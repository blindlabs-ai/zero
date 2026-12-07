//! Scalar GPR instruction symbolic execution and flag updates for raw `x86_64` bytes.

use crate::tv::smt2::{
    SmtBuilder, TvError, bv_i64, bv_lzcnt64, bv_popcnt64, bv_tzcnt64, bv_u64, bvadd, bvand, bvashr,
    bveq, bvlshr, bvmul, bvneg, bvnot, bvor, bvsdiv, bvshl, bvslt, bvsrem, bvsub, bvudiv, bvurem,
    concat, extract, sign_extend, smt_ite, zero_extend,
};

use super::mem::{extract_w, mask_for_width, read_rm, write_rm, zext_to_64};
use super::scalar_flags::{eval_alu_with_flags, update_shift_cl_flags, update_shift_imm_flags};
use super::{
    ExecState, FlagsState, RAX, RBP, RCX, RDX, RSP, RegVal, RmOperand, ShiftOp, StepCtx, X86AluOp,
    X86Op,
};

fn width_bytes(width: u16) -> u8 {
    match width {
        64 => 8,
        32 => 4,
        16 => 2,
        _ => 1,
    }
}

fn update_test_flags(
    builder: &mut SmtBuilder,
    state: &mut ExecState,
    res_w: &str,
    conc_res: Option<u64>,
    width: u16,
    tag: &str,
) {
    let zero_w = bv_u64(0, width);
    let res_sym = builder.define_bv(&format!("{tag}_tst"), width, res_w);
    state.flags = FlagsState {
        zf: bveq(&res_sym, &zero_w),
        sf: bveq(&extract(width - 1, width - 1, &res_sym), "#b1"),
        cf: "false".to_owned(),
        of: "false".to_owned(),
        conc_zf: conc_res.map(|r| mask_for_width(r, width) == 0),
        conc_sf: conc_res.map(|r| ((r >> u32::from(width - 1)) & 1) == 1),
        conc_cf: Some(false),
        conc_of: Some(false),
    };
}

fn zero_flags() -> FlagsState {
    FlagsState {
        zf: "true".to_owned(),
        sf: "false".to_owned(),
        cf: "false".to_owned(),
        of: "false".to_owned(),
        conc_zf: Some(true),
        conc_sf: Some(false),
        conc_cf: Some(false),
        conc_of: Some(false),
    }
}

fn shift_bv(op: ShiftOp, lw: &str, sh: &str) -> String {
    match op {
        ShiftOp::Shl => bvshl(lw, sh),
        ShiftOp::Ushr => bvlshr(lw, sh),
        ShiftOp::Shr => bvashr(lw, sh),
    }
}

fn shift_conc(op: ShiftOp, l: u64, s: u32, width: u16) -> u64 {
    match op {
        ShiftOp::Shl => mask_for_width(l.wrapping_shl(s), width),
        ShiftOp::Ushr => mask_for_width(l, width).wrapping_shr(s),
        ShiftOp::Shr if width == 32 => ((l as i32).wrapping_shr(s) as u32) as u64,
        ShiftOp::Shr => (l as i64).wrapping_shr(s) as u64,
    }
}

fn read_rm_opt(
    ctx: &mut StepCtx<'_>,
    state: &ExecState,
    rm: RmOperand,
    sz: u8,
    signed: bool,
    tag: &str,
) -> Result<Option<RegVal>, TvError> {
    let (v, trapped) = read_rm(ctx.builder, state, ctx.ir, ctx.inputs, rm, sz, signed, tag)?;
    if trapped {
        ctx.push_trap();
        Ok(None)
    } else {
        Ok(Some(v))
    }
}

fn finish_write_rm(
    ctx: &mut StepCtx<'_>,
    mut state: ExecState,
    rm: RmOperand,
    rv: RegVal,
    sz: u8,
    tag: &str,
) -> Result<(), TvError> {
    if write_rm(ctx.builder, &mut state, ctx.ir, rm, rv, sz, tag)? {
        ctx.push_trap();
    } else {
        ctx.push_next(state);
    }
    Ok(())
}

fn eval_alu_or_xor(
    ctx: &mut StepCtx<'_>,
    state: &mut ExecState,
    op: X86AluOp,
    same_xor: bool,
    lw: &str,
    rw: &str,
    lc: Option<u64>,
    rc: Option<u64>,
    width: u16,
    tag: &str,
) -> (String, Option<u64>) {
    if same_xor {
        state.flags = zero_flags();
        (bv_u64(0, width), Some(0))
    } else {
        eval_alu_with_flags(ctx.builder, state, op, lw, rw, lc, rc, width, tag)
    }
}

pub(super) fn exec_scalar_op(
    ctx: &mut StepCtx<'_>,
    mut state: ExecState,
    op: X86Op,
) -> Result<(), TvError> {
    let tag = ctx.tag.clone();
    match op {
        X86Op::Push(r) => {
            state.rsp_off -= 8;
            let v = state.regs[usize::from(r)].clone();
            state.stack.insert(state.rsp_off, v);
            ctx.push_next(state);
        }
        X86Op::Pop(r) => {
            let v = state.stack.remove(&state.rsp_off).ok_or_else(|| {
                TvError::LoweringStructure(format!(
                    "pop from uninitialized stack slot at rsp_off={}",
                    state.rsp_off
                ))
            })?;
            state.regs[usize::from(r)] = v;
            state.rsp_off += 8;
            ctx.push_next(state);
        }
        X86Op::Leave => {
            let bp_off = state.regs[usize::from(RBP)].stack_off.ok_or_else(|| {
                TvError::LoweringStructure("leave without active frame pointer".to_owned())
            })?;
            state.rsp_off = bp_off;
            let saved_bp = state.stack.remove(&state.rsp_off).ok_or_else(|| {
                TvError::LoweringStructure(format!(
                    "leave pop from uninitialized stack slot at rsp_off={}",
                    state.rsp_off
                ))
            })?;
            state.regs[usize::from(RBP)] = saved_bp;
            state.rsp_off += 8;
            ctx.push_next(state);
        }
        X86Op::MovImm { dst, imm, width64 } => {
            let v = if width64 {
                imm as u64
            } else {
                imm as u32 as u64
            };
            state.regs[usize::from(dst)] = RegVal::imm(ctx.builder, &tag, v);
            ctx.push_next(state);
        }
        X86Op::MovRmImm32 { rm, imm, width64 } => {
            let v = if width64 {
                i64::from(imm) as u64
            } else {
                imm as u32 as u64
            };
            let rv = RegVal::imm(ctx.builder, &tag, v);
            let sz = if width64 { 8 } else { 4 };
            if write_rm(ctx.builder, &mut state, ctx.ir, rm, rv, sz, &tag)? {
                ctx.push_trap();
            } else {
                ctx.push_next(state);
            }
        }
        X86Op::MovRmReg { rm, reg, bytes } => {
            let mut rv = state.regs[usize::from(reg)].clone();
            if reg == RSP && bytes == 8 {
                rv.stack_off = Some(state.rsp_off);
            }
            if write_rm(ctx.builder, &mut state, ctx.ir, rm, rv, bytes, &tag)? {
                ctx.push_trap();
            } else {
                ctx.push_next(state);
            }
        }
        X86Op::MovRegRm {
            reg,
            rm,
            bytes,
            signed,
        } => {
            let (mut rv, trapped) = read_rm(
                ctx.builder,
                &state,
                ctx.ir,
                ctx.inputs,
                rm,
                bytes,
                signed,
                &tag,
            )?;
            if trapped {
                ctx.push_trap();
            } else {
                if matches!(rm, RmOperand::Reg(r) if r == RSP) && bytes == 8 && !signed {
                    rv.stack_off = Some(state.rsp_off);
                }
                state.regs[usize::from(reg)] = rv;
                ctx.push_next(state);
            }
        }
        X86Op::Lea { reg, addr, width } => {
            let (mut bv, mut conc, mut ptr, mut stack_off) = match addr.base {
                Some(r) if r == RSP && addr.index.is_none() => (
                    bvadd(&state.regs[usize::from(RSP)].bv, &bv_i64(state.rsp_off, 64)),
                    None,
                    None,
                    Some(state.rsp_off),
                ),
                Some(r) => {
                    let rv = &state.regs[usize::from(r)];
                    let soff = if addr.index.is_none() {
                        rv.stack_off
                    } else {
                        None
                    };
                    (rv.bv.clone(), rv.concrete, rv.ptr, soff)
                }
                None => (bv_u64(0, 64), Some(0u64), None, None),
            };
            if let Some((idx_r, scale)) = addr.index {
                let iv = &state.regs[usize::from(idx_r)];
                let term = if scale == 1 {
                    iv.bv.clone()
                } else {
                    bvmul(&iv.bv, &bv_u64(u64::from(scale), 64))
                };
                bv = bvadd(&bv, &term);
                conc = conc
                    .zip(iv.concrete)
                    .map(|(b, i)| b.wrapping_add(i.wrapping_mul(u64::from(scale))));
                ptr = iv.concrete.and_then(|i| {
                    ptr.map(|(b_id, off)| {
                        (
                            b_id,
                            off.wrapping_add((i as i64).wrapping_mul(i64::from(scale))),
                        )
                    })
                });
            }
            if addr.disp != 0 {
                bv = bvadd(&bv, &bv_i64(i64::from(addr.disp), 64));
                conc = conc.map(|c| c.wrapping_add(i64::from(addr.disp) as u64));
                ptr = ptr.map(|(b_id, off)| (b_id, off.wrapping_add(i64::from(addr.disp))));
                stack_off = stack_off.map(|o| o.wrapping_add(i64::from(addr.disp)));
            }
            if width < 64 {
                bv = zext_to_64(&extract_w(&bv, width), width);
                conc = conc.map(|c| mask_for_width(c, width));
                ptr = None;
                stack_off = None;
            }
            state.regs[usize::from(reg)] = RegVal {
                bv: ctx.builder.define_bv(&tag, 64, &bv),
                concrete: conc,
                ptr,
                stack_off,
            };
            ctx.push_next(state);
        }
        X86Op::AluRmReg { op, rm, reg, width } => {
            let sz = width_bytes(width);
            let Some(lhs) = read_rm_opt(ctx, &state, rm, sz, false, &tag)? else {
                return Ok(());
            };
            let rhs = &state.regs[usize::from(reg)];
            let (lw, rw) = (extract_w(&lhs.bv, width), extract_w(&rhs.bv, width));
            let same = matches!(op, X86AluOp::Xor) && matches!(rm, RmOperand::Reg(r) if r == reg);
            let rc = rhs.concrete;
            let (expr, conc) = eval_alu_or_xor(
                ctx,
                &mut state,
                op,
                same,
                &lw,
                &rw,
                lhs.concrete,
                rc,
                width,
                &tag,
            );
            if !matches!(op, X86AluOp::Cmp) {
                let res64 = ctx.builder.define_bv(&tag, 64, &zext_to_64(&expr, width));
                return finish_write_rm(ctx, state, rm, RegVal::val(res64, conc, None), sz, &tag);
            }
            ctx.push_next(state);
        }
        X86Op::AluRegRm { op, reg, rm, width } => {
            let sz = width_bytes(width);
            let Some(rhs) = read_rm_opt(ctx, &state, rm, sz, false, &tag)? else {
                return Ok(());
            };
            let lhs = state.regs[usize::from(reg)].clone();
            let (lw, rw) = (extract_w(&lhs.bv, width), extract_w(&rhs.bv, width));
            let same = matches!(op, X86AluOp::Xor) && matches!(rm, RmOperand::Reg(r) if r == reg);
            let (expr, conc) = eval_alu_or_xor(
                ctx,
                &mut state,
                op,
                same,
                &lw,
                &rw,
                lhs.concrete,
                rhs.concrete,
                width,
                &tag,
            );
            if !matches!(op, X86AluOp::Cmp) {
                let res64 = ctx.builder.define_bv(&tag, 64, &zext_to_64(&expr, width));
                let ptr = match (op, rhs.concrete) {
                    (X86AluOp::Add, Some(c)) => lhs.ptr.map(|(b, o)| (b, o.wrapping_add(c as i64))),
                    (X86AluOp::Sub, Some(c)) => lhs.ptr.map(|(b, o)| (b, o.wrapping_sub(c as i64))),
                    _ => None,
                };
                state.regs[usize::from(reg)] = RegVal::val(res64, conc, ptr);
            }
            ctx.push_next(state);
        }
        X86Op::AluRmImm { op, rm, imm, width } => {
            if matches!(rm, RmOperand::Reg(r) if r == RSP)
                && width == 64
                && matches!(op, X86AluOp::Add | X86AluOp::Sub)
            {
                if matches!(op, X86AluOp::Sub) {
                    state.rsp_off -= imm
                } else {
                    state.rsp_off += imm
                }
                ctx.push_next(state);
                return Ok(());
            }
            let sz = width_bytes(width);
            let Some(lhs) = read_rm_opt(ctx, &state, rm, sz, false, &tag)? else {
                return Ok(());
            };
            let (lw, rw) = (extract_w(&lhs.bv, width), bv_i64(imm, width));
            let rc = Some(mask_for_width(imm as u64, width));
            let (expr, conc) = eval_alu_with_flags(
                ctx.builder,
                &mut state,
                op,
                &lw,
                &rw,
                lhs.concrete,
                rc,
                width,
                &tag,
            );
            if !matches!(op, X86AluOp::Cmp) {
                let res64 = ctx.builder.define_bv(&tag, 64, &zext_to_64(&expr, width));
                let delta = match (width, op) {
                    (64, X86AluOp::Add) => Some(imm),
                    (64, X86AluOp::Sub) => Some(-imm),
                    _ => None,
                };
                let rv = RegVal {
                    bv: res64,
                    concrete: conc,
                    ptr: delta.and_then(|d| lhs.ptr.map(|(b, o)| (b, o.wrapping_add(d)))),
                    stack_off: delta.and_then(|d| lhs.stack_off.map(|o| o.wrapping_add(d))),
                };
                return finish_write_rm(ctx, state, rm, rv, sz, &tag);
            }
            ctx.push_next(state);
        }
        X86Op::TestRmReg { rm, reg, width } => {
            let Some(lhs) = read_rm_opt(ctx, &state, rm, width_bytes(width), false, &tag)? else {
                return Ok(());
            };
            let rhs = &state.regs[usize::from(reg)];
            let res_w = bvand(&extract_w(&lhs.bv, width), &extract_w(&rhs.bv, width));
            let conc_res = lhs
                .concrete
                .zip(rhs.concrete)
                .map(|(l, r)| mask_for_width(l & r, width));
            update_test_flags(ctx.builder, &mut state, &res_w, conc_res, width, &tag);
            ctx.push_next(state);
        }
        X86Op::TestRmImm { rm, imm, width } => {
            let Some(lhs) = read_rm_opt(ctx, &state, rm, width_bytes(width), false, &tag)? else {
                return Ok(());
            };
            let res_w = bvand(&extract_w(&lhs.bv, width), &bv_i64(i64::from(imm), width));
            let conc_res = lhs
                .concrete
                .map(|l| mask_for_width(l & (i64::from(imm) as u64), width));
            update_test_flags(ctx.builder, &mut state, &res_w, conc_res, width, &tag);
            ctx.push_next(state);
        }
        X86Op::ShiftImm { op, rm, imm, width } => {
            let sz = width_bytes(width);
            let Some(lhs) = read_rm_opt(ctx, &state, rm, sz, false, &tag)? else {
                return Ok(());
            };
            let sh_u16 = u16::from(imm) & (width - 1);
            let lw = extract_w(&lhs.bv, width);
            let expr = shift_bv(op, &lw, &bv_u64(u64::from(sh_u16), width));
            let conc = lhs
                .concrete
                .map(|l| shift_conc(op, l, u32::from(sh_u16), width));
            update_shift_imm_flags(
                ctx.builder,
                &mut state,
                op,
                &lw,
                &expr,
                lhs.concrete,
                conc,
                sh_u16,
                width,
                &tag,
            );
            let res64 = ctx.builder.define_bv(&tag, 64, &zext_to_64(&expr, width));
            return finish_write_rm(ctx, state, rm, RegVal::val(res64, conc, None), sz, &tag);
        }
        X86Op::ShiftCl { op, rm, width } => {
            let sz = width_bytes(width);
            let Some(lhs) = read_rm_opt(ctx, &state, rm, sz, false, &tag)? else {
                return Ok(());
            };
            let cl = &state.regs[usize::from(RCX)];
            let (lw, cw) = (
                extract_w(&lhs.bv, width),
                bvand(
                    &extract_w(&cl.bv, width),
                    &bv_u64(u64::from(width - 1), width),
                ),
            );
            let expr = shift_bv(op, &lw, &cw);
            let conc = lhs
                .concrete
                .zip(cl.concrete)
                .map(|(l, c)| shift_conc(op, l, (c as u32) & u32::from(width - 1), width));
            let cl_c = cl.concrete;
            update_shift_cl_flags(
                ctx.builder,
                &mut state,
                op,
                &lw,
                &cw,
                &expr,
                lhs.concrete,
                cl_c,
                conc,
                width,
                &tag,
            );
            let res64 = ctx.builder.define_bv(&tag, 64, &zext_to_64(&expr, width));
            return finish_write_rm(ctx, state, rm, RegVal::val(res64, conc, None), sz, &tag);
        }
        X86Op::ShrdImm {
            rm,
            reg,
            imm,
            width,
        } => {
            let sz = width_bytes(width);
            let (lhs, trapped) =
                read_rm(ctx.builder, &state, ctx.ir, ctx.inputs, rm, sz, false, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let sh = u64::from(imm) & u64::from(width - 1);
            let rhs = &state.regs[usize::from(reg)];
            let lw = extract_w(&lhs.bv, width);
            let rw = extract_w(&rhs.bv, width);
            let (expr, conc) = if sh == 0 {
                (lw, lhs.concrete.map(|l| mask_for_width(l, width)))
            } else {
                let inv = u64::from(width) - sh;
                let expr = bvor(
                    &bvshl(&rw, &bv_u64(inv, width)),
                    &bvlshr(&lw, &bv_u64(sh, width)),
                );
                let conc = lhs.concrete.zip(rhs.concrete).map(|(l, r)| {
                    let lm = mask_for_width(l, width);
                    let rm_v = mask_for_width(r, width);
                    mask_for_width((lm >> sh) | (rm_v << inv), width)
                });
                (expr, conc)
            };
            let res64 = ctx.builder.define_bv(&tag, 64, &zext_to_64(&expr, width));
            let rv = RegVal::val(res64, conc, None);
            if write_rm(ctx.builder, &mut state, ctx.ir, rm, rv, sz, &tag)? {
                ctx.push_trap();
            } else {
                ctx.push_next(state);
            }
        }
        X86Op::ShrdCl { rm, reg, width } => {
            let sz = width_bytes(width);
            let Some(lhs) = read_rm_opt(ctx, &state, rm, sz, false, &tag)? else {
                return Ok(());
            };
            let (cl, rhs) = (&state.regs[usize::from(RCX)], &state.regs[usize::from(reg)]);
            let (lw, rw) = (extract_w(&lhs.bv, width), extract_w(&rhs.bv, width));
            let sh = bvand(
                &extract_w(&cl.bv, width),
                &bv_u64(u64::from(width - 1), width),
            );
            let inv = bvsub(&bv_u64(u64::from(width), width), &sh);
            let shifted = bvor(&bvshl(&rw, &inv), &bvlshr(&lw, &sh));
            let expr = smt_ite(&bveq(&sh, &bv_u64(0, width)), &lw, &shifted);
            let conc = lhs
                .concrete
                .zip(rhs.concrete)
                .zip(cl.concrete)
                .map(|((l, r), c)| {
                    let (s, lm) = ((c as u32) & u32::from(width - 1), mask_for_width(l, width));
                    if s == 0 {
                        lm
                    } else {
                        mask_for_width(
                            (lm >> s) | (mask_for_width(r, width) << (u32::from(width) - s)),
                            width,
                        )
                    }
                });
            let res64 = ctx.builder.define_bv(&tag, 64, &zext_to_64(&expr, width));
            return finish_write_rm(ctx, state, rm, RegVal::val(res64, conc, None), sz, &tag);
        }
        X86Op::Not { rm, width } | X86Op::Neg { rm, width } => {
            let sz = width_bytes(width);
            let Some(lhs) = read_rm_opt(ctx, &state, rm, sz, false, &tag)? else {
                return Ok(());
            };
            let lw = extract_w(&lhs.bv, width);
            let is_not = matches!(op, X86Op::Not { .. });
            let expr = if is_not { bvnot(&lw) } else { bvneg(&lw) };
            let conc = lhs
                .concrete
                .map(|l| mask_for_width(if is_not { !l } else { l.wrapping_neg() }, width));
            let res64 = ctx.builder.define_bv(&tag, 64, &zext_to_64(&expr, width));
            return finish_write_rm(ctx, state, rm, RegVal::val(res64, conc, None), sz, &tag);
        }
        X86Op::MulU64 { rm } | X86Op::ImulI64 { rm } => {
            let signed = matches!(op, X86Op::ImulI64 { .. });
            let Some(rhs) = read_rm_opt(ctx, &state, rm, 8, signed, &tag)? else {
                return Ok(());
            };
            let lhs = &state.regs[usize::from(RAX)];
            let prod = if signed {
                bvmul(&sign_extend(64, &lhs.bv), &sign_extend(64, &rhs.bv))
            } else {
                bvmul(&zero_extend(64, &lhs.bv), &zero_extend(64, &rhs.bv))
            };
            let lo = ctx
                .builder
                .define_bv(&format!("{tag}_lo"), 64, &extract(63, 0, &prod));
            let hi = ctx
                .builder
                .define_bv(&format!("{tag}_hi"), 64, &extract(127, 64, &prod));
            let conc = lhs.concrete.zip(rhs.concrete).map(|(l, r)| {
                if signed {
                    (i128::from(l as i64) * i128::from(r as i64)) as u128
                } else {
                    u128::from(l) * u128::from(r)
                }
            });
            state.regs[usize::from(RAX)] = RegVal::val(lo, conc.map(|p| p as u64), None);
            state.regs[usize::from(RDX)] =
                RegVal::val(hi, conc.map(|p| ((p >> 32) >> 32) as u64), None);
            ctx.push_next(state);
        }
        X86Op::Cqo => {
            let rax = &state.regs[usize::from(RAX)];
            let sign = smt_ite(
                &bvslt(&rax.bv, &bv_u64(0, 64)),
                &bv_i64(-1, 64),
                &bv_u64(0, 64),
            );
            let hi = ctx.builder.define_bv(&tag, 64, &sign);
            let conc = rax
                .concrete
                .map(|v| if (v as i64) < 0 { u64::MAX } else { 0 });
            state.regs[usize::from(RDX)] = RegVal::val(hi, conc, None);
            ctx.push_next(state);
        }
        X86Op::DivU64 { rm } => step_div_128_64(ctx, state, rm, false, &tag)?,
        X86Op::IdivI64 { rm } => step_div_128_64(ctx, state, rm, true, &tag)?,
        X86Op::Imul2 { reg, rm, width } => {
            let Some(rhs) = read_rm_opt(ctx, &state, rm, width_bytes(width), false, &tag)? else {
                return Ok(());
            };
            let lhs = &state.regs[usize::from(reg)];
            let prod = bvmul(&extract_w(&lhs.bv, width), &extract_w(&rhs.bv, width));
            let res64 = ctx.builder.define_bv(&tag, 64, &zext_to_64(&prod, width));
            let conc = lhs
                .concrete
                .zip(rhs.concrete)
                .map(|(l, r)| mask_for_width(l.wrapping_mul(r), width));
            state.regs[usize::from(reg)] = RegVal::val(res64, conc, None);
            ctx.push_next(state);
        }
        X86Op::Imul3 {
            reg,
            rm,
            imm,
            width,
        } => {
            let Some(lhs) = read_rm_opt(ctx, &state, rm, width_bytes(width), false, &tag)? else {
                return Ok(());
            };
            let prod = bvmul(&extract_w(&lhs.bv, width), &bv_i64(i64::from(imm), width));
            let res64 = ctx.builder.define_bv(&tag, 64, &zext_to_64(&prod, width));
            let conc = lhs
                .concrete
                .map(|l| mask_for_width(l.wrapping_mul(i64::from(imm) as u64), width));
            state.regs[usize::from(reg)] = RegVal::val(res64, conc, None);
            ctx.push_next(state);
        }
        X86Op::Cmovcc { cc, reg, rm, width } => {
            let Some(src) = read_rm_opt(ctx, &state, rm, width_bytes(width), false, &tag)? else {
                return Ok(());
            };
            let (cond_sym, cond_conc) = state.flags.eval_cc(cc);
            let dst_old = &state.regs[usize::from(reg)];
            let (new_bv, new_conc, new_ptr) = match cond_conc {
                Some(true) => (src.bv.clone(), src.concrete, src.ptr),
                Some(false) => (dst_old.bv.clone(), dst_old.concrete, dst_old.ptr),
                None => (
                    ctx.builder
                        .define_bv(&tag, 64, &smt_ite(&cond_sym, &src.bv, &dst_old.bv)),
                    None,
                    None,
                ),
            };
            state.regs[usize::from(reg)] = RegVal::val(
                zext_to_64(&extract_w(&new_bv, width), width),
                new_conc.map(|c| mask_for_width(c, width)),
                new_ptr,
            );
            ctx.push_next(state);
        }
        X86Op::Setcc { cc, rm } => {
            let (cond_sym, cond_conc) = state.flags.eval_cc(cc);
            let bv = ctx.builder.define_bv(
                &tag,
                64,
                &smt_ite(&cond_sym, &bv_u64(1, 64), &bv_u64(0, 64)),
            );
            return finish_write_rm(
                ctx,
                state,
                rm,
                RegVal::val(bv, cond_conc.map(u64::from), None),
                1,
                &tag,
            );
        }
        X86Op::Popcnt { reg, rm, width }
        | X86Op::Tzcnt { reg, rm, width }
        | X86Op::Lzcnt { reg, rm, width } => {
            let Some(src) = read_rm_opt(ctx, &state, rm, width_bytes(width), false, &tag)? else {
                return Ok(());
            };
            let val = zext_to_64(&extract_w(&src.bv, width), width);
            let (out, conc) = match op {
                X86Op::Popcnt { .. } => (
                    bv_popcnt64(ctx.builder, &val),
                    src.concrete
                        .map(|v| u64::from(mask_for_width(v, width).count_ones())),
                ),
                X86Op::Tzcnt { .. } => (
                    bv_tzcnt64(ctx.builder, &val),
                    src.concrete.map(|v| {
                        let m = mask_for_width(v, width);
                        if m == 0 {
                            u64::from(width)
                        } else {
                            u64::from(m.trailing_zeros())
                        }
                    }),
                ),
                _ => (
                    bv_lzcnt64(ctx.builder, &val),
                    src.concrete.map(|v| {
                        let m = mask_for_width(v, width);
                        if width == 32 {
                            u64::from((m as u32).leading_zeros())
                        } else {
                            u64::from(m.leading_zeros())
                        }
                    }),
                ),
            };
            state.regs[usize::from(reg)] = RegVal::val(out, conc, None);
            ctx.push_next(state);
        }
        other => {
            return Err(TvError::UnsupportedIr(format!(
                "non-scalar op routed to scalar executor: {other:?}"
            )));
        }
    }
    Ok(())
}

/// Steps 128-by-64 division (`0xF7 /6` unsigned `div`, `/7` signed `idiv`).
fn step_div_128_64(
    ctx: &mut StepCtx<'_>,
    mut state: ExecState,
    rm: RmOperand,
    signed: bool,
    tag: &str,
) -> Result<(), TvError> {
    let (rhs, trapped) = read_rm(ctx.builder, &state, ctx.ir, ctx.inputs, rm, 8, signed, tag)?;
    if trapped {
        ctx.push_trap();
        return Ok(());
    }
    let (q_expr, r_expr) =
        if !signed && crate::tv::sexpr::is_zero_bv_lit(&state.regs[usize::from(RDX)].bv) {
            let rax = &state.regs[usize::from(RAX)].bv;
            (bvudiv(rax, &rhs.bv), bvurem(rax, &rhs.bv))
        } else {
            let dividend = concat(
                &state.regs[usize::from(RDX)].bv,
                &state.regs[usize::from(RAX)].bv,
            );
            let (divisor, q_128, r_128) = if signed {
                let d = sign_extend(64, &rhs.bv);
                (d.clone(), bvsdiv(&dividend, &d), bvsrem(&dividend, &d))
            } else {
                let d = zero_extend(64, &rhs.bv);
                (d.clone(), bvudiv(&dividend, &d), bvurem(&dividend, &d))
            };
            let _ = divisor;
            (extract(63, 0, &q_128), extract(63, 0, &r_128))
        };
    let q = ctx.builder.define_bv(&format!("{tag}_q"), 64, &q_expr);
    let rem = ctx.builder.define_bv(&format!("{tag}_r"), 64, &r_expr);
    state.regs[usize::from(RAX)] = RegVal::sym(q);
    state.regs[usize::from(RDX)] = RegVal::sym(rem);
    ctx.push_next(state);
    Ok(())
}
