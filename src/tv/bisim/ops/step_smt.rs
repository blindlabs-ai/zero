//! Pure-`QF_BV` symbolic instruction stepper over decoded `x86_64`/AVX2 step bytes.

use crate::tv::smt2::{
    SmtBuilder, TvError, bv_lzcnt64, bv_popcnt64, bv_tzcnt64, bv_u64, bvand, bvashr, bveq, bvlshr,
    bvne, bvneg, bvnot, bvshl, extract, smt_ite,
};
use crate::tv::x86_decode::decode::decode_insn;
use crate::tv::x86_decode::mem::{extend_to_ymm256, extract_w, zext_to_64};
use crate::tv::x86_decode::{RCX, RmOperand, ShiftOp, X86AluOp, X86Op};

use super::super::consts::MAX_STEP_INSNS;
use super::mem_buf::{
    BisimState, apply_alu_flags, apply_shift_cl_flags, apply_shift_imm_flags, eval_cc, eval_lea_bv,
    read_scalar_rm, shift_ptr, width_bytes, write_gpr, write_scalar_rm,
};
use super::step_vex::step_vex_op;

/// Decodes and symbolically executes one straight-line loop step (`code_bytes`).
pub fn exec_step_bytes(
    builder: &mut SmtBuilder,
    state: &mut BisimState,
    code_bytes: &[u8],
) -> Result<usize, TvError> {
    if code_bytes.is_empty() {
        return Err(TvError::LoweringStructure(
            "bisim step machine byte slice is empty".to_owned(),
        ));
    }
    let mut pc = 0usize;
    let mut insns = 0usize;
    while pc < code_bytes.len() {
        let decoded = decode_insn(code_bytes, pc)?;
        insns += 1;
        if insns > MAX_STEP_INSNS {
            return Err(TvError::UnsupportedIr(format!(
                "bisim step exceeded {MAX_STEP_INSNS} instructions"
            )));
        }
        let tag = format!("bs_{insns}_p{pc}");
        match decoded.op {
            X86Op::Nop => {}
            X86Op::Ret => return Ok(insns),
            X86Op::Jmp { target } | X86Op::Jcc { target, .. } => {
                return Err(TvError::UnsupportedIr(format!(
                    "control-flow branch to {target} is disallowed inside 1-step bisimulation"
                )));
            }
            op => step_single_op(builder, state, op, &tag)?,
        }
        pc = decoded.next_pc;
    }
    Ok(insns)
}

fn eval_conc_alu(op: X86AluOp, a: u64, b: u64, width: u16) -> Option<u64> {
    if !matches!(width, 32 | 64) {
        return None;
    }
    let mask = if width == 32 { 0xFFFF_FFFF } else { u64::MAX };
    let (lhs, rhs) = (a & mask, b & mask);
    let res = match op {
        X86AluOp::Add => lhs.wrapping_add(rhs),
        X86AluOp::Sub => lhs.wrapping_sub(rhs),
        X86AluOp::And => lhs & rhs,
        X86AluOp::Or => lhs | rhs,
        X86AluOp::Xor => lhs ^ rhs,
        X86AluOp::Cmp | X86AluOp::Sbb => return None,
    };
    Some(res & mask)
}

fn step_single_op(
    builder: &mut SmtBuilder,
    state: &mut BisimState,
    op: X86Op,
    tag: &str,
) -> Result<(), TvError> {
    match op {
        X86Op::Vzeroupper { zero_all } => {
            for r in 0..16 {
                let expr = if zero_all {
                    bv_u64(0, 256)
                } else {
                    extend_to_ymm256(&extract(127, 0, &state.ymms[r]), 128)
                };
                state.ymms[r] = builder.define_bv(&format!("{tag}_vzu{r}"), 256, &expr);
            }
        }
        X86Op::MovImm { dst, imm, width64 } => {
            let imm_u64 = if width64 {
                imm as u64
            } else {
                u64::from(imm as u32)
            };
            let val = bv_u64(imm_u64, 64);
            write_gpr(builder, state, dst, &val, 8, tag);
            state.conc_regs[usize::from(dst)] = Some(imm_u64);
        }
        X86Op::MovRmImm32 { rm, imm, width64 } => {
            let bytes = if width64 { 8 } else { 4 };
            let imm_u64 = if width64 {
                i64::from(imm) as u64
            } else {
                u64::from(imm as u32)
            };
            let val = bv_u64(imm_u64, 64);
            write_scalar_rm(builder, state, rm, &val, bytes, tag)?;
            if let RmOperand::Reg(dst) = rm {
                state.conc_regs[usize::from(dst)] = Some(imm_u64);
            }
        }
        X86Op::MovRmReg { rm, reg, bytes } => {
            let src = state.regs[usize::from(reg)].clone();
            let ptr = state.ptrs[usize::from(reg)];
            let conc = state.conc_regs[usize::from(reg)];
            write_scalar_rm(builder, state, rm, &src, bytes, tag)?;
            if let RmOperand::Reg(dst) = rm {
                if bytes == 8 {
                    state.ptrs[usize::from(dst)] = ptr;
                    state.conc_regs[usize::from(dst)] = conc;
                } else if bytes == 4 {
                    state.conc_regs[usize::from(dst)] = conc.map(|v| u64::from(v as u32));
                }
            }
        }
        X86Op::MovRegRm {
            reg,
            rm,
            bytes,
            signed,
        } => {
            let val = read_scalar_rm(builder, state, rm, bytes, signed, tag)?;
            write_gpr(builder, state, reg, &val, bytes.max(4), tag);
            if let RmOperand::Reg(src) = rm {
                let sc = state.conc_regs[usize::from(src)];
                if bytes == 8 {
                    state.ptrs[usize::from(reg)] = state.ptrs[usize::from(src)];
                    state.conc_regs[usize::from(reg)] = sc;
                } else if bytes == 4 {
                    state.conc_regs[usize::from(reg)] = sc.map(|v| {
                        if signed {
                            i64::from(v as i32) as u64
                        } else {
                            u64::from(v as u32)
                        }
                    });
                }
            }
        }
        X86Op::Lea { reg, addr, width } => {
            let base_ptr = addr.base.and_then(|b| state.ptrs[usize::from(b)]);
            let val = eval_lea_bv(builder, state, addr, width, tag);
            write_gpr(
                builder,
                state,
                reg,
                &val,
                if width == 64 { 8 } else { 4 },
                tag,
            );
            if width == 64 && addr.index.is_none() {
                state.ptrs[usize::from(reg)] = base_ptr.map(|p| shift_ptr(p, i64::from(addr.disp)));
            }
        }
        X86Op::AluRmReg { op, rm, reg, width } => {
            let saved_conc = match rm {
                RmOperand::Reg(d) => state.conc_regs[usize::from(d)],
                RmOperand::Mem(_) | RmOperand::RipConst { .. } => None,
            };
            let lhs = read_scalar_rm(builder, state, rm, width_bytes(width), false, tag)?;
            let rhs = state.regs[usize::from(reg)].clone();
            let res = apply_alu_flags(builder, state, op, &lhs, &rhs, width, tag);
            if !matches!(op, X86AluOp::Cmp) {
                write_scalar_rm(builder, state, rm, &res, width_bytes(width), tag)?;
                if let RmOperand::Reg(d) = rm {
                    state.conc_regs[usize::from(d)] =
                        if matches!(op, X86AluOp::Xor) && d == reg && matches!(width, 32 | 64) {
                            Some(0)
                        } else if let (Some(a), Some(b)) =
                            (saved_conc, state.conc_regs[usize::from(reg)])
                        {
                            eval_conc_alu(op, a, b, width)
                        } else {
                            None
                        };
                }
            }
        }
        X86Op::AluRegRm { op, reg, rm, width } => {
            let saved_conc = state.conc_regs[usize::from(reg)];
            let rhs_conc = match rm {
                RmOperand::Reg(s) => state.conc_regs[usize::from(s)],
                RmOperand::Mem(_) | RmOperand::RipConst { .. } => None,
            };
            let lhs = state.regs[usize::from(reg)].clone();
            let rhs = read_scalar_rm(builder, state, rm, width_bytes(width), false, tag)?;
            let res = apply_alu_flags(builder, state, op, &lhs, &rhs, width, tag);
            if !matches!(op, X86AluOp::Cmp) {
                write_gpr(builder, state, reg, &res, width_bytes(width).max(4), tag);
                state.conc_regs[usize::from(reg)] = if matches!(op, X86AluOp::Xor)
                    && matches!(rm, RmOperand::Reg(s) if s == reg)
                    && matches!(width, 32 | 64)
                {
                    Some(0)
                } else if let (Some(a), Some(b)) = (saved_conc, rhs_conc) {
                    eval_conc_alu(op, a, b, width)
                } else {
                    None
                };
            }
        }
        X86Op::AluRmImm { op, rm, imm, width } => {
            let (saved_ptr, saved_conc) = match rm {
                RmOperand::Reg(r) => (
                    if width == 64 {
                        state.ptrs[usize::from(r)]
                    } else {
                        None
                    },
                    state.conc_regs[usize::from(r)],
                ),
                RmOperand::Mem(_) | RmOperand::RipConst { .. } => (None, None),
            };
            let lhs = read_scalar_rm(builder, state, rm, width_bytes(width), false, tag)?;
            let rhs = builder.define_bv(&format!("{tag}_imm"), 64, &bv_u64(imm as u64, 64));
            let res = apply_alu_flags(builder, state, op, &lhs, &rhs, width, tag);
            if !matches!(op, X86AluOp::Cmp) {
                write_scalar_rm(builder, state, rm, &res, width_bytes(width), tag)?;
                if let RmOperand::Reg(r) = rm {
                    if let Some(ptr) = saved_ptr {
                        state.ptrs[usize::from(r)] = match op {
                            X86AluOp::Add => Some(shift_ptr(ptr, imm)),
                            X86AluOp::Sub => Some(shift_ptr(ptr, -imm)),
                            _ => None,
                        };
                    }
                    state.conc_regs[usize::from(r)] =
                        saved_conc.and_then(|a| eval_conc_alu(op, a, imm as u64, width));
                }
            }
        }
        X86Op::TestRmReg { rm, reg, width } => {
            let lhs = read_scalar_rm(builder, state, rm, width_bytes(width), false, tag)?;
            let rhs = state.regs[usize::from(reg)].clone();
            apply_alu_flags(builder, state, X86AluOp::And, &lhs, &rhs, width, tag);
        }
        X86Op::TestRmImm { rm, imm, width } => {
            let lhs = read_scalar_rm(builder, state, rm, width_bytes(width), false, tag)?;
            let rhs = builder.define_bv(
                &format!("{tag}_timm"),
                64,
                &bv_u64(i64::from(imm) as u64, 64),
            );
            apply_alu_flags(builder, state, X86AluOp::And, &lhs, &rhs, width, tag);
        }
        X86Op::ShiftImm { op, rm, imm, width } => {
            let val = read_scalar_rm(builder, state, rm, width_bytes(width), false, tag)?;
            let lw = extract_w(&val, width);
            let amt = u16::from(imm & if width == 64 { 63 } else { 31 });
            let sh = bv_u64(u64::from(amt), width);
            let shifted = match op {
                ShiftOp::Shl => bvshl(&lw, &sh),
                ShiftOp::Ushr => bvlshr(&lw, &sh),
                ShiftOp::Shr => bvashr(&lw, &sh),
            };
            let res_sym = apply_shift_imm_flags(builder, state, op, &lw, &shifted, amt, width, tag);
            let res = zext_to_64(&res_sym, width);
            write_scalar_rm(builder, state, rm, &res, width_bytes(width), tag)?;
        }
        X86Op::ShiftCl { op, rm, width } => {
            let val = read_scalar_rm(builder, state, rm, width_bytes(width), false, tag)?;
            let lw = extract_w(&val, width);
            let cw = bvand(
                &extract_w(&state.regs[usize::from(RCX)], width),
                &bv_u64(u64::from(width - 1), width),
            );
            let shifted = match op {
                ShiftOp::Shl => bvshl(&lw, &cw),
                ShiftOp::Ushr => bvlshr(&lw, &cw),
                ShiftOp::Shr => bvashr(&lw, &cw),
            };
            let res_sym = apply_shift_cl_flags(builder, state, op, &lw, &cw, &shifted, width, tag);
            let res = zext_to_64(&res_sym, width);
            write_scalar_rm(builder, state, rm, &res, width_bytes(width), tag)?;
        }
        X86Op::Not { rm, width } => {
            let val = read_scalar_rm(builder, state, rm, width_bytes(width), false, tag)?;
            let res = zext_to_64(&bvnot(&extract_w(&val, width)), width);
            write_scalar_rm(builder, state, rm, &res, width_bytes(width), tag)?;
        }
        X86Op::Neg { rm, width } => {
            let val = read_scalar_rm(builder, state, rm, width_bytes(width), false, tag)?;
            let w_val = extract_w(&val, width);
            state.cf = bvne(&w_val, &bv_u64(0, width));
            let neg = bvneg(&w_val);
            state.zf = bveq(&neg, &bv_u64(0, width));
            state.sf = bveq(&extract(width - 1, width - 1, &neg), "#b1");
            let res = zext_to_64(&neg, width);
            write_scalar_rm(builder, state, rm, &res, width_bytes(width), tag)?;
        }
        X86Op::Cmovcc { cc, reg, rm, width } => {
            let cond = eval_cc(state, cc);
            let src = read_scalar_rm(builder, state, rm, width_bytes(width), false, tag)?;
            let dst_cur = &state.regs[usize::from(reg)];
            let sel = smt_ite(&cond, &extract_w(&src, width), &extract_w(dst_cur, width));
            let out = builder.define_bv(&format!("{tag}_cmov"), 64, &zext_to_64(&sel, width));
            write_gpr(builder, state, reg, &out, width_bytes(width).max(4), tag);
        }
        X86Op::Setcc { cc, rm } => {
            let cond = eval_cc(state, cc);
            let bit_bv = smt_ite(&cond, &bv_u64(1, 64), &bv_u64(0, 64));
            let val = builder.define_bv(&format!("{tag}_setcc"), 64, &bit_bv);
            write_scalar_rm(builder, state, rm, &val, 1, tag)?;
        }
        X86Op::Popcnt { reg, rm, width }
        | X86Op::Tzcnt { reg, rm, width }
        | X86Op::Lzcnt { reg, rm, width } => {
            let src = read_scalar_rm(builder, state, rm, width_bytes(width), false, tag)?;
            let val = zext_to_64(&extract_w(&src, width), width);
            let out = match op {
                X86Op::Popcnt { .. } => bv_popcnt64(builder, &val),
                X86Op::Tzcnt { .. } => bv_tzcnt64(builder, &val),
                _ => bv_lzcnt64(builder, &val),
            };
            write_gpr(builder, state, reg, &out, 8, tag);
        }
        vex_op => step_vex_op(builder, state, vex_op, tag)?,
    }
    Ok(())
}
