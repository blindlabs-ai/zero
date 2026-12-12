//! Compact scalar `x86_64` instruction stepper.

use crate::ir::Function;
use crate::tv::smt2::{
    SmtBuilder, TvError, bv_i64, bv_lzcnt64, bv_popcnt64, bv_tzcnt64, bv_u64, bvadd, bveq, bvlshr,
    bvmul, bvne, bvneg, bvnot, bvor, bvsdiv, bvshl, bvslt, bvsrem, bvudiv, bvurem, concat, extract,
    sign_extend, smt_ite, zero_extend,
};
use crate::tv::x86_decode::mem::{extract_w, mask_for_width, zext_to_64};
use crate::tv::x86_decode::{DecodedInsn, RAX, RBP, RDX, RSP, RmOperand, X86Op};

use super::step_alu::{LocalFlags, apply_shift_rm, step_alu_or_test, step_alu_reg_rm};
use super::step_mem::{LocalState, LocalVal, StepOutcome, read_scalar_rm, write_scalar_rm};
use super::step_vex::step_vex_fp;
use super::step_vex_int::step_vex_int;

pub(crate) fn step_decoded_insn(
    b: &mut SmtBuilder,
    st: &mut LocalState,
    ir: &Function,
    text: &[u8],
    code_len: usize,
    insn: &DecodedInsn,
    tag: &str,
) -> Result<StepOutcome, TvError> {
    let next_pc = insn.next_pc;
    let wb = |w: u16| ((w / 8) as u8).max(1);
    match insn.op.clone() {
        X86Op::Nop | X86Op::Vzeroupper { .. } => Ok(StepOutcome::Next(next_pc)),
        X86Op::Ret => Ok(StepOutcome::Ret),
        X86Op::Jmp { target } => Ok(StepOutcome::Jmp(target)),
        X86Op::Jcc { cc, target } => Ok(StepOutcome::Branch {
            cond: st.flags.eval_cc(cc),
            taken: target,
            fall: next_pc,
        }),
        X86Op::Push(r) => {
            st.rsp_off -= 8;
            let v = st.regs[usize::from(r)].clone();
            st.stack.insert(st.rsp_off, v);
            Ok(StepOutcome::Next(next_pc))
        }
        X86Op::Pop(r) => {
            st.regs[usize::from(r)] = st
                .stack
                .remove(&st.rsp_off)
                .ok_or_else(|| TvError::LoweringStructure(format!("pop uninit {}", st.rsp_off)))?;
            st.rsp_off += 8;
            Ok(StepOutcome::Next(next_pc))
        }
        X86Op::Leave => {
            st.rsp_off = st.regs[usize::from(RBP)]
                .stack_off
                .ok_or_else(|| TvError::LoweringStructure("leave no RBP".to_owned()))?;
            st.regs[usize::from(RBP)] = st
                .stack
                .remove(&st.rsp_off)
                .ok_or_else(|| TvError::LoweringStructure("leave uninit".to_owned()))?;
            st.rsp_off += 8;
            Ok(StepOutcome::Next(next_pc))
        }
        X86Op::MovImm { dst, imm, width64 } => {
            let v = if width64 {
                imm as u64
            } else {
                imm as u32 as u64
            };
            st.regs[usize::from(dst)] = LocalVal::imm(b, tag, v);
            Ok(StepOutcome::Next(next_pc))
        }
        X86Op::MovRmImm32 { rm, imm, width64 } => {
            let v = if width64 {
                i64::from(imm) as u64
            } else {
                imm as u32 as u64
            };
            let lv = LocalVal::imm(b, tag, v);
            Ok(
                if write_scalar_rm(b, st, ir, rm, lv, if width64 { 8 } else { 4 }, tag)? {
                    StepOutcome::Trap
                } else {
                    StepOutcome::Next(next_pc)
                },
            )
        }
        X86Op::MovRmReg { rm, reg, bytes } => {
            let mut rv = st.regs[usize::from(reg)].clone();
            if reg == RSP && bytes == 8 {
                rv.stack_off = Some(st.rsp_off);
            }
            Ok(if write_scalar_rm(b, st, ir, rm, rv, bytes, tag)? {
                StepOutcome::Trap
            } else {
                StepOutcome::Next(next_pc)
            })
        }
        X86Op::MovRegRm {
            reg,
            rm,
            bytes,
            signed,
        } => {
            let Some(mut rv) = read_scalar_rm(b, st, ir, text, code_len, rm, bytes, signed, tag)?
            else {
                return Ok(StepOutcome::Trap);
            };
            if matches!(rm, RmOperand::Reg(r) if r == RSP) && bytes == 8 && !signed {
                rv.stack_off = Some(st.rsp_off);
            }
            st.regs[usize::from(reg)] = rv;
            Ok(StepOutcome::Next(next_pc))
        }
        X86Op::Lea { reg, addr, width } => {
            let (mut bv, mut conc, mut ptr, mut soff) = match addr.base {
                Some(r) if r == RSP && addr.index.is_none() => (
                    bvadd(&st.regs[usize::from(RSP)].bv, &bv_i64(st.rsp_off, 64)),
                    None,
                    None,
                    Some(st.rsp_off),
                ),
                Some(r) => {
                    let rv = &st.regs[usize::from(r)];
                    (
                        rv.bv.clone(),
                        rv.concrete,
                        rv.ptr,
                        if addr.index.is_none() {
                            rv.stack_off
                        } else {
                            None
                        },
                    )
                }
                None => (bv_u64(0, 64), Some(0u64), None, None),
            };
            if let Some((ir_r, sc)) = addr.index {
                let iv = &st.regs[usize::from(ir_r)];
                bv = bvadd(
                    &bv,
                    &if sc == 1 {
                        iv.bv.clone()
                    } else {
                        bvmul(&iv.bv, &bv_u64(u64::from(sc), 64))
                    },
                );
                conc = conc
                    .zip(iv.concrete)
                    .map(|(a, c)| a.wrapping_add(c.wrapping_mul(u64::from(sc))));
                ptr = iv.concrete.and_then(|i| {
                    ptr.map(|(bi, o)| (bi, o.wrapping_add((i as i64).wrapping_mul(i64::from(sc)))))
                });
            }
            if addr.disp != 0 {
                bv = bvadd(&bv, &bv_i64(i64::from(addr.disp), 64));
                conc = conc.map(|c| c.wrapping_add(i64::from(addr.disp) as u64));
                ptr = ptr.map(|(bi, o)| (bi, o.wrapping_add(i64::from(addr.disp))));
                soff = soff.map(|o| o.wrapping_add(i64::from(addr.disp)));
            }
            if width < 64 {
                bv = zext_to_64(&extract_w(&bv, width), width);
                conc = conc.map(|c| mask_for_width(c, width));
                ptr = None;
                soff = None;
            }
            st.regs[usize::from(reg)] = LocalVal {
                bv: b.define_bv(tag, 64, &bv),
                concrete: conc,
                ptr,
                stack_off: soff,
            };
            Ok(StepOutcome::Next(next_pc))
        }
        X86Op::AluRmReg { op, rm, reg, width } => step_alu_reg_rm(
            b, st, ir, text, code_len, op, rm, reg, width, true, next_pc, tag,
        ),
        X86Op::AluRegRm { op, rm, reg, width } => step_alu_reg_rm(
            b, st, ir, text, code_len, op, rm, reg, width, false, next_pc, tag,
        ),
        op @ (X86Op::AluRmImm { .. } | X86Op::TestRmReg { .. } | X86Op::TestRmImm { .. }) => {
            step_alu_or_test(b, st, ir, text, code_len, op, next_pc, tag)
        }
        X86Op::ShiftImm { op, rm, imm, width } => apply_shift_rm(
            b,
            st,
            ir,
            text,
            code_len,
            op,
            rm,
            Some(imm),
            width,
            next_pc,
            tag,
        ),
        X86Op::ShiftCl { op, rm, width } => {
            apply_shift_rm(b, st, ir, text, code_len, op, rm, None, width, next_pc, tag)
        }
        X86Op::ShrdImm {
            rm,
            reg,
            imm,
            width,
        } => {
            let sz = wb(width);
            let Some(lhs) = read_scalar_rm(b, st, ir, text, code_len, rm, sz, false, tag)? else {
                return Ok(StepOutcome::Trap);
            };
            let (sh, lw) = (
                u64::from(imm) & u64::from(width - 1),
                extract_w(&lhs.bv, width),
            );
            let expr = if sh == 0 {
                lw
            } else {
                bvor(
                    &bvshl(
                        &extract_w(&st.regs[usize::from(reg)].bv, width),
                        &bv_u64(u64::from(width) - sh, width),
                    ),
                    &bvlshr(&lw, &bv_u64(sh, width)),
                )
            };
            let lv = LocalVal::sym(b.define_bv(tag, 64, &zext_to_64(&expr, width)));
            Ok(if write_scalar_rm(b, st, ir, rm, lv, sz, tag)? {
                StepOutcome::Trap
            } else {
                StepOutcome::Next(next_pc)
            })
        }
        X86Op::Not { rm, width } | X86Op::Neg { rm, width } => {
            let sz = wb(width);
            let Some(lhs) = read_scalar_rm(b, st, ir, text, code_len, rm, sz, false, tag)? else {
                return Ok(StepOutcome::Trap);
            };
            let lw = extract_w(&lhs.bv, width);
            let expr = if matches!(insn.op, X86Op::Not { .. }) {
                bvnot(&lw)
            } else {
                let res = b.define_bv(&format!("{tag}_neg"), width, &bvneg(&lw));
                let sign_bit = 1u64 << u32::from(width - 1);
                st.flags = LocalFlags {
                    zf: bveq(&res, &bv_u64(0, width)),
                    sf: bveq(&extract(width - 1, width - 1, &res), "#b1"),
                    cf: bvne(&lw, &bv_u64(0, width)),
                    of: bveq(&lw, &bv_u64(sign_bit, width)),
                };
                res
            };
            let lv = LocalVal::sym(b.define_bv(tag, 64, &zext_to_64(&expr, width)));
            Ok(if write_scalar_rm(b, st, ir, rm, lv, sz, tag)? {
                StepOutcome::Trap
            } else {
                StepOutcome::Next(next_pc)
            })
        }
        X86Op::MulU64 { rm } | X86Op::ImulI64 { rm } => {
            let sg = matches!(insn.op, X86Op::ImulI64 { .. });
            let Some(rhs) = read_scalar_rm(b, st, ir, text, code_len, rm, 8, sg, tag)? else {
                return Ok(StepOutcome::Trap);
            };
            let lhs = &st.regs[usize::from(RAX)].bv;
            let prod = if sg {
                bvmul(&sign_extend(64, lhs), &sign_extend(64, &rhs.bv))
            } else {
                bvmul(&zero_extend(64, lhs), &zero_extend(64, &rhs.bv))
            };
            st.regs[usize::from(RAX)] =
                LocalVal::sym(b.define_bv(&format!("{tag}_lo"), 64, &extract(63, 0, &prod)));
            st.regs[usize::from(RDX)] =
                LocalVal::sym(b.define_bv(&format!("{tag}_hi"), 64, &extract(127, 64, &prod)));
            Ok(StepOutcome::Next(next_pc))
        }
        X86Op::Cqo => {
            let s = smt_ite(
                &bvslt(&st.regs[usize::from(RAX)].bv, &bv_u64(0, 64)),
                &bv_i64(-1, 64),
                &bv_u64(0, 64),
            );
            st.regs[usize::from(RDX)] = LocalVal::sym(b.define_bv(tag, 64, &s));
            Ok(StepOutcome::Next(next_pc))
        }
        X86Op::DivU64 { rm } | X86Op::IdivI64 { rm } => {
            let sg = matches!(insn.op, X86Op::IdivI64 { .. });
            let Some(rhs) = read_scalar_rm(b, st, ir, text, code_len, rm, 8, sg, tag)? else {
                return Ok(StepOutcome::Trap);
            };
            let (num, den) = (
                concat(&st.regs[usize::from(RDX)].bv, &st.regs[usize::from(RAX)].bv),
                if sg {
                    sign_extend(64, &rhs.bv)
                } else {
                    zero_extend(64, &rhs.bv)
                },
            );
            let (q, r) = if sg {
                (bvsdiv(&num, &den), bvsrem(&num, &den))
            } else {
                (bvudiv(&num, &den), bvurem(&num, &den))
            };
            st.regs[usize::from(RAX)] =
                LocalVal::sym(b.define_bv(&format!("{tag}_q"), 64, &extract(63, 0, &q)));
            st.regs[usize::from(RDX)] =
                LocalVal::sym(b.define_bv(&format!("{tag}_r"), 64, &extract(63, 0, &r)));
            Ok(StepOutcome::Next(next_pc))
        }
        X86Op::Imul2 { reg, rm, width } => {
            let Some(rhs) = read_scalar_rm(b, st, ir, text, code_len, rm, wb(width), false, tag)?
            else {
                return Ok(StepOutcome::Trap);
            };
            let prod = bvmul(
                &extract_w(&st.regs[usize::from(reg)].bv, width),
                &extract_w(&rhs.bv, width),
            );
            st.regs[usize::from(reg)] =
                LocalVal::sym(b.define_bv(tag, 64, &zext_to_64(&prod, width)));
            Ok(StepOutcome::Next(next_pc))
        }
        X86Op::Imul3 {
            reg,
            rm,
            imm,
            width,
        } => {
            let Some(lhs) = read_scalar_rm(b, st, ir, text, code_len, rm, wb(width), false, tag)?
            else {
                return Ok(StepOutcome::Trap);
            };
            let prod = bvmul(&extract_w(&lhs.bv, width), &bv_i64(i64::from(imm), width));
            st.regs[usize::from(reg)] =
                LocalVal::sym(b.define_bv(tag, 64, &zext_to_64(&prod, width)));
            Ok(StepOutcome::Next(next_pc))
        }
        X86Op::Cmovcc { cc, reg, rm, width } => {
            let Some(rhs) = read_scalar_rm(b, st, ir, text, code_len, rm, wb(width), false, tag)?
            else {
                return Ok(StepOutcome::Trap);
            };
            let sel = smt_ite(
                &st.flags.eval_cc(cc),
                &extract_w(&rhs.bv, width),
                &extract_w(&st.regs[usize::from(reg)].bv, width),
            );
            st.regs[usize::from(reg)] =
                LocalVal::sym(b.define_bv(tag, 64, &zext_to_64(&sel, width)));
            Ok(StepOutcome::Next(next_pc))
        }
        X86Op::Setcc { cc, rm } => {
            let bv = b.define_bv(
                tag,
                64,
                &smt_ite(&st.flags.eval_cc(cc), &bv_u64(1, 64), &bv_u64(0, 64)),
            );
            Ok(
                if write_scalar_rm(b, st, ir, rm, LocalVal::sym(bv), 1, tag)? {
                    StepOutcome::Trap
                } else {
                    StepOutcome::Next(next_pc)
                },
            )
        }
        X86Op::Popcnt { reg, rm, width }
        | X86Op::Tzcnt { reg, rm, width }
        | X86Op::Lzcnt { reg, rm, width } => {
            let Some(rhs) = read_scalar_rm(b, st, ir, text, code_len, rm, wb(width), false, tag)?
            else {
                return Ok(StepOutcome::Trap);
            };
            let src = zext_to_64(&extract_w(&rhs.bv, width), width);
            let res = match insn.op {
                X86Op::Popcnt { .. } => bv_popcnt64(b, &src),
                X86Op::Tzcnt { .. } => bv_tzcnt64(b, &src),
                _ => bv_lzcnt64(b, &src),
            };
            st.regs[usize::from(reg)] =
                LocalVal::sym(b.define_bv(tag, 64, &zext_to_64(&extract_w(&res, width), width)));
            Ok(StepOutcome::Next(next_pc))
        }
        X86Op::VexFp(fp_op) => Ok(if step_vex_fp(b, st, ir, text, code_len, fp_op, tag)? {
            StepOutcome::Trap
        } else {
            StepOutcome::Next(next_pc)
        }),
        X86Op::Evex(_) => Err(TvError::UnsupportedIr(
            "EVEX outside local AVX2 bisim".to_owned(),
        )),
        other => Ok(if step_vex_int(b, st, ir, text, code_len, other, tag)? {
            StepOutcome::Trap
        } else {
            StepOutcome::Next(next_pc)
        }),
    }
}
