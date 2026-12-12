//! ALU, TEST, and shift stepping helpers for `LocalState`.

use crate::ir::Function;
use crate::tv::smt2::{
    SmtBuilder, TvError, bv_i64, bv_u64, bvadd, bvand, bvashr, bveq, bvlshr, bvne, bvor, bvshl,
    bvsub, bvule, bvult, bvxor, extract, sign_extend, smt_and, smt_ite, smt_not, smt_or,
};
use crate::tv::x86_decode::mem::{extract_w, zext_to_64};
use crate::tv::x86_decode::{RCX, RSP, RmOperand, ShiftOp, X86AluOp, X86Op};

use super::step_mem::{LocalState, LocalVal, StepOutcome, read_scalar_rm, write_scalar_rm};

#[derive(Clone, Debug)]
pub struct LocalFlags {
    pub zf: String,
    pub sf: String,
    pub cf: String,
    pub of: String,
}

fn parse_cmp_cf_zf<'a>(cf: &'a str, zf: &'a str) -> Option<(&'a str, &'a str)> {
    let inner = cf.strip_prefix("(bvult ")?.strip_suffix(')')?;
    let (l, r) = inner.split_once(' ')?;
    let atom = |s: &str| !s.is_empty() && !s.contains([' ', '(', ')']);
    if atom(l) && atom(r) && zf == format!("(= {l} {r})") {
        Some((l, r))
    } else {
        None
    }
}

impl LocalFlags {
    pub fn initial() -> Self {
        Self {
            zf: "false".to_owned(),
            sf: "false".to_owned(),
            cf: "false".to_owned(),
            of: "false".to_owned(),
        }
    }
    pub fn fresh(b: &mut SmtBuilder, tag: &str) -> Self {
        let mut f = |k: &str| bveq(&b.declare_bv(&format!("{tag}_{k}"), 1), "#b1");
        Self {
            zf: f("zf"),
            sf: f("sf"),
            cf: f("cf"),
            of: f("of"),
        }
    }
    pub fn eval_cc(&self, cc: u8) -> String {
        let pair = (cc >> 1) & 0x7;
        if pair == 3
            && let Some((l, r)) = parse_cmp_cf_zf(&self.cf, &self.zf)
        {
            return if (cc & 1) != 0 {
                bvult(r, l)
            } else {
                smt_not(&bvult(r, l))
            };
        }
        let base = match pair {
            0 => self.of.clone(),
            1 => self.cf.clone(),
            2 => self.zf.clone(),
            3 => smt_or(&[self.cf.clone(), self.zf.clone()]),
            4 => self.sf.clone(),
            5 => smt_and(&[self.zf.clone(), self.cf.clone()]),
            6 => bvne(&self.sf, &self.of),
            _ => smt_or(&[self.zf.clone(), bvne(&self.sf, &self.of)]),
        };
        if (cc & 1) != 0 { smt_not(&base) } else { base }
    }
}

pub(super) fn eval_alu_flags(
    b: &mut SmtBuilder,
    st: &mut LocalState,
    op: X86AluOp,
    lw: &str,
    rw: &str,
    width: u16,
    tag: &str,
) -> String {
    let l = b.define_bv(&format!("{tag}_al"), width, lw);
    let r = b.define_bv(&format!("{tag}_ar"), width, rw);
    let cf_in = st.flags.cf.clone();
    let res_e = match op {
        X86AluOp::Add => bvadd(&l, &r),
        X86AluOp::Sub | X86AluOp::Cmp => bvsub(&l, &r),
        X86AluOp::Sbb => bvsub(
            &bvsub(&l, &r),
            &smt_ite(&cf_in, &bv_u64(1, width), &bv_u64(0, width)),
        ),
        X86AluOp::And => bvand(&l, &r),
        X86AluOp::Or => bvor(&l, &r),
        X86AluOp::Xor => bvxor(&l, &r),
    };
    let res = b.define_bv(&format!("{tag}_ares"), width, &res_e);
    let (ml, mr, mres) = (
        extract(width - 1, width - 1, &l),
        extract(width - 1, width - 1, &r),
        extract(width - 1, width - 1, &res),
    );
    st.flags.cf = match op {
        X86AluOp::Add => bvult(&res, &l),
        X86AluOp::Sub | X86AluOp::Cmp => bvult(&l, &r),
        X86AluOp::Sbb => smt_ite(&cf_in, &bvule(&l, &r), &bvult(&l, &r)),
        _ => "false".to_owned(),
    };
    st.flags.of = match op {
        X86AluOp::Add => smt_and(&[bveq(&ml, &mr), bvne(&ml, &mres)]),
        X86AluOp::Sub | X86AluOp::Cmp => smt_and(&[bvne(&ml, &mr), bvne(&ml, &mres)]),
        X86AluOp::Sbb => {
            let d = bvsub(
                &bvsub(&sign_extend(1, &l), &sign_extend(1, &r)),
                &smt_ite(&cf_in, &bv_u64(1, width + 1), &bv_u64(0, width + 1)),
            );
            bvne(&extract(width, width, &d), &mres)
        }
        _ => "false".to_owned(),
    };
    st.flags.zf = if matches!(op, X86AluOp::Sub | X86AluOp::Cmp) {
        bveq(&l, &r)
    } else {
        bveq(&res, &bv_u64(0, width))
    };
    st.flags.sf = bveq(&mres, "#b1");
    res
}

pub(super) fn apply_shift_rm(
    b: &mut SmtBuilder,
    st: &mut LocalState,
    ir: &Function,
    text: &[u8],
    code_len: usize,
    op: ShiftOp,
    rm: RmOperand,
    imm: Option<u8>,
    width: u16,
    next_pc: usize,
    tag: &str,
) -> Result<StepOutcome, TvError> {
    let sz = ((width / 8) as u8).max(1);
    let Some(lhs) = read_scalar_rm(b, st, ir, text, code_len, rm, sz, false, tag)? else {
        return Ok(StepOutcome::Trap);
    };
    let lw = extract_w(&lhs.bv, width);
    let sh_bv = match imm {
        Some(c) => bv_u64(u64::from(u16::from(c) & (width - 1)), width),
        None => bvand(
            &extract_w(&st.regs[usize::from(RCX)].bv, width),
            &bv_u64(u64::from(width - 1), width),
        ),
    };
    let raw = match op {
        ShiftOp::Shl => bvshl(&lw, &sh_bv),
        ShiftOp::Shr => bvashr(&lw, &sh_bv),
        ShiftOp::Ushr => bvlshr(&lw, &sh_bv),
    };
    let res = b.define_bv(&format!("{tag}_sh"), width, &raw);
    let cf_bit = |sh: u16| match op {
        ShiftOp::Shl => extract(width - sh, width - sh, &lw),
        ShiftOp::Ushr | ShiftOp::Shr => extract(sh - 1, sh - 1, &lw),
    };
    let of_1 = || match op {
        ShiftOp::Shl => bvne(
            &extract(width - 1, width - 1, &res),
            &extract(width - 1, width - 1, &lw),
        ),
        ShiftOp::Ushr => bveq(&extract(width - 1, width - 1, &lw), "#b1"),
        ShiftOp::Shr => "false".to_owned(),
    };
    match imm {
        Some(c) => {
            let sh = u16::from(c) & (width - 1);
            if sh > 0 {
                st.flags = LocalFlags {
                    zf: bveq(&res, &bv_u64(0, width)),
                    sf: bveq(&extract(width - 1, width - 1, &res), "#b1"),
                    cf: bveq(&cf_bit(sh), "#b1"),
                    of: if sh == 1 { of_1() } else { "false".to_owned() },
                };
            }
        }
        None => {
            let zero_w = bv_u64(0, width);
            let one_w = bv_u64(1, width);
            let nz = bvne(&sh_bv, &zero_w);
            let cw_m1 = bvsub(&sh_bv, &one_w);
            let new_cf = match op {
                ShiftOp::Shl => bveq(&extract(width - 1, width - 1, &bvshl(&lw, &cw_m1)), "#b1"),
                ShiftOp::Ushr => bveq(&extract(0, 0, &bvlshr(&lw, &cw_m1)), "#b1"),
                ShiftOp::Shr => bveq(&extract(0, 0, &bvashr(&lw, &cw_m1)), "#b1"),
            };
            let new_of = smt_ite(&bveq(&sh_bv, &one_w), &of_1(), "false");
            let old = st.flags.clone();
            st.flags = LocalFlags {
                zf: smt_ite(&nz, &bveq(&res, &zero_w), &old.zf),
                sf: smt_ite(
                    &nz,
                    &bveq(&extract(width - 1, width - 1, &res), "#b1"),
                    &old.sf,
                ),
                cf: smt_ite(&nz, &new_cf, &old.cf),
                of: smt_ite(&nz, &new_of, &old.of),
            };
        }
    }
    let lv = LocalVal::sym(b.define_bv(tag, 64, &zext_to_64(&res, width)));
    Ok(if write_scalar_rm(b, st, ir, rm, lv, sz, tag)? {
        StepOutcome::Trap
    } else {
        StepOutcome::Next(next_pc)
    })
}

pub(super) fn step_alu_or_test(
    b: &mut SmtBuilder,
    st: &mut LocalState,
    ir: &Function,
    text: &[u8],
    code_len: usize,
    op: X86Op,
    next_pc: usize,
    tag: &str,
) -> Result<StepOutcome, TvError> {
    let wb = |w: u16| ((w / 8) as u8).max(1);
    match op {
        X86Op::AluRmImm { op, rm, imm, width } => {
            if matches!(rm, RmOperand::Reg(r) if r == RSP)
                && width == 64
                && matches!(op, X86AluOp::Add | X86AluOp::Sub)
            {
                st.rsp_off += if matches!(op, X86AluOp::Sub) {
                    -imm
                } else {
                    imm
                };
                return Ok(StepOutcome::Next(next_pc));
            }
            let sz = wb(width);
            let Some(lhs) = read_scalar_rm(b, st, ir, text, code_len, rm, sz, false, tag)? else {
                return Ok(StepOutcome::Trap);
            };
            let res = eval_alu_flags(
                b,
                st,
                op,
                &extract_w(&lhs.bv, width),
                &bv_i64(imm, width),
                width,
                tag,
            );
            if !matches!(op, X86AluOp::Cmp) {
                let delta = match (width, op) {
                    (64, X86AluOp::Add) => Some(imm),
                    (64, X86AluOp::Sub) => Some(-imm),
                    _ => None,
                };
                let rv = LocalVal {
                    bv: b.define_bv(tag, 64, &zext_to_64(&res, width)),
                    concrete: None,
                    ptr: delta.and_then(|d| lhs.ptr.map(|(bi, o)| (bi, o.wrapping_add(d)))),
                    stack_off: delta.and_then(|d| lhs.stack_off.map(|o| o.wrapping_add(d))),
                };
                if write_scalar_rm(b, st, ir, rm, rv, sz, tag)? {
                    return Ok(StepOutcome::Trap);
                }
            }
            Ok(StepOutcome::Next(next_pc))
        }
        X86Op::TestRmReg { rm, reg, width } => {
            let Some(lhs) = read_scalar_rm(b, st, ir, text, code_len, rm, wb(width), false, tag)?
            else {
                return Ok(StepOutcome::Trap);
            };
            let rw = extract_w(&st.regs[usize::from(reg)].bv, width);
            let _ = eval_alu_flags(
                b,
                st,
                X86AluOp::And,
                &extract_w(&lhs.bv, width),
                &rw,
                width,
                tag,
            );
            Ok(StepOutcome::Next(next_pc))
        }
        X86Op::TestRmImm { rm, imm, width } => {
            let Some(lhs) = read_scalar_rm(b, st, ir, text, code_len, rm, wb(width), false, tag)?
            else {
                return Ok(StepOutcome::Trap);
            };
            let _ = eval_alu_flags(
                b,
                st,
                X86AluOp::And,
                &extract_w(&lhs.bv, width),
                &bv_i64(i64::from(imm), width),
                width,
                tag,
            );
            Ok(StepOutcome::Next(next_pc))
        }
        _ => unreachable!(),
    }
}

pub(super) fn step_alu_reg_rm(
    b: &mut SmtBuilder,
    st: &mut LocalState,
    ir: &Function,
    text: &[u8],
    code_len: usize,
    op: X86AluOp,
    rm: RmOperand,
    reg: u8,
    width: u16,
    is_rm_dst: bool,
    next_pc: usize,
    tag: &str,
) -> Result<StepOutcome, TvError> {
    let sz = ((width / 8) as u8).max(1);
    let Some(rmv) = read_scalar_rm(b, st, ir, text, code_len, rm, sz, false, tag)? else {
        return Ok(StepOutcome::Trap);
    };
    let regv = st.regs[usize::from(reg)].clone();
    let (lhs, rhs) = if is_rm_dst {
        (&rmv, &regv)
    } else {
        (&regv, &rmv)
    };
    let self_zero =
        matches!(op, X86AluOp::Xor | X86AluOp::Sub) && matches!(rm, RmOperand::Reg(r) if r == reg);
    let res = if self_zero {
        st.flags = LocalFlags {
            zf: "true".to_owned(),
            sf: "false".to_owned(),
            cf: "false".to_owned(),
            of: "false".to_owned(),
        };
        bv_u64(0, width)
    } else {
        eval_alu_flags(
            b,
            st,
            op,
            &extract_w(&lhs.bv, width),
            &extract_w(&rhs.bv, width),
            width,
            tag,
        )
    };
    if !matches!(op, X86AluOp::Cmp) {
        let bv = b.define_bv(tag, 64, &zext_to_64(&res, width));
        let concrete = (self_zero && width >= 32).then_some(0);
        if is_rm_dst {
            let lv = LocalVal {
                bv,
                concrete,
                ptr: None,
                stack_off: None,
            };
            if write_scalar_rm(b, st, ir, rm, lv, sz, tag)? {
                return Ok(StepOutcome::Trap);
            }
        } else {
            let ptr = match (op, rhs.concrete) {
                (X86AluOp::Add, Some(c)) => lhs.ptr.map(|(bi, o)| (bi, o.wrapping_add(c as i64))),
                (X86AluOp::Sub, Some(c)) => lhs.ptr.map(|(bi, o)| (bi, o.wrapping_sub(c as i64))),
                _ => None,
            };
            st.regs[usize::from(reg)] = LocalVal {
                bv,
                concrete,
                ptr,
                stack_off: None,
            };
        }
    }
    Ok(StepOutcome::Next(next_pc))
}
