// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Concrete scalar x86-64 executor backed directly by `x86_decode::decode_one_insn`.
//!
//! Zero duplicated instruction decoding: steps decoded `X86Op` instructions over
//! SysV ABI integer registers (`RDI`, `RSI`, `RDX`, `RCX`, `R8`, `R9` -> `RAX`)
//! and fails closed on unsupported opcodes, stack bounds errors, or fuel loss.

use std::collections::BTreeMap;

use crate::tv::x86_decode::{MemAddr, RAX, RmOperand, ShiftOp, X86_ABI_ARGS, X86AluOp, X86Op, decode_one_insn};

const MAX_EXEC_STEPS: usize = 4096;
const HALT_RET_ADDR: u64 = 0xFFFF_FFFF_FFFF_FFF0;
const INIT_RSP: u64 = 0x0010_0000;
const STACK_MIN: u64 = 0x000F_0000;
const STACK_MAX: u64 = 0x0010_0008;

struct Flags {
    zf: bool,
    sf: bool,
    cf: bool,
    of: bool,
}

impl Flags {
    fn new() -> Self {
        Self {
            zf: false,
            sf: false,
            cf: false,
            of: false,
        }
    }

    fn set_logic(&mut self, res: u64, width: u16) {
        let m = width_mask(width);
        let r = res & m;
        self.zf = r == 0;
        self.sf = (r & sign_bit(width)) != 0;
        self.cf = false;
        self.of = false;
    }

    fn set_add(&mut self, a: u64, b: u64, res: u64, width: u16) {
        let m = width_mask(width);
        let s = sign_bit(width);
        let av = a & m;
        let bv = b & m;
        let rv = res & m;
        self.zf = rv == 0;
        self.sf = (rv & s) != 0;
        self.cf = u128::from(av) + u128::from(bv) > u128::from(m);
        self.of = ((av ^ rv) & (bv ^ rv) & s) != 0;
    }

    fn set_sub(&mut self, a: u64, b: u64, res: u64, width: u16) {
        let m = width_mask(width);
        let s = sign_bit(width);
        let av = a & m;
        let bv = b & m;
        let rv = res & m;
        self.zf = rv == 0;
        self.sf = (rv & s) != 0;
        self.cf = av < bv;
        self.of = ((av ^ bv) & (av ^ rv) & s) != 0;
    }

    fn eval_cc(&self, cc: u8) -> bool {
        match cc & 0xF {
            0x0 => self.of,
            0x1 => !self.of,
            0x2 => self.cf,
            0x3 => !self.cf,
            0x4 => self.zf,
            0x5 => !self.zf,
            0x6 => self.cf || self.zf,
            0x7 => !(self.cf || self.zf),
            0x8 => self.sf,
            0x9 => !self.sf,
            0xA => self.zf && self.cf,
            0xB => !(self.zf && self.cf),
            0xC => self.sf != self.of,
            0xD => self.sf == self.of,
            0xE => self.zf || (self.sf != self.of),
            _ => !self.zf && (self.sf == self.of),
        }
    }
}

fn width_mask(width: u16) -> u64 {
    match width {
        8 => 0xFF,
        16 => 0xFFFF,
        32 => 0xFFFF_FFFF,
        _ => u64::MAX,
    }
}

fn sign_bit(width: u16) -> u64 {
    match width {
        8 => 1u64 << 7,
        16 => 1u64 << 15,
        32 => 1u64 << 31,
        _ => 1u64 << 63,
    }
}

fn write_reg(regs: &mut [u64; 16], reg: u8, val: u64, width: u16) {
    let idx = usize::from(reg & 15);
    let cur = regs[idx];
    regs[idx] = match width {
        8 => (cur & !0xFF) | (val & 0xFF),
        16 => (cur & !0xFFFF) | (val & 0xFFFF),
        32 => val & 0xFFFF_FFFF,
        _ => val,
    };
}

fn read_reg(regs: &[u64; 16], reg: u8, width: u16) -> u64 {
    regs[usize::from(reg & 15)] & width_mask(width)
}

fn calc_addr(regs: &[u64; 16], addr: MemAddr) -> u64 {
    let base = addr.base.map_or(0, |r| regs[usize::from(r & 15)]);
    let scaled = addr.index.map_or(0, |(r, scale)| {
        let shift = match scale {
            2 => 1u32,
            4 => 2u32,
            8 => 3u32,
            _ => 0u32,
        };
        regs[usize::from(r & 15)].wrapping_shl(shift)
    });
    base.wrapping_add(scaled).wrapping_add(addr.disp as i64 as u64)
}

fn read_mem(mem: &BTreeMap<u64, u8>, addr: u64, bytes: u16) -> Result<u64, String> {
    if addr < STACK_MIN || addr.saturating_add(u64::from(bytes)) > STACK_MAX {
        return Err(format!("x86_64 stack read OOB at 0x{addr:x}"));
    }
    let mut out = 0u64;
    for i in 0..u64::from(bytes) {
        let b = mem.get(&addr.wrapping_add(i)).copied().unwrap_or(0);
        out |= u64::from(b) << (i * 8);
    }
    Ok(out)
}

fn write_mem(mem: &mut BTreeMap<u64, u8>, addr: u64, val: u64, bytes: u16) -> Result<(), String> {
    if addr < STACK_MIN || addr.saturating_add(u64::from(bytes)) > STACK_MAX {
        return Err(format!("x86_64 stack write OOB at 0x{addr:x}"));
    }
    for i in 0..u64::from(bytes) {
        let b = ((val >> (i * 8)) & 0xFF) as u8;
        mem.insert(addr.wrapping_add(i), b);
    }
    Ok(())
}

fn read_rm(
    regs: &[u64; 16],
    mem: &BTreeMap<u64, u8>,
    code: &[u8],
    rm: RmOperand,
    width: u16,
) -> Result<u64, String> {
    match rm {
        RmOperand::Reg(r) => Ok(read_reg(regs, r, width)),
        RmOperand::Mem(a) => read_mem(mem, calc_addr(regs, a), width >> 3),
        RmOperand::RipConst { target_pc } => {
            let bytes = usize::from(width >> 3);
            let slice = code
                .get(target_pc..target_pc.saturating_add(bytes))
                .ok_or_else(|| format!("x86_64 RIP-relative read OOB at {target_pc}"))?;
            let mut v = 0u64;
            for (i, &b) in slice.iter().enumerate() {
                v |= u64::from(b) << ((i as u32) * 8);
            }
            Ok(v)
        }
    }
}

fn write_rm(
    regs: &mut [u64; 16],
    mem: &mut BTreeMap<u64, u8>,
    rm: RmOperand,
    val: u64,
    width: u16,
) -> Result<(), String> {
    match rm {
        RmOperand::Reg(r) => {
            write_reg(regs, r, val, width);
            Ok(())
        }
        RmOperand::Mem(a) => write_mem(mem, calc_addr(regs, a), val, width >> 3),
        RmOperand::RipConst { .. } => Err("x86_64 cannot write to RIP-relative constant".into()),
    }
}

fn apply_alu(op: X86AluOp, a: u64, b: u64, width: u16, flags: &mut Flags) -> (bool, u64) {
    let m = width_mask(width);
    let av = a & m;
    let bv = b & m;
    match op {
        X86AluOp::Add => {
            let r = av.wrapping_add(bv) & m;
            flags.set_add(av, bv, r, width);
            (true, r)
        }
        X86AluOp::Or => {
            let r = (av | bv) & m;
            flags.set_logic(r, width);
            (true, r)
        }
        X86AluOp::And => {
            let r = (av & bv) & m;
            flags.set_logic(r, width);
            (true, r)
        }
        X86AluOp::Sub => {
            let r = av.wrapping_sub(bv) & m;
            flags.set_sub(av, bv, r, width);
            (true, r)
        }
        X86AluOp::Sbb => {
            let borrow = u64::from(flags.cf);
            let r = av.wrapping_sub(bv).wrapping_sub(borrow) & m;
            flags.set_sub(av, bv.wrapping_add(borrow), r, width);
            (true, r)
        }
        X86AluOp::Xor => {
            let r = (av ^ bv) & m;
            flags.set_logic(r, width);
            (true, r)
        }
        X86AluOp::Cmp => {
            let r = av.wrapping_sub(bv) & m;
            flags.set_sub(av, bv, r, width);
            (false, av)
        }
    }
}

fn apply_shift(op: ShiftOp, val: u64, raw_cnt: u8, width: u16, flags: &mut Flags) -> u64 {
    let cnt = u32::from(raw_cnt & if width == 64 { 63 } else { 31 });
    if cnt == 0 {
        return val & width_mask(width);
    }
    let m = width_mask(width);
    let v = val & m;
    let r = match op {
        ShiftOp::Shl => v.wrapping_shl(cnt) & m,
        ShiftOp::Ushr => v.wrapping_shr(cnt) & m,
        ShiftOp::Shr => match width {
            8 => ((v as i8).wrapping_shr(cnt)) as u8 as u64,
            16 => ((v as i16).wrapping_shr(cnt)) as u16 as u64,
            32 => ((v as i32).wrapping_shr(cnt)) as u32 as u64,
            _ => ((v as i64).wrapping_shr(cnt)) as u64,
        },
    };
    flags.set_logic(r, width);
    r
}

fn sign_extend_width(val: u64, bytes: u8) -> u64 {
    match bytes {
        1 => (val as i8) as i64 as u64,
        2 => (val as i16) as i64 as u64,
        4 => (val as i32) as i64 as u64,
        _ => val,
    }
}

/// Concretely evaluate emitted scalar x86-64 machine code using `decode_one_insn`.
pub(crate) fn eval_x86_64_scalar(code: &[u8], args: &[u64]) -> Result<u64, String> {
    if args.len() > X86_ABI_ARGS.len() {
        return Err(format!(
            "x86_64 SysV ABI scalar eval supports <= {} args, got {}",
            X86_ABI_ARGS.len(),
            args.len()
        ));
    }
    let mut regs = [0u64; 16];
    for (i, &v) in args.iter().enumerate() {
        regs[usize::from(X86_ABI_ARGS[i])] = v;
    }
    regs[4] = INIT_RSP;
    let mut mem: BTreeMap<u64, u8> = BTreeMap::new();
    write_mem(&mut mem, INIT_RSP, HALT_RET_ADDR, 8)?;
    let mut flags = Flags::new();
    let mut pc = 0usize;

    for _ in 0..MAX_EXEC_STEPS {
        if pc >= code.len() {
            return Err(format!("x86_64 eval pc {pc} ran past code_len {}", code.len()));
        }
        let insn = decode_one_insn(code, pc)
            .map_err(|e| format!("x86_64 decode failed at pc={pc}: {e}"))?;
        let mut next_pc = insn.next_pc;

        match insn.op {
            X86Op::Nop | X86Op::Vzeroupper { .. } => {}
            X86Op::Ret => {
                let ret_addr = read_mem(&mem, regs[4], 8)?;
                regs[4] = regs[4].wrapping_add(8);
                if ret_addr == HALT_RET_ADDR {
                    return Ok(regs[usize::from(RAX)]);
                }
                return Err(format!("x86_64 eval unexpected return address 0x{ret_addr:x}"));
            }
            X86Op::Push(r) => {
                let v = regs[usize::from(r & 15)];
                regs[4] = regs[4].wrapping_sub(8);
                write_mem(&mut mem, regs[4], v, 8)?;
            }
            X86Op::Pop(r) => {
                let v = read_mem(&mem, regs[4], 8)?;
                regs[4] = regs[4].wrapping_add(8);
                regs[usize::from(r & 15)] = v;
            }
            X86Op::MovImm { dst, imm, width64 } => {
                write_reg(&mut regs, dst, imm as u64, if width64 { 64 } else { 32 });
            }
            X86Op::MovRmImm32 { rm, imm, width64 } => {
                let w = if width64 { 64 } else { 32 };
                let v = if width64 { i64::from(imm) as u64 } else { imm as u32 as u64 };
                write_rm(&mut regs, &mut mem, rm, v, w)?;
            }
            X86Op::MovRmReg { rm, reg, bytes } => {
                let w = u16::from(bytes) * 8;
                let v = read_reg(&regs, reg, w);
                write_rm(&mut regs, &mut mem, rm, v, w)?;
            }
            X86Op::MovRegRm { reg, rm, bytes, signed } => {
                let w = u16::from(bytes) * 8;
                let raw = read_rm(&regs, &mem, code, rm, w)?;
                let v = if signed { sign_extend_width(raw, bytes) } else { raw };
                write_reg(&mut regs, reg, v, if signed || bytes < 4 { 64 } else { w });
            }
            X86Op::Lea { reg, addr, width } => {
                let v = calc_addr(&regs, addr);
                write_reg(&mut regs, reg, v, width);
            }
            X86Op::AluRmReg { op, rm, reg, width } => {
                let a = read_rm(&regs, &mem, code, rm, width)?;
                let b = read_reg(&regs, reg, width);
                let (wb, r) = apply_alu(op, a, b, width, &mut flags);
                if wb {
                    write_rm(&mut regs, &mut mem, rm, r, width)?;
                }
            }
            X86Op::AluRegRm { op, reg, rm, width } => {
                let a = read_reg(&regs, reg, width);
                let b = read_rm(&regs, &mem, code, rm, width)?;
                let (wb, r) = apply_alu(op, a, b, width, &mut flags);
                if wb {
                    write_reg(&mut regs, reg, r, width);
                }
            }
            X86Op::AluRmImm { op, rm, imm, width } => {
                let a = read_rm(&regs, &mem, code, rm, width)?;
                let (wb, r) = apply_alu(op, a, imm as u64, width, &mut flags);
                if wb {
                    write_rm(&mut regs, &mut mem, rm, r, width)?;
                }
            }
            X86Op::TestRmReg { rm, reg, width } => {
                let a = read_rm(&regs, &mem, code, rm, width)?;
                let b = read_reg(&regs, reg, width);
                flags.set_logic(a & b, width);
            }
            X86Op::TestRmImm { rm, imm, width } => {
                let a = read_rm(&regs, &mem, code, rm, width)?;
                flags.set_logic(a & (i64::from(imm) as u64), width);
            }
            X86Op::ShiftImm { op, rm, imm, width } => {
                let a = read_rm(&regs, &mem, code, rm, width)?;
                let r = apply_shift(op, a, imm, width, &mut flags);
                write_rm(&mut regs, &mut mem, rm, r, width)?;
            }
            X86Op::ShiftCl { op, rm, width } => {
                let a = read_rm(&regs, &mem, code, rm, width)?;
                let cl = (regs[1] & 0xFF) as u8;
                let r = apply_shift(op, a, cl, width, &mut flags);
                write_rm(&mut regs, &mut mem, rm, r, width)?;
            }
            X86Op::Not { rm, width } => {
                let a = read_rm(&regs, &mem, code, rm, width)?;
                write_rm(&mut regs, &mut mem, rm, !a & width_mask(width), width)?;
            }
            X86Op::Neg { rm, width } => {
                let a = read_rm(&regs, &mem, code, rm, width)?;
                let r = 0u64.wrapping_sub(a) & width_mask(width);
                flags.set_sub(0, a, r, width);
                write_rm(&mut regs, &mut mem, rm, r, width)?;
            }
            X86Op::Imul2 { reg, rm, width } => {
                let a = read_reg(&regs, reg, width);
                let b = read_rm(&regs, &mem, code, rm, width)?;
                let r = a.wrapping_mul(b) & width_mask(width);
                write_reg(&mut regs, reg, r, width);
            }
            X86Op::Imul3 { reg, rm, imm, width } => {
                let a = read_rm(&regs, &mem, code, rm, width)?;
                let r = a.wrapping_mul(i64::from(imm) as u64) & width_mask(width);
                write_reg(&mut regs, reg, r, width);
            }
            X86Op::MulU64 { rm } => {
                let b = read_rm(&regs, &mem, code, rm, 64)?;
                let prod = u128::from(regs[0]) * u128::from(b);
                regs[0] = prod as u64;
                regs[2] = (prod >> 64) as u64;
            }
            X86Op::ImulI64 { rm } => {
                let b = read_rm(&regs, &mem, code, rm, 64)?;
                let prod = i128::from(regs[0] as i64) * i128::from(b as i64);
                regs[0] = prod as u64;
                regs[2] = (prod >> 64) as u64;
            }
            X86Op::Cmovcc { cc, reg, rm, width } => {
                if flags.eval_cc(cc) {
                    let v = read_rm(&regs, &mem, code, rm, width)?;
                    write_reg(&mut regs, reg, v, width);
                }
            }
            X86Op::Setcc { cc, rm } => {
                let v = u64::from(flags.eval_cc(cc));
                write_rm(&mut regs, &mut mem, rm, v, 8)?;
            }
            X86Op::Jmp { target } => next_pc = target,
            X86Op::Jcc { cc, target } => {
                if flags.eval_cc(cc) {
                    next_pc = target;
                }
            }
            other => {
                return Err(format!("x86_64 scalar eval unsupported op at pc={pc}: {other:?}"));
            }
        }
        pc = next_pc;
    }
    Err("x86_64 scalar eval exceeded step fuel".into())
}
