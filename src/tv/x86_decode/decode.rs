//! Raw `x86_64` scalar, REX, ModR/M/SIB, and VEX prefix instruction byte decoder.

use super::decode_vex::decode_vex_body;
use super::{DecodedInsn, MemAddr, RAX, RmOperand, ShiftOp, VexPrefix, X86AluOp, X86Op};
use crate::tv::smt2::TvError;

fn read_i8(bytes: &[u8], off: usize) -> Result<i8, TvError> {
    read_u8(bytes, off).map(|b| b as i8)
}

pub(super) fn read_u8(bytes: &[u8], off: usize) -> Result<u8, TvError> {
    bytes
        .get(off)
        .copied()
        .ok_or_else(|| TvError::LoweringStructure(format!("truncated x86 byte at {off}")))
}

fn read_le<const N: usize>(bytes: &[u8], off: usize, what: &str) -> Result<[u8; N], TvError> {
    let s = bytes
        .get(off..off + N)
        .ok_or_else(|| TvError::LoweringStructure(format!("truncated {what} at {off}")))?;
    let mut a = [0u8; N];
    a.copy_from_slice(s);
    Ok(a)
}

fn read_i32(bytes: &[u8], off: usize) -> Result<i32, TvError> {
    read_le::<4>(bytes, off, "imm32/disp32").map(i32::from_le_bytes)
}

fn read_i64(bytes: &[u8], off: usize) -> Result<i64, TvError> {
    read_le::<8>(bytes, off, "imm64").map(i64::from_le_bytes)
}

pub(super) fn decode_modrm(
    bytes: &[u8],
    pos: usize,
    rex_r: u8,
    rex_x: u8,
    rex_b: u8,
) -> Result<(u8, RmOperand, usize), TvError> {
    decode_modrm_opt(bytes, pos, rex_r, rex_x, rex_b, false)
}

pub(super) fn decode_modrm_opt(
    bytes: &[u8],
    pos: usize,
    rex_r: u8,
    rex_x: u8,
    rex_b: u8,
    allow_rip: bool,
) -> Result<(u8, RmOperand, usize), TvError> {
    let m = read_u8(bytes, pos)?;
    let (mut cur, md) = (pos + 1, (m >> 6) & 3);
    let (reg, rml) = (((m >> 3) & 7) | (rex_r << 3), m & 7);
    if md == 3 {
        return Ok((reg, RmOperand::Reg(rml | (rex_b << 3)), cur));
    }
    let (base, index, disp32) = if rml == 4 {
        let sib = read_u8(bytes, cur)?;
        cur += 1;
        let idx = ((sib >> 3) & 7) | (rex_x << 3);
        let index = (idx != 4).then_some((idx, 1u8 << ((sib >> 6) & 3)));
        let bl = sib & 7;
        if md == 0 && bl == 5 {
            (None, index, true)
        } else {
            (Some(bl | (rex_b << 3)), index, false)
        }
    } else if md == 0 && rml == 5 {
        if !allow_rip || rex_b != 0 {
            return Err(TvError::UnsupportedIr(
                "RIP-relative addressing is outside kernel byte subset".to_owned(),
            ));
        }
        let disp = read_i32(bytes, cur)?;
        cur += 4;
        let target_pc = cur.checked_add_signed(disp as isize).ok_or_else(|| {
            TvError::LoweringStructure(format!(
                "RIP-relative target out of range from pc={cur} disp={disp}"
            ))
        })?;
        return Ok((reg, RmOperand::RipConst { target_pc }, cur));
    } else {
        (Some(rml | (rex_b << 3)), None, false)
    };
    let disp = if disp32 || md == 2 {
        let d = read_i32(bytes, cur)?;
        cur += 4;
        d
    } else if md == 1 {
        let d = i32::from(read_i8(bytes, cur)?);
        cur += 1;
        d
    } else {
        0
    };
    Ok((reg, RmOperand::Mem(MemAddr { base, index, disp }), cur))
}

fn decode_alu_subop(sub: u8) -> Result<X86AluOp, TvError> {
    use X86AluOp::*;
    match sub & 7 {
        0 => Ok(Add),
        1 => Ok(Or),
        3 => Ok(Sbb),
        4 => Ok(And),
        5 => Ok(Sub),
        6 => Ok(Xor),
        7 => Ok(Cmp),
        c => Err(TvError::UnsupportedIr(format!(
            "unsupported ALU group1 subop /{c}"
        ))),
    }
}

fn decode_shift_subop(sub: u8) -> Result<ShiftOp, TvError> {
    match sub & 7 {
        4 => Ok(ShiftOp::Shl),
        5 => Ok(ShiftOp::Ushr),
        7 => Ok(ShiftOp::Shr),
        c => Err(TvError::UnsupportedIr(format!(
            "unsupported shift subop /{c}"
        ))),
    }
}

fn rel_target(next_pc: usize, rel: isize) -> Result<usize, TvError> {
    usize::try_from(next_pc as isize + rel).map_err(|_| {
        TvError::LoweringStructure(format!(
            "branch target out of range from pc={next_pc} rel={rel}"
        ))
    })
}

fn insn(op: X86Op, next_pc: usize) -> Result<DecodedInsn, TvError> {
    Ok(DecodedInsn { op, next_pc })
}

fn alu_from_opc(opc: u8) -> X86AluOp {
    use X86AluOp::*;
    match opc & 0xFC {
        0x00 => Add,
        0x08 => Or,
        0x18 => Sbb,
        0x20 => And,
        0x28 => Sub,
        0x30 => Xor,
        _ => Cmp,
    }
}

pub(crate) fn decode_insn(bytes: &[u8], pc: usize) -> Result<DecodedInsn, TvError> {
    let (mut cur, mut has_66, mut has_f3) = (pc, false, false);
    loop {
        match read_u8(bytes, cur)? {
            0x66 => {
                has_66 = true;
                cur += 1;
            }
            0xF3 => {
                has_f3 = true;
                cur += 1;
            }
            _ => break,
        }
    }
    let first = read_u8(bytes, cur)?;
    if !has_66 && !has_f3 {
        if first == 0x62 {
            return super::decode_evex::decode_evex_at(bytes, cur).map(|(i, _)| i);
        }
        if first == 0xC5 {
            let b1 = read_u8(bytes, cur + 1)?;
            let v = VexPrefix {
                r: ((b1 >> 7) & 1) ^ 1,
                x: 0,
                b: 0,
                map: 1,
                w: 0,
                vvvv: ((b1 >> 3) & 0xF) ^ 0xF,
                l: (b1 >> 2) & 1,
                pp: b1 & 3,
            };
            return decode_vex_body(bytes, cur + 2, v, pc);
        }
        if first == 0xC4 {
            let (b1, b2) = (read_u8(bytes, cur + 1)?, read_u8(bytes, cur + 2)?);
            let v = VexPrefix {
                r: ((b1 >> 7) & 1) ^ 1,
                x: ((b1 >> 6) & 1) ^ 1,
                b: ((b1 >> 5) & 1) ^ 1,
                map: b1 & 0x1F,
                w: (b2 >> 7) & 1,
                vvvv: ((b2 >> 3) & 0xF) ^ 0xF,
                l: (b2 >> 2) & 1,
                pp: b2 & 3,
            };
            return decode_vex_body(bytes, cur + 3, v, pc);
        }
    }
    let (rex_w, rex_r, rex_x, rex_b) = if (0x40..=0x4F).contains(&first) {
        cur += 1;
        (
            (first & 8) != 0,
            (first >> 2) & 1,
            (first >> 1) & 1,
            first & 1,
        )
    } else {
        (false, 0, 0, 0)
    };
    let width = if rex_w { 64 } else { 32 };
    let sz = if has_66 {
        2
    } else if rex_w {
        8
    } else {
        4
    };
    let opc = read_u8(bytes, cur)?;
    cur += 1;
    let modrm = |p| decode_modrm(bytes, p, rex_r, rex_x, rex_b);
    match opc {
        0x90 => insn(X86Op::Nop, cur),
        0xC3 => insn(X86Op::Ret, cur),
        0xC9 => insn(X86Op::Leave, cur),
        0x99 if rex_w => insn(X86Op::Cqo, cur),
        0x50..=0x57 => insn(X86Op::Push((opc - 0x50) | (rex_b << 3)), cur),
        0x58..=0x5F => insn(X86Op::Pop((opc - 0x58) | (rex_b << 3)), cur),
        0xB8..=0xBF => {
            let dst = (opc - 0xB8) | (rex_b << 3);
            let (imm, n) = if rex_w {
                (read_i64(bytes, cur)?, 8)
            } else {
                (i64::from(read_i32(bytes, cur)? as u32), 4)
            };
            insn(
                X86Op::MovImm {
                    dst,
                    imm,
                    width64: rex_w,
                },
                cur + n,
            )
        }
        0xC7 => {
            let (sub, rm, nxt) = modrm(cur)?;
            if (sub & 7) != 0 {
                return Err(TvError::UnsupportedIr(format!(
                    "unsupported 0xC7 subop /{sub} at offset {pc}"
                )));
            }
            insn(
                X86Op::MovRmImm32 {
                    rm,
                    imm: read_i32(bytes, nxt)?,
                    width64: rex_w,
                },
                nxt + 4,
            )
        }
        0x88 | 0x89 => {
            let (reg, rm, nxt) = modrm(cur)?;
            insn(
                X86Op::MovRmReg {
                    rm,
                    reg,
                    bytes: if opc == 0x88 { 1 } else { sz },
                },
                nxt,
            )
        }
        0x8B | 0x63 => {
            let (reg, rm, nxt) = modrm(cur)?;
            let (b, s) = if opc == 0x63 { (4, true) } else { (sz, false) };
            insn(
                X86Op::MovRegRm {
                    reg,
                    rm,
                    bytes: b,
                    signed: s,
                },
                nxt,
            )
        }
        0x8D => {
            let (reg, rm, nxt) = modrm(cur)?;
            let RmOperand::Mem(addr) = rm else {
                return Err(TvError::UnsupportedIr(format!(
                    "LEA expects memory operand at offset {pc}"
                )));
            };
            insn(X86Op::Lea { reg, addr, width }, nxt)
        }
        0x00..=0x03
        | 0x08..=0x0B
        | 0x18..=0x1B
        | 0x20..=0x23
        | 0x28..=0x2B
        | 0x30..=0x33
        | 0x38..=0x3B => {
            let (reg, rm, nxt) = modrm(cur)?;
            let (op, w) = (alu_from_opc(opc), if (opc & 1) == 0 { 8 } else { width });
            let x = if (opc & 2) == 0 {
                X86Op::AluRmReg {
                    op,
                    rm,
                    reg,
                    width: w,
                }
            } else {
                X86Op::AluRegRm {
                    op,
                    reg,
                    rm,
                    width: w,
                }
            };
            insn(x, nxt)
        }
        0x84 | 0x85 => {
            let (reg, rm, nxt) = modrm(cur)?;
            insn(
                X86Op::TestRmReg {
                    rm,
                    reg,
                    width: if opc == 0x84 { 8 } else { width },
                },
                nxt,
            )
        }
        0xA8 | 0xA9 => {
            let (imm, w, n) = if opc == 0xA8 {
                (i32::from(read_i8(bytes, cur)?), 8, 1)
            } else {
                (read_i32(bytes, cur)?, width, 4)
            };
            insn(
                X86Op::TestRmImm {
                    rm: RmOperand::Reg(RAX),
                    imm,
                    width: w,
                },
                cur + n,
            )
        }
        0x80 | 0x81 | 0x83 => {
            let (sub, rm, nxt) = modrm(cur)?;
            let (imm, n) = if opc == 0x81 {
                (i64::from(read_i32(bytes, nxt)?), 4)
            } else {
                (i64::from(read_i8(bytes, nxt)?), 1)
            };
            let w = if opc == 0x80 { 8 } else { width };
            insn(
                X86Op::AluRmImm {
                    op: decode_alu_subop(sub)?,
                    rm,
                    imm,
                    width: w,
                },
                nxt + n,
            )
        }
        0xC0 | 0xC1 | 0xD0 | 0xD1 | 0xD3 => {
            let (sub, rm, nxt) = modrm(cur)?;
            let (op, w) = (
                decode_shift_subop(sub)?,
                if (opc & 1) == 0 { 8 } else { width },
            );
            match opc {
                0xC0 | 0xC1 => insn(
                    X86Op::ShiftImm {
                        op,
                        rm,
                        imm: read_u8(bytes, nxt)?,
                        width: w,
                    },
                    nxt + 1,
                ),
                0xD0 | 0xD1 => insn(
                    X86Op::ShiftImm {
                        op,
                        rm,
                        imm: 1,
                        width: w,
                    },
                    nxt,
                ),
                _ => insn(X86Op::ShiftCl { op, rm, width }, nxt),
            }
        }
        0xF6 | 0xF7 => {
            let (sub, rm, nxt) = modrm(cur)?;
            let (w, is_b) = (if opc == 0xF6 { 8 } else { width }, opc == 0xF6);
            match sub & 7 {
                0 if is_b => insn(
                    X86Op::TestRmImm {
                        rm,
                        imm: i32::from(read_i8(bytes, nxt)?),
                        width: 8,
                    },
                    nxt + 1,
                ),
                0 => insn(
                    X86Op::TestRmImm {
                        rm,
                        imm: read_i32(bytes, nxt)?,
                        width,
                    },
                    nxt + 4,
                ),
                2 => insn(X86Op::Not { rm, width: w }, nxt),
                3 => insn(X86Op::Neg { rm, width: w }, nxt),
                4 if !is_b => insn(X86Op::MulU64 { rm }, nxt),
                5 if !is_b => insn(X86Op::ImulI64 { rm }, nxt),
                6 if !is_b && width == 64 => insn(X86Op::DivU64 { rm }, nxt),
                7 if !is_b && width == 64 => insn(X86Op::IdivI64 { rm }, nxt),
                o => Err(TvError::UnsupportedIr(format!(
                    "unsupported {opc:#04x} subop /{o} at offset {pc}"
                ))),
            }
        }
        0xFF => {
            let (sub, rm, nxt) = modrm(cur)?;
            match sub & 7 {
                0 => insn(
                    X86Op::AluRmImm {
                        op: X86AluOp::Add,
                        rm,
                        imm: 1,
                        width,
                    },
                    nxt,
                ),
                1 => insn(
                    X86Op::AluRmImm {
                        op: X86AluOp::Sub,
                        rm,
                        imm: 1,
                        width,
                    },
                    nxt,
                ),
                o => Err(TvError::UnsupportedIr(format!(
                    "unsupported 0xFF subop /{o} at offset {pc}"
                ))),
            }
        }
        0x69 => {
            let (reg, rm, nxt) = modrm(cur)?;
            insn(
                X86Op::Imul3 {
                    reg,
                    rm,
                    imm: read_i32(bytes, nxt)?,
                    width,
                },
                nxt + 4,
            )
        }
        0xE9 => {
            let nxt = cur + 4;
            insn(
                X86Op::Jmp {
                    target: rel_target(nxt, read_i32(bytes, cur)? as isize)?,
                },
                nxt,
            )
        }
        0xEB => {
            let nxt = cur + 1;
            insn(
                X86Op::Jmp {
                    target: rel_target(nxt, isize::from(read_i8(bytes, cur)?))?,
                },
                nxt,
            )
        }
        0x70..=0x7F => {
            let nxt = cur + 1;
            let target = rel_target(nxt, isize::from(read_i8(bytes, cur)?))?;
            insn(
                X86Op::Jcc {
                    cc: opc & 0xF,
                    target,
                },
                nxt,
            )
        }
        0x0F => {
            let opc2 = read_u8(bytes, cur)?;
            cur += 1;
            match opc2 {
                0x18 | 0x1F => insn(X86Op::Nop, modrm(cur)?.2),
                0xAE => {
                    let m = read_u8(bytes, cur)?;
                    if (m >> 6) == 3 && matches!((m >> 3) & 7, 5 | 6 | 7) {
                        insn(X86Op::Nop, cur + 1)
                    } else {
                        Err(TvError::UnsupportedIr(format!(
                            "unsupported 0x0F 0xAE modrm={m:#04x} at offset {pc}"
                        )))
                    }
                }
                0x40..=0x4F => {
                    let (reg, rm, nxt) = modrm(cur)?;
                    insn(
                        X86Op::Cmovcc {
                            cc: opc2 & 0xF,
                            reg,
                            rm,
                            width,
                        },
                        nxt,
                    )
                }
                0x80..=0x8F => {
                    let nxt = cur + 4;
                    let target = rel_target(nxt, read_i32(bytes, cur)? as isize)?;
                    insn(
                        X86Op::Jcc {
                            cc: opc2 & 0xF,
                            target,
                        },
                        nxt,
                    )
                }
                0x90..=0x9F => {
                    let (_, rm, nxt) = modrm(cur)?;
                    insn(X86Op::Setcc { cc: opc2 & 0xF, rm }, nxt)
                }
                0xAC => {
                    let (reg, rm, nxt) = modrm(cur)?;
                    insn(
                        X86Op::ShrdImm {
                            rm,
                            reg,
                            imm: read_u8(bytes, nxt)?,
                            width,
                        },
                        nxt + 1,
                    )
                }
                0xAD => {
                    let (reg, rm, nxt) = modrm(cur)?;
                    insn(X86Op::ShrdCl { rm, reg, width }, nxt)
                }
                0xAF => {
                    let (reg, rm, nxt) = modrm(cur)?;
                    insn(X86Op::Imul2 { reg, rm, width }, nxt)
                }
                0xB6 | 0xB7 | 0xBE | 0xBF => {
                    let (reg, rm, nxt) = modrm(cur)?;
                    let (b, signed) = (if (opc2 & 1) == 0 { 1 } else { 2 }, opc2 >= 0xBE);
                    insn(
                        X86Op::MovRegRm {
                            reg,
                            rm,
                            bytes: b,
                            signed,
                        },
                        nxt,
                    )
                }
                0xB8 | 0xBC | 0xBD if has_f3 => {
                    let (reg, rm, nxt) = modrm(cur)?;
                    let op = match opc2 {
                        0xB8 => X86Op::Popcnt { reg, rm, width },
                        0xBC => X86Op::Tzcnt { reg, rm, width },
                        _ => X86Op::Lzcnt { reg, rm, width },
                    };
                    insn(op, nxt)
                }
                _ => Err(TvError::UnsupportedIr(format!(
                    "unsupported two-byte opcode 0x0F {opc2:#04x} at offset {pc}"
                ))),
            }
        }
        _ => Err(TvError::UnsupportedIr(format!(
            "unsupported x86 opcode {opc:#04x} at offset {pc}"
        ))),
    }
}
