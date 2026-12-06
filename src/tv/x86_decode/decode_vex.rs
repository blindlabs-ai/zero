//! VEX2/VEX3 AVX2 instruction body decoder for `x86_decode`.

use super::decode::{decode_insn, decode_modrm_opt, read_u8};
use super::decode_evex::DecodedMem;
use super::{DecodedInsn, RmOperand, ShiftOp, VecAluKind, VexPrefix, X86Op};
use crate::ir::ElemTy;
use crate::tv::smt2::TvError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedVexAluInsn {
    pub kind: VecAluKind,
    pub dst: u8,
    pub lhs: u8,
    pub rm_reg: Option<u8>,
    pub rm_mem: Option<DecodedMem>,
    pub lane_bits: u8,
    pub l: u8,
    pub len: usize,
}

pub fn decode_vex_alu_insn(bytes: &[u8]) -> Result<DecodedVexAluInsn, TvError> {
    let insn = decode_insn(bytes, 0)?;
    let X86Op::VexVecAlu {
        kind,
        dst,
        lhs,
        rm,
        lane_bits,
        l,
    } = insn.op
    else {
        return Err(TvError::LoweringStructure(format!(
            "expected VexVecAlu, got {:?}",
            insn.op
        )));
    };
    let (rm_reg, rm_mem) = match rm {
        RmOperand::Reg(r) => (Some(r), None),
        RmOperand::Mem(m) => (
            None,
            Some(DecodedMem {
                base: m.base,
                index: m.index,
                disp: m.disp,
            }),
        ),
        RmOperand::RipConst { .. } => {
            return Err(TvError::UnsupportedIr(
                "RIP-relative operand not supported in decode_vex_alu_insn".to_owned(),
            ));
        }
    };
    Ok(DecodedVexAluInsn {
        kind,
        dst,
        lhs,
        rm_reg,
        rm_mem,
        lane_bits,
        l,
        len: insn.next_pc,
    })
}

fn alu_entry(map: u8, pp: u8, opc: u8) -> Option<(VecAluKind, u8)> {
    use VecAluKind::*;
    if pp != 1 {
        return None;
    }
    Some(match (map, opc) {
        (1, 0x64) => (CmpGtSigned, 8),
        (1, 0x65) => (CmpGtSigned, 16),
        (1, 0x66) => (CmpGtSigned, 32),
        (1, 0x74) => (CmpEq, 8),
        (1, 0x75) => (CmpEq, 16),
        (1, 0x76) => (CmpEq, 32),
        (1, 0xD4) => (Add, 64),
        (1, 0xD5) => (MulLow, 16),
        (1, 0xDA) => (MinUnsigned, 8),
        (1, 0xDE) => (MaxUnsigned, 8),
        (1, 0xEA) => (MinSigned, 16),
        (1, 0xEE) => (MaxSigned, 16),
        (1, 0xDB) => (And, 64),
        (1, 0xDF) => (AndNot, 64),
        (1, 0xEB) => (Or, 64),
        (1, 0xEF) => (Xor, 64),
        (1, 0xF4) => (MulUdq, 64),
        (1, 0xF8..=0xFB) => (Sub, 8u8 << (opc - 0xF8)),
        (1, 0xFC..=0xFE) => (Add, 8u8 << (opc - 0xFC)),
        (2, 0x29) => (CmpEq, 64),
        (2, 0x37) => (CmpGtSigned, 64),
        (2, 0x39) => (MinSigned, 32),
        (2, 0x3B) => (MinUnsigned, 32),
        (2, 0x3D) => (MaxSigned, 32),
        (2, 0x3F) => (MaxUnsigned, 32),
        (2, 0x40) => (MulLow, 32),
        _ => return None,
    })
}

fn pack_entry(map: u8, pp: u8, opc: u8) -> Option<(ElemTy, ElemTy)> {
    use ElemTy::*;
    if pp != 1 {
        return None;
    }
    Some(match (map, opc) {
        (1, 0x63) => (I16, I8),
        (1, 0x67) => (I16, U8),
        (1, 0x6B) => (I32, I16),
        (2, 0x2B) => (I32, U16),
        _ => return None,
    })
}

pub(super) fn decode_vex_body(
    bytes: &[u8],
    pos: usize,
    v: VexPrefix,
    pc: usize,
) -> Result<DecodedInsn, TvError> {
    let (opc, cur) = (read_u8(bytes, pos)?, pos + 1);
    if (v.map, v.pp, opc) == (1, 0, 0x77) {
        return Ok(DecodedInsn {
            op: X86Op::Vzeroupper { zero_all: v.l != 0 },
            next_pc: cur,
        });
    }
    let (dst, rm, mut nxt) = decode_modrm_opt(bytes, cur, v.r, v.x, v.b, true)?;
    if matches!(rm, RmOperand::RipConst { .. }) {
        let rip_ok = (v.w == 0)
            && (((v.map, v.pp, opc) == (2, 1, 0x58) && v.vvvv == 0)
                || (v.map, v.pp) == (1, 1) && matches!(opc, 0xDB | 0xEB));
        if !rip_ok {
            return Err(TvError::UnsupportedIr(format!(
                "RIP-relative addressing disallowed for VEX opcode map={} pp={} w={} vvvv={} opc={opc:#04x} at offset {pc}",
                v.map, v.pp, v.w, v.vvvv
            )));
        }
    }
    let (lhs, l, wb, lb) = (
        v.vvvv,
        v.l,
        if v.w != 0 { 8 } else { 4 },
        if v.l != 0 { 32 } else { 16 },
    );
    if let Some((kind, lane_bits)) = alu_entry(v.map, v.pp, opc) {
        let op = X86Op::VexVecAlu {
            kind,
            dst,
            lhs,
            rm,
            lane_bits,
            l,
        };
        return Ok(DecodedInsn { op, next_pc: nxt });
    }
    if let Some((src_ty, dst_ty)) = pack_entry(v.map, v.pp, opc) {
        let op = X86Op::VexVecPack {
            dst,
            lhs,
            rm,
            src_ty,
            dst_ty,
            saturating: true,
            l,
        };
        return Ok(DecodedInsn { op, next_pc: nxt });
    }
    let mut imm = || -> Result<u8, TvError> {
        let b = read_u8(bytes, nxt)?;
        nxt += 1;
        Ok(b)
    };
    let op = match (v.map, v.pp, opc) {
        (1, 1, 0x60..=0x62 | 0x68..=0x6A | 0x6C | 0x6D) => {
            let high = opc >= 0x68 && opc != 0x6C;
            let lane_bits = match opc {
                0x60 | 0x68 => 8,
                0x61 | 0x69 => 16,
                0x62 | 0x6A => 32,
                _ => 64,
            };
            X86Op::VexUnpack {
                dst,
                lhs,
                rm,
                lane_bits,
                high,
                l,
            }
        }
        (1, 1, 0x6E) => X86Op::VexMovGprToXmm { dst, rm, bytes: wb },
        (1, 1 | 2, 0x6F) => X86Op::VexLoad { dst, rm, bytes: lb },
        (1, 1, 0x70) => X86Op::VexPshufd {
            dst,
            rm,
            imm: imm()?,
            l,
        },
        (1, 1, 0x71..=0x73) => {
            let im = imm()?;
            let RmOperand::Reg(src) = rm else {
                return Err(TvError::UnsupportedIr(format!(
                    "VEX immediate shift expects register rm at offset {pc}"
                )));
            };
            if opc == 0x73 && matches!(dst & 7, 3 | 7) {
                let op = if (dst & 7) == 3 {
                    ShiftOp::Ushr
                } else {
                    ShiftOp::Shl
                };
                X86Op::VexVecShiftImm {
                    op,
                    dst: lhs,
                    src,
                    lane_bits: 128,
                    imm: im.min(16) * 8,
                    l,
                }
            } else {
                let lane_bits = match opc {
                    0x71 => 16,
                    0x72 => 32,
                    _ => 64,
                };
                let op = match dst & 7 {
                    2 => ShiftOp::Ushr,
                    4 if opc != 0x73 => ShiftOp::Shr,
                    6 => ShiftOp::Shl,
                    o => {
                        return Err(TvError::UnsupportedIr(format!(
                            "unsupported VEX shift {opc:#04x} /{o} at offset {pc}"
                        )));
                    }
                };
                X86Op::VexVecShiftImm {
                    op,
                    dst: lhs,
                    src,
                    lane_bits,
                    imm: im,
                    l,
                }
            }
        }
        (1, 1, 0x7E) => X86Op::VexMovXmmToGpr {
            src: dst,
            rm,
            bytes: wb,
        },
        (1, 2, 0x7E) => X86Op::VexLoad { dst, rm, bytes: 8 },
        (1, 1 | 2, 0x7F) => X86Op::VexStore {
            src: dst,
            rm,
            bytes: lb,
        },
        (1, 1, 0xD6) => X86Op::VexStore {
            src: dst,
            rm,
            bytes: 8,
        },
        (1, 1, 0xD7) => {
            let RmOperand::Reg(src) = rm else {
                return Err(TvError::UnsupportedIr(format!(
                    "vpmovmskb expects register rm at offset {pc}"
                )));
            };
            X86Op::VexPmovmskb { dst, src, l }
        }
        (1, 1, 0xF6) => X86Op::VexPsadbw { dst, lhs, rm, l },
        (2, 1, 0x00) => X86Op::VexPshufb { dst, lhs, rm, l },
        (2, 1, 0x1C..=0x1E) => X86Op::VexVecAbs {
            dst,
            rm,
            lane_bits: 8u8 << (opc - 0x1C),
            l,
        },
        (2, 1, 0x20..=0x25 | 0x30..=0x35) => {
            let (src_bits, dst_bits) = match opc & 0xF {
                0 => (8, 16),
                1 => (8, 32),
                2 => (8, 64),
                3 => (16, 32),
                4 => (16, 64),
                _ => (32, 64),
            };
            X86Op::VexExtend {
                dst,
                rm,
                src_bits,
                dst_bits,
                signed: opc < 0x30,
                l,
            }
        }
        (2, 1, 0x45..=0x47) => {
            let op = match opc {
                0x45 => ShiftOp::Ushr,
                0x46 => ShiftOp::Shr,
                _ => ShiftOp::Shl,
            };
            let lane_bits = if v.w != 0 && opc != 0x46 { 64 } else { 32 };
            X86Op::VexVarShift {
                op,
                dst,
                lhs,
                rm,
                lane_bits,
                l,
            }
        }
        (2, 1, 0x58 | 0x59 | 0x78 | 0x79) => {
            let lane_bits = match opc {
                0x78 => 8,
                0x79 => 16,
                0x58 => 32,
                _ => 64,
            };
            X86Op::VexBroadcast {
                dst,
                rm,
                lane_bits,
                l,
            }
        }
        (3, 1, 0x00) => X86Op::VexVpermq {
            dst,
            rm,
            imm: imm()?,
        },
        (3, 1, 0x02) => X86Op::VexVpblendd {
            dst,
            lhs,
            rm,
            imm: imm()?,
            l,
        },
        (3, 1, 0x0E) => {
            if v.w != 0 {
                return Err(TvError::UnsupportedIr(format!(
                    "vpblendw requires VEX.W=0 at offset {pc}"
                )));
            }
            X86Op::VexVpblendw {
                dst,
                lhs,
                rm,
                imm: imm()?,
                l,
            }
        }
        (3, 1, 0x16) => X86Op::VexPextr {
            src: dst,
            rm,
            imm: imm()?,
            bytes: wb,
        },
        (3, 1, 0x22) => X86Op::VexPinsr {
            dst,
            lhs,
            rm,
            imm: imm()?,
            bytes: wb,
        },
        (3, 1, 0x38) => X86Op::VexInsertI128 {
            dst,
            lhs,
            rm,
            imm: imm()?,
        },
        (3, 1, 0x39) => X86Op::VexExtractI128 {
            src: dst,
            rm,
            imm: imm()?,
        },
        (3, 1, 0x46) => X86Op::VexPerm2I128 {
            dst,
            lhs,
            rm,
            imm: imm()?,
        },
        (3, 1, 0x4A) => {
            if v.w != 0 {
                return Err(TvError::UnsupportedIr(format!(
                    "vblendvps requires VEX.W=0 at offset {pc}"
                )));
            }
            let im = imm()?;
            if (im & 0x0F) != 0 {
                return Err(TvError::UnsupportedIr(format!(
                    "vblendvps requires imm8[3:0]==0, got {im:#04x} at offset {pc}"
                )));
            }
            X86Op::VexVblendvps {
                dst,
                lhs,
                rm,
                mask_reg: (im >> 4) & 0xF,
                l,
            }
        }
        (3, 1, 0x4C) => X86Op::VexVpblendvb {
            dst,
            lhs,
            rm,
            mask_reg: (imm()? >> 4) & 0xF,
            l,
        },
        (1, 2, 0x58 | 0x59 | 0x5C | 0x5D | 0x5E | 0x5F) => {
            return Err(TvError::UnsupportedIr(format!(
                "scalar f32 VEX opc={opc:#04x} requires QF_FP verifier, not QF_BV at offset {pc}"
            )));
        }
        (2, 1, 0x99 | 0xA9 | 0xB9) => {
            return Err(TvError::UnsupportedIr(format!(
                "scalar f32 VEX FMA opc={opc:#04x} requires QF_FP verifier, not QF_BV at offset {pc}"
            )));
        }
        _ => {
            return Err(TvError::UnsupportedIr(format!(
                "unsupported VEX opcode map={} pp={} opc={opc:#04x} at offset {pc}",
                v.map, v.pp
            )));
        }
    };
    Ok(DecodedInsn { op, next_pc: nxt })
}
