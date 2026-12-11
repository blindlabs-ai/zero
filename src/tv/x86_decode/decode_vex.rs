//! VEX2/VEX3 AVX2 instruction body decoder for `x86_decode`.

use super::decode::{decode_insn, decode_modrm_opt, read_u8};
use super::decode_evex::DecodedMem;
use super::mem::{read_rm, read_vec_rm_bits, write_vec_rm_bits};
use super::{
    DecodedInsn, ExecState, FlagsState, RegVal, RmOperand, ShiftOp, StepCtx, VecAluKind, VexPrefix,
    X86Op,
};
use crate::ir::ElemTy;
use crate::tv::smt2::{
    TvError, bv_u64, bvand, bvor, bvxor, concat, extract, sign_extend, zero_extend,
};
use crate::tv::smt2_fp::{FP32_RNE, FP32_SORT};
use crate::tv::smt2_fp_mem::{
    PackedF32LaneOp, ScalarFpAlu, ScalarFpBitwise, ScalarFpCvtKind, ScalarFpFmaKind, VexFpOp,
    build_vex_packed_f32_ymm, build_vex_scalar_alu_bv32, build_vex_scalar_fma_bv32,
    build_vucomiss_flags, bv32_to_fp32, define_fp32, fp_cse::resolve_lo32, fp32_to_ieee_bv,
};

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
        (1, 0xF5) => (MulAddWd, 32),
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

fn decode_fp_alu_opc(opc: u8) -> Option<ScalarFpAlu> {
    Some(match opc {
        0x58 => ScalarFpAlu::Add,
        0x5C => ScalarFpAlu::Sub,
        0x59 => ScalarFpAlu::Mul,
        0x5E => ScalarFpAlu::Div,
        0x5D => ScalarFpAlu::Min,
        0x5F => ScalarFpAlu::Max,
        0x51 => ScalarFpAlu::Sqrt,
        _ => return None,
    })
}

fn decode_fp_fma_kind(opc: u8) -> Option<ScalarFpFmaKind> {
    Some(match opc & !1 {
        0x98 => ScalarFpFmaKind::Fmadd132,
        0xA8 => ScalarFpFmaKind::Fmadd213,
        0xB8 => ScalarFpFmaKind::Fmadd231,
        0x9A => ScalarFpFmaKind::Fmsub132,
        0xAA => ScalarFpFmaKind::Fmsub213,
        0xBA => ScalarFpFmaKind::Fmsub231,
        0x9C => ScalarFpFmaKind::Fnmadd132,
        0xAC => ScalarFpFmaKind::Fnmadd213,
        0xBC => ScalarFpFmaKind::Fnmadd231,
        0x9E => ScalarFpFmaKind::Fnmsub132,
        0xAE => ScalarFpFmaKind::Fnmsub213,
        0xBE => ScalarFpFmaKind::Fnmsub231,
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
            && (((v.map, v.pp) == (2, 1) && matches!(opc, 0x18 | 0x58) && v.vvvv == 0)
                || (v.map, v.pp) == (1, 1) && matches!(opc, 0xDB | 0xEB)
                || (v.map, v.pp) == (1, 2)
                    && (matches!(opc, 0x10 | 0x51 | 0x58 | 0x59 | 0x5C..=0x5F)
                        || (opc == 0x6F && v.vvvv == 0))
                || (v.map, v.pp) == (1, 0)
                    && matches!(
                        opc,
                        0x10 | 0x28 | 0x2E | 0x2F | 0x51 | 0x54 | 0x56..=0x59 | 0x5C..=0x5F
                    )
                || (v.map, v.pp) == (2, 1)
                    && matches!(
                        opc & !1,
                        0x98 | 0xA8
                            | 0xB8
                            | 0x9A
                            | 0xAA
                            | 0xBA
                            | 0x9C
                            | 0xAC
                            | 0xBC
                            | 0x9E
                            | 0xAE
                            | 0xBE
                    ));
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
        (2, 1, 0x18 | 0x58 | 0x59 | 0x78 | 0x79) => {
            let lane_bits = match opc {
                0x78 => 8,
                0x79 => 16,
                0x18 | 0x58 => 32,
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
        (1, 2, 0x10) => X86Op::VexFp(VexFpOp::MovssLoad { dst, lhs, rm }),
        (1, 2, 0x11) => X86Op::VexFp(VexFpOp::MovssStore { src: dst, lhs, rm }),
        (1, 0, 0x10 | 0x28) => X86Op::VexFp(VexFpOp::MovVec { dst, rm, l }),
        (1, 0, 0x11 | 0x29) => X86Op::VexFp(VexFpOp::MovVecStore { src: dst, rm, l }),
        (1, 0, 0x14) => X86Op::VexFp(VexFpOp::Unpcklps { dst, lhs, rm, l }),
        (1, 0, 0x2E | 0x2F) if v.l == 0 && v.w == 0 => {
            X86Op::VexFp(VexFpOp::Ucomiss { lhs: dst, rm })
        }
        (1, 0, 0x54 | 0x56 | 0x57) => {
            let op = match opc {
                0x54 => ScalarFpBitwise::And,
                0x56 => ScalarFpBitwise::Or,
                _ => ScalarFpBitwise::Xor,
            };
            X86Op::VexFp(VexFpOp::BitwisePs {
                op,
                dst,
                lhs,
                rm,
                l,
            })
        }
        (1, 2, 0x2A | 0x2C | 0x2D) => {
            let kind = match opc {
                0x2A => ScalarFpCvtKind::Si2Ss,
                0x2C => ScalarFpCvtKind::TtSs2Si,
                _ => ScalarFpCvtKind::Ss2Si,
            };
            X86Op::VexFp(VexFpOp::Cvt {
                kind,
                dst,
                lhs,
                rm,
                is_64: v.w != 0,
            })
        }
        (1, 0, 0x51 | 0x58 | 0x59 | 0x5C..=0x5F) => {
            let op = decode_fp_alu_opc(opc).expect("packed fp alu");
            X86Op::VexFp(VexFpOp::PackedAlu {
                op,
                dst,
                lhs,
                rm,
                l,
            })
        }
        (1, 2, 0x51 | 0x58 | 0x59 | 0x5C..=0x5F) => {
            let op = decode_fp_alu_opc(opc).expect("scalar fp alu");
            X86Op::VexFp(VexFpOp::ScalarAlu { op, dst, lhs, rm })
        }
        (2, 1, _)
            if v.w == 0
                && matches!(
                    opc & !1,
                    0x98 | 0xA8
                        | 0xB8
                        | 0x9A
                        | 0xAA
                        | 0xBA
                        | 0x9C
                        | 0xAC
                        | 0xBC
                        | 0x9E
                        | 0xAE
                        | 0xBE
                ) =>
        {
            let kind = decode_fp_fma_kind(opc).expect("fp fma");
            if (opc & 1) != 0 {
                X86Op::VexFp(VexFpOp::ScalarFma { kind, dst, lhs, rm })
            } else {
                X86Op::VexFp(VexFpOp::PackedFma {
                    kind,
                    dst,
                    lhs,
                    rm,
                    l,
                })
            }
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

fn read_scalar_f32_rm(
    ctx: &mut StepCtx<'_>,
    state: &ExecState,
    rm: RmOperand,
    tag: &str,
) -> Result<(String, bool), TvError> {
    if let RmOperand::Reg(r) = rm {
        return Ok((
            resolve_lo32(ctx.builder, &state.ymms[usize::from(r)]),
            false,
        ));
    }
    let (bv32, trapped) = read_vec_rm_bits(
        ctx.builder,
        state,
        ctx.ir,
        rm,
        4,
        Some((ctx.code_bytes, ctx.code_len)),
        tag,
    )?;
    if trapped {
        return Ok((bv32, true));
    }
    let f32_sym = ctx.builder.define_bv(&format!("{tag}_f32"), 32, &bv32);
    let _z64 = ctx
        .builder
        .define_bv(&format!("{tag}_z64"), 64, &zero_extend(32, &f32_sym));
    Ok((f32_sym, false))
}

fn write_scalar_f32_ymm(
    ctx: &mut StepCtx<'_>,
    state: &mut ExecState,
    dst: u8,
    preserve_from: Option<u8>,
    val32: &str,
    tag: &str,
) {
    let ymm = match preserve_from {
        Some(src_reg) => concat(
            &bv_u64(0, 128),
            &concat(&extract(127, 32, &state.ymms[usize::from(src_reg)]), val32),
        ),
        None => zero_extend(224, val32),
    };
    state.ymms[usize::from(dst)] = ctx.builder.define_bv(tag, 256, &ymm);
    state.zmms.remove(&dst);
}

pub(super) fn exec_vex_fp_op(
    ctx: &mut StepCtx<'_>,
    mut state: ExecState,
    op: VexFpOp,
) -> Result<(), TvError> {
    let tag = ctx.tag.clone();
    let rip = Some((ctx.code_bytes, ctx.code_len));
    match op {
        VexFpOp::MovssLoad { dst, lhs, rm } => {
            let (f32_sym, trapped) = read_scalar_f32_rm(ctx, &state, rm, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            if matches!(rm, RmOperand::Reg(_)) {
                write_scalar_f32_ymm(ctx, &mut state, dst, Some(lhs), &f32_sym, &tag);
            } else {
                let _xmm =
                    ctx.builder
                        .define_bv(&format!("{tag}_xmm"), 128, &zero_extend(96, &f32_sym));
                write_scalar_f32_ymm(ctx, &mut state, dst, None, &f32_sym, &tag);
            }
        }
        VexFpOp::MovssStore { src, lhs, rm } => {
            let v32 = resolve_lo32(ctx.builder, &state.ymms[usize::from(src)]);
            if let RmOperand::Reg(r) = rm {
                write_scalar_f32_ymm(ctx, &mut state, r, Some(lhs), &v32, &tag);
            } else if write_vec_rm_bits(ctx.builder, &mut state, ctx.ir, rm, &v32, 4, &tag)? {
                ctx.push_trap();
                return Ok(());
            }
        }
        VexFpOp::MovVec { dst, rm, l } => {
            let bytes = if l != 0 { 32 } else { 16 };
            let (bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, bytes, rip, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let ymm = if bytes == 16 {
                zero_extend(128, &bv)
            } else {
                bv
            };
            state.ymms[usize::from(dst)] = ctx.builder.define_bv(&tag, 256, &ymm);
            state.zmms.remove(&dst);
        }
        VexFpOp::MovVecStore { src, rm, l } => {
            let bytes = if l != 0 { 32 } else { 16 };
            let bv = if bytes == 32 {
                state.ymms[usize::from(src)].clone()
            } else {
                extract(127, 0, &state.ymms[usize::from(src)])
            };
            if write_vec_rm_bits(ctx.builder, &mut state, ctx.ir, rm, &bv, bytes, &tag)? {
                ctx.push_trap();
                return Ok(());
            }
            if let RmOperand::Reg(r) = rm {
                state.zmms.remove(&r);
            }
        }
        VexFpOp::Unpcklps { dst, lhs, rm, l } => {
            let bytes = if l != 0 { 32 } else { 16 };
            let (rbv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, bytes, rip, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lbv = &state.ymms[usize::from(lhs)];
            let lo128 = concat(
                &extract(63, 32, &rbv),
                &concat(
                    &extract(63, 32, lbv),
                    &concat(
                        &resolve_lo32(ctx.builder, &rbv),
                        &resolve_lo32(ctx.builder, lbv),
                    ),
                ),
            );
            let ymm = if l == 0 {
                zero_extend(128, &lo128)
            } else {
                let hi128 = concat(
                    &extract(191, 160, &rbv),
                    &concat(
                        &extract(191, 160, lbv),
                        &concat(&extract(159, 128, &rbv), &extract(159, 128, lbv)),
                    ),
                );
                concat(&hi128, &lo128)
            };
            state.ymms[usize::from(dst)] = ctx.builder.define_bv(&tag, 256, &ymm);
            state.zmms.remove(&dst);
        }
        VexFpOp::ScalarAlu { op, dst, lhs, rm } => {
            let (b32, trapped) = read_scalar_f32_rm(ctx, &state, rm, &format!("{tag}_rm"))?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let a32 = resolve_lo32(ctx.builder, &state.ymms[usize::from(lhs)]);
            let res32 = build_vex_scalar_alu_bv32(ctx.builder, &tag, op, &a32, &b32);
            let res32_val =
                if matches!(op, ScalarFpAlu::Min | ScalarFpAlu::Max) && res32.len() <= 512 {
                    res32
                } else {
                    ctx.builder.define_bv(&format!("{tag}_f32"), 32, &res32)
                };
            write_scalar_f32_ymm(ctx, &mut state, dst, Some(lhs), &res32_val, &tag);
        }
        VexFpOp::PackedAlu {
            op,
            dst,
            lhs,
            rm,
            l,
        } => {
            let bytes = if l != 0 { 32 } else { 16 };
            let (rbv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, bytes, rip, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lbv = &state.ymms[usize::from(lhs)];
            state.ymms[usize::from(dst)] = build_vex_packed_f32_ymm(
                ctx.builder,
                &tag,
                PackedF32LaneOp::Alu(op),
                None,
                lbv,
                &rbv,
                l,
            );
            state.zmms.remove(&dst);
        }
        VexFpOp::ScalarFma { kind, dst, lhs, rm } => {
            let (r32, trapped) = read_scalar_f32_rm(ctx, &state, rm, &format!("{tag}_rm"))?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let d32 = resolve_lo32(ctx.builder, &state.ymms[usize::from(dst)]);
            let l32 = resolve_lo32(ctx.builder, &state.ymms[usize::from(lhs)]);
            let res32 = build_vex_scalar_fma_bv32(ctx.builder, &tag, kind, &d32, &l32, &r32);
            let res32_sym = ctx.builder.define_bv(&format!("{tag}_f32"), 32, &res32);
            // Intel SDM: VFMADD*SS preserves DEST[127:32] (dst, not lhs/vvvv).
            write_scalar_f32_ymm(ctx, &mut state, dst, Some(dst), &res32_sym, &tag);
        }
        VexFpOp::PackedFma {
            kind,
            dst,
            lhs,
            rm,
            l,
        } => {
            let bytes = if l != 0 { 32 } else { 16 };
            let (rbv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, bytes, rip, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let dbv = &state.ymms[usize::from(dst)];
            let lbv = &state.ymms[usize::from(lhs)];
            state.ymms[usize::from(dst)] = build_vex_packed_f32_ymm(
                ctx.builder,
                &tag,
                PackedF32LaneOp::Fma(kind),
                Some(dbv),
                lbv,
                &rbv,
                l,
            );
            state.zmms.remove(&dst);
        }
        VexFpOp::Ucomiss { lhs, rm } => {
            let (b32, trapped) = read_scalar_f32_rm(ctx, &state, rm, &format!("{tag}_rm"))?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let a32 = resolve_lo32(ctx.builder, &state.ymms[usize::from(lhs)]);
            let (zf, cf) = build_vucomiss_flags(ctx.builder, &tag, &a32, &b32);
            state.flags = FlagsState {
                zf,
                sf: "false".to_owned(),
                cf,
                of: "false".to_owned(),
                conc_zf: None,
                conc_sf: Some(false),
                conc_cf: None,
                conc_of: Some(false),
            };
        }
        VexFpOp::BitwisePs {
            op,
            dst,
            lhs,
            rm,
            l,
        } => {
            let bytes = if l != 0 { 32 } else { 16 };
            let (rbv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, bytes, rip, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lbv = if bytes == 32 {
                state.ymms[usize::from(lhs)].clone()
            } else {
                extract(127, 0, &state.ymms[usize::from(lhs)])
            };
            let res = match op {
                ScalarFpBitwise::And => bvand(&lbv, &rbv),
                ScalarFpBitwise::Or => bvor(&lbv, &rbv),
                ScalarFpBitwise::Xor => bvxor(&lbv, &rbv),
            };
            let ymm = if bytes == 16 {
                zero_extend(128, &res)
            } else {
                res
            };
            state.ymms[usize::from(dst)] = ctx.builder.define_bv(&tag, 256, &ymm);
            state.zmms.remove(&dst);
        }
        VexFpOp::Cvt {
            kind,
            dst,
            lhs,
            rm,
            is_64,
        } => {
            let w: u16 = if is_64 { 64 } else { 32 };
            match kind {
                ScalarFpCvtKind::Si2Ss => {
                    let (rv, trapped) = read_rm(
                        ctx.builder,
                        &state,
                        ctx.ir,
                        ctx.inputs,
                        rm,
                        (w / 8) as u8,
                        true,
                        &tag,
                    )?;
                    if trapped {
                        ctx.push_trap();
                        return Ok(());
                    }
                    let src_bv = if is_64 { rv.bv } else { extract(31, 0, &rv.bv) };
                    let fp_sym = define_fp32(
                        ctx.builder,
                        &format!("{tag}_fp"),
                        &format!("((_ to_fp 8 24) {FP32_RNE} {src_bv})"),
                    );
                    let res32 = fp32_to_ieee_bv(&fp_sym);
                    write_scalar_f32_ymm(ctx, &mut state, dst, Some(lhs), &res32, &tag);
                }
                ScalarFpCvtKind::TtSs2Si | ScalarFpCvtKind::Ss2Si => {
                    let (b32, trapped) = read_scalar_f32_rm(ctx, &state, rm, &format!("{tag}_rm"))?;
                    if trapped {
                        ctx.push_trap();
                        return Ok(());
                    }
                    let mode = if matches!(kind, ScalarFpCvtKind::TtSs2Si) {
                        "RTZ"
                    } else {
                        FP32_RNE
                    };
                    let fp_sym =
                        define_fp32(ctx.builder, &format!("{tag}_fp"), &bv32_to_fp32(&b32));
                    let sbv = format!("((_ fp.to_sbv {w}) {mode} {fp_sym})");
                    let val64 = if is_64 { sbv } else { zero_extend(32, &sbv) };
                    let sym64 = ctx.builder.define_bv(&tag, 64, &val64);
                    state.regs[usize::from(dst)] = RegVal::sym(sym64);
                }
            }
            let _ = (FP32_SORT, sign_extend(1, "#b0"));
        }
    }
    ctx.push_next(state);
    Ok(())
}
