//! VEX AVX/AVX2 symbolic step execution delegating to `x86_decode::vex` SSOT encoders.

use crate::tv::smt2::{SmtBuilder, TvError, concat, extract};
use crate::tv::x86_decode::X86Op;
use crate::tv::x86_decode::mem::{extend_to_ymm256, zext_to_64};
use crate::tv::x86_decode::vex::{
    encode_vex_broadcast, encode_vex_extend, encode_vex_imm_blend, encode_vex_pack,
    encode_vex_perm2i128, encode_vex_pmovmskb, encode_vex_psadbw, encode_vex_pshufb,
    encode_vex_pshufd, encode_vex_shift_imm, encode_vex_sign_blend, encode_vex_unpack,
    encode_vex_var_shift, encode_vex_vec_abs, encode_vex_vec_alu, encode_vex_vpermq,
};

use super::mem_buf::{
    BisimState, read_scalar_rm, read_vec_rm, write_gpr, write_scalar_rm, write_vec_rm,
};

pub(crate) fn step_vex_op(
    builder: &mut SmtBuilder,
    state: &mut BisimState,
    op: X86Op,
    tag: &str,
) -> Result<(), TvError> {
    match op {
        X86Op::VexMovGprToXmm { dst, rm, bytes } => {
            let val = read_scalar_rm(builder, state, rm, bytes, false, tag)?;
            let bits = u16::from(bytes) * 8;
            let low = extract(bits - 1, 0, &val);
            state.ymms[usize::from(dst)] =
                builder.define_bv(&format!("{tag}_vg2x"), 256, &extend_to_ymm256(&low, bits));
        }
        X86Op::VexMovXmmToGpr { src, rm, bytes } => {
            let bits = u16::from(bytes) * 8;
            let val = zext_to_64(&extract(bits - 1, 0, &state.ymms[usize::from(src)]), bits);
            let def = builder.define_bv(&format!("{tag}_vx2g"), 64, &val);
            write_scalar_rm(builder, state, rm, &def, bytes, tag)?;
        }
        X86Op::VexLoad { dst, rm, bytes } => {
            let bits = u16::from(bytes) * 8;
            let bv = read_vec_rm(builder, state, rm, bytes, tag)?;
            state.ymms[usize::from(dst)] =
                builder.define_bv(&format!("{tag}_vld"), 256, &extend_to_ymm256(&bv, bits));
        }
        X86Op::VexStore { src, rm, bytes } => {
            let bits = u16::from(bytes) * 8;
            let val = if bits >= 256 {
                state.ymms[usize::from(src)].clone()
            } else {
                extract(bits - 1, 0, &state.ymms[usize::from(src)])
            };
            write_vec_rm(builder, state, rm, &val, bytes, tag)?;
        }
        X86Op::VexBroadcast {
            dst,
            rm,
            lane_bits,
            l,
        } => {
            let src = read_vec_rm(builder, state, rm, lane_bits / 8, tag)?;
            state.ymms[usize::from(dst)] = encode_vex_broadcast(builder, &src, lane_bits, l, tag);
        }
        X86Op::VexExtend {
            dst,
            rm,
            src_bits,
            dst_bits,
            signed,
            l,
        } => {
            let total_bits = if l != 0 { 256u16 } else { 128u16 };
            let num_lanes = total_bits / u16::from(dst_bits);
            let src_bytes = u8::try_from(usize::from(num_lanes) * usize::from(src_bits / 8))
                .map_err(|_| TvError::LoweringStructure("vex extend size overflow".to_owned()))?;
            let src = read_vec_rm(builder, state, rm, src_bytes, tag)?;
            state.ymms[usize::from(dst)] =
                encode_vex_extend(builder, &src, src_bits, dst_bits, signed, l, tag);
        }
        X86Op::VexVecAlu {
            kind,
            dst,
            lhs,
            rm,
            lane_bits,
            l,
        } => {
            let req = if l != 0 { 32 } else { 16 };
            let rhs = read_vec_rm(builder, state, rm, req, tag)?;
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_vec_alu(builder, kind, &lhs_bv, &rhs, lane_bits, l, tag);
        }
        X86Op::VexVecAbs {
            dst,
            rm,
            lane_bits,
            l,
        } => {
            let req = if l != 0 { 32 } else { 16 };
            let src = read_vec_rm(builder, state, rm, req, tag)?;
            state.ymms[usize::from(dst)] = encode_vex_vec_abs(builder, &src, lane_bits, l, tag);
        }
        X86Op::VexVecShiftImm {
            op,
            dst,
            src,
            lane_bits,
            imm,
            l,
        } => {
            let src_bv = state.ymms[usize::from(src)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_shift_imm(builder, op, &src_bv, lane_bits, imm, l, tag);
        }
        X86Op::VexVarShift {
            op,
            dst,
            lhs,
            rm,
            lane_bits,
            l,
        } => {
            let req = if l != 0 { 32 } else { 16 };
            let rhs = read_vec_rm(builder, state, rm, req, tag)?;
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_var_shift(builder, op, &lhs_bv, &rhs, lane_bits, l, tag);
        }
        X86Op::VexVecPack {
            dst,
            lhs,
            rm,
            src_ty,
            dst_ty,
            saturating,
            l,
        } => {
            let req = if l != 0 { 32 } else { 16 };
            let rhs = read_vec_rm(builder, state, rm, req, tag)?;
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_pack(builder, &lhs_bv, &rhs, src_ty, dst_ty, saturating, l, tag);
        }
        X86Op::VexPshufd { dst, rm, imm, l } => {
            let req = if l != 0 { 32 } else { 16 };
            let src = read_vec_rm(builder, state, rm, req, tag)?;
            state.ymms[usize::from(dst)] = encode_vex_pshufd(builder, &src, imm, l, tag);
        }
        X86Op::VexVpermq { dst, rm, imm } => {
            let src = read_vec_rm(builder, state, rm, 32, tag)?;
            state.ymms[usize::from(dst)] = encode_vex_vpermq(builder, &src, imm, tag);
        }
        X86Op::VexVpblendvb {
            dst,
            lhs,
            rm,
            mask_reg,
            l,
        }
        | X86Op::VexVblendvps {
            dst,
            lhs,
            rm,
            mask_reg,
            l,
        } => {
            let lane_bits = if matches!(op, X86Op::VexVpblendvb { .. }) {
                8
            } else {
                32
            };
            let req = if l != 0 { 32 } else { 16 };
            let rhs = read_vec_rm(builder, state, rm, req, tag)?;
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            let mask_bv = state.ymms[usize::from(mask_reg)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_sign_blend(builder, &lhs_bv, &rhs, &mask_bv, lane_bits, l, tag);
        }
        X86Op::VexVpblendd {
            dst,
            lhs,
            rm,
            imm,
            l,
        }
        | X86Op::VexVpblendw {
            dst,
            lhs,
            rm,
            imm,
            l,
        } => {
            let lane_bits = if matches!(op, X86Op::VexVpblendd { .. }) {
                32
            } else {
                16
            };
            let req = if l != 0 { 32 } else { 16 };
            let rhs = read_vec_rm(builder, state, rm, req, tag)?;
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_imm_blend(builder, &lhs_bv, &rhs, imm, lane_bits, l, tag);
        }
        X86Op::VexUnpack {
            dst,
            lhs,
            rm,
            lane_bits,
            high,
            l,
        } => {
            let req = if l != 0 { 32 } else { 16 };
            let rhs = read_vec_rm(builder, state, rm, req, tag)?;
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_unpack(builder, &lhs_bv, &rhs, lane_bits, high, l, tag);
        }
        X86Op::VexPshufb { dst, lhs, rm, l } => {
            let req = if l != 0 { 32 } else { 16 };
            let rhs = read_vec_rm(builder, state, rm, req, tag)?;
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] = encode_vex_pshufb(builder, &lhs_bv, &rhs, l, tag);
        }
        X86Op::VexInsertI128 { dst, lhs, rm, imm } => {
            let rm128 = read_vec_rm(builder, state, rm, 16, tag)?;
            let lhs_bv = &state.ymms[usize::from(lhs)];
            let res = if (imm & 1) == 0 {
                concat(&extract(255, 128, lhs_bv), &rm128)
            } else {
                concat(&rm128, &extract(127, 0, lhs_bv))
            };
            state.ymms[usize::from(dst)] = builder.define_bv(&format!("{tag}_vins"), 256, &res);
        }
        X86Op::VexExtractI128 { src, rm, imm } => {
            let src_bv = &state.ymms[usize::from(src)];
            let half = if (imm & 1) == 0 {
                extract(127, 0, src_bv)
            } else {
                extract(255, 128, src_bv)
            };
            write_vec_rm(builder, state, rm, &half, 16, tag)?;
        }
        X86Op::VexPerm2I128 { dst, lhs, rm, imm } => {
            let rhs = read_vec_rm(builder, state, rm, 32, tag)?;
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] = encode_vex_perm2i128(builder, &lhs_bv, &rhs, imm, tag);
        }
        X86Op::VexPmovmskb { dst, src, l } => {
            let src_bv = &state.ymms[usize::from(src)];
            let mask = encode_vex_pmovmskb(builder, src_bv, l, tag);
            write_gpr(builder, state, dst, &mask, 8, tag);
        }
        X86Op::VexPsadbw { dst, lhs, rm, l } => {
            let req = if l != 0 { 32 } else { 16 };
            let rhs = read_vec_rm(builder, state, rm, req, tag)?;
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] = encode_vex_psadbw(builder, &lhs_bv, &rhs, l, tag);
        }
        other => {
            return Err(TvError::UnsupportedIr(format!(
                "unsupported x86 op in 1-step bisimulation: {other:?}"
            )));
        }
    }
    Ok(())
}
