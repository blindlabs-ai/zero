//! VEX integer vector stepping helpers for `LocalState`.

use crate::ir::Function;
use crate::tv::smt2::{SmtBuilder, TvError, concat, extract, zero_extend};
use crate::tv::x86_decode::X86Op;
use crate::tv::x86_decode::mem::{extract_w, zext_to_64};
use crate::tv::x86_decode::vex::{
    encode_vex_extend, encode_vex_imm_blend, encode_vex_pack, encode_vex_perm2i128,
    encode_vex_pmovmskb, encode_vex_psadbw, encode_vex_pshufb, encode_vex_pshufd,
    encode_vex_shift_imm, encode_vex_sign_blend, encode_vex_unpack, encode_vex_var_shift,
    encode_vex_vec_abs, encode_vex_vec_alu, encode_vex_vpermq,
};

use super::step_mem::{LocalState, LocalVal, read_scalar_rm, write_scalar_rm};
use super::step_vex::{read_vec_rm, write_vec_rm};

pub(super) fn step_vex_int(
    b: &mut SmtBuilder,
    st: &mut LocalState,
    ir: &Function,
    text: &[u8],
    code_len: usize,
    op: X86Op,
    tag: &str,
) -> Result<bool, TvError> {
    match op {
        X86Op::VexMovGprToXmm { dst, rm, bytes } => {
            let Some(rv) = read_scalar_rm(b, st, ir, text, code_len, rm, bytes, false, tag)? else {
                return Ok(true);
            };
            let bits = u16::from(bytes) * 8;
            st.ymms[usize::from(dst)] =
                b.define_bv(tag, 256, &zero_extend(256 - bits, &extract_w(&rv.bv, bits)));
        }
        X86Op::VexMovXmmToGpr { src, rm, bytes } => {
            let bits = u16::from(bytes) * 8;
            let val = LocalVal::sym(b.define_bv(
                &format!("{tag}_x"),
                64,
                &zext_to_64(&extract(bits - 1, 0, &st.ymms[usize::from(src)]), bits),
            ));
            return write_scalar_rm(b, st, ir, rm, val, bytes, tag);
        }
        X86Op::VexLoad { dst, rm, bytes } => {
            let Some(v) = read_vec_rm(b, st, ir, text, code_len, rm, bytes, tag)? else {
                return Ok(true);
            };
            let bits = u16::from(bytes) * 8;
            st.ymms[usize::from(dst)] = b.define_bv(
                tag,
                256,
                &if bits < 256 {
                    zero_extend(256 - bits, &v)
                } else {
                    v
                },
            );
        }
        X86Op::VexStore { src, rm, bytes } => {
            let bits = u16::from(bytes) * 8;
            let v = if bits == 256 {
                st.ymms[usize::from(src)].clone()
            } else {
                extract(bits - 1, 0, &st.ymms[usize::from(src)])
            };
            return write_vec_rm(b, st, ir, rm, &v, bytes, tag);
        }
        X86Op::VexBroadcast {
            dst,
            rm,
            lane_bits,
            l,
        } => {
            let Some(v) = read_vec_rm(b, st, ir, text, code_len, rm, lane_bits / 8, tag)? else {
                return Ok(true);
            };
            let lb = u16::from(lane_bits);
            let lane = extract_w(&v, lb);
            let cnt = (if l != 0 { 256 } else { 128 }) / usize::from(lb);
            let mut acc = lane.clone();
            for _ in 1..cnt {
                acc = concat(&lane, &acc);
            }
            st.ymms[usize::from(dst)] =
                b.define_bv(tag, 256, &if l == 0 { zero_extend(128, &acc) } else { acc });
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
            let Some(src) = read_vec_rm(b, st, ir, text, code_len, rm, src_bytes, tag)? else {
                return Ok(true);
            };
            st.ymms[usize::from(dst)] =
                encode_vex_extend(b, &src, src_bits, dst_bits, signed, l, tag);
        }
        X86Op::VexVecAlu {
            kind,
            dst,
            lhs,
            rm,
            lane_bits,
            l,
        } => {
            let bytes = if l != 0 { 32 } else { 16 };
            let Some(rbv) = read_vec_rm(b, st, ir, text, code_len, rm, bytes, tag)? else {
                return Ok(true);
            };
            let lhs_bv = st.ymms[usize::from(lhs)].clone();
            st.ymms[usize::from(dst)] =
                encode_vex_vec_alu(b, kind, &lhs_bv, &rbv, lane_bits, l, tag);
        }
        X86Op::VexVecAbs {
            dst,
            rm,
            lane_bits,
            l,
        } => {
            let bytes = if l != 0 { 32 } else { 16 };
            let Some(sbv) = read_vec_rm(b, st, ir, text, code_len, rm, bytes, tag)? else {
                return Ok(true);
            };
            st.ymms[usize::from(dst)] = encode_vex_vec_abs(b, &sbv, lane_bits, l, tag);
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
            let bytes = if l != 0 { 32 } else { 16 };
            let Some(rbv) = read_vec_rm(b, st, ir, text, code_len, rm, bytes, tag)? else {
                return Ok(true);
            };
            let lhs_bv = st.ymms[usize::from(lhs)].clone();
            st.ymms[usize::from(dst)] =
                encode_vex_pack(b, &lhs_bv, &rbv, src_ty, dst_ty, saturating, l, tag);
        }
        X86Op::VexPshufd { dst, rm, imm, l } => {
            let bytes = if l != 0 { 32 } else { 16 };
            let Some(sbv) = read_vec_rm(b, st, ir, text, code_len, rm, bytes, tag)? else {
                return Ok(true);
            };
            st.ymms[usize::from(dst)] = encode_vex_pshufd(b, &sbv, imm, l, tag);
        }
        X86Op::VexVpermq { dst, rm, imm } => {
            let Some(sbv) = read_vec_rm(b, st, ir, text, code_len, rm, 32, tag)? else {
                return Ok(true);
            };
            st.ymms[usize::from(dst)] = encode_vex_vpermq(b, &sbv, imm, tag);
        }
        X86Op::VexPsadbw { dst, lhs, rm, l } => {
            let bytes = if l != 0 { 32 } else { 16 };
            let Some(rbv) = read_vec_rm(b, st, ir, text, code_len, rm, bytes, tag)? else {
                return Ok(true);
            };
            let lhs_bv = st.ymms[usize::from(lhs)].clone();
            st.ymms[usize::from(dst)] = encode_vex_psadbw(b, &lhs_bv, &rbv, l, tag);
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
            let bytes = if l != 0 { 32 } else { 16 };
            let Some(rbv) = read_vec_rm(b, st, ir, text, code_len, rm, bytes, tag)? else {
                return Ok(true);
            };
            let lhs_bv = st.ymms[usize::from(lhs)].clone();
            let mask_bv = st.ymms[usize::from(mask_reg)].clone();
            st.ymms[usize::from(dst)] =
                encode_vex_sign_blend(b, &lhs_bv, &rbv, &mask_bv, lane_bits, l, tag);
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
            let bytes = if l != 0 { 32 } else { 16 };
            let Some(rbv) = read_vec_rm(b, st, ir, text, code_len, rm, bytes, tag)? else {
                return Ok(true);
            };
            let lhs_bv = st.ymms[usize::from(lhs)].clone();
            st.ymms[usize::from(dst)] =
                encode_vex_imm_blend(b, &lhs_bv, &rbv, imm, lane_bits, l, tag);
        }
        X86Op::VexVarShift {
            op,
            dst,
            lhs,
            rm,
            lane_bits,
            l,
        } => {
            let bytes = if l != 0 { 32 } else { 16 };
            let Some(rbv) = read_vec_rm(b, st, ir, text, code_len, rm, bytes, tag)? else {
                return Ok(true);
            };
            let lhs_bv = st.ymms[usize::from(lhs)].clone();
            st.ymms[usize::from(dst)] =
                encode_vex_var_shift(b, op, &lhs_bv, &rbv, lane_bits, l, tag);
        }
        X86Op::VexVecShiftImm {
            op,
            dst,
            src,
            lane_bits,
            imm,
            l,
        } => {
            let src_bv = st.ymms[usize::from(src)].clone();
            st.ymms[usize::from(dst)] =
                encode_vex_shift_imm(b, op, &src_bv, lane_bits, imm, l, tag);
        }
        X86Op::VexPshufb { dst, lhs, rm, l } => {
            let bytes = if l != 0 { 32 } else { 16 };
            let Some(rhs_bv) = read_vec_rm(b, st, ir, text, code_len, rm, bytes, tag)? else {
                return Ok(true);
            };
            let lhs_bv = st.ymms[usize::from(lhs)].clone();
            st.ymms[usize::from(dst)] = encode_vex_pshufb(b, &lhs_bv, &rhs_bv, l, tag);
        }
        X86Op::VexPmovmskb { dst, src, l } => {
            let src_bv = st.ymms[usize::from(src)].clone();
            let mask64 = encode_vex_pmovmskb(b, &src_bv, l, tag);
            st.regs[usize::from(dst)] = LocalVal::sym(mask64);
        }
        X86Op::VexUnpack {
            dst,
            lhs,
            rm,
            lane_bits,
            high,
            l,
        } => {
            let bytes = if l != 0 { 32 } else { 16 };
            let Some(rhs_bv) = read_vec_rm(b, st, ir, text, code_len, rm, bytes, tag)? else {
                return Ok(true);
            };
            let lhs_bv = st.ymms[usize::from(lhs)].clone();
            st.ymms[usize::from(dst)] =
                encode_vex_unpack(b, &lhs_bv, &rhs_bv, lane_bits, high, l, tag);
        }
        X86Op::VexInsertI128 { dst, lhs, rm, imm } => {
            let Some(rm128) = read_vec_rm(b, st, ir, text, code_len, rm, 16, tag)? else {
                return Ok(true);
            };
            let lhs_bv = &st.ymms[usize::from(lhs)];
            let res = if (imm & 1) == 0 {
                concat(&extract(255, 128, lhs_bv), &rm128)
            } else {
                concat(&rm128, &extract(127, 0, lhs_bv))
            };
            st.ymms[usize::from(dst)] = b.define_bv(&format!("{tag}_vins"), 256, &res);
        }
        X86Op::VexExtractI128 { src, rm, imm } => {
            let src_bv = &st.ymms[usize::from(src)];
            let half = if (imm & 1) == 0 {
                extract(127, 0, src_bv)
            } else {
                extract(255, 128, src_bv)
            };
            return write_vec_rm(b, st, ir, rm, &half, 16, tag);
        }
        X86Op::VexPerm2I128 { dst, lhs, rm, imm } => {
            let Some(rhs_bv) = read_vec_rm(b, st, ir, text, code_len, rm, 32, tag)? else {
                return Ok(true);
            };
            let lhs_bv = st.ymms[usize::from(lhs)].clone();
            st.ymms[usize::from(dst)] = encode_vex_perm2i128(b, &lhs_bv, &rhs_bv, imm, tag);
        }
        other => {
            return Err(TvError::UnsupportedIr(format!(
                "unsupported VEX op: {other:?}"
            )));
        }
    }
    Ok(false)
}
