//! VEX integer vector stepping helpers for `LocalState`.

use crate::ir::Function;
use crate::tv::smt2::{
    SmtBuilder, TvError, bv_i64, bv_u64, bvadd, bvand, bveq, bvmul, bvnot, bvor, bvslt, bvsub,
    bvxor, concat, extract, sign_extend, smt_ite, zero_extend,
};
use crate::tv::x86_decode::mem::{concat_le_lanes, extract_w, zext_to_64};
use crate::tv::x86_decode::vex::{
    encode_vex_extend, encode_vex_perm2i128, encode_vex_pmovmskb, encode_vex_pshufb,
    encode_vex_shift_imm, encode_vex_unpack,
};
use crate::tv::x86_decode::{VecAluKind, X86Op};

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
                &zext_to_64(&extract_w(&st.ymms[usize::from(src)], bits), bits),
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
            let lb = u16::from(lane_bits);
            let lanes = (usize::from(bytes) * 8) / usize::from(lb);
            let mut out = Vec::with_capacity(lanes);
            for k in 0..lanes {
                let (lo, hi) = (k as u16 * lb, (k as u16 + 1) * lb - 1);
                let (a, c) = (
                    extract(hi, lo, &st.ymms[usize::from(lhs)]),
                    extract(hi, lo, &rbv),
                );
                let res = match kind {
                    VecAluKind::Add => bvadd(&a, &c),
                    VecAluKind::Sub => bvsub(&a, &c),
                    VecAluKind::MulLow => bvmul(&a, &c),
                    VecAluKind::MulAddWd => {
                        let a0 = sign_extend(16, &extract(15, 0, &a));
                        let c0 = sign_extend(16, &extract(15, 0, &c));
                        let a1 = sign_extend(16, &extract(31, 16, &a));
                        let c1 = sign_extend(16, &extract(31, 16, &c));
                        bvadd(&bvmul(&a0, &c0), &bvmul(&a1, &c1))
                    }
                    VecAluKind::And => bvand(&a, &c),
                    VecAluKind::AndNot => bvand(&bvnot(&a), &c),
                    VecAluKind::Or => bvor(&a, &c),
                    VecAluKind::Xor => bvxor(&a, &c),
                    VecAluKind::CmpEq => smt_ite(&bveq(&a, &c), &bv_i64(-1, lb), &bv_u64(0, lb)),
                    VecAluKind::CmpGtSigned => {
                        smt_ite(&bvslt(&c, &a), &bv_i64(-1, lb), &bv_u64(0, lb))
                    }
                    _ => {
                        return Err(TvError::UnsupportedIr(format!(
                            "VEX alu {kind:?} unsupported"
                        )));
                    }
                };
                out.push(res);
            }
            let joined = concat_le_lanes(&out);
            st.ymms[usize::from(dst)] = b.define_bv(
                tag,
                256,
                &if l == 0 {
                    zero_extend(128, &joined)
                } else {
                    joined
                },
            );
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
