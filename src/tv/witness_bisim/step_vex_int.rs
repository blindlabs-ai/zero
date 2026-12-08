//! VEX integer vector stepping helpers for `LocalState`.

use crate::ir::Function;
use crate::tv::smt2::{
    SmtBuilder, TvError, bv_i64, bv_u64, bvadd, bvand, bveq, bvmul, bvnot, bvor, bvslt, bvsub,
    bvxor, concat, extract, smt_ite, zero_extend,
};
use crate::tv::x86_decode::mem::{concat_le_lanes, extract_w, zext_to_64};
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
        other => {
            return Err(TvError::UnsupportedIr(format!(
                "unsupported VEX op: {other:?}"
            )));
        }
    }
    Ok(false)
}
