//! VEX2/VEX3 128-bit and 256-bit AVX2 integer/vector ALU, broadcast, extend,
//! pack, shift, and SAD symbolic encoders.

use crate::ir::ElemTy;
use crate::smt2::{
    SmtBuilder, bv_abs, bv_i64, bv_smax, bv_smin, bv_u64, bvadd, bvand, bvashr, bveq, bvlshr,
    bvmul, bvnot, bvor, bvsgt, bvshl, bvsub, bvugt, bvult, bvxor, cast_bv64_to_elem_ty, extract,
    saturating_pack_bv, sign_extend, smt_ite, zero_extend,
};

use super::mem::{concat_le_lanes, extend_to_ymm256};
use super::{ShiftOp, VecAluKind};

pub(crate) fn encode_vex_broadcast(
    builder: &mut SmtBuilder,
    src_bv: &str,
    lane_bits: u8,
    l: u8,
    tag: &str,
) -> String {
    let total_bits = if l != 0 { 256u16 } else { 128u16 };
    let num_lanes = usize::from(total_bits / u16::from(lane_bits));
    let lanes = vec![src_bv.to_owned(); num_lanes];
    let packed = concat_le_lanes(&lanes);
    let ymm_expr = extend_to_ymm256(&packed, total_bits);
    builder.define_bv(&format!("{tag}_vbcast"), 256, &ymm_expr)
}

pub(crate) fn encode_vex_extend(
    builder: &mut SmtBuilder,
    src_bv: &str,
    src_bits: u8,
    dst_bits: u8,
    signed: bool,
    l: u8,
    tag: &str,
) -> String {
    let total_bits = if l != 0 { 256u16 } else { 128u16 };
    let num_lanes = total_bits / u16::from(dst_bits);
    let extra = u16::from(dst_bits - src_bits);
    let mut out_lanes = Vec::with_capacity(usize::from(num_lanes));
    for k in 0..num_lanes {
        let lo = k * u16::from(src_bits);
        let hi = lo + u16::from(src_bits) - 1;
        let s_lane = if num_lanes == 1 {
            src_bv.to_owned()
        } else {
            extract(hi, lo, src_bv)
        };
        let d_lane = if signed {
            sign_extend(extra, &s_lane)
        } else {
            zero_extend(extra, &s_lane)
        };
        out_lanes.push(d_lane);
    }
    let packed = concat_le_lanes(&out_lanes);
    let ymm_expr = extend_to_ymm256(&packed, total_bits);
    builder.define_bv(&format!("{tag}_vext"), 256, &ymm_expr)
}

pub(crate) fn encode_vex_pack(
    builder: &mut SmtBuilder,
    lhs_bv: &str,
    rhs_bv: &str,
    src_ty: ElemTy,
    dst_ty: ElemTy,
    saturating: bool,
    l: u8,
    tag: &str,
) -> String {
    let halves = if l != 0 { 2u16 } else { 1u16 };
    let src_bits = u16::from(src_ty.bits());
    let dst_bits = u16::from(dst_ty.bits());
    let lanes_per_half = 128 / src_bits;
    let mut half_bvs = Vec::with_capacity(usize::from(halves));
    for half in 0..halves {
        let base_bit = half * 128;
        let mut packed_lanes = Vec::with_capacity(usize::from(lanes_per_half * 2));
        for side_bv in [lhs_bv, rhs_bv] {
            for k in 0..lanes_per_half {
                let lo = base_bit + k * src_bits;
                let hi = lo + src_bits - 1;
                let s_lane = extract(hi, lo, side_bv);
                let p64 = if saturating {
                    saturating_pack_bv(&s_lane, src_bits, dst_ty)
                } else {
                    cast_bv64_to_elem_ty(&sign_extend(64 - src_bits, &s_lane), dst_ty)
                };
                packed_lanes.push(extract(dst_bits - 1, 0, &p64));
            }
        }
        half_bvs.push(concat_le_lanes(&packed_lanes));
    }
    let total_bits = halves * 128;
    let packed = concat_le_lanes(&half_bvs);
    let ymm_expr = extend_to_ymm256(&packed, total_bits);
    builder.define_bv(&format!("{tag}_vpack"), 256, &ymm_expr)
}

pub(crate) fn encode_vex_vec_alu(
    builder: &mut SmtBuilder,
    kind: VecAluKind,
    lhs_bv: &str,
    rhs_bv: &str,
    lane_bits: u8,
    l: u8,
    tag: &str,
) -> String {
    let total_bits = if l != 0 { 256u16 } else { 128u16 };
    if matches!(
        kind,
        VecAluKind::And | VecAluKind::AndNot | VecAluKind::Or | VecAluKind::Xor
    ) {
        let la = if total_bits == 256 {
            lhs_bv.to_owned()
        } else {
            extract(127, 0, lhs_bv)
        };
        let rb = if total_bits == 256 {
            rhs_bv.to_owned()
        } else {
            extract(127, 0, rhs_bv)
        };
        if matches!(kind, VecAluKind::Xor | VecAluKind::AndNot) && la == rb {
            return "(_ bv0 256)".to_owned();
        }
        let res = match kind {
            VecAluKind::And => bvand(&la, &rb),
            VecAluKind::AndNot => bvand(&bvnot(&la), &rb),
            VecAluKind::Or => bvor(&la, &rb),
            _ => bvxor(&la, &rb),
        };
        let ymm_expr = extend_to_ymm256(&res, total_bits);
        return builder.define_bv(&format!("{tag}_valu"), 256, &ymm_expr);
    }
    let lw = u16::from(lane_bits);
    let num_lanes = total_bits / lw;
    let mut out_lanes = Vec::with_capacity(usize::from(num_lanes));
    for k in 0..num_lanes {
        let lo = k * lw;
        let hi = lo + lw - 1;
        let la = extract(hi, lo, lhs_bv);
        let rb = extract(hi, lo, rhs_bv);
        let res = match kind {
            VecAluKind::Add => bvadd(&la, &rb),
            VecAluKind::Sub => bvsub(&la, &rb),
            VecAluKind::MulLow => bvmul(&la, &rb),
            VecAluKind::MulUdq => bvmul(
                &zero_extend(32, &extract(31, 0, &la)),
                &zero_extend(32, &extract(31, 0, &rb)),
            ),
            VecAluKind::MulAddWd => {
                let mut mul_half = |sub: &str, hi: u16, lo: u16| -> String {
                    let a32 = sign_extend(16, &extract(hi, lo, &la));
                    let prod = if rb == la {
                        let aw = builder.define_bv(
                            &format!("{tag}_a{sub}w_{k}"),
                            64,
                            &sign_extend(32, &a32),
                        );
                        let a32_sym = extract(31, 0, &aw);
                        bvmul(&a32_sym, &a32_sym)
                    } else {
                        let b32 = sign_extend(16, &extract(hi, lo, &rb));
                        bvmul(&a32, &b32)
                    };
                    builder.define_bv(&format!("{tag}_m{sub}w_{k}"), 64, &sign_extend(32, &prod))
                };
                let p0w = mul_half("0", 15, 0);
                let p1w = mul_half("1", 31, 16);
                bvadd(&extract(31, 0, &p0w), &extract(31, 0, &p1w))
            }
            VecAluKind::MinSigned => bv_smin(&la, &rb),
            VecAluKind::MaxSigned => bv_smax(&la, &rb),
            VecAluKind::MinUnsigned => smt_ite(&bvult(&la, &rb), &la, &rb),
            VecAluKind::MaxUnsigned => smt_ite(&bvugt(&la, &rb), &la, &rb),
            VecAluKind::CmpEq => smt_ite(&bveq(&la, &rb), &bv_i64(-1, lw), &bv_u64(0, lw)),
            VecAluKind::CmpGtSigned => smt_ite(&bvsgt(&la, &rb), &bv_i64(-1, lw), &bv_u64(0, lw)),
            VecAluKind::And | VecAluKind::AndNot | VecAluKind::Or | VecAluKind::Xor => {
                unreachable!()
            }
        };
        out_lanes.push(res);
    }
    let packed = concat_le_lanes(&out_lanes);
    let ymm_expr = extend_to_ymm256(&packed, total_bits);
    builder.define_bv(&format!("{tag}_valu"), 256, &ymm_expr)
}

pub(crate) fn encode_vex_vec_abs(
    builder: &mut SmtBuilder,
    src_bv: &str,
    lane_bits: u8,
    l: u8,
    tag: &str,
) -> String {
    let total_bits = if l != 0 { 256u16 } else { 128u16 };
    let lw = u16::from(lane_bits);
    let num_lanes = total_bits / lw;
    let mut out_lanes = Vec::with_capacity(usize::from(num_lanes));
    for k in 0..num_lanes {
        let lo = k * lw;
        let hi = lo + lw - 1;
        out_lanes.push(bv_abs(&extract(hi, lo, src_bv), lw));
    }
    let packed = concat_le_lanes(&out_lanes);
    let ymm_expr = extend_to_ymm256(&packed, total_bits);
    builder.define_bv(&format!("{tag}_vabs"), 256, &ymm_expr)
}

pub(crate) fn encode_vex_shift_imm(
    builder: &mut SmtBuilder,
    op: ShiftOp,
    src_bv: &str,
    lane_bits: u8,
    imm: u8,
    l: u8,
    tag: &str,
) -> String {
    let total_bits = if l != 0 { 256u16 } else { 128u16 };
    let lw = u16::from(lane_bits);
    let num_lanes = total_bits / lw;
    let mut out_lanes = Vec::with_capacity(usize::from(num_lanes));
    for k in 0..num_lanes {
        let lo = k * lw;
        let hi = lo + lw - 1;
        let la = extract(hi, lo, src_bv);
        let shifted = if imm >= lane_bits {
            match op {
                ShiftOp::Shl | ShiftOp::Ushr => bv_u64(0, lw),
                ShiftOp::Shr => bvashr(&la, &bv_u64(u64::from(lane_bits - 1), lw)),
            }
        } else {
            let sh = bv_u64(u64::from(imm), lw);
            match op {
                ShiftOp::Shl => bvshl(&la, &sh),
                ShiftOp::Ushr => bvlshr(&la, &sh),
                ShiftOp::Shr => bvashr(&la, &sh),
            }
        };
        out_lanes.push(shifted);
    }
    let packed = concat_le_lanes(&out_lanes);
    let ymm_expr = extend_to_ymm256(&packed, total_bits);
    builder.define_bv(&format!("{tag}_vsh"), 256, &ymm_expr)
}

pub(crate) fn encode_vex_var_shift(
    builder: &mut SmtBuilder,
    op: ShiftOp,
    lhs_bv: &str,
    rhs_bv: &str,
    lane_bits: u8,
    l: u8,
    tag: &str,
) -> String {
    let total_bits = if l != 0 { 256u16 } else { 128u16 };
    let lw = u16::from(lane_bits);
    let num_lanes = total_bits / lw;
    let limit = bv_u64(u64::from(lane_bits), lw);
    let mut out_lanes = Vec::with_capacity(usize::from(num_lanes));
    for k in 0..num_lanes {
        let lo = k * lw;
        let hi = lo + lw - 1;
        let la = extract(hi, lo, lhs_bv);
        let rb = extract(hi, lo, rhs_bv);
        let shifted = match op {
            ShiftOp::Shl => bvshl(&la, &rb),
            ShiftOp::Ushr => bvlshr(&la, &rb),
            ShiftOp::Shr => bvashr(&la, &rb),
        };
        let oob = match op {
            ShiftOp::Shl | ShiftOp::Ushr => bv_u64(0, lw),
            ShiftOp::Shr => bvashr(&la, &bv_u64(u64::from(lane_bits - 1), lw)),
        };
        out_lanes.push(smt_ite(&bvult(&rb, &limit), &shifted, &oob));
    }
    let packed = concat_le_lanes(&out_lanes);
    let ymm_expr = extend_to_ymm256(&packed, total_bits);
    builder.define_bv(&format!("{tag}_vvsh"), 256, &ymm_expr)
}

pub(crate) fn encode_vex_psadbw(
    builder: &mut SmtBuilder,
    lhs_bv: &str,
    rhs_bv: &str,
    l: u8,
    tag: &str,
) -> String {
    let total_bits = if l != 0 { 256u16 } else { 128u16 };
    let num_qwords = total_bits / 64;
    let lhs_zero = lhs_bv == "(_ bv0 256)";
    let rhs_zero = rhs_bv == "(_ bv0 256)";
    let mut qwords = Vec::with_capacity(usize::from(num_qwords));
    for q in 0..num_qwords {
        let base = q * 64;
        // Each byte |a - b| <= 255, so 8-byte lane sum <= 2040 < 2^16: summing in
        // 64 bits avoids zero_extend(48, sum16) blocking Z3 AC associative flattening.
        let mut sum64 = bv_u64(0, 64);
        for b in 0..8u16 {
            let lo = base + b * 8;
            let hi = lo + 7;
            let abs_diff = if rhs_zero {
                extract(hi, lo, lhs_bv)
            } else if lhs_zero {
                extract(hi, lo, rhs_bv)
            } else {
                let la = extract(hi, lo, lhs_bv);
                let rb = extract(hi, lo, rhs_bv);
                let la_norm = builder.normalize_term(&la, Some(8));
                let rb_norm = builder.normalize_term(&rb, Some(8));
                if rb_norm == "#x00" {
                    la
                } else if la_norm == "#x00" {
                    rb
                } else {
                    smt_ite(&bvugt(&la, &rb), &bvsub(&la, &rb), &bvsub(&rb, &la))
                }
            };
            let diff64 = zero_extend(56, &abs_diff);
            sum64 = bvadd(&sum64, &diff64);
        }
        qwords.push(sum64);
    }
    let packed = concat_le_lanes(&qwords);
    let ymm_expr = extend_to_ymm256(&packed, total_bits);
    builder.define_bv(&format!("{tag}_psadbw"), 256, &ymm_expr)
}
