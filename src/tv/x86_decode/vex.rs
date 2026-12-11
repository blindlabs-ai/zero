//! VEX2/VEX3 128-bit and 256-bit AVX2 vector instruction symbolic execution.

use zero_ir::ElemTy;

use crate::smt2::{
    SmtBuilder, TvError, bv_abs, bv_i64, bv_smax, bv_smin, bv_u64, bvadd, bvand, bvashr, bveq,
    bvlshr, bvmul, bvnot, bvor, bvsgt, bvshl, bvsub, bvugt, bvult, bvxor, cast_bv64_to_elem_ty,
    concat, extract, saturating_pack_bv, sign_extend, smt_ite, zero_extend,
};

use super::mem::{
    concat_le_lanes, extend_to_ymm256, read_rm, read_vec_rm_bits, write_rm, write_vec_rm_bits,
};
use super::{ExecState, RegVal, RmOperand, ShiftOp, StepCtx, VecAluKind, X86Op};

pub(super) fn is_vex_op(op: &X86Op) -> bool {
    matches!(
        op,
        X86Op::Vzeroupper { .. }
            | X86Op::VexMovGprToXmm { .. }
            | X86Op::VexMovXmmToGpr { .. }
            | X86Op::VexLoad { .. }
            | X86Op::VexStore { .. }
            | X86Op::VexBroadcast { .. }
            | X86Op::VexExtend { .. }
            | X86Op::VexVecAlu { .. }
            | X86Op::VexVecAbs { .. }
            | X86Op::VexVecShiftImm { .. }
            | X86Op::VexVarShift { .. }
            | X86Op::VexVecPack { .. }
            | X86Op::VexUnpack { .. }
            | X86Op::VexPshufd { .. }
            | X86Op::VexPshufb { .. }
            | X86Op::VexVpermq { .. }
            | X86Op::VexVpblendvb { .. }
            | X86Op::VexVblendvps { .. }
            | X86Op::VexVpblendd { .. }
            | X86Op::VexVpblendw { .. }
            | X86Op::VexPextr { .. }
            | X86Op::VexPinsr { .. }
            | X86Op::VexInsertI128 { .. }
            | X86Op::VexExtractI128 { .. }
            | X86Op::VexPerm2I128 { .. }
            | X86Op::VexPmovmskb { .. }
            | X86Op::VexPsadbw { .. }
    )
}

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

pub(crate) fn encode_vex_pshufd(
    builder: &mut SmtBuilder,
    src_bv: &str,
    imm: u8,
    l: u8,
    tag: &str,
) -> String {
    let halves = if l != 0 { 2u16 } else { 1u16 };
    let mut half_bvs = Vec::with_capacity(usize::from(halves));
    for half in 0..halves {
        let base = half * 128;
        let sel = [
            u16::from(imm & 3),
            u16::from((imm >> 2) & 3),
            u16::from((imm >> 4) & 3),
            u16::from((imm >> 6) & 3),
        ];
        // Coalesce aligned 64-bit dword pairs (e.g. 0x4E swap) to avoid tearing 64-bit bvadd terms.
        let mut chunks = Vec::with_capacity(4);
        let mut k = 0usize;
        while k < 4 {
            if k % 2 == 0 && (sel[k] & 1) == 0 && sel[k + 1] == sel[k] + 1 {
                let lo = base + sel[k] * 32;
                chunks.push(extract(lo + 63, lo, src_bv));
                k += 2;
            } else {
                let lo = base + sel[k] * 32;
                chunks.push(extract(lo + 31, lo, src_bv));
                k += 1;
            }
        }
        half_bvs.push(concat_le_lanes(&chunks));
    }
    let total_bits = halves * 128;
    let packed = concat_le_lanes(&half_bvs);
    let ymm_expr = extend_to_ymm256(&packed, total_bits);
    builder.define_bv(&format!("{tag}_pshufd"), 256, &ymm_expr)
}

pub(crate) fn encode_vex_vpermq(
    builder: &mut SmtBuilder,
    src_bv: &str,
    imm: u8,
    tag: &str,
) -> String {
    let mut qwords = Vec::with_capacity(4);
    for k in 0..4u8 {
        let sel = u16::from((imm >> (2 * k)) & 3);
        let lo = sel * 64;
        qwords.push(extract(lo + 63, lo, src_bv));
    }
    builder.define_bv(&format!("{tag}_vpermq"), 256, &concat_le_lanes(&qwords))
}

pub(crate) fn encode_vex_sign_blend(
    builder: &mut SmtBuilder,
    lhs_bv: &str,
    rhs_bv: &str,
    mask_bv: &str,
    lane_bits: u16,
    l: u8,
    tag: &str,
) -> String {
    let total_bits = if l != 0 { 256u16 } else { 128u16 };
    let num_lanes = total_bits / lane_bits;
    let mut out_lanes = Vec::with_capacity(usize::from(num_lanes));
    for k in 0..num_lanes {
        let lo = k * lane_bits;
        let hi = lo + lane_bits - 1;
        let cond = bveq(&extract(hi, hi, mask_bv), "#b1");
        out_lanes.push(smt_ite(
            &cond,
            &extract(hi, lo, rhs_bv),
            &extract(hi, lo, lhs_bv),
        ));
    }
    let packed = concat_le_lanes(&out_lanes);
    let ymm_expr = extend_to_ymm256(&packed, total_bits);
    builder.define_bv(&format!("{tag}_vsblend{lane_bits}"), 256, &ymm_expr)
}

pub(crate) fn encode_vex_imm_blend(
    builder: &mut SmtBuilder,
    lhs_bv: &str,
    rhs_bv: &str,
    imm: u8,
    lane_bits: u16,
    l: u8,
    tag: &str,
) -> String {
    let total_bits = if l != 0 { 256u16 } else { 128u16 };
    let num_lanes = total_bits / lane_bits;
    let mut out_lanes = Vec::with_capacity(usize::from(num_lanes));
    for k in 0..num_lanes {
        let lo = k * lane_bits;
        let hi = lo + lane_bits - 1;
        let take_rhs = ((imm >> (k % 8)) & 1) != 0;
        let src = if take_rhs { rhs_bv } else { lhs_bv };
        out_lanes.push(extract(hi, lo, src));
    }
    let packed = concat_le_lanes(&out_lanes);
    let ymm_expr = extend_to_ymm256(&packed, total_bits);
    builder.define_bv(&format!("{tag}_vblend{lane_bits}"), 256, &ymm_expr)
}

pub(crate) fn encode_vex_unpack(
    builder: &mut SmtBuilder,
    lhs_bv: &str,
    rhs_bv: &str,
    lane_bits: u8,
    high: bool,
    l: u8,
    tag: &str,
) -> String {
    let halves = if l != 0 { 2u16 } else { 1u16 };
    let lw = u16::from(lane_bits);
    let half_src = (128 / lw) / 2;
    let start = if high { half_src } else { 0 };
    let mut half_bvs = Vec::with_capacity(usize::from(halves));
    for half in 0..halves {
        let base = half * 128;
        let mut lanes = Vec::with_capacity(usize::from(half_src * 2));
        for k in 0..half_src {
            let lo = base + (start + k) * lw;
            let hi = lo + lw - 1;
            lanes.push(extract(hi, lo, lhs_bv));
            lanes.push(extract(hi, lo, rhs_bv));
        }
        half_bvs.push(concat_le_lanes(&lanes));
    }
    let total_bits = halves * 128;
    let packed = concat_le_lanes(&half_bvs);
    let ymm_expr = extend_to_ymm256(&packed, total_bits);
    builder.define_bv(&format!("{tag}_vunpck"), 256, &ymm_expr)
}

fn is_popcnt_nibble_lut_half(builder: &SmtBuilder, lhs_bv: &str, base: u16) -> bool {
    (0u16..16).all(|i| {
        let norm =
            builder.normalize_term(&extract(base + i * 8 + 7, base + i * 8, lhs_bv), Some(8));
        crate::tv::sexpr::parse_bv_lit(&norm) == Some((u128::from(i.count_ones()), 8))
    })
}

pub(crate) fn encode_vex_pshufb(
    builder: &mut SmtBuilder,
    lhs_bv: &str,
    rhs_bv: &str,
    l: u8,
    tag: &str,
) -> String {
    let halves = if l != 0 { 2u16 } else { 1u16 };
    let mut half_bvs = Vec::with_capacity(usize::from(halves));
    for half in 0..halves {
        let base = half * 128;
        let mut out_bytes = Vec::with_capacity(16);
        if is_popcnt_nibble_lut_half(builder, lhs_bv, base) {
            for k in 0u16..16 {
                let lo = base + k * 8;
                let ctrl = extract(lo + 7, lo, rhs_bv);
                let b0 = zero_extend(7, &extract(0, 0, &ctrl));
                let b1 = zero_extend(7, &extract(1, 1, &ctrl));
                let b2 = zero_extend(7, &extract(2, 2, &ctrl));
                let b3 = zero_extend(7, &extract(3, 3, &ctrl));
                let sum4 = bvadd(&bvadd(&b0, &b1), &bvadd(&b2, &b3));
                let bit7 = extract(7, 7, &ctrl);
                let bit7_norm = builder.normalize_term(&bit7, Some(1));
                let res = match crate::tv::sexpr::parse_bv_lit(&bit7_norm) {
                    Some((1, 1)) => bv_u64(0, 8),
                    Some((0, 1)) => sum4,
                    _ => smt_ite(&bveq(&bit7, "#b1"), &bv_u64(0, 8), &sum4),
                };
                out_bytes.push(res);
            }
        } else {
            let src_bytes: Vec<String> = (0u16..16)
                .map(|i| extract(base + i * 8 + 7, base + i * 8, lhs_bv))
                .collect();
            for k in 0u16..16 {
                let lo = base + k * 8;
                let ctrl = extract(lo + 7, lo, rhs_bv);
                let idx = extract(3, 0, &ctrl);
                let mut sel = src_bytes[15].clone();
                for i in (0usize..15).rev() {
                    sel = smt_ite(&bveq(&idx, &bv_u64(i as u64, 4)), &src_bytes[i], &sel);
                }
                let zero_flag = bveq(&extract(7, 7, &ctrl), "#b1");
                out_bytes.push(smt_ite(&zero_flag, &bv_u64(0, 8), &sel));
            }
        }
        half_bvs.push(concat_le_lanes(&out_bytes));
    }
    let total_bits = halves * 128;
    let packed = concat_le_lanes(&half_bvs);
    let ymm_expr = extend_to_ymm256(&packed, total_bits);
    builder.define_bv(&format!("{tag}_vshufb"), 256, &ymm_expr)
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

pub(crate) fn encode_vex_pmovmskb(
    builder: &mut SmtBuilder,
    src_bv: &str,
    l: u8,
    tag: &str,
) -> String {
    let num_bytes = if l != 0 { 32u16 } else { 16u16 };
    let mut bits = Vec::with_capacity(usize::from(num_bytes));
    for k in 0..num_bytes {
        let msb = k * 8 + 7;
        bits.push(extract(msb, msb, src_bv));
    }
    let mask = concat_le_lanes(&bits);
    let val64 = zero_extend(64 - num_bytes, &mask);
    builder.define_bv(&format!("{tag}_pmovmskb"), 64, &val64)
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

pub(crate) fn encode_vex_perm2i128(
    builder: &mut SmtBuilder,
    lhs256: &str,
    rhs256: &str,
    imm: u8,
    tag: &str,
) -> String {
    let pick_half = |nib: u8| -> String {
        if (nib & 0x8) != 0 {
            bv_u64(0, 128)
        } else {
            match nib & 3 {
                0 => extract(127, 0, lhs256),
                1 => extract(255, 128, lhs256),
                2 => extract(127, 0, rhs256),
                _ => extract(255, 128, rhs256),
            }
        }
    };
    let res = concat(&pick_half(imm >> 4), &pick_half(imm));
    builder.define_bv(&format!("{tag}_vperm2"), 256, &res)
}

pub(super) fn exec_vex_op(
    ctx: &mut StepCtx<'_>,
    mut state: ExecState,
    op: X86Op,
) -> Result<(), TvError> {
    let tag = ctx.tag.clone();
    match op {
        X86Op::Vzeroupper { zero_all } => {
            for r in 0..16 {
                let next_ymm = if zero_all {
                    ctx.builder
                        .define_bv(&format!("{tag}_vza{r}"), 256, &bv_u64(0, 256))
                } else {
                    let lo = extract(127, 0, &state.ymms[r]);
                    ctx.builder.define_bv(
                        &format!("{tag}_vzu{r}"),
                        256,
                        &extend_to_ymm256(&lo, 128),
                    )
                };
                state.ymms[r] = next_ymm;
            }
            ctx.push_next(state);
        }
        X86Op::VexMovGprToXmm { dst, rm, bytes } => {
            let (rv, trapped) = read_rm(
                ctx.builder,
                &state,
                ctx.ir,
                ctx.inputs,
                rm,
                bytes,
                false,
                &tag,
            )?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let bits = u16::from(bytes) * 8;
            let low = if bits < 64 {
                extract(bits - 1, 0, &rv.bv)
            } else {
                rv.bv
            };
            state.ymms[usize::from(dst)] =
                ctx.builder
                    .define_bv(&format!("{tag}_vgpr2x"), 256, &extend_to_ymm256(&low, bits));
            ctx.push_next(state);
        }
        X86Op::VexMovXmmToGpr { src, rm, bytes } => {
            let bits = u16::from(bytes) * 8;
            let raw = extract(bits - 1, 0, &state.ymms[usize::from(src)]);
            let val64 = if bits < 64 {
                zero_extend(64 - bits, &raw)
            } else {
                raw
            };
            let rv = RegVal::sym(ctx.builder.define_bv(&format!("{tag}_vx2gpr"), 64, &val64));
            if write_rm(ctx.builder, &mut state, ctx.ir, rm, rv, bytes, &tag)? {
                ctx.push_trap();
            } else {
                ctx.push_next(state);
            }
        }
        X86Op::VexLoad { dst, rm, bytes } => {
            let rip_pool = matches!(bytes, 16 | 32).then_some((ctx.code_bytes, ctx.code_len));
            let (bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, bytes, rip_pool, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let bits = u16::from(bytes) * 8;
            state.ymms[usize::from(dst)] =
                ctx.builder
                    .define_bv(&format!("{tag}_vload"), 256, &extend_to_ymm256(&bv, bits));
            ctx.push_next(state);
        }
        X86Op::VexStore { src, rm, bytes } => {
            let bits = u16::from(bytes) * 8;
            let val_bv = if bits >= 256 {
                state.ymms[usize::from(src)].clone()
            } else {
                extract(bits - 1, 0, &state.ymms[usize::from(src)])
            };
            if write_vec_rm_bits(ctx.builder, &mut state, ctx.ir, rm, &val_bv, bytes, &tag)? {
                ctx.push_trap();
            } else {
                ctx.push_next(state);
            }
        }
        X86Op::VexBroadcast {
            dst,
            rm,
            lane_bits,
            l,
        } => {
            let rip_pool = (lane_bits == 32).then_some((ctx.code_bytes, ctx.code_len));
            let (src_bv, trapped) = read_vec_rm_bits(
                ctx.builder,
                &state,
                ctx.ir,
                rm,
                lane_bits / 8,
                rip_pool,
                &tag,
            )?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            state.ymms[usize::from(dst)] =
                encode_vex_broadcast(ctx.builder, &src_bv, lane_bits, l, &tag);
            ctx.push_next(state);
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
                .map_err(|_| {
                    TvError::LoweringStructure("vector extend byte size overflow".to_owned())
                })?;
            let (src_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, src_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            state.ymms[usize::from(dst)] =
                encode_vex_extend(ctx.builder, &src_bv, src_bits, dst_bits, signed, l, &tag);
            ctx.push_next(state);
        }
        X86Op::VexVecAlu {
            kind,
            dst,
            lhs,
            rm,
            lane_bits,
            l,
        } => {
            let req_bytes = if l != 0 { 32 } else { 16 };
            let rip_pool = matches!(kind, VecAluKind::And | VecAluKind::Or)
                .then_some((ctx.code_bytes, ctx.code_len));
            let (rhs_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, rip_pool, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_vec_alu(ctx.builder, kind, &lhs_bv, &rhs_bv, lane_bits, l, &tag);
            ctx.push_next(state);
        }
        X86Op::VexVecAbs {
            dst,
            rm,
            lane_bits,
            l,
        } => {
            let req_bytes = if l != 0 { 32 } else { 16 };
            let (src_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            state.ymms[usize::from(dst)] =
                encode_vex_vec_abs(ctx.builder, &src_bv, lane_bits, l, &tag);
            ctx.push_next(state);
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
                encode_vex_shift_imm(ctx.builder, op, &src_bv, lane_bits, imm, l, &tag);
            ctx.push_next(state);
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
            let req_bytes = if l != 0 { 32 } else { 16 };
            let (rhs_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] = encode_vex_pack(
                ctx.builder,
                &lhs_bv,
                &rhs_bv,
                src_ty,
                dst_ty,
                saturating,
                l,
                &tag,
            );
            ctx.push_next(state);
        }
        X86Op::VexPshufd { dst, rm, imm, l } => {
            let req_bytes = if l != 0 { 32 } else { 16 };
            let (src_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            state.ymms[usize::from(dst)] = encode_vex_pshufd(ctx.builder, &src_bv, imm, l, &tag);
            ctx.push_next(state);
        }
        X86Op::VexVpermq { dst, rm, imm } => {
            let (src_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, 32, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            state.ymms[usize::from(dst)] = encode_vex_vpermq(ctx.builder, &src_bv, imm, &tag);
            ctx.push_next(state);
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
            let req_bytes = if l != 0 { 32 } else { 16 };
            let (rhs_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            let mask_bv = state.ymms[usize::from(mask_reg)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_sign_blend(ctx.builder, &lhs_bv, &rhs_bv, &mask_bv, lane_bits, l, &tag);
            ctx.push_next(state);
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
            let req_bytes = if l != 0 { 32 } else { 16 };
            let (rhs_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_imm_blend(ctx.builder, &lhs_bv, &rhs_bv, imm, lane_bits, l, &tag);
            ctx.push_next(state);
        }
        X86Op::VexUnpack {
            dst,
            lhs,
            rm,
            lane_bits,
            high,
            l,
        } => {
            let req_bytes = if l != 0 { 32 } else { 16 };
            let (rhs_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_unpack(ctx.builder, &lhs_bv, &rhs_bv, lane_bits, high, l, &tag);
            ctx.push_next(state);
        }
        X86Op::VexPshufb { dst, lhs, rm, l } => {
            let req_bytes = if l != 0 { 32 } else { 16 };
            let (rhs_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_pshufb(ctx.builder, &lhs_bv, &rhs_bv, l, &tag);
            ctx.push_next(state);
        }
        X86Op::VexVarShift {
            op,
            dst,
            lhs,
            rm,
            lane_bits,
            l,
        } => {
            let req_bytes = if l != 0 { 32 } else { 16 };
            let (rhs_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_var_shift(ctx.builder, op, &lhs_bv, &rhs_bv, lane_bits, l, &tag);
            ctx.push_next(state);
        }
        X86Op::VexPextr {
            src,
            rm,
            imm,
            bytes,
        } => {
            let bits = u16::from(bytes) * 8;
            let lane = u16::from(imm & if bytes == 8 { 1 } else { 3 });
            let lo = lane * bits;
            let raw = extract(lo + bits - 1, lo, &state.ymms[usize::from(src)]);
            let val64 = if bits < 64 {
                zero_extend(64 - bits, &raw)
            } else {
                raw
            };
            let rv = RegVal::sym(ctx.builder.define_bv(&format!("{tag}_pextr"), 64, &val64));
            if write_rm(ctx.builder, &mut state, ctx.ir, rm, rv, bytes, &tag)? {
                ctx.push_trap();
            } else {
                ctx.push_next(state);
            }
        }
        X86Op::VexPinsr {
            dst,
            lhs,
            rm,
            imm,
            bytes,
        } => {
            let (rv, trapped) = read_rm(
                ctx.builder,
                &state,
                ctx.ir,
                ctx.inputs,
                rm,
                bytes,
                false,
                &tag,
            )?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let bits = u16::from(bytes) * 8;
            let elem = if bits < 64 {
                extract(bits - 1, 0, &rv.bv)
            } else {
                rv.bv
            };
            let lhs_bv = &state.ymms[usize::from(lhs)];
            let num_lanes = 128 / bits;
            let target_lane = u16::from(imm) & (num_lanes - 1);
            let mut lanes = Vec::with_capacity(usize::from(num_lanes));
            for k in 0..num_lanes {
                if k == target_lane {
                    lanes.push(elem.clone());
                } else {
                    let lo = k * bits;
                    lanes.push(extract(lo + bits - 1, lo, lhs_bv));
                }
            }
            let lo128 = concat_le_lanes(&lanes);
            state.ymms[usize::from(dst)] =
                ctx.builder
                    .define_bv(&format!("{tag}_pinsr"), 256, &extend_to_ymm256(&lo128, 128));
            ctx.push_next(state);
        }
        X86Op::VexInsertI128 { dst, lhs, rm, imm } => {
            let (rm128, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, 16, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs_bv = &state.ymms[usize::from(lhs)];
            let res = if (imm & 1) == 0 {
                concat(&extract(255, 128, lhs_bv), &rm128)
            } else {
                concat(&rm128, &extract(127, 0, lhs_bv))
            };
            state.ymms[usize::from(dst)] = ctx.builder.define_bv(&format!("{tag}_vins"), 256, &res);
            ctx.push_next(state);
        }
        X86Op::VexExtractI128 { src, rm, imm } => {
            let src_bv = &state.ymms[usize::from(src)];
            let half = if (imm & 1) == 0 {
                extract(127, 0, src_bv)
            } else {
                extract(255, 128, src_bv)
            };
            if write_vec_rm_bits(ctx.builder, &mut state, ctx.ir, rm, &half, 16, &tag)? {
                ctx.push_trap();
            } else {
                ctx.push_next(state);
            }
        }
        X86Op::VexPerm2I128 { dst, lhs, rm, imm } => {
            let (rhs256, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, 32, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs256 = &state.ymms[usize::from(lhs)];
            state.ymms[usize::from(dst)] =
                encode_vex_perm2i128(ctx.builder, lhs256, &rhs256, imm, &tag);
            ctx.push_next(state);
        }
        X86Op::VexPmovmskb { dst, src, l } => {
            let src_bv = &state.ymms[usize::from(src)];
            let mask64 = encode_vex_pmovmskb(ctx.builder, src_bv, l, &tag);
            state.regs[usize::from(dst)] = RegVal::sym(mask64);
            ctx.push_next(state);
        }
        X86Op::VexPsadbw { dst, lhs, rm, l } => {
            let req_bytes = if l != 0 { 32 } else { 16 };
            let (rhs_bv, trapped) =
                read_vec_rm_bits(ctx.builder, &state, ctx.ir, rm, req_bytes, None, &tag)?;
            if trapped {
                ctx.push_trap();
                return Ok(());
            }
            let lhs_bv = state.ymms[usize::from(lhs)].clone();
            state.ymms[usize::from(dst)] =
                encode_vex_psadbw(ctx.builder, &lhs_bv, &rhs_bv, l, &tag);
            ctx.push_next(state);
        }
        other => {
            return Err(TvError::UnsupportedIr(format!(
                "non-VEX op routed to VEX executor: {other:?}"
            )));
        }
    }
    Ok(())
}

pub(super) fn vex_written_reg(op: &X86Op) -> Option<u8> {
    match *op {
        X86Op::VexMovGprToXmm { dst, .. }
        | X86Op::VexLoad { dst, .. }
        | X86Op::VexBroadcast { dst, .. }
        | X86Op::VexExtend { dst, .. }
        | X86Op::VexVecAlu { dst, .. }
        | X86Op::VexVecAbs { dst, .. }
        | X86Op::VexVecShiftImm { dst, .. }
        | X86Op::VexVecPack { dst, .. }
        | X86Op::VexPshufd { dst, .. }
        | X86Op::VexVpermq { dst, .. }
        | X86Op::VexVpblendvb { dst, .. }
        | X86Op::VexVblendvps { dst, .. }
        | X86Op::VexVpblendd { dst, .. }
        | X86Op::VexVpblendw { dst, .. }
        | X86Op::VexUnpack { dst, .. }
        | X86Op::VexPshufb { dst, .. }
        | X86Op::VexVarShift { dst, .. }
        | X86Op::VexPinsr { dst, .. }
        | X86Op::VexInsertI128 { dst, .. }
        | X86Op::VexPerm2I128 { dst, .. }
        | X86Op::VexPsadbw { dst, .. } => Some(dst),
        X86Op::VexStore { rm, .. } | X86Op::VexExtractI128 { rm, .. } => match rm {
            RmOperand::Reg(r) => Some(r),
            RmOperand::Mem(_) | RmOperand::RipConst { .. } => None,
        },
        _ => None,
    }
}
