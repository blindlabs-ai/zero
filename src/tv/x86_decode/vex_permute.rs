//! VEX2/VEX3 128-bit and 256-bit AVX2 shuffle, blend, unpack, permute, and
//! bitmask symbolic encoders.

use crate::smt2::{SmtBuilder, bv_u64, bvadd, bveq, concat, extract, smt_ite, zero_extend};

use super::mem::{concat_le_lanes, extend_to_ymm256};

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
