//! Two-query `QF_BV` equivalence bridges and bit-slice projections for
//! `online_elf` (`AssocFold(Add, u16->u64)`, `AssocFold(Popcnt, u64)`,
//! `AssocFold(BitXor, u8)`, and `MaskedRingStride`).

use std::path::Path;
use std::time::Instant;

use crate::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, bv_popcnt64_parts, bv_u64, bvadd, bvand, bveq, bvlshr, bvne,
    bvsub, bvule, bvxor, extract, smt_and, smt_ite, smt_not, smt_or, zero_extend,
};

use super::verify::encode_popcnt8;

fn run_two_query_bridge(
    qa: &SmtBuilder,
    qb: &SmtBuilder,
    qb_slices: &[String],
    z3_path: Option<&Path>,
    timeout_ms: u32,
) -> Result<(TvVerdict, usize, u64), TvError> {
    let smt2_a = qa.render_body(timeout_ms).len();
    let t0 = Instant::now();
    let verdict_a = qa.check_sat_with_z3(z3_path, timeout_ms)?;
    let mut z3_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
    if verdict_a != TvVerdict::ProvenEquivalent {
        return Ok((verdict_a, smt2_a, z3_ms));
    }
    let smt2_b = qb.render_body(timeout_ms).len();
    let t1 = Instant::now();
    let verdict_b = if qb_slices.is_empty() {
        qb.check_sat_with_z3(z3_path, timeout_ms)?
    } else {
        qb.check_sat_slices_with_z3(z3_path, timeout_ms, qb_slices)?
    };
    z3_ms = z3_ms.saturating_add(u64::try_from(t1.elapsed().as_millis()).unwrap_or(u64::MAX));
    Ok((verdict_b, smt2_a + smt2_b, z3_ms))
}

fn nibble_lut_popcnt8(b: &mut SmtBuilder, byte_bv: &str, tag: &str) -> String {
    const LUT: [u64; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];
    let nib_pop = |builder: &mut SmtBuilder, nib: &str, suffix: &str| {
        let mut expr = bv_u64(LUT[15], 8);
        for idx in (0..15).rev() {
            expr = smt_ite(
                &bveq(nib, &bv_u64(idx as u64, 4)),
                &bv_u64(LUT[idx], 8),
                &expr,
            );
        }
        builder.define_bv(&format!("{tag}_{suffix}"), 8, &expr)
    };
    let lo = nib_pop(b, &extract(3, 0, byte_bv), "lo");
    let hi = nib_pop(b, &extract(7, 4, byte_bv), "hi");
    b.define_bv(&format!("{tag}_p8"), 8, &bvadd(&lo, &hi))
}

/// Projects `AssocFold(BitXor, u8)` onto 9 exact bit-slices (`[63:8]` and bits
/// `0..8`) so `pop_hi` from `popcnt(vpmovmskb)` cancels syntactically.
pub(crate) fn verify_bitxor_u8_bit_slice(
    builder: &mut SmtBuilder,
    got_acc64: &str,
    acc_0: &str,
    in_bytes: &[String],
    z3_path: Option<&Path>,
    timeout_ms: u32,
) -> Result<(TvVerdict, usize, u64), TvError> {
    let mut diffs = Vec::with_capacity(9);
    diffs.push(bvne(&extract(63, 8, got_acc64), &extract(63, 8, acc_0)));
    for bit in 0u16..8 {
        let mut xor_bit = extract(bit, bit, acc_0);
        for byte_bv in in_bytes {
            xor_bit = bvxor(&xor_bit, &extract(bit, bit, byte_bv));
        }
        let rhs_bit = builder.define_bv(&format!("xor_b{bit}"), 1, &xor_bit);
        diffs.push(bvne(&extract(bit, bit, got_acc64), &rhs_bit));
    }
    builder.assert(&smt_or(&diffs));
    let smt2_bytes = builder.render_body(timeout_ms).len();
    let t0 = Instant::now();
    let verdict = builder.check_sat_with_z3(z3_path, timeout_ms)?;
    let z3_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok((verdict, smt2_bytes, z3_ms))
}

fn swar_popcnt8(b: &mut SmtBuilder, byte_bv: &str, tag: &str) -> String {
    let s1 = b.define_bv(
        &format!("{tag}_sw1"),
        8,
        &bvsub(
            byte_bv,
            &bvand(&bvlshr(byte_bv, &bv_u64(1, 8)), &bv_u64(0x55, 8)),
        ),
    );
    let s2 = b.define_bv(
        &format!("{tag}_sw2"),
        8,
        &bvadd(
            &bvand(&s1, &bv_u64(0x33, 8)),
            &bvand(&bvlshr(&s1, &bv_u64(2, 8)), &bv_u64(0x33, 8)),
        ),
    );
    b.define_bv(
        &format!("{tag}_sw3"),
        8,
        &bvand(&bvadd(&s2, &bvlshr(&s2, &bv_u64(4, 8))), &bv_u64(0x0f, 8)),
    )
}

fn carry_free_u8_sum_slice(qb: &mut SmtBuilder, tag: &str, count: usize, elem_max: u64) -> String {
    let mut conds = Vec::with_capacity(count + 1);
    let mut sum8 = String::new();
    let mut sum64 = String::new();
    for i in 0..count {
        let sym = qb.declare_bv(&format!("{tag}_{i}"), 8);
        conds.push(bvule(&sym, &bv_u64(elem_max, 8)));
        if i == 0 {
            sum8 = sym.clone();
            sum64 = zero_extend(56, &sym);
        } else {
            sum8 = bvadd(&sum8, &sym);
            sum64 = bvadd(&sum64, &zero_extend(56, &sym));
        }
    }
    let total_max = elem_max * (count as u64);
    conds.push(smt_or(&[
        bvne(&zero_extend(56, &sum8), &sum64),
        smt_not(&bvule(&sum8, &bv_u64(total_max, 8))),
    ]));
    smt_and(&conds)
}

/// Two-query `QF_BV` equivalence bridge for `AssocFold(Popcnt, u64)`:
/// - Query A mirrors the exact AVX2 hardware reduction tree (`vpshufb` nibble
///   LUTs -> 8-bit `vpaddb` across chunks -> 64-bit `vpsadbw` 8-byte lane sums
///   -> `vpaddq`/`HReduce`).
/// - Query B proves `nibble_lut_popcnt8 == popcnt8 <= 8`, 8-bit `vpaddb` and
///   8-lane `vpsadbw` carry-freedom, `swar_popcnt8 == popcnt8 <= 8`, and
///   `bv_popcnt64` byte-by-byte SWAR + parity decomposition via independent
///   `(reset)`-delimited slices.
pub(crate) fn verify_popcnt_u64_two_query(
    builder: &mut SmtBuilder,
    got_acc64: &str,
    acc_0: &str,
    in_bytes: &[String],
    z3_path: Option<&Path>,
    timeout_ms: u32,
) -> Result<(TvVerdict, usize, u64), TvError> {
    if in_bytes.is_empty() || !in_bytes.len().is_multiple_of(32) || in_bytes.len() / 32 > 31 {
        return Err(TvError::UnsupportedIr(format!(
            "popcnt two-query hardware tree expects 32*k bytes (1 <= k <= 31), got {}",
            in_bytes.len()
        )));
    }
    let chunks = in_bytes.len() / 32;
    let p8: Vec<String> = in_bytes
        .iter()
        .enumerate()
        .map(|(i, byte_bv)| nibble_lut_popcnt8(builder, byte_bv, &format!("nib_{i}")))
        .collect();
    let s8: Vec<String> = (0..32usize)
        .map(|lane| {
            let mut acc = p8[lane].clone();
            for c in 1..chunks {
                acc = bvadd(&acc, &p8[c * 32 + lane]);
            }
            builder.define_bv(&format!("s8_{lane}"), 8, &acc)
        })
        .collect();
    let s64: Vec<String> = (0..4usize)
        .map(|q| {
            let mut q_sum = bv_u64(0, 64);
            for b in 0..8usize {
                q_sum = bvadd(&q_sum, &zero_extend(56, &s8[q * 8 + b]));
            }
            builder.define_bv(&format!("s64_{q}"), 64, &q_sum)
        })
        .collect();
    let mut total64 = acc_0.to_owned();
    for lane64 in &s64 {
        total64 = bvadd(&total64, lane64);
    }
    let exp_acc64 = builder.define_bv("pop_exp64", 64, &total64);
    builder.assert(&bvne(got_acc64, &exp_acc64));

    let mut qb = SmtBuilder::new();
    qb.enable_simd_bv_tactic();
    let b_sym = qb.declare_bv("b_sym", 8);
    let nib_b = nibble_lut_popcnt8(&mut qb, &b_sym, "qb");
    let swar_b = swar_popcnt8(&mut qb, &b_sym, "qb");
    let pop_b = encode_popcnt8(&mut qb, &b_sym, 0);
    let slice_a = smt_or(&[
        bvne(&nib_b, &pop_b),
        bvne(&swar_b, &pop_b),
        smt_not(&bvule(&nib_b, &bv_u64(8, 8))),
    ]);

    let max_s8 = u64::try_from(chunks * 8).unwrap_or(255);
    let slice_b = carry_free_u8_sum_slice(&mut qb, "c", chunks, 8);
    let slice_d8 = carry_free_u8_sum_slice(&mut qb, "u", 8, 8);

    let mut x_bounds = Vec::with_capacity(9);
    let mut x_sum16 = bv_u64(0, 16);
    let mut x_sum64 = bv_u64(0, 64);
    for m in 0..8usize {
        let sym = qb.declare_bv(&format!("x_{m}"), 8);
        x_bounds.push(bvule(&sym, &bv_u64(max_s8, 8)));
        x_sum16 = bvadd(&x_sum16, &zero_extend(8, &sym));
        x_sum64 = bvadd(&x_sum64, &zero_extend(56, &sym));
    }
    x_bounds.push(smt_or(&[
        bvne(&zero_extend(48, &x_sum16), &x_sum64),
        smt_not(&bvule(&x_sum16, &bv_u64(max_s8 * 8, 16))),
    ]));
    let slice_c = smt_and(&x_bounds);

    let q_sym = qb.declare_bv("q_sym", 64);
    let (q_pop, q_pop3, q_sum8) = bv_popcnt64_parts(&mut qb, &q_sym);
    let mut slices = vec![slice_a, slice_b, slice_c, slice_d8];
    let mut sum_pop3 = bv_u64(0, 8);
    for j in 0u16..8 {
        let bj = extract(j * 8 + 7, j * 8, &q_sym);
        let pj_pop3 = extract(j * 8 + 7, j * 8, &q_pop3);
        let pj_swar = swar_popcnt8(&mut qb, &bj, &format!("qj_{j}"));
        sum_pop3 = bvadd(&sum_pop3, &pj_pop3);
        slices.push(bvne(&pj_pop3, &pj_swar));
    }
    slices.push(smt_or(&[
        bvne(&q_sum8, &sum_pop3),
        bvne(&extract(63, 8, &q_pop), &bv_u64(0, 56)),
        bvne(&extract(7, 1, &q_pop), &extract(7, 1, &q_sum8)),
        bvne(&extract(0, 0, &q_pop), &extract(0, 0, &q_sum8)),
    ]));

    run_two_query_bridge(builder, &qb, &slices, z3_path, timeout_ms)
}

/// Two-query `QF_BV` equivalence bridge for summing `u16` lanes in `u32`
/// before accumulating into a `u64` accumulator.
pub(crate) fn verify_u16_sum32_to_u64_two_query(
    builder: &mut SmtBuilder,
    got_acc64: &str,
    acc_0: &str,
    terms16: &[String],
    z3_path: Option<&Path>,
    timeout_ms: u32,
) -> Result<(TvVerdict, usize, u64), TvError> {
    let chunk_elems = terms16.len();
    let max_next = u64::try_from(chunk_elems)
        .unwrap_or(u64::MAX)
        .saturating_mul(65_535);
    if chunk_elems == 0 || max_next > u64::from(u32::MAX) {
        return Err(TvError::UnsupportedIr(format!(
            "u16->u64 sum32 bridge overflow for chunk_elems={chunk_elems}"
        )));
    }
    let mut sum32 = bv_u64(0, 32);
    for (k, term16) in terms16.iter().enumerate() {
        let term32 = zero_extend(16, term16);
        sum32 = builder.define_bv(&format!("sum32_{k}"), 32, &bvadd(&sum32, &term32));
    }
    let exp_a = bvadd(acc_0, &zero_extend(32, &sum32));
    builder.assert(&bvne(got_acc64, &exp_a));

    let max_prev = u64::try_from(chunk_elems - 1)
        .unwrap_or(u64::MAX)
        .saturating_mul(65_535);
    let mut qb = SmtBuilder::new();
    qb.enable_simd_bv_tactic();
    let s = qb.declare_bv("s", 32);
    let x = qb.declare_bv("x", 16);
    let next32 = qb.define_bv("next32", 32, &bvadd(&s, &zero_extend(16, &x)));
    let lhs64 = zero_extend(32, &next32);
    let rhs64 = bvadd(&zero_extend(32, &s), &zero_extend(48, &x));
    qb.assert(&bvule(&s, &bv_u64(max_prev, 32)));
    qb.assert(&smt_or(&[
        bvne(&lhs64, &rhs64),
        smt_not(&bvule(&next32, &bv_u64(max_next, 32))),
    ]));
    run_two_query_bridge(builder, &qb, &[], z3_path, timeout_ms)
}
