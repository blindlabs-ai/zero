//! Pure `QF_BV` 4-byte `0x62` EVEX prefix decoder and 512-bit AVX-512 integer
//! SIMD lane encoders (matching `zero_asm::x86_64::evex4_bytes`).

use crate::tv::smt2::{
    TvError, bv_u64, bvadd, bvand, bvmul, bvor, bvsub, bvxor, concat, extract, zero_extend,
};

/// Decoded 4-byte `0x62` EVEX prefix fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvexPrefix {
    pub r: u8,
    pub x: u8,
    pub b: u8,
    pub r2: u8,
    pub map: u8,
    pub w: u8,
    pub vvvv: u8,
    pub pp: u8,
    pub z: u8,
    pub ll: u8,
    pub bcast: u8,
    pub aaa: u8,
}

/// Supported 512-bit (and 128/256-bit EVEX) integer lane ALU operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvexIntAlu {
    Add,
    Sub,
    MulLow,
    And,
    Or,
    Xor,
}

/// Decodes a 4-byte `0x62` EVEX prefix (`[0x62, p0, p1, p2]`).
pub fn decode_evex_prefix(bytes: &[u8]) -> Result<EvexPrefix, TvError> {
    if bytes.len() < 4 || bytes[0] != 0x62 {
        return Err(TvError::LoweringStructure(
            "expected 4-byte 0x62 EVEX prefix".to_owned(),
        ));
    }
    let p0 = bytes[1];
    let p1 = bytes[2];
    let p2 = bytes[3];
    if (p0 & 0x0C) != 0 || (p1 & 0x04) == 0 {
        return Err(TvError::UnsupportedIr(format!(
            "invalid EVEX prefix bytes {p0:#04x} {p1:#04x} {p2:#04x}"
        )));
    }
    Ok(EvexPrefix {
        r: ((p0 >> 7) & 1) ^ 1,
        x: ((p0 >> 6) & 1) ^ 1,
        b: ((p0 >> 5) & 1) ^ 1,
        r2: ((p0 >> 4) & 1) ^ 1,
        map: p0 & 3,
        w: (p1 >> 7) & 1,
        vvvv: (((p1 >> 3) & 0xF) ^ 0xF) | ((((p2 >> 3) & 1) ^ 1) << 4),
        pp: p1 & 3,
        z: (p2 >> 7) & 1,
        ll: (p2 >> 5) & 3,
        bcast: (p2 >> 4) & 1,
        aaa: p2 & 7,
    })
}

/// Returns total vector width in bits from EVEX `L'L` (`0 => 128`, `1 => 256`, `2 => 512`).
pub fn total_bits_from_ll(ll: u8) -> Result<u16, TvError> {
    if ll < 3 {
        Ok(128u16 << ll)
    } else {
        Err(TvError::UnsupportedIr(format!(
            "reserved EVEX L'L={ll} encoding"
        )))
    }
}

/// Concatenates little-endian bitvector lanes into one wide vector expression.
#[must_use]
pub fn pack_le_lanes_bv(lanes: &[String]) -> String {
    let mut iter = lanes.iter();
    let Some(first) = iter.next() else {
        return bv_u64(0, 64);
    };
    let mut acc = first.clone();
    for lane in iter {
        acc = concat(lane, &acc);
    }
    acc
}

/// Zero-extends a 128/256/512-bit EVEX result to full 512-bit ZMM width.
#[must_use]
pub fn extend_to_zmm512(expr: &str, total_bits: u16) -> String {
    if total_bits >= 512 {
        expr.to_owned()
    } else {
        zero_extend(512 - total_bits, expr)
    }
}

/// Encodes lane-wise EVEX integer SIMD arithmetic/bitwise operations in `QF_BV`.
#[must_use]
pub fn encode_evex_vec_alu(
    kind: EvexIntAlu,
    lhs_bv: &str,
    rhs_bv: &str,
    lane_bits: u16,
    total_bits: u16,
) -> String {
    let la_full = if total_bits == 512 {
        lhs_bv.to_owned()
    } else {
        extract(total_bits - 1, 0, lhs_bv)
    };
    let rb_full = if total_bits == 512 {
        rhs_bv.to_owned()
    } else {
        extract(total_bits - 1, 0, rhs_bv)
    };
    let raw = match kind {
        EvexIntAlu::And => bvand(&la_full, &rb_full),
        EvexIntAlu::Or => bvor(&la_full, &rb_full),
        EvexIntAlu::Xor => bvxor(&la_full, &rb_full),
        EvexIntAlu::Add | EvexIntAlu::Sub | EvexIntAlu::MulLow => {
            let num_lanes = total_bits / lane_bits;
            let mut lanes = Vec::with_capacity(usize::from(num_lanes));
            for k in 0..num_lanes {
                let lo = k * lane_bits;
                let hi = lo + lane_bits - 1;
                let l = extract(hi, lo, &la_full);
                let r = extract(hi, lo, &rb_full);
                let res = match kind {
                    EvexIntAlu::Add => bvadd(&l, &r),
                    EvexIntAlu::Sub => bvsub(&l, &r),
                    EvexIntAlu::MulLow => bvmul(&l, &r),
                    _ => unreachable!(),
                };
                lanes.push(res);
            }
            pack_le_lanes_bv(&lanes)
        }
    };
    extend_to_zmm512(&raw, total_bits)
}

/// Encodes EVEX `vpbroadcastd/q` in `QF_BV`, zero-extending to 512 bits when `total_bits < 512`.
#[must_use]
pub fn encode_evex_broadcast(src_bv: &str, lane_bits: u16, total_bits: u16) -> String {
    let elem = extract(lane_bits - 1, 0, src_bv);
    let num_lanes = usize::from(total_bits / lane_bits);
    let lanes = vec![elem; num_lanes];
    let packed = pack_le_lanes_bv(&lanes);
    extend_to_zmm512(&packed, total_bits)
}
