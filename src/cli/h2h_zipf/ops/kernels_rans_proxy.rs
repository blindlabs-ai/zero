//! `zero-rans` compression and `zero-proxy` network/crypto benchmark kernels
//! with reference implementations for bit-exact parity verification.

#![forbid(unsafe_code)]

/// `zero-rans` Kernel 4: Tableless Castagnoli CRC32C (`0x82F63B78`) bit-exact inner loop.
pub const ZRANS_CRC32C_SW_SRC: &str = r#"
/// @domain n: 0..=4096
pub fn zrans_crc32c_sw(data: &[u8], n: usize) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let mut i = 0usize;
    while i < n && i < data.len() {
        crc ^= data[i] as u32;
        let m0 = 0u32.wrapping_sub(crc & 1u32);
        crc = (crc >> 1) ^ (0x82F6_3B78u32 & m0);
        let m1 = 0u32.wrapping_sub(crc & 1u32);
        crc = (crc >> 1) ^ (0x82F6_3B78u32 & m1);
        let m2 = 0u32.wrapping_sub(crc & 1u32);
        crc = (crc >> 1) ^ (0x82F6_3B78u32 & m2);
        let m3 = 0u32.wrapping_sub(crc & 1u32);
        crc = (crc >> 1) ^ (0x82F6_3B78u32 & m3);
        let m4 = 0u32.wrapping_sub(crc & 1u32);
        crc = (crc >> 1) ^ (0x82F6_3B78u32 & m4);
        let m5 = 0u32.wrapping_sub(crc & 1u32);
        crc = (crc >> 1) ^ (0x82F6_3B78u32 & m5);
        let m6 = 0u32.wrapping_sub(crc & 1u32);
        crc = (crc >> 1) ^ (0x82F6_3B78u32 & m6);
        let m7 = 0u32.wrapping_sub(crc & 1u32);
        crc = (crc >> 1) ^ (0x82F6_3B78u32 & m7);
        i += 1usize;
    }
    !crc
}
"#;

/// `zero-rans` Kernel 5: Branchless 12-bit rANS decode step with state renormalization.
pub const ZRANS_RANS_STEP_SRC: &str = r#"
/// @domain states_in: 0..=4294967295, lut_entries: 0..=4294967295, refill_words: 0..=4294967295
pub fn zrans_rans_step(
    states_in: &[u32; 8],
    lut_entries: &[u32; 8],
    refill_words: &[u32; 8],
    states_out: &mut [u32; 8],
    syms_out: &mut [u32; 8],
) {
    for k in 0..8usize {
        let e = lut_entries[k];
        let freq = (e >> 20) + 1u32;
        let bias = (e >> 8) & 4095u32;
        let next = freq.wrapping_mul(states_in[k] >> 12).wrapping_add(bias);
        let need = if next < 32_768u32 { 1u32 } else { 0u32 };
        let refilled = (next << 16) | (refill_words[k] & 65_535u32);
        let mask = 0u32.wrapping_sub(need);
        states_out[k] = next ^ ((refilled ^ next) & mask);
        syms_out[k] = (need << 8) | (e & 255u32);
    }
}
"#;

/// `zero-proxy` Kernel 6: ML-DSA-87 (`Q = 8380417`) NTT butterfly step with Montgomery reduction.
pub const ZPROXY_NTT_BUTTERFLY_SRC: &str = r#"
/// @domain u: 0..=8380416, v: 0..=8380416, zeta: 0..=8380416
pub fn zproxy_ntt_butterfly(
    u: &[i64; 8],
    v: &[i64; 8],
    zeta: &[i64; 8],
    out_even: &mut [i64; 8],
    out_odd: &mut [i64; 8],
) {
    for k in 0..8usize {
        let a = v[k] * zeta[k];
        let t_lo = (a as i32).wrapping_mul(58_728_449i32) as i64;
        let mr = (a - t_lo * 8_380_417i64) >> 32;
        let t = if mr < 0 { mr + 8_380_417i64 } else { mr };
        let uk = u[k];
        let sum = uk + t;
        out_even[k] = if sum >= 8_380_417i64 {
            sum - 8_380_417i64
        } else {
            sum
        };
        let diff = uk - t;
        out_odd[k] = if diff < 0 {
            diff + 8_380_417i64
        } else {
            diff
        };
    }
}
"#;

/// `zero-proxy` Kernel 7: RFC-1071 16-bit folded IPv4/UDP header checksum loop.
pub const ZPROXY_XDP_CKSUM_SRC: &str = r#"
/// @domain n: 0..=4096
pub fn zproxy_xdp_cksum(words: &[u16], n: usize) -> u32 {
    let mut sum = 0u32;
    let mut i = 0usize;
    while i < n && i < words.len() {
        sum = sum.wrapping_add(words[i] as u32);
        i += 1usize;
    }
    let f1 = (sum & 65_535u32) + (sum >> 16);
    let f2 = (f1 & 65_535u32) + (f1 >> 16);
    (!f2) & 65_535u32
}
"#;

const CRC32C_BYTE_LUT: [u32; 256] = {
    let mut lut = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            let m = 0u32.wrapping_sub(c & 1);
            c = (c >> 1) ^ (0x82F6_3B78u32 & m);
            k += 1;
        }
        lut[i] = c;
        i += 1;
    }
    lut
};

/// Reference Rust evaluation of `zrans_crc32c_sw`.
#[must_use]
pub fn ref_zrans_crc32c_sw(data: &[u8], n: usize) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let lim = n.min(data.len());
    for &b in &data[..lim] {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_BYTE_LUT[idx];
    }
    !crc
}

/// Reference Rust evaluation of `zrans_rans_step`.
pub fn ref_zrans_rans_step(
    states_in: &[u32; 8],
    lut_entries: &[u32; 8],
    refill_words: &[u32; 8],
    states_out: &mut [u32; 8],
    syms_out: &mut [u32; 8],
) {
    for k in 0..8usize {
        let e = lut_entries[k];
        let freq = (e >> 20) + 1;
        let bias = (e >> 8) & 4095;
        let next = freq.wrapping_mul(states_in[k] >> 12).wrapping_add(bias);
        let need = u32::from(next < 32_768);
        let refilled = (next << 16) | (refill_words[k] & 65_535);
        let mask = 0u32.wrapping_sub(need);
        states_out[k] = next ^ ((refilled ^ next) & mask);
        syms_out[k] = (need << 8) | (e & 255);
    }
}

/// Reference Rust evaluation of `zproxy_ntt_butterfly`.
pub fn ref_zproxy_ntt_butterfly(
    u: &[i64; 8],
    v: &[i64; 8],
    zeta: &[i64; 8],
    out_even: &mut [i64; 8],
    out_odd: &mut [i64; 8],
) {
    const Q: i64 = 8_380_417;
    for k in 0..8usize {
        let a = v[k] * zeta[k];
        let t_lo = i64::from((a as i32).wrapping_mul(58_728_449));
        let mr = (a - t_lo * Q) >> 32;
        let t = if mr < 0 { mr + Q } else { mr };
        let uk = u[k];
        let sum = uk + t;
        out_even[k] = if sum >= Q { sum - Q } else { sum };
        let diff = uk - t;
        out_odd[k] = if diff < 0 { diff + Q } else { diff };
    }
}

/// Reference Rust evaluation of `zproxy_xdp_cksum`.
#[must_use]
pub fn ref_zproxy_xdp_cksum(words: &[u16], n: usize) -> u32 {
    let mut sum = 0u32;
    let lim = n.min(words.len());
    for &w in &words[..lim] {
        sum = sum.wrapping_add(u32::from(w));
    }
    let f1 = (sum & 0xFFFF) + (sum >> 16);
    let f2 = (f1 & 0xFFFF) + (f1 >> 16);
    (!f2) & 0xFFFF
}
