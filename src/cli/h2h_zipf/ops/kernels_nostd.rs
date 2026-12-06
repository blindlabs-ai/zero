//! `no_std` core byte-scanning and encoding benchmark kernels with reference
//! implementations for bit-exact parity verification.

#![forbid(unsafe_code)]

/// `no_std` Kernel 8: Byte-search loop across slice (`memchr` returning first index or `n`).
pub const NOSTD_MEMCHR_U8_SRC: &str = r#"
/// @domain n: 0..=4096
pub fn nostd_memchr_u8(hay: &[u8], n: usize, needle: u8) -> usize {
    let mut i = 0usize;
    let mut found = n;
    while i < n && i < hay.len() {
        if hay[i] == needle && found == n {
            found = i;
        }
        i += 1usize;
    }
    found
}
"#;

/// `no_std` Kernel 9: Branchless nibble-to-ASCII hex encoding kernel (`[u8; 8]` -> packed `[u16; 8]`).
pub const NOSTD_HEX_ENCODE_SRC: &str = r#"
pub fn nostd_hex_encode(src: &[u8; 8], out_pairs: &mut [u16; 8]) {
    for k in 0..8usize {
        let b = src[k];
        let hi = b >> 4;
        let lo = b & 15u8;
        let hi_c = if hi < 10u8 { hi + 48u8 } else { hi + 87u8 };
        let lo_c = if lo < 10u8 { lo + 48u8 } else { lo + 87u8 };
        out_pairs[k] = (hi_c as u16) | ((lo_c as u16) << 8);
    }
}
"#;

/// `no_std` Kernel 10: ASCII/UTF-8 high-bit fast-path validator loop (`1` if pure ASCII, `0` otherwise).
pub const NOSTD_UTF8_ASCII_SCAN_SRC: &str = r#"
/// @domain n: 0..=4096
pub fn nostd_utf8_ascii_scan(bytes: &[u8], n: usize) -> u8 {
    let mut i = 0usize;
    let mut or_acc = 0u8;
    while i < n && i < bytes.len() {
        or_acc |= bytes[i];
        i += 1usize;
    }
    if (or_acc & 128u8) == 0u8 {
        1u8
    } else {
        0u8
    }
}
"#;

/// Reference Rust evaluation of `nostd_memchr_u8`.
#[must_use]
pub fn ref_nostd_memchr_u8(hay: &[u8], n: usize, needle: u8) -> usize {
    let mut found = n;
    let lim = n.min(hay.len());
    for (i, &b) in hay[..lim].iter().enumerate() {
        if b == needle && found == n {
            found = i;
        }
    }
    found
}

/// Reference Rust evaluation of `nostd_hex_encode`.
pub fn ref_nostd_hex_encode(src: &[u8; 8], out_pairs: &mut [u16; 8]) {
    for k in 0..8usize {
        let b = src[k];
        let hi = b >> 4;
        let lo = b & 15;
        let hi_c = if hi < 10 { hi + b'0' } else { hi + (b'a' - 10) };
        let lo_c = if lo < 10 { lo + b'0' } else { lo + (b'a' - 10) };
        out_pairs[k] = u16::from(hi_c) | (u16::from(lo_c) << 8);
    }
}

/// Reference Rust evaluation of `nostd_utf8_ascii_scan`.
#[must_use]
pub fn ref_nostd_utf8_ascii_scan(bytes: &[u8], n: usize) -> u8 {
    let lim = n.min(bytes.len());
    let mut or_acc = 0u8;
    for &b in &bytes[..lim] {
        or_acc |= b;
    }
    u8::from((or_acc & 0x80) == 0)
}
