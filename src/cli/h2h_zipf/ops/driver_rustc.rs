//! Generated `rustc -O3 -C target-cpu=native` staticlib source for the 10
//! Zipfian-weighted `no_std`/systems `--h2h-bench` kernels.

#![forbid(unsafe_code)]

/// Rust edition-2021 `--crate-type staticlib` source compiled with
/// `rustc -C opt-level=3 -C target-cpu=native` (pure safe Rust).
pub(crate) const RUSTC_ZIPF_LIB_SRC: &str = r#"
use std::hint::black_box;
#[no_mangle]
#[inline(never)]
pub extern "C" fn rustc_soma_virtio_queue_avail( avail_ring: &[u16; 256], desc_flags: &[u16; 256], n: usize, avail_idx: u16,
ring_mask: u16, ) -> u64 { let lim = n.min(256); let mut acc = 0u64; for i in 0..lim {
let slot = usize::from(avail_idx.wrapping_add(i as u16) & ring_mask); if slot < 256 {
let v = avail_ring[slot] ^ desc_flags[slot] ^ (slot as u16); acc = acc.wrapping_add(u64::from(v)); } } black_box(acc) }
#[no_mangle]
#[inline(never)]
pub extern "C" fn rustc_soma_cow_dirty_bitmap(bitmap: &[u64; 1024], n: usize) -> u64 { let lim = n.min(1024); let mut dirty = 0u64;
for &w in &bitmap[..lim] { dirty = dirty.wrapping_add(u64::from(w.count_ones())); } black_box(dirty) }
#[no_mangle]
#[inline(never)]
pub extern "C" fn rustc_soma_memory_layout_align_batch( req_bytes: &[u64; 16384], out_span: &mut [u64; 16384], n_batches: usize, ) {
let len = (n_batches * 8).min(16384); for k in 0..len { let aligned = (req_bytes[k] + 4095u64) & (!4095u64);
let high_hole = if aligned > 0xC000_0000u64 { 0x4000_0000u64 } else { 0u64 }; out_span[k] = aligned + high_hole; } black_box(out_span);
}
#[no_mangle]
#[inline(never)]
pub extern "C" fn rustc_zrans_crc32c_sw(data: &[u8; 256], n: usize) -> u32 { let lim = n.min(256); let mut crc = 0xFFFF_FFFFu32;
for &b in &data[..lim] { crc ^= u32::from(b); for _ in 0..8 { let m = 0u32.wrapping_sub(crc & 1);
crc = (crc >> 1) ^ (0x82F6_3B78u32 & m); } } black_box(!crc) }
#[no_mangle]
#[inline(never)]
pub extern "C" fn rustc_zrans_rans_step( states_in: &[u32; 8], lut_entries: &[u32; 8], refill_words: &[u32; 8],
states_out: &mut [u32; 8], syms_out: &mut [u32; 8], ) { for k in 0..8usize { let e = lut_entries[k]; let freq = (e >> 20) + 1;
let bias = (e >> 8) & 4095; let next = freq.wrapping_mul(states_in[k] >> 12).wrapping_add(bias); let need = u32::from(next < 32_768);
let refilled = (next << 16) | (refill_words[k] & 65_535); let mask = 0u32.wrapping_sub(need);
states_out[k] = next ^ ((refilled ^ next) & mask); syms_out[k] = (need << 8) | (e & 255); } black_box(states_out); black_box(syms_out);
}
#[no_mangle]
#[inline(never)]
pub extern "C" fn rustc_zproxy_ntt_butterfly( u: &[i64; 8], v: &[i64; 8], zeta: &[i64; 8], out_even: &mut [i64; 8],
out_odd: &mut [i64; 8], ) { const Q: i64 = 8_380_417; for k in 0..8usize { let a = v[k] * zeta[k];
let t_lo = i64::from((a as i32).wrapping_mul(58_728_449)); let mr = (a - t_lo * Q) >> 32; let t = if mr < 0 { mr + Q } else { mr };
let uk = u[k]; let sum = uk + t; out_even[k] = if sum >= Q { sum - Q } else { sum }; let diff = uk - t;
out_odd[k] = if diff < 0 { diff + Q } else { diff }; } black_box(out_even); black_box(out_odd); }
#[no_mangle]
#[inline(never)]
pub extern "C" fn rustc_zproxy_xdp_cksum(words: &[u16; 256], n: usize) -> u32 { let lim = n.min(256); let mut sum = 0u32;
for &w in &words[..lim] { sum = sum.wrapping_add(u32::from(w)); } let f1 = (sum & 0xFFFF) + (sum >> 16);
let f2 = (f1 & 0xFFFF) + (f1 >> 16); black_box((!f2) & 0xFFFF) }
#[no_mangle]
#[inline(never)]
pub extern "C" fn rustc_nostd_memchr_u8(hay: &[u8; 1024], n: usize, needle: u8) -> usize { let lim = n.min(1024); let mut found = n;
for (i, &b) in hay[..lim].iter().enumerate() { if b == needle && found == n { found = i; } } black_box(found) }
#[no_mangle]
#[inline(never)]
pub extern "C" fn rustc_nostd_memchr_u8_simd_peer(hay: &[u8; 1024], n: usize, needle: u8) -> usize { let lim = n.min(1024);
black_box(hay[..lim].iter().position(|&b| b == needle).unwrap_or(n)) }
#[no_mangle]
#[inline(never)]
pub extern "C" fn rustc_nostd_hex_encode_batch( src: &[u8; 16384], out_pairs: &mut [u16; 16384], n_batches: usize, ) {
let len = (n_batches * 8).min(16384); for k in 0..len { let b = src[k]; let hi = b >> 4; let lo = b & 15;
let hi_c = if hi < 10 { hi + b'0' } else { hi + (b'a' - 10) }; let lo_c = if lo < 10 { lo + b'0' } else { lo + (b'a' - 10) };
out_pairs[k] = u16::from(hi_c) | (u16::from(lo_c) << 8); } black_box(out_pairs); }
#[no_mangle]
#[inline(never)]
pub extern "C" fn rustc_nostd_utf8_ascii_scan(bytes: &[u8; 1024], n: usize) -> u8 { let lim = n.min(1024); let mut or_acc = 0u8;
for &b in &bytes[..lim] { or_acc |= b; } black_box(u8::from((or_acc & 0x80) == 0)) }
"#;
