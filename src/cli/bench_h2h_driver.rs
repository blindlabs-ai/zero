//! Generated `rustc -O3 -C target-cpu=native` staticlib source for `--h2h-bench`.

#![forbid(unsafe_code)]

pub(crate) const RUSTC_H2H_LIB_SRC: &str = r#"
use std::hint::black_box;
#[inline(always)] fn idct8_sat_i32(v: i64) -> i32 {
    if v > 2_147_483_647 { 2_147_483_647 } else if v < -2_147_483_648 { -2_147_483_648 } else { v as i32 }
}
#[inline(always)] fn paeth_one(wv: i32, nv: i32, nwv: i32) -> i32 {
    let (d_n, d_w) = (nv - nwv, wv - nwv);
    let (pa, pb, pc) = (d_n.max(-d_n), d_w.max(-d_w), (d_w + d_n).max(-(d_w + d_n)));
    let (m_ab, m_ac, m_bc) = ((pa - pb - 1) >> 31, (pa - pc - 1) >> 31, (pb - pc - 1) >> 31);
    let n_or_nw = nwv ^ ((nv ^ nwv) & m_bc);
    n_or_nw ^ ((wv ^ n_or_nw) & (m_ab & m_ac))
}
#[inline(always)] fn sgemm_ikj_slice(a: &[f32], b: &[f32], c: &mut [f32], n: usize) {
    c.fill(0.0);
    for i in 0..n { for p in 0..n {
        let av = a[i * n + p];
        let (brow, crow) = (&b[p * n..(p + 1) * n], &mut c[i * n..(i + 1) * n]);
        for j in 0..n { crow[j] = av.mul_add(brow[j], crow[j]); }
    } }
    black_box(c);
}
#[inline(always)] fn bdq_n(a: &[u64], b: &[u64], o: &mut [u64], n: usize) {
    for k in 0..n { o[k] = b[k].wrapping_sub(a[k]) % 9_223_372_036_854_775_807u64; } black_box(o);
}
#[inline(always)] fn bcmp_n(l: &[u8], r: &[u8], o: &mut [u8], n: usize) {
    for k in 0..n { o[k] = if (l[k] ^ r[k]) < 1 { 1u8 } else { 0u8 }; } black_box(o);
}
#[inline(always)] fn idct_blk(e: &[i64], o: &[i64], out: &mut [i32], b: usize) {
    for k in 0..4usize {
        let (a, d) = (e[b * 4 + k], o[b * 4 + k]);
        let ok = (-70_000_000_000..=70_000_000_000).contains(&a) && (-70_000_000_000..=70_000_000_000).contains(&d);
        out[b * 8 + k] = if ok { idct8_sat_i32(a + d) } else { 0 };
        out[b * 8 + 7 - k] = if ok { idct8_sat_i32(a - d) } else { 0 };
    }
}
#[inline(always)] fn rans_one(nx: u32, wd: u16) -> (u32, u64) {
    let need = if nx < 32_768 { 1u32 } else { 0u32 };
    let (mask, refill) = (0u32.wrapping_sub(need), (nx << 16) | (wd as u32));
    (nx ^ ((refill ^ nx) & mask), (need as u64) << 1)
}
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_backward_deque_idx(a: &[u64; 8], b: &[u64; 8], o: &mut [u64; 8]) { bdq_n(a, b, o, 8); }
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_backward_deque_idx_batch(a: &[u64; 16384], b: &[u64; 16384], o: &mut [u64; 16384], nb: usize) { bdq_n(a, b, o, (nb * 8).min(16384)); }
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_backward_deque_idx_16(a: &[u64; 16], b: &[u64; 16], o: &mut [u64; 16]) { bdq_n(a, b, o, 16); }
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_byte_cmp_ct(l: &[u8; 8], r: &[u8; 8], o: &mut [u8; 8]) { bcmp_n(l, r, o, 8); }
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_byte_cmp_ct_batch(l: &[u8; 16384], r: &[u8; 16384], o: &mut [u8; 16384], nb: usize) { bcmp_n(l, r, o, (nb * 8).min(16384)); }
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_byte_cmp_ct_128(l: &[u8; 128], r: &[u8; 128], o: &mut [u8; 128]) { bcmp_n(l, r, o, 128); }
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_idct8_1d_combine(e: &[i64; 4], o: &[i64; 4], out: &mut [i32; 8]) { idct_blk(e, o, out, 0); black_box(out); }
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_idct8_1d_combine_batch(e: &[i64; 8192], o: &[i64; 8192], out: &mut [i32; 16384], nb: usize) {
    for b in 0..nb.min(2048) { idct_blk(e, o, out, b); } black_box(out);
}
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_rans_refill_branchless(next: u32, word: u16, os: &mut u32, oa: &mut u64) {
    let (s, a) = rans_one(next, word); *os = s; *oa = a;
}
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_rans_refill_branchless_batch(nx: &[u32; 16384], wd: &[u16; 16384], os: &mut [u32; 16384], oa: &mut [u64; 16384], n: usize) {
    for k in 0..n.min(16384) { let (s, a) = rans_one(nx[k], wd[k]); os[k] = s; oa[k] = a; } black_box(os); black_box(oa);
}
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_zcc_paeth_pred8(w: &[i32; 8], n: &[i32; 8], nw: &[i32; 8], o: &mut [i32; 8]) {
    for k in 0..8 { o[k] = paeth_one(w[k], n[k], nw[k]); } black_box(o);
}
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_zcc_paeth_pred8_batch(w: &[i32; 16384], n: &[i32; 16384], nw: &[i32; 16384], o: &mut [i32; 16384], nb: usize) {
    for k in 0..(nb * 8).min(16384) { o[k] = paeth_one(w[k], n[k], nw[k]); } black_box(o);
}
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_zcc_zigzag_u8_8(e: &[i32; 8], o: &mut [i32; 8]) {
    for k in 0..8 { o[k] = ((e[k] << 1) ^ (e[k] >> 7)) & 255; } black_box(o);
}
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_zcc_zigzag_u8_8_batch(e: &[i32; 16384], o: &mut [i32; 16384], nb: usize) {
    for k in 0..(nb * 8).min(16384) { o[k] = ((e[k] << 1) ^ (e[k] >> 7)) & 255; } black_box(o);
}
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_wtx_mask_xor8_u32(s: &[u32; 8], o: &mut [u32; 8], m: u32) {
    for k in 0..8 { o[k] = s[k] ^ m; } black_box(o);
}
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_wtx_mask_xor8_u32_batch(s: &[u32; 16384], o: &mut [u32; 16384], m: u32, nb: usize) {
    for k in 0..(nb * 8).min(16384) { o[k] = s[k] ^ m; } black_box(o);
}
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_wtx_mask_xor_32_u32(s: &[u32; 32], o: &mut [u32; 32], m: u32) {
    for k in 0..32 { o[k] = s[k] ^ m; } black_box(o);
}
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_day_of_year_bits(r: &[u64; 8], o: &mut [u16; 8]) {
    for k in 0..8 { o[k] = ((r[k] >> 47) & 511) as u16; } black_box(o);
}
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_day_of_year_bits_batch(r: &[u64; 16384], o: &mut [u16; 16384], nb: usize) {
    for k in 0..(nb * 8).min(16384) { o[k] = ((r[k] >> 47) & 511) as u16; } black_box(o);
}
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_cyclic_slice_acc8(xs: &[i64; 8], n: usize) -> i64 {
    let (mut acc, mut i) = (0i64, 0); while i < n.min(8) { acc = acc.wrapping_add(xs[i].wrapping_mul(3).wrapping_add(1)); i += 1; } acc
}
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_cyclic_slice_acc_4096(xs: &[i64; 4096], n: usize) -> i64 {
    let (mut acc, mut i) = (0i64, 0); while i < n.min(4096) { acc = acc.wrapping_add(xs[i].wrapping_mul(3).wrapping_add(1)); i += 1; } acc
}
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_slice_acc_i32_4096(xs: &[i32; 4096], n: usize) -> i32 {
    let (mut acc, mut i) = (0i32, 0); while i < n.min(4096) { acc = acc.wrapping_add(xs[i].wrapping_mul(3).wrapping_add(1)); i += 1; } acc
}
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_slice_xor_map_u32_4096(s: &[u32; 4096], o: &mut [u32; 4096], n: usize, m: u32) {
    let mut i = 0; while i < n.min(4096) { o[i] = s[i] ^ m; i += 1; } black_box(o);
}
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_u8_theta_map_xor_4096(l: &[u8; 4096], r: &[u8; 4096], o: &mut [u8; 4096], n: usize) {
    let mut i = 0; while i < n.min(4096) { o[i] = (l[i] ^ r[i]).wrapping_add(7); i += 1; } black_box(o);
}
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_sgemm_ikj_64(a: &[f32; 4096], b: &[f32; 4096], c: &mut [f32; 4096]) { sgemm_ikj_slice(a, b, c, 64); }
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_sgemm_ikj_128(a: &[f32; 16384], b: &[f32; 16384], c: &mut [f32; 16384]) { sgemm_ikj_slice(a, b, c, 128); }
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_sgemm_ikj_256(a: &[f32; 65536], b: &[f32; 65536], c: &mut [f32; 65536]) { sgemm_ikj_slice(a, b, c, 256); }
#[no_mangle] #[inline(never)] pub extern "C" fn rustc_sgemm_ikj_512(a: &[f32; 262144], b: &[f32; 262144], c: &mut [f32; 262144]) { sgemm_ikj_slice(a, b, c, 512); }
"#;
