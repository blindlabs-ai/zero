//! Generated C `CLOCK_MONOTONIC_RAW` identical-ruler benchmark driver for the
//! 10 Zipfian-weighted `no_std`/systems kernels (`zero` vs `rustc -O3` vs real `zero-cc`).

#![forbid(unsafe_code)]

use std::fmt::Write as _;

use super::driver_c_hdr::ZIPF_C_PREAMBLE;

/// Builds the standalone C benchmark driver for the 10 Zipfian kernels.
#[must_use]
pub(crate) fn build_zipf_c_driver_source(zcc_flags: &[bool; 10]) -> String {
    let mut s = String::with_capacity(20_480);
    let names = [
        "HAS_ZCC_VIRTIO",
        "HAS_ZCC_DIRTY",
        "HAS_ZCC_ALIGN",
        "HAS_ZCC_CRC32C",
        "HAS_ZCC_RANS",
        "HAS_ZCC_NTT",
        "HAS_ZCC_XDP",
        "HAS_ZCC_MEMCHR",
        "HAS_ZCC_HEX",
        "HAS_ZCC_UTF8",
    ];
    for (macro_name, &flag) in names.iter().zip(zcc_flags.iter()) {
        let _ = writeln!(s, "#define {macro_name} {}", usize::from(flag));
    }

    s.push_str(ZIPF_C_PREAMBLE);
    s.push_str(
        r#"
int main(void) { const uint64_t NB = 2048; const uint64_t N16 = 16384; const uint64_t ITERS_B = 2000ULL;
const uint64_t DENOM_B = ITERS_B * NB; uint64_t rng = 0xD1B54A32D192ED03ULL; /* 1. soma_virtio_queue_avail */
DECL_HDR_BUF(uint16_t, vq_ar, 256, 256) DECL_HDR_BUF(uint16_t, vq_df, 256, 256) for (uint64_t i = 0; i < 256; i++) {
uint64_t r = splitmix64(&rng); vq_ar[i] = (uint16_t)r; vq_df[i] = (uint16_t)(r >> 16); }
uint64_t vq_z1 = zero_soma_virtio_queue_avail(vq_ar, 256, vq_df, 256, 256, 13, 255);
uint64_t vq_r1 = rustc_soma_virtio_queue_avail(vq_ar, vq_df, 256, 13, 255);
uint64_t vq_z2 = zero_soma_virtio_queue_avail(vq_ar, 256, vq_df, 256, 256, 19, 127);
uint64_t vq_r2 = rustc_soma_virtio_queue_avail(vq_ar, vq_df, 256, 19, 127);
if (vq_z1 != vq_r1 || vq_z2 != vq_r2 || vq_z1 == vq_z2) fail_parity("soma_virtio_queue_avail"); RUN3_PAIR("soma_virtio_queue_avail",
g_sink ^= zero_soma_virtio_queue_avail(vq_ar, 256, vq_df, 256, 256, 13, 255),
g_sink ^= rustc_soma_virtio_queue_avail(vq_ar, vq_df, 256, 13, 255), 80000ULL, 80000ULL); /* 2. soma_cow_dirty_bitmap */
DECL_HDR_BUF(uint64_t, cow_bm, 1024, 1024) DECL_HDR_BUF(uint64_t, cow_bm2, 1024, 1024) for (uint64_t i = 0; i < 1024; i++) {
cow_bm[i] = splitmix64(&rng); cow_bm2[i] = splitmix64(&rng); } uint64_t cow_z1 = zero_soma_cow_dirty_bitmap(cow_bm, 1024, 1024);
uint64_t cow_r1 = rustc_soma_cow_dirty_bitmap(cow_bm, 1024); uint64_t cow_z2 = zero_soma_cow_dirty_bitmap(cow_bm2, 1024, 1024);
uint64_t cow_r2 = rustc_soma_cow_dirty_bitmap(cow_bm2, 1024);
if (cow_z1 != cow_r1 || cow_z2 != cow_r2 || cow_z1 == cow_z2) fail_parity("soma_cow_dirty_bitmap"); RUN3_PAIR("soma_cow_dirty_bitmap",
g_sink ^= zero_soma_cow_dirty_bitmap(cow_bm, 1024, 1024), g_sink ^= rustc_soma_cow_dirty_bitmap(cow_bm, 1024), 40000ULL, 40000ULL);
/* 3. soma_memory_layout_align */ DECL_HDR_BUF(uint64_t, ml_req, 16384, 16384) DECL_HDR_BUF(uint64_t, ml_oz, 16384, 16384)
static _Alignas(32) uint64_t ml_or[16384], ml_oc[16384]; DECL_HDR_BUF(uint64_t, ml_req2, 8, 8) DECL_HDR_BUF(uint64_t, ml_oz2, 8, 8)
static _Alignas(32) uint64_t ml_or2[8], ml_oc2[8];
for (uint64_t i = 0; i < N16; i++) ml_req[i] = (splitmix64(&rng) % 0x1000000000ULL) + 1ULL;
for (uint64_t i = 0; i < 8; i++) ml_req2[i] = (splitmix64(&rng) % 0x1000000000ULL) + 1ULL;
zero_soma_memory_layout_align_batch(ml_req, N16, ml_oz, N16, NB); rustc_soma_memory_layout_align_batch(ml_req, ml_or, NB);
zero_soma_memory_layout_align_batch(ml_req2, 8, ml_oz2, 8, 1); rustc_soma_memory_layout_align_batch(ml_req2, ml_or2, 1);
if (memcmp(ml_oz, ml_or, N16 * sizeof(uint64_t)) != 0 || memcmp(ml_oz2, ml_or2, 8 * sizeof(uint64_t)) != 0 ||
memcmp(ml_oz, ml_oz2, 8 * sizeof(uint64_t)) == 0) fail_parity("soma_memory_layout_align"); if (HAS_ZCC_ALIGN) {
zero_cc_soma_memory_layout_align_batch(ml_req, ml_oc, NB); zero_cc_soma_memory_layout_align_batch(ml_req2, ml_oc2, 1);
if (memcmp(ml_oz, ml_oc, N16 * sizeof(uint64_t)) != 0 || memcmp(ml_oz2, ml_oc2, 8 * sizeof(uint64_t)) != 0)
fail_parity("zcc_soma_memory_layout_align"); } RUN3_OPT_ZCC(HAS_ZCC_ALIGN, "soma_memory_layout_align",
(zero_soma_memory_layout_align_batch(ml_req, N16, ml_oz, N16, NB), g_sink ^= ml_oz[0]),
(rustc_soma_memory_layout_align_batch(ml_req, ml_or, NB), g_sink ^= ml_or[0]),
(zero_cc_soma_memory_layout_align_batch(ml_req, ml_oc, NB), g_sink ^= ml_oc[0]), ITERS_B, DENOM_B); /* 4. zrans_crc32c_sw */
DECL_HDR_BUF(uint8_t, crc_buf, 256, 256) DECL_HDR_BUF(uint8_t, crc_buf2, 256, 256) for (uint64_t i = 0; i < 256; i++) {
crc_buf[i] = (uint8_t)splitmix64(&rng); crc_buf2[i] = (uint8_t)splitmix64(&rng); }
uint32_t crc_z1 = zero_zrans_crc32c_sw(crc_buf, 256, 256); uint32_t crc_r1 = rustc_zrans_crc32c_sw(crc_buf, 256);
uint32_t crc_z2 = zero_zrans_crc32c_sw(crc_buf2, 256, 256); uint32_t crc_r2 = rustc_zrans_crc32c_sw(crc_buf2, 256);
if (crc_z1 != crc_r1 || crc_z2 != crc_r2 || crc_z1 == crc_z2) fail_parity("zrans_crc32c_sw"); RUN3_PAIR("zrans_crc32c_sw",
g_sink ^= (uint64_t)zero_zrans_crc32c_sw(crc_buf, 256, 256), g_sink ^= (uint64_t)rustc_zrans_crc32c_sw(crc_buf, 256),
40000ULL, 40000ULL);
#define LOOP5_8(FN, A, B, C, D, E, NB) do { \
for (uint64_t _b = 0; _b < (NB); _b++) { \
(FN)((A) + _b * 8, (B) + _b * 8, (C) + _b * 8, (D) + _b * 8, (E) + _b * 8); \
} \
} while (0)
/* 5. zrans_rans_step (0D_16K apples-to-apples) */
static _Alignas(32) uint32_t rn_si[16384], rn_lu[16384], rn_rw[16384], rn_soz[16384], rn_syz[16384], rn_sor[16384], rn_syr[16384], rn_soc[16384], rn_syc[16384];
static _Alignas(32) uint32_t rn_si2[8], rn_lu2[8], rn_rw2[8], rn_soz2[8], rn_syz2[8], rn_sor2[8], rn_syr2[8], rn_soc2[8], rn_syc2[8];
for (uint64_t i = 0; i < N16; i++) { uint64_t r = splitmix64(&rng); rn_si[i] = (uint32_t)(r | 0x8000U);
rn_lu[i] = (uint32_t)((r >> 32) & 0x00FFFFFFU) | ((uint32_t)(i & 15) << 20); rn_rw[i] = (uint32_t)(r >> 16); }
for (uint64_t i = 0; i < 8; i++) { uint64_t r = splitmix64(&rng); rn_si2[i] = (uint32_t)(r | 0x8000U);
rn_lu2[i] = (uint32_t)((r >> 32) & 0x00FFFFFFU) | ((uint32_t)(i & 15) << 20); rn_rw2[i] = (uint32_t)(r >> 16); }
LOOP5_8(zero_zrans_rans_step, rn_si, rn_lu, rn_rw, rn_soz, rn_syz, NB);
LOOP5_8(rustc_zrans_rans_step, rn_si, rn_lu, rn_rw, rn_sor, rn_syr, NB);
zero_zrans_rans_step(rn_si2, rn_lu2, rn_rw2, rn_soz2, rn_syz2); rustc_zrans_rans_step(rn_si2, rn_lu2, rn_rw2, rn_sor2, rn_syr2);
if (memcmp(rn_soz, rn_sor, sizeof(rn_soz)) != 0 || memcmp(rn_syz, rn_syr, sizeof(rn_syz)) != 0 ||
memcmp(rn_soz2, rn_sor2, sizeof(rn_soz2)) != 0 || memcmp(rn_syz2, rn_syr2, sizeof(rn_syz2)) != 0 ||
(memcmp(rn_soz, rn_soz2, sizeof(rn_soz2)) == 0 && memcmp(rn_syz, rn_syz2, sizeof(rn_syz2)) == 0)) fail_parity("zrans_rans_step");
if (HAS_ZCC_RANS) { LOOP5_8(zero_cc_zrans_rans_step, rn_si, rn_lu, rn_rw, rn_soc, rn_syc, NB);
zero_cc_zrans_rans_step(rn_si2, rn_lu2, rn_rw2, rn_soc2, rn_syc2);
if (memcmp(rn_soz, rn_soc, sizeof(rn_soz)) != 0 || memcmp(rn_syz, rn_syc, sizeof(rn_syz)) != 0 ||
memcmp(rn_soz2, rn_soc2, sizeof(rn_soz2)) != 0 || memcmp(rn_syz2, rn_syc2, sizeof(rn_syz2)) != 0) fail_parity("zcc_zrans_rans_step"); }
RUN3_OPT_ZCC(HAS_ZCC_RANS, "zrans_rans_step",
{ LOOP5_8(zero_zrans_rans_step, rn_si, rn_lu, rn_rw, rn_soz, rn_syz, NB); g_sink ^= (uint64_t)rn_soz[0] ^ rn_syz[0]; },
{ LOOP5_8(rustc_zrans_rans_step, rn_si, rn_lu, rn_rw, rn_sor, rn_syr, NB); g_sink ^= (uint64_t)rn_sor[0] ^ rn_syr[0]; },
{ LOOP5_8(zero_cc_zrans_rans_step, rn_si, rn_lu, rn_rw, rn_soc, rn_syc, NB); g_sink ^= (uint64_t)rn_soc[0] ^ rn_syc[0]; },
ITERS_B, DENOM_B); /* 6. zproxy_ntt_butterfly (0D_16K apples-to-apples) */
static _Alignas(32) int64_t ntt_u[16384], ntt_v[16384], ntt_z[16384], ntt_ez[16384], ntt_oz[16384], ntt_er[16384], ntt_or[16384], ntt_ec[16384], ntt_oc[16384];
static _Alignas(32) int64_t ntt_u2[8], ntt_v2[8], ntt_z2[8], ntt_ez2[8], ntt_oz2[8], ntt_er2[8], ntt_or2[8], ntt_ec2[8], ntt_oc2[8];
for (uint64_t i = 0; i < N16; i++) { ntt_u[i] = (int64_t)(splitmix64(&rng) % 8380417ULL);
ntt_v[i] = (int64_t)(splitmix64(&rng) % 8380417ULL); ntt_z[i] = (int64_t)(splitmix64(&rng) % 8380417ULL); }
for (uint64_t i = 0; i < 8; i++) { ntt_u2[i] = (int64_t)(splitmix64(&rng) % 8380417ULL);
ntt_v2[i] = (int64_t)(splitmix64(&rng) % 8380417ULL); ntt_z2[i] = (int64_t)(splitmix64(&rng) % 8380417ULL); }
LOOP5_8(zero_zproxy_ntt_butterfly, ntt_u, ntt_v, ntt_z, ntt_ez, ntt_oz, NB);
LOOP5_8(rustc_zproxy_ntt_butterfly, ntt_u, ntt_v, ntt_z, ntt_er, ntt_or, NB);
zero_zproxy_ntt_butterfly(ntt_u2, ntt_v2, ntt_z2, ntt_ez2, ntt_oz2);
rustc_zproxy_ntt_butterfly(ntt_u2, ntt_v2, ntt_z2, ntt_er2, ntt_or2);
if (memcmp(ntt_ez, ntt_er, sizeof(ntt_ez)) != 0 || memcmp(ntt_oz, ntt_or, sizeof(ntt_oz)) != 0 ||
memcmp(ntt_ez2, ntt_er2, sizeof(ntt_ez2)) != 0 || memcmp(ntt_oz2, ntt_or2, sizeof(ntt_oz2)) != 0 ||
(memcmp(ntt_ez, ntt_ez2, sizeof(ntt_ez2)) == 0 && memcmp(ntt_oz, ntt_oz2, sizeof(ntt_oz2)) == 0)) fail_parity("zproxy_ntt_butterfly");
if (HAS_ZCC_NTT) { LOOP5_8(zero_cc_zproxy_ntt_butterfly, ntt_u, ntt_v, ntt_z, ntt_ec, ntt_oc, NB);
zero_cc_zproxy_ntt_butterfly(ntt_u2, ntt_v2, ntt_z2, ntt_ec2, ntt_oc2);
if (memcmp(ntt_ez, ntt_ec, sizeof(ntt_ez)) != 0 || memcmp(ntt_oz, ntt_oc, sizeof(ntt_oz)) != 0 ||
memcmp(ntt_ez2, ntt_ec2, sizeof(ntt_ez2)) != 0 || memcmp(ntt_oz2, ntt_oc2, sizeof(ntt_oz2)) != 0)
fail_parity("zcc_zproxy_ntt_butterfly"); } RUN3_OPT_ZCC(HAS_ZCC_NTT, "zproxy_ntt_butterfly",
{ LOOP5_8(zero_zproxy_ntt_butterfly, ntt_u, ntt_v, ntt_z, ntt_ez, ntt_oz, NB); g_sink ^= (uint64_t)ntt_ez[0] ^ (uint64_t)ntt_oz[0]; },
{ LOOP5_8(rustc_zproxy_ntt_butterfly, ntt_u, ntt_v, ntt_z, ntt_er, ntt_or, NB); g_sink ^= (uint64_t)ntt_er[0] ^ (uint64_t)ntt_or[0]; },
{ LOOP5_8(zero_cc_zproxy_ntt_butterfly, ntt_u, ntt_v, ntt_z, ntt_ec, ntt_oc, NB); g_sink ^= (uint64_t)ntt_ec[0] ^ (uint64_t)ntt_oc[0]; },
ITERS_B, DENOM_B); /* 7. zproxy_xdp_cksum */ DECL_HDR_BUF(uint16_t, xdp_w, 256, 256) DECL_HDR_BUF(uint16_t, xdp_w2, 256, 256)
for (uint64_t i = 0; i < 256; i++) { xdp_w[i] = (uint16_t)splitmix64(&rng); xdp_w2[i] = (uint16_t)splitmix64(&rng); }
uint32_t xdp_z1 = zero_zproxy_xdp_cksum(xdp_w, 256, 256); uint32_t xdp_r1 = rustc_zproxy_xdp_cksum(xdp_w, 256);
uint32_t xdp_z2 = zero_zproxy_xdp_cksum(xdp_w2, 256, 256); uint32_t xdp_r2 = rustc_zproxy_xdp_cksum(xdp_w2, 256);
if (xdp_z1 != xdp_r1 || xdp_z2 != xdp_r2 || xdp_z1 == xdp_z2) fail_parity("zproxy_xdp_cksum"); RUN3_PAIR("zproxy_xdp_cksum",
g_sink ^= (uint64_t)zero_zproxy_xdp_cksum(xdp_w, 256, 256), g_sink ^= (uint64_t)rustc_zproxy_xdp_cksum(xdp_w, 256),
400000ULL, 400000ULL); /* 8. nostd_memchr_u8 */ DECL_HDR_BUF(uint8_t, mem_hay, 1024, 1024) DECL_HDR_BUF(uint8_t, mem_hay2, 1024, 1024)
for (uint64_t i = 0; i < 1024; i++) { uint8_t v = (uint8_t)(splitmix64(&rng) & 0x7F); mem_hay[i] = (v == 0x5A) ? 0x5B : v;
uint8_t v2 = (uint8_t)(splitmix64(&rng) & 0x7F); mem_hay2[i] = (v2 == 0x5A) ? 0x5B : v2; } mem_hay[773] = 0x5A; mem_hay2[311] = 0x5A;
uint64_t mem_z1 = zero_nostd_memchr_u8(mem_hay, 1024, 1024, 0x5A); uint64_t mem_r1 = rustc_nostd_memchr_u8(mem_hay, 1024, 0x5A);
uint64_t mem_rp1 = rustc_nostd_memchr_u8_simd_peer(mem_hay, 1024, 0x5A);
uint64_t mem_z2 = zero_nostd_memchr_u8(mem_hay2, 1024, 1024, 0x5A); uint64_t mem_r2 = rustc_nostd_memchr_u8(mem_hay2, 1024, 0x5A);
uint64_t mem_rp2 = rustc_nostd_memchr_u8_simd_peer(mem_hay2, 1024, 0x5A);
if (mem_z1 != mem_r1 || mem_z1 != mem_rp1 || mem_z1 != 773 || mem_z2 != mem_r2 || mem_z2 != mem_rp2 || mem_z2 != 311 || mem_z1 == mem_z2)
fail_parity("nostd_memchr_u8"); RUN3_PAIR("nostd_memchr_u8", g_sink ^= zero_nostd_memchr_u8(mem_hay, 1024, 1024, 0x5A),
g_sink ^= rustc_nostd_memchr_u8(mem_hay, 1024, 0x5A), 150000ULL, 150000ULL); RUN3_PAIR("nostd_memchr_u8_simd_peer",
g_sink ^= zero_nostd_memchr_u8(mem_hay, 1024, 1024, 0x5A), g_sink ^= rustc_nostd_memchr_u8_simd_peer(mem_hay, 1024, 0x5A),
150000ULL, 150000ULL); /* 9. nostd_hex_encode */ DECL_HDR_BUF(uint8_t, hex_in, 16384, 16384) DECL_HDR_BUF(uint8_t, hex_in2, 8, 8)
DECL_HDR_BUF(uint16_t, hex_oz, 16384, 16384) static _Alignas(32) uint16_t hex_or[16384], hex_oc[16384];
DECL_HDR_BUF(uint16_t, hex_oz2, 8, 8) static _Alignas(32) uint16_t hex_or2[8], hex_oc2[8];
for (uint64_t i = 0; i < N16; i++) hex_in[i] = (uint8_t)splitmix64(&rng);
for (uint64_t i = 0; i < 8; i++) hex_in2[i] = (uint8_t)splitmix64(&rng); zero_nostd_hex_encode_batch(hex_in, N16, hex_oz, N16, NB);
rustc_nostd_hex_encode_batch(hex_in, hex_or, NB); zero_nostd_hex_encode_batch(hex_in2, 8, hex_oz2, 8, 1);
rustc_nostd_hex_encode_batch(hex_in2, hex_or2, 1);
if (memcmp(hex_oz, hex_or, N16 * sizeof(uint16_t)) != 0 || memcmp(hex_oz2, hex_or2, 8 * sizeof(uint16_t)) != 0 ||
memcmp(hex_oz, hex_oz2, 8 * sizeof(uint16_t)) == 0) fail_parity("nostd_hex_encode"); if (HAS_ZCC_HEX) {
zero_cc_nostd_hex_encode_batch(hex_in, hex_oc, NB); zero_cc_nostd_hex_encode_batch(hex_in2, hex_oc2, 1);
if (memcmp(hex_oz, hex_oc, N16 * sizeof(uint16_t)) != 0 || memcmp(hex_oz2, hex_oc2, 8 * sizeof(uint16_t)) != 0)
fail_parity("zcc_nostd_hex_encode"); } RUN3_OPT_ZCC(HAS_ZCC_HEX, "nostd_hex_encode",
(zero_nostd_hex_encode_batch(hex_in, N16, hex_oz, N16, NB), g_sink ^= (uint64_t)hex_oz[0]),
(rustc_nostd_hex_encode_batch(hex_in, hex_or, NB), g_sink ^= (uint64_t)hex_or[0]),
(zero_cc_nostd_hex_encode_batch(hex_in, hex_oc, NB), g_sink ^= (uint64_t)hex_oc[0]), ITERS_B, DENOM_B); /* 10. nostd_utf8_ascii_scan */
DECL_HDR_BUF(uint8_t, utf_buf, 1024, 1024) DECL_HDR_BUF(uint8_t, utf_buf2, 1024, 1024) for (uint64_t i = 0; i < 1024; i++) {
utf_buf[i] = (uint8_t)(splitmix64(&rng) & 0x7F); utf_buf2[i] = (uint8_t)(splitmix64(&rng) & 0x7F); } utf_buf2[517] |= 0x80;
uint8_t utf_z1 = zero_nostd_utf8_ascii_scan(utf_buf, 1024, 1024); uint8_t utf_r1 = rustc_nostd_utf8_ascii_scan(utf_buf, 1024);
uint8_t utf_z2 = zero_nostd_utf8_ascii_scan(utf_buf2, 1024, 1024); uint8_t utf_r2 = rustc_nostd_utf8_ascii_scan(utf_buf2, 1024);
if (utf_z1 != utf_r1 || utf_z1 != 1 || utf_z2 != utf_r2 || utf_z2 != 0 || utf_z1 == utf_z2) fail_parity("nostd_utf8_ascii_scan");
RUN3_PAIR("nostd_utf8_ascii_scan", g_sink ^= (uint64_t)zero_nostd_utf8_ascii_scan(utf_buf, 1024, 1024),
g_sink ^= (uint64_t)rustc_nostd_utf8_ascii_scan(utf_buf, 1024), 400000ULL, 400000ULL);
if (g_sink == 0x123456789ABCDEF0ULL) putchar('\0'); return 0; }
"#,
    );
    s
}
