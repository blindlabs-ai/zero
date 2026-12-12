//! C99 Dudect interleaved constant-time timing driver for emitted `zero` ELF64 kernels.

#![forbid(unsafe_code)]

pub(crate) const DUDECT_C_SRC: &str = r#"
#define _POSIX_C_SOURCE 199309L
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
extern uint8_t zero_nostd_utf8_ascii_scan(const uint8_t *bytes, uint64_t len, uint64_t n); extern void zero_nostd_hex_encode_batch(
const uint8_t *src, uint64_t sl, uint16_t *out, uint64_t ol, uint64_t nb);
extern uint64_t zero_nostd_memchr_u8(const uint8_t *hay, uint64_t hl, uint64_t n, uint8_t needle);
static inline uint64_t now_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec; } static volatile uint64_t g_sink = 0;
__attribute__((noinline))
uint64_t measure_utf8(const uint8_t *buf, uint64_t len, int iters) {
    for (int w = 0; w < 64; w++) g_sink ^= zero_nostd_utf8_ascii_scan(buf, len, len);
    __asm__ __volatile__("" ::: "memory");
    uint64_t t0 = now_ns();
    for (int it = 0; it < iters; it++) g_sink ^= zero_nostd_utf8_ascii_scan(buf, len, len);
    uint64_t t1 = now_ns();
    return t1 - t0;
}
__attribute__((noinline))
uint64_t measure_hex(const uint8_t *src, uint64_t sl, uint16_t *out, uint64_t ol, uint64_t nb, int iters) {
    for (int w = 0; w < 16; w++) { zero_nostd_hex_encode_batch(src, sl, out, ol, nb); g_sink ^= out[0]; }
    __asm__ __volatile__("" ::: "memory");
    uint64_t t0 = now_ns();
    for (int it = 0; it < iters; it++) { zero_nostd_hex_encode_batch(src, sl, out, ol, nb); g_sink ^= out[0]; }
    uint64_t t1 = now_ns();
    return t1 - t0;
}
__attribute__((noinline))
uint64_t measure_memchr(const uint8_t *buf, uint64_t len, uint8_t needle, int iters) {
    for (int w = 0; w < 16; w++) g_sink ^= zero_nostd_memchr_u8(buf, len, len, needle);
    __asm__ __volatile__("" ::: "memory");
    uint64_t t0 = now_ns();
    for (int it = 0; it < iters; it++) g_sink ^= zero_nostd_memchr_u8(buf, len, len, needle);
    uint64_t t1 = now_ns();
    return t1 - t0;
}
#define DECL_HDR_BUF(TY, NAME, CAP, LEN_VAL) \
static _Alignas(64) uint8_t NAME##_raw[64 + (CAP) * sizeof(TY)]; \
TY *NAME = (TY *)(NAME##_raw + 64); \
*(uint64_t *)(NAME##_raw + 56) = (uint64_t)(LEN_VAL);
int main(void) { DECL_HDR_BUF(uint8_t, u_buf, 1024, 1024) DECL_HDR_BUF(uint8_t, u_nz_buf, 257, 257)
DECL_HDR_BUF(uint8_t, h_buf, 2048, 2048) DECL_HDR_BUF(uint16_t, ho_buf, 2048, 2048) DECL_HDR_BUF(uint8_t, m_buf, 1024, 1024)
memset(u_buf, 0x00, 1024); if (zero_nostd_utf8_ascii_scan(u_buf, 1024, 1024) != 1) return 2; memset(u_buf, 0x7F, 1024);
if (zero_nostd_utf8_ascii_scan(u_buf, 1024, 1024) != 1) return 2; memset(u_nz_buf, 0x00, 257);
if (zero_nostd_utf8_ascii_scan(u_nz_buf, 257, 257) != 1) return 2; memset(u_nz_buf, 0x7F, 257);
if (zero_nostd_utf8_ascii_scan(u_nz_buf, 257, 257) != 1) return 2; memset(m_buf, 0x11, 1024); m_buf[3] = 0x5A;
if (zero_nostd_memchr_u8(m_buf, 1024, 1024, 0x5A) != 3) return 3; memset(m_buf, 0x11, 1024); m_buf[1000] = 0x5A;
if (zero_nostd_memchr_u8(m_buf, 1024, 1024, 0x5A) != 1000) return 3; memset(h_buf, 0x00, 2048);
zero_nostd_hex_encode_batch(h_buf, 2048, ho_buf, 2048, 256); if (ho_buf[0] != 0x3030U) return 4; memset(h_buf, 0x7F, 2048);
zero_nostd_hex_encode_batch(h_buf, 2048, ho_buf, 2048, 256); if (ho_buf[0] != 0x6637U) return 4; /* Warmup */
for (int w = 0; w < 2048; w++) { g_sink ^= zero_nostd_utf8_ascii_scan(u_buf, 1024, 1024);
g_sink ^= zero_nostd_utf8_ascii_scan(u_nz_buf, 257, 257); g_sink ^= zero_nostd_memchr_u8(m_buf, 1024, 1024, 0x5A);
zero_nostd_hex_encode_batch(h_buf, 2048, ho_buf, 2048, 256); } for (int r = 0; r < 128; r++) { uint64_t da, db;
if ((r & 1) == 0) { memset(u_buf, 0x00, 1024); da = measure_utf8(u_buf, 1024, 2000);
memset(u_buf, 0x7F, 1024); db = measure_utf8(u_buf, 1024, 2000); } else {
memset(u_buf, 0x7F, 1024); db = measure_utf8(u_buf, 1024, 2000);
memset(u_buf, 0x00, 1024); da = measure_utf8(u_buf, 1024, 2000); }
printf("DUDECT utf8_0x00_vs_0x7f_len1024 %llu %llu\n", (unsigned long long)da, (unsigned long long)db);
if ((r & 1) == 0) { memset(u_nz_buf, 0x00, 257); da = measure_utf8(u_nz_buf, 257, 4000);
memset(u_nz_buf, 0x7F, 257); db = measure_utf8(u_nz_buf, 257, 4000); } else {
memset(u_nz_buf, 0x7F, 257); db = measure_utf8(u_nz_buf, 257, 4000);
memset(u_nz_buf, 0x00, 257); da = measure_utf8(u_nz_buf, 257, 4000); }
printf("DUDECT utf8_0x00_vs_0x7f_len_mod32_nz %llu %llu\n", (unsigned long long)da, (unsigned long long)db);
if ((r & 1) == 0) { memset(h_buf, 0x00, 2048); da = measure_hex(h_buf, 2048, ho_buf, 2048, 256, 400);
memset(h_buf, 0x7F, 2048); db = measure_hex(h_buf, 2048, ho_buf, 2048, 256, 400); } else {
memset(h_buf, 0x7F, 2048); db = measure_hex(h_buf, 2048, ho_buf, 2048, 256, 400);
memset(h_buf, 0x00, 2048); da = measure_hex(h_buf, 2048, ho_buf, 2048, 256, 400); }
printf("DUDECT hex_0x00_vs_0x7f_batch %llu %llu\n", (unsigned long long)da, (unsigned long long)db);
memset(m_buf, 0x11, 1024); m_buf[3] = 0x5A; da = measure_memchr(m_buf, 1024, 0x5A, 2000);
memset(m_buf, 0x11, 1024); m_buf[1000] = 0x5A; db = measure_memchr(m_buf, 1024, 0x5A, 2000);
printf("DUDECT memchr_early_vs_late_match %llu %llu\n", (unsigned long long)da, (unsigned long long)db); } return 0; }
"#;
