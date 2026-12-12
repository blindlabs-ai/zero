//! C preamble, `extern` declarations, PRNG, and timing macros for the Zipfian H2H driver.

#![forbid(unsafe_code)]

pub(super) const ZIPF_C_PREAMBLE: &str = r#"
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
/* zero certified ET_REL symbols */ extern uint64_t zero_soma_virtio_queue_avail( const uint16_t *ar, uint64_t arl,
const uint16_t *df, uint64_t dfl, uint64_t n, uint64_t avail_idx, uint64_t ring_mask);
extern uint64_t zero_soma_cow_dirty_bitmap(const uint64_t *bitmap, uint64_t bl, uint64_t n);
extern void zero_soma_memory_layout_align_batch( const uint64_t *req, uint64_t rl, uint64_t *out, uint64_t ol, uint64_t nb);
extern uint32_t zero_zrans_crc32c_sw(const uint8_t *data, uint64_t dl, uint64_t n); extern void zero_zrans_rans_step(
const uint32_t *si, const uint32_t *lu, const uint32_t *rw, uint32_t *so, uint32_t *sy); extern void zero_zproxy_ntt_butterfly(
const int64_t *u, const int64_t *v, const int64_t *z, int64_t *oe, int64_t *oo);
extern uint32_t zero_zproxy_xdp_cksum(const uint16_t *words, uint64_t wl, uint64_t n);
extern uint64_t zero_nostd_memchr_u8(const uint8_t *hay, uint64_t hl, uint64_t n, uint8_t needle);
extern void zero_nostd_hex_encode_batch( const uint8_t *src, uint64_t sl, uint16_t *out, uint64_t ol, uint64_t nb);
extern uint8_t zero_nostd_utf8_ascii_scan(const uint8_t *bytes, uint64_t bl, uint64_t n); /* rustc -O3 -C target-cpu=native symbols */
extern uint64_t rustc_soma_virtio_queue_avail(
const uint16_t *ar, const uint16_t *df, uint64_t n, uint16_t avail_idx, uint16_t ring_mask);
extern uint64_t rustc_soma_cow_dirty_bitmap(const uint64_t *bitmap, uint64_t n);
extern void rustc_soma_memory_layout_align_batch(const uint64_t *req, uint64_t *out, uint64_t nb);
extern uint32_t rustc_zrans_crc32c_sw(const uint8_t *data, uint64_t n); extern void rustc_zrans_rans_step(
const uint32_t *si, const uint32_t *lu, const uint32_t *rw, uint32_t *so, uint32_t *sy); extern void rustc_zproxy_ntt_butterfly(
const int64_t *u, const int64_t *v, const int64_t *z, int64_t *oe, int64_t *oo);
extern uint32_t rustc_zproxy_xdp_cksum(const uint16_t *words, uint64_t n);
extern uint64_t rustc_nostd_memchr_u8(const uint8_t *hay, uint64_t n, uint8_t needle);
extern uint64_t rustc_nostd_memchr_u8_simd_peer(const uint8_t *hay, uint64_t n, uint8_t needle);
extern void rustc_nostd_hex_encode_batch(const uint8_t *src, uint16_t *out, uint64_t nb);
extern uint8_t rustc_nostd_utf8_ascii_scan(const uint8_t *bytes, uint64_t n);
#if HAS_ZCC_ALIGN
extern void zero_cc_soma_memory_layout_align_batch(const uint64_t *req, uint64_t *out, uint64_t nb);
#else
static inline void zero_cc_soma_memory_layout_align_batch(const uint64_t *a, uint64_t *b, uint64_t n) {(void)a;(void)b;(void)n;}
#endif
#if HAS_ZCC_RANS
extern void zero_cc_zrans_rans_step( const uint32_t *si, const uint32_t *lu, const uint32_t *rw, uint32_t *so, uint32_t *sy);
#else
static inline void zero_cc_zrans_rans_step(
const uint32_t *a, const uint32_t *b, const uint32_t *c, uint32_t *d, uint32_t *e) {(void)a;(void)b;(void)c;(void)d;(void)e;}
#endif
#if HAS_ZCC_NTT
extern void zero_cc_zproxy_ntt_butterfly( const int64_t *u, const int64_t *v, const int64_t *z, int64_t *oe, int64_t *oo);
#else
static inline void zero_cc_zproxy_ntt_butterfly(
const int64_t *a, const int64_t *b, const int64_t *c, int64_t *d, int64_t *e) {(void)a;(void)b;(void)c;(void)d;(void)e;}
#endif
#if HAS_ZCC_HEX
extern void zero_cc_nostd_hex_encode_batch(const uint8_t *src, uint16_t *out, uint64_t nb);
#else
static inline void zero_cc_nostd_hex_encode_batch(const uint8_t *a, uint16_t *b, uint64_t n) {(void)a;(void)b;(void)n;}
#endif
static inline uint64_t now_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec; } static inline uint64_t splitmix64(uint64_t *x) {
uint64_t z = (*x += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
return z ^ (z >> 31); } static int cmp_double(const void *a, const void *b) { double da = *(const double *)a, db = *(const double *)b;
return (da > db) - (da < db); } static double median5(double *v) { qsort(v, 5, sizeof(double), cmp_double); return v[1]; }
static void fail_parity(const char *name) { fprintf(stderr, "ZIPF_PARITY_FAIL %s\n", name); exit(2); }
static volatile uint64_t g_sink = 0;
#define DECL_HDR_BUF(TY, NAME, CAP, LEN_VAL) \
static _Alignas(32) uint8_t NAME##_raw[32 + (CAP) * sizeof(TY)]; \
TY *NAME = (TY *)(NAME##_raw + 32); \
*(uint64_t *)(NAME##_raw + 24) = (uint64_t)(LEN_VAL);
#define RUN3_PAIR(NAME, CALL_ZERO, CALL_RUSTC, ITERS, DENOM) do { \
double tz[5], tr[5]; \
for (uint64_t w = 0; w < ((ITERS) / 16 + 1); w++) { CALL_ZERO; CALL_RUSTC; } \
for (int t = 0; t < 5; t++) { \
uint64_t t0 = now_ns(); \
for (uint64_t it = 0; it < (ITERS); it++) { CALL_ZERO; } \
uint64_t t1 = now_ns(); \
tz[t] = (double)(t1 - t0) / (double)(DENOM); \
uint64_t r0 = now_ns(); \
for (uint64_t it = 0; it < (ITERS); it++) { CALL_RUSTC; } \
uint64_t r1 = now_ns(); \
tr[t] = (double)(r1 - r0) / (double)(DENOM); \
} \
printf("ZIPF %s %.4f %.4f -1.0\n", (NAME), median5(tz), median5(tr)); \
} while (0)
#define RUN3_TRIPLE(NAME, CALL_ZERO, CALL_RUSTC, CALL_ZCC, ITERS, DENOM) do { \
double tz[5], tr[5], tc[5]; \
for (uint64_t w = 0; w < ((ITERS) / 16 + 1); w++) { CALL_ZERO; CALL_RUSTC; CALL_ZCC; } \
for (int t = 0; t < 5; t++) { \
uint64_t t0 = now_ns(); \
for (uint64_t it = 0; it < (ITERS); it++) { CALL_ZERO; } \
uint64_t t1 = now_ns(); \
tz[t] = (double)(t1 - t0) / (double)(DENOM); \
uint64_t r0 = now_ns(); \
for (uint64_t it = 0; it < (ITERS); it++) { CALL_RUSTC; } \
uint64_t r1 = now_ns(); \
tr[t] = (double)(r1 - r0) / (double)(DENOM); \
uint64_t c0 = now_ns(); \
for (uint64_t it = 0; it < (ITERS); it++) { CALL_ZCC; } \
uint64_t c1 = now_ns(); \
tc[t] = (double)(c1 - c0) / (double)(DENOM); \
} \
printf("ZIPF %s %.4f %.4f %.4f\n", (NAME), median5(tz), median5(tr), median5(tc)); \
} while (0)
#define RUN3_OPT_ZCC(HAS_C, NAME, CZ, CR, CC, ITERS, DENOM) do { \
if (HAS_C) { RUN3_TRIPLE(NAME, CZ, CR, CC, ITERS, DENOM); } \
else { RUN3_PAIR(NAME, CZ, CR, ITERS, DENOM); } \
} while (0)
"#;
