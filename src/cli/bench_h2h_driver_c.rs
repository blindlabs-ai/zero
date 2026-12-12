//! Generated C `CLOCK_MONOTONIC_RAW` identical-ruler benchmark driver with symmetric
//! `*_batch` invocation across `zero`, `rustc -O3`, and `zero-cc`, plus 7-round interleaved
//! `sgemm_f32` (`64/128/256/512`) vs 1T `scipy_cblas_sgemm` (`F_meas` + `% Peak_meas`).

#![forbid(unsafe_code)]

use std::fmt::Write as _;

/// Builds the C benchmark driver source for `--h2h-bench`.
pub(crate) fn build_c_driver_source(
    has_zcc: bool,
    openblas_path: Option<&str>,
    include_w8: bool,
) -> String {
    let mut s = String::with_capacity(28_672);
    let _ = writeln!(s, "#define HAS_ZCC {}", usize::from(has_zcc));
    let _ = writeln!(s, "#define HAS_W8 {}", usize::from(include_w8));
    match openblas_path {
        Some(p) => {
            let escaped = p.replace('\\', "\\\\").replace('"', "\\\"");
            let _ = writeln!(s, "#define HAS_OPENBLAS 1");
            let _ = writeln!(s, "#define OPENBLAS_LIB_PATH \"{escaped}\"");
        }
        None => {
            let _ = writeln!(s, "#define HAS_OPENBLAS 0");
            let _ = writeln!(s, "#define OPENBLAS_LIB_PATH \"\"");
        }
    }

    s.push_str(
        r#"
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef struct { uint64_t state; uint64_t adv; } RansRet; typedef void (*sgemm_fn_t)(const float *a, const float *b, float *c);
typedef void (*scipy_sgemm_fn_t)( int order, int transa, int transb, int m, int n, int k,
float alpha, const float *a, int lda, const float *b, int ldb, float beta, float *c, int ldc);
typedef void (*scipy_set_threads_fn_t)(int num_threads); /* zero 0D + 0D batch ET_REL symbols */
extern void zero_backward_deque_idx(const uint64_t *a, const uint64_t *b, uint64_t *o);
extern void zero_backward_deque_idx_batch(const uint64_t *a, uint64_t al, const uint64_t *b, uint64_t bl, uint64_t *o, uint64_t ol, uint64_t nb);
extern void zero_byte_cmp_ct(const uint8_t *a, const uint8_t *b, uint8_t *o);
extern void zero_byte_cmp_ct_batch(const uint8_t *a, uint64_t al, const uint8_t *b, uint64_t bl, uint8_t *o, uint64_t ol, uint64_t nb);
extern void zero_idct8_1d_combine(const int64_t *e, const int64_t *o, int32_t *out);
extern void zero_idct8_1d_combine_batch(const int64_t *e, uint64_t el, const int64_t *o, uint64_t ol, int32_t *out, uint64_t outl, uint64_t nb);
extern RansRet zero_rans_refill_branchless(uint32_t next, uint16_t word);
extern void zero_rans_refill_branchless_batch(const uint32_t *nx, uint64_t nxl, const uint16_t *wd, uint64_t wdl, uint32_t *os, uint64_t osl, uint64_t *oa, uint64_t oal, uint64_t n_items);
extern void zero_zcc_paeth_pred8(const int32_t *w, const int32_t *n, const int32_t *nw, int32_t *out);
extern void zero_zcc_paeth_pred8_batch(const int32_t *w, uint64_t wl, const int32_t *n, uint64_t nl, const int32_t *nw, uint64_t nwl, int32_t *out, uint64_t outl, uint64_t nb);
extern void zero_zcc_zigzag_u8_8(const int32_t *err, int32_t *out);
extern void zero_zcc_zigzag_u8_8_batch(const int32_t *err, uint64_t el, int32_t *out, uint64_t outl, uint64_t nb);
extern void zero_wtx_mask_xor8_u32(const uint32_t *src, uint32_t *out, uint32_t mask);
extern void zero_wtx_mask_xor8_u32_batch(const uint32_t *src, uint64_t sl, uint32_t *out, uint64_t ol, uint32_t mask, uint64_t nb);
#if HAS_W8
extern void zero_day_of_year_bits(const uint64_t *rn, uint16_t *out);
extern void zero_day_of_year_bits_batch(const uint64_t *rn, uint64_t rnl, uint16_t *out, uint64_t outl, uint64_t nb);
#endif
extern int64_t zero_cyclic_slice_acc(const int64_t *xs, uint64_t xs_len, uint64_t n); /* zero 1D + 2D ET_REL symbols */
extern int64_t zero_cyclic_slice_acc_1d(const int64_t *xs, uint64_t xs_len, uint64_t n);
extern int32_t zero_slice_acc_i32(const int32_t *xs, uint64_t xs_len, int64_t n);
extern void zero_slice_xor_map_u32(const uint32_t *src, uint32_t *out, int64_t n, uint32_t mask);
extern void zero_u8_theta_map_xor(const uint8_t *lhs, const uint8_t *rhs, uint8_t *out, uint64_t n);
extern void zero_byte_cmp_ct_128(const uint8_t *a, const uint8_t *b, uint8_t *o);
extern void zero_backward_deque_idx_16(const uint64_t *a, const uint64_t *b, uint64_t *o);
extern void zero_wtx_mask_xor_32_u32(const uint32_t *src, uint32_t *out, uint32_t mask);
extern void zero_sgemm_f32_64x64x64(const float *a, const float *b, float *c);
extern void zero_sgemm_f32_128x128x128(const float *a, const float *b, float *c);
extern void zero_sgemm_f32_256x256x256(const float *a, const float *b, float *c);
#if HAS_W8
extern void zero_sgemm_f32_512x512x512(const float *a, const float *b, float *c);
#endif
/* rustc -O3 -C target-cpu=native symbols */ extern void rustc_backward_deque_idx(const uint64_t *a, const uint64_t *b, uint64_t *o);
extern void rustc_backward_deque_idx_batch(const uint64_t *a, const uint64_t *b, uint64_t *o, uint64_t nb);
extern void rustc_byte_cmp_ct(const uint8_t *a, const uint8_t *b, uint8_t *o);
extern void rustc_byte_cmp_ct_batch(const uint8_t *a, const uint8_t *b, uint8_t *o, uint64_t nb);
extern void rustc_idct8_1d_combine(const int64_t *e, const int64_t *o, int32_t *out);
extern void rustc_idct8_1d_combine_batch(const int64_t *e, const int64_t *o, int32_t *out, uint64_t nb);
extern void rustc_rans_refill_branchless(uint32_t next, uint16_t word, uint32_t *os, uint64_t *oa);
extern void rustc_rans_refill_branchless_batch(const uint32_t *nx, const uint16_t *wd, uint32_t *os, uint64_t *oa, uint64_t n_items);
extern void rustc_zcc_paeth_pred8(const int32_t *w, const int32_t *n, const int32_t *nw, int32_t *out);
extern void rustc_zcc_paeth_pred8_batch(const int32_t *w, const int32_t *n, const int32_t *nw, int32_t *out, uint64_t nb);
extern void rustc_zcc_zigzag_u8_8(const int32_t *err, int32_t *out);
extern void rustc_zcc_zigzag_u8_8_batch(const int32_t *err, int32_t *out, uint64_t nb);
extern void rustc_wtx_mask_xor8_u32(const uint32_t *src, uint32_t *out, uint32_t mask);
extern void rustc_wtx_mask_xor8_u32_batch(const uint32_t *src, uint32_t *out, uint32_t mask, uint64_t nb);
#if HAS_W8
extern void rustc_day_of_year_bits(const uint64_t *rn, uint16_t *out);
extern void rustc_day_of_year_bits_batch(const uint64_t *rn, uint16_t *out, uint64_t nb);
#endif
extern int64_t rustc_cyclic_slice_acc8(const int64_t *xs, uint64_t n);
extern int64_t rustc_cyclic_slice_acc_4096(const int64_t *xs, uint64_t n);
extern int32_t rustc_slice_acc_i32_4096(const int32_t *xs, uint64_t n);
extern void rustc_slice_xor_map_u32_4096(const uint32_t *src, uint32_t *out, uint64_t n, uint32_t mask);
extern void rustc_u8_theta_map_xor_4096(const uint8_t *lhs, const uint8_t *rhs, uint8_t *out, uint64_t n);
extern void rustc_byte_cmp_ct_128(const uint8_t *a, const uint8_t *b, uint8_t *o);
extern void rustc_backward_deque_idx_16(const uint64_t *a, const uint64_t *b, uint64_t *o);
extern void rustc_wtx_mask_xor_32_u32(const uint32_t *src, uint32_t *out, uint32_t mask);
extern void rustc_sgemm_ikj_64(const float *a, const float *b, float *c);
extern void rustc_sgemm_ikj_128(const float *a, const float *b, float *c);
extern void rustc_sgemm_ikj_256(const float *a, const float *b, float *c);
#if HAS_W8
extern void rustc_sgemm_ikj_512(const float *a, const float *b, float *c);
#endif
#if HAS_ZCC
extern void zero_cc_backward_deque_idx(const uint64_t *a, const uint64_t *b, uint64_t *o);
extern void zero_cc_backward_deque_idx_batch(const uint64_t *a, const uint64_t *b, uint64_t *o, uint64_t nb);
extern void zero_cc_byte_cmp_ct(const uint8_t *a, const uint8_t *b, uint8_t *o);
extern void zero_cc_byte_cmp_ct_batch(const uint8_t *a, const uint8_t *b, uint8_t *o, uint64_t nb);
extern void zero_cc_idct8_1d_combine(const int64_t *e, const int64_t *o, int32_t *out);
extern void zero_cc_idct8_1d_combine_batch(const int64_t *e, const int64_t *o, int32_t *out, uint64_t nb);
extern void zero_cc_rans_refill_branchless(const uint32_t *n8, const uint16_t *w8, uint32_t *os8, uint64_t *oa8);
extern void zero_cc_rans_refill_branchless_batch(const uint32_t *n8, const uint16_t *w8, uint32_t *os8, uint64_t *oa8, uint64_t nb);
extern void zero_cc_zcc_paeth_pred8(const int32_t *w, const int32_t *n, const int32_t *nw, int32_t *out);
extern void zero_cc_zcc_paeth_pred8_batch(const int32_t *w, const int32_t *n, const int32_t *nw, int32_t *out, uint64_t nb);
extern void zero_cc_zcc_zigzag_u8_8(const int32_t *err, int32_t *out);
extern void zero_cc_zcc_zigzag_u8_8_batch(const int32_t *err, int32_t *out, uint64_t nb);
extern void zero_cc_wtx_mask_xor8_u32(const uint32_t *src, uint32_t *out, const uint32_t *mask_ptr);
extern void zero_cc_wtx_mask_xor8_u32_batch(const uint32_t *src, uint32_t *out, const uint32_t *mask_ptr, uint64_t nb);
#if HAS_W8
extern void zero_cc_day_of_year_bits(const uint64_t *rn, uint16_t *out);
extern void zero_cc_day_of_year_bits_batch(const uint64_t *rn, uint16_t *out, uint64_t nb);
#endif
#endif
static inline uint64_t now_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec; } static int cmp_double(const void *a, const void *b) {
double da = *(const double *)a, db = *(const double *)b; return (da > db) - (da < db); } static double median_n(double *v, int n) {
qsort(v, (size_t)n, sizeof(double), cmp_double); return v[n / 2]; } static double read_cpu_ghz(void) { int cpu = sched_getcpu();
if (cpu < 0) cpu = 0; char path[96]; snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", cpu);
FILE *f = fopen(path, "r"); if (!f && cpu != 0) f = fopen("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", "r");
if (!f) return 0.0; long khz = 0; if (fscanf(f, "%ld", &khz) != 1) khz = 0; fclose(f); return (double)khz / 1e6; }
static void fail_parity(const char *name) { fprintf(stderr, "PARITY_FAIL %s\n", name); exit(2); }
#define DECL_HDR_BUF(TY, NAME, CAP, LEN_VAL) \
static _Alignas(32) uint8_t NAME##_raw[32 + (CAP) * sizeof(TY)]; \
TY *NAME = (TY *)(NAME##_raw + 32); \
*(uint64_t *)(NAME##_raw + 24) = (uint64_t)(LEN_VAL);
#define RUN3_PAIR(NAME, CALL_ZERO, CALL_RUSTC, ITERS, DENOM) do { \
double tz[3], tr[3]; \
CALL_ZERO; CALL_RUSTC; \
for (int t = 0; t < 3; t++) { \
uint64_t t0 = now_ns(); \
for (uint64_t it = 0; it < (ITERS); it++) { CALL_ZERO; } \
uint64_t t1 = now_ns(); \
tz[t] = (double)(t1 - t0) / (double)(DENOM); \
uint64_t r0 = now_ns(); \
for (uint64_t it = 0; it < (ITERS); it++) { CALL_RUSTC; } \
uint64_t r1 = now_ns(); \
tr[t] = (double)(r1 - r0) / (double)(DENOM); \
} \
printf("H2H %s %.4f %.4f -1.0\n", (NAME), median_n(tz, 3), median_n(tr, 3)); \
} while (0)
#define RUN3_TRIPLE(NAME, CALL_ZERO, CALL_RUSTC, CALL_ZCC, ITERS, DENOM) do { \
double tz[3], tr[3], tc[3]; \
CALL_ZERO; CALL_RUSTC; CALL_ZCC; \
for (int t = 0; t < 3; t++) { \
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
printf("H2H %s %.4f %.4f %.4f\n", (NAME), median_n(tz, 3), median_n(tr, 3), median_n(tc, 3)); \
} while (0)
#if HAS_ZCC
#define RUN_0D_BOTH(NAME, K1_Z, K1_R, K1_C, I1, KB_Z, KB_R, KB_C, IB, DENOM_B) do { \
RUN3_TRIPLE("0d_1:" NAME, K1_Z, K1_R, K1_C, I1, I1); \
RUN3_TRIPLE("0d_16k:" NAME, KB_Z, KB_R, KB_C, IB, DENOM_B); \
} while (0)
#else
#define RUN_0D_BOTH(NAME, K1_Z, K1_R, K1_C, I1, KB_Z, KB_R, KB_C, IB, DENOM_B) do { \
RUN3_PAIR("0d_1:" NAME, K1_Z, K1_R, I1, I1); \
RUN3_PAIR("0d_16k:" NAME, KB_Z, KB_R, IB, DENOM_B); \
} while (0)
#endif
static volatile uint64_t g_sink = 0; static void bench_0d(void) { const uint64_t NB = 2048; const uint64_t N = 16384;
const uint64_t ITERS_B = 2000ULL; /* 1. backward_deque_idx */ DECL_HDR_BUF(uint64_t, bd_a, 16384, N)
DECL_HDR_BUF(uint64_t, bd_b, 16384, N) DECL_HDR_BUF(uint64_t, bd_oz, 16384, N) static _Alignas(32) uint64_t bd_or[16384], bd_oc[16384];
for (uint64_t i = 0; i < N; i++) { bd_a[i] = (i * 37 + 10) % 1000000; bd_b[i] = (i * 91 + 500000) % 1000000; }
zero_backward_deque_idx(bd_a, bd_b, bd_oz); rustc_backward_deque_idx(bd_a, bd_b, bd_or);
if (memcmp(bd_oz, bd_or, 64) != 0) fail_parity("backward_deque_idx_1"); zero_backward_deque_idx_batch(bd_a, N, bd_b, N, bd_oz, N, NB);
rustc_backward_deque_idx_batch(bd_a, bd_b, bd_or, NB); if (memcmp(bd_oz, bd_or, N * 8) != 0) fail_parity("backward_deque_idx_batch");
#if HAS_ZCC
zero_cc_backward_deque_idx(bd_a, bd_b, bd_oc); if (memcmp(bd_oz, bd_oc, 64) != 0) fail_parity("backward_deque_idx_zcc");
zero_cc_backward_deque_idx_batch(bd_a, bd_b, bd_oc, NB); if (memcmp(bd_oz, bd_oc, N * 8) != 0) fail_parity("backward_deque_idx_zcc_b");
#endif
RUN_0D_BOTH("backward_deque_idx", zero_backward_deque_idx(bd_a, bd_b, bd_oz), rustc_backward_deque_idx(bd_a, bd_b, bd_or),
zero_cc_backward_deque_idx(bd_a, bd_b, bd_oc), 1000000ULL, zero_backward_deque_idx_batch(bd_a, N, bd_b, N, bd_oz, N, NB),
rustc_backward_deque_idx_batch(bd_a, bd_b, bd_or, NB), zero_cc_backward_deque_idx_batch(bd_a, bd_b, bd_oc, NB), ITERS_B, ITERS_B * NB);
g_sink ^= bd_oz[0]; /* 2. byte_cmp_ct */ DECL_HDR_BUF(uint8_t, bc_a, 16384, N) DECL_HDR_BUF(uint8_t, bc_b, 16384, N)
DECL_HDR_BUF(uint8_t, bc_oz, 16384, N) static _Alignas(32) uint8_t bc_or[16384], bc_oc[16384]; for (uint64_t i = 0; i < N; i++) {
bc_a[i] = (uint8_t)(i * 13); bc_b[i] = (i % 5 == 0) ? bc_a[i] : (uint8_t)(bc_a[i] ^ 1); } zero_byte_cmp_ct(bc_a, bc_b, bc_oz);
rustc_byte_cmp_ct(bc_a, bc_b, bc_or); if (memcmp(bc_oz, bc_or, 8) != 0) fail_parity("byte_cmp_ct_1");
zero_byte_cmp_ct_batch(bc_a, N, bc_b, N, bc_oz, N, NB); rustc_byte_cmp_ct_batch(bc_a, bc_b, bc_or, NB);
if (memcmp(bc_oz, bc_or, N) != 0) fail_parity("byte_cmp_ct_batch");
#if HAS_ZCC
zero_cc_byte_cmp_ct(bc_a, bc_b, bc_oc); if (memcmp(bc_oz, bc_oc, 8) != 0) fail_parity("byte_cmp_ct_zcc");
zero_cc_byte_cmp_ct_batch(bc_a, bc_b, bc_oc, NB); if (memcmp(bc_oz, bc_oc, N) != 0) fail_parity("byte_cmp_ct_zcc_b");
#endif
RUN_0D_BOTH("byte_cmp_ct", zero_byte_cmp_ct(bc_a, bc_b, bc_oz), rustc_byte_cmp_ct(bc_a, bc_b, bc_or),
zero_cc_byte_cmp_ct(bc_a, bc_b, bc_oc), 1000000ULL, zero_byte_cmp_ct_batch(bc_a, N, bc_b, N, bc_oz, N, NB),
rustc_byte_cmp_ct_batch(bc_a, bc_b, bc_or, NB), zero_cc_byte_cmp_ct_batch(bc_a, bc_b, bc_oc, NB), ITERS_B, ITERS_B * NB);
g_sink ^= bc_oz[0]; /* 3. idct8_1d_combine */ DECL_HDR_BUF(int64_t, id_e, 8192, 8192) DECL_HDR_BUF(int64_t, id_o, 8192, 8192)
DECL_HDR_BUF(int32_t, id_oz, 16384, N) static _Alignas(32) int32_t id_or[16384], id_oc[16384]; for (uint64_t i = 0; i < 8192; i++) {
id_e[i] = ((int64_t)((i * 123457ULL) % 100000000ULL) - 50000000LL) * 1000LL;
id_o[i] = ((int64_t)((i * 77773ULL) % 100000000ULL) - 50000000LL) * 1000LL; } zero_idct8_1d_combine(id_e, id_o, id_oz);
rustc_idct8_1d_combine(id_e, id_o, id_or); if (memcmp(id_oz, id_or, 32) != 0) fail_parity("idct8_1d_combine_1");
zero_idct8_1d_combine_batch(id_e, 8192, id_o, 8192, id_oz, N, NB); rustc_idct8_1d_combine_batch(id_e, id_o, id_or, NB);
if (memcmp(id_oz, id_or, N * 4) != 0) fail_parity("idct8_1d_combine_batch");
#if HAS_ZCC
zero_cc_idct8_1d_combine(id_e, id_o, id_oc); if (memcmp(id_oz, id_oc, 32) != 0) fail_parity("idct8_1d_combine_zcc");
zero_cc_idct8_1d_combine_batch(id_e, id_o, id_oc, NB); if (memcmp(id_oz, id_oc, N * 4) != 0) fail_parity("idct8_1d_combine_zcc_b");
#endif
RUN_0D_BOTH("idct8_1d_combine", zero_idct8_1d_combine(id_e, id_o, id_oz), rustc_idct8_1d_combine(id_e, id_o, id_or),
zero_cc_idct8_1d_combine(id_e, id_o, id_oc), 1000000ULL, zero_idct8_1d_combine_batch(id_e, 8192, id_o, 8192, id_oz, N, NB),
rustc_idct8_1d_combine_batch(id_e, id_o, id_or, NB), zero_cc_idct8_1d_combine_batch(id_e, id_o, id_oc, NB), ITERS_B, ITERS_B * NB);
g_sink ^= (uint64_t)(uint32_t)id_oz[0]; /* 4. rans_refill_branchless */ DECL_HDR_BUF(uint32_t, r_nx, 16384, N)
DECL_HDR_BUF(uint16_t, r_wd, 16384, N) DECL_HDR_BUF(uint32_t, r_osz, 16384, N) DECL_HDR_BUF(uint64_t, r_oaz, 16384, N)
static _Alignas(32) uint32_t r_osr[16384], r_osc[16384]; static _Alignas(32) uint64_t r_oar[16384], r_oac[16384];
for (uint64_t i = 0; i < N; i++) { r_nx[i] = (i % 3 == 0) ? (10000u + (uint32_t)i) : (50000u + (uint32_t)i);
r_wd[i] = (uint16_t)(i * 313 + 7); } RansRet rr = zero_rans_refill_branchless(10000u, 0xABCDu); uint32_t rs1 = 0; uint64_t ra1 = 0;
rustc_rans_refill_branchless(10000u, 0xABCDu, &rs1, &ra1);
if ((uint32_t)rr.state != rs1 || rr.adv != ra1) fail_parity("rans_refill_1");
zero_rans_refill_branchless_batch(r_nx, N, r_wd, N, r_osz, N, r_oaz, N, N);
rustc_rans_refill_branchless_batch(r_nx, r_wd, r_osr, r_oar, N);
if (memcmp(r_osz, r_osr, N * 4) != 0 || memcmp(r_oaz, r_oar, N * 8) != 0) fail_parity("rans_refill_batch");
#if HAS_ZCC
zero_cc_rans_refill_branchless(r_nx, r_wd, r_osc, r_oac);
if (memcmp(r_osz, r_osc, 32) != 0 || memcmp(r_oaz, r_oac, 64) != 0) fail_parity("rans_refill_zcc");
zero_cc_rans_refill_branchless_batch(r_nx, r_wd, r_osc, r_oac, NB);
if (memcmp(r_osz, r_osc, N * 4) != 0 || memcmp(r_oaz, r_oac, N * 8) != 0) fail_parity("rans_refill_zcc_b");
#endif
RUN_0D_BOTH("rans_refill_branchless", { RansRet r = zero_rans_refill_branchless(10000u, 0xABCDu); g_sink ^= r.state ^ r.adv; },
{ uint32_t s; uint64_t a; rustc_rans_refill_branchless(10000u, 0xABCDu, &s, &a); g_sink ^= s ^ a; },
{ zero_cc_rans_refill_branchless(r_nx, r_wd, r_osc, r_oac); g_sink ^= r_osc[0]; }, 1000000ULL,
zero_rans_refill_branchless_batch(r_nx, N, r_wd, N, r_osz, N, r_oaz, N, N),
rustc_rans_refill_branchless_batch(r_nx, r_wd, r_osr, r_oar, N),
zero_cc_rans_refill_branchless_batch(r_nx, r_wd, r_osc, r_oac, NB), ITERS_B, ITERS_B * N); g_sink ^= r_osz[0] ^ r_oaz[0];
/* 5. zcc_paeth_pred8 */ DECL_HDR_BUF(int32_t, pw, 16384, N) DECL_HDR_BUF(int32_t, pn, 16384, N) DECL_HDR_BUF(int32_t, pnw, 16384, N)
DECL_HDR_BUF(int32_t, p_oz, 16384, N) static _Alignas(32) int32_t p_or[16384], p_oc[16384]; for (uint64_t i = 0; i < N; i++) {
pw[i] = (int32_t)((i * 29) % 256); pn[i] = (int32_t)((i * 41 + 17) % 256); pnw[i] = (int32_t)((i * 61 + 5) % 256); }
zero_zcc_paeth_pred8(pw, pn, pnw, p_oz); rustc_zcc_paeth_pred8(pw, pn, pnw, p_or);
if (memcmp(p_oz, p_or, 32) != 0) fail_parity("zcc_paeth_pred8_1"); zero_zcc_paeth_pred8_batch(pw, N, pn, N, pnw, N, p_oz, N, NB);
rustc_zcc_paeth_pred8_batch(pw, pn, pnw, p_or, NB); if (memcmp(p_oz, p_or, N * 4) != 0) fail_parity("zcc_paeth_pred8_batch");
#if HAS_ZCC
zero_cc_zcc_paeth_pred8(pw, pn, pnw, p_oc); if (memcmp(p_oz, p_oc, 32) != 0) fail_parity("zcc_paeth_pred8_zcc");
zero_cc_zcc_paeth_pred8_batch(pw, pn, pnw, p_oc, NB); if (memcmp(p_oz, p_oc, N * 4) != 0) fail_parity("zcc_paeth_pred8_zcc_b");
#endif
RUN_0D_BOTH("zcc_paeth_pred8", zero_zcc_paeth_pred8(pw, pn, pnw, p_oz), rustc_zcc_paeth_pred8(pw, pn, pnw, p_or),
zero_cc_zcc_paeth_pred8(pw, pn, pnw, p_oc), 1000000ULL, zero_zcc_paeth_pred8_batch(pw, N, pn, N, pnw, N, p_oz, N, NB),
rustc_zcc_paeth_pred8_batch(pw, pn, pnw, p_or, NB), zero_cc_zcc_paeth_pred8_batch(pw, pn, pnw, p_oc, NB), ITERS_B, ITERS_B * NB);
g_sink ^= (uint64_t)(uint32_t)p_oz[0]; /* 6. zcc_zigzag_u8_8 */ DECL_HDR_BUF(int32_t, ze, 16384, N)
DECL_HDR_BUF(int32_t, z_oz, 16384, N) static _Alignas(32) int32_t z_or[16384], z_oc[16384];
for (uint64_t i = 0; i < N; i++) ze[i] = (int32_t)((i * 17) % 256) - 128; zero_zcc_zigzag_u8_8(ze, z_oz);
rustc_zcc_zigzag_u8_8(ze, z_or); if (memcmp(z_oz, z_or, 32) != 0) fail_parity("zcc_zigzag_u8_8_1");
zero_zcc_zigzag_u8_8_batch(ze, N, z_oz, N, NB); rustc_zcc_zigzag_u8_8_batch(ze, z_or, NB);
if (memcmp(z_oz, z_or, N * 4) != 0) fail_parity("zcc_zigzag_u8_8_batch");
#if HAS_ZCC
zero_cc_zcc_zigzag_u8_8(ze, z_oc); if (memcmp(z_oz, z_oc, 32) != 0) fail_parity("zcc_zigzag_u8_8_zcc");
zero_cc_zcc_zigzag_u8_8_batch(ze, z_oc, NB); if (memcmp(z_oz, z_oc, N * 4) != 0) fail_parity("zcc_zigzag_u8_8_zcc_b");
#endif
RUN_0D_BOTH("zcc_zigzag_u8_8", zero_zcc_zigzag_u8_8(ze, z_oz), rustc_zcc_zigzag_u8_8(ze, z_or),
zero_cc_zcc_zigzag_u8_8(ze, z_oc), 1000000ULL, zero_zcc_zigzag_u8_8_batch(ze, N, z_oz, N, NB),
rustc_zcc_zigzag_u8_8_batch(ze, z_or, NB), zero_cc_zcc_zigzag_u8_8_batch(ze, z_oc, NB), ITERS_B, ITERS_B * NB);
g_sink ^= (uint64_t)(uint32_t)z_oz[0]; /* 7. wtx_mask_xor8_u32 */ DECL_HDR_BUF(uint32_t, w_in, 16384, N)
DECL_HDR_BUF(uint32_t, w_oz, 16384, N) static _Alignas(32) uint32_t w_or[16384], w_oc[16384], w_mb[2048]; uint32_t wmask = 0xA5A55A5Au;
for (uint64_t i = 0; i < N; i++) w_in[i] = (uint32_t)i * 0x9E3779B9u; for (uint64_t i = 0; i < NB; i++) w_mb[i] = wmask;
zero_wtx_mask_xor8_u32(w_in, w_oz, wmask); rustc_wtx_mask_xor8_u32(w_in, w_or, wmask);
if (memcmp(w_oz, w_or, 32) != 0) fail_parity("wtx_mask_xor8_u32_1"); zero_wtx_mask_xor8_u32_batch(w_in, N, w_oz, N, wmask, NB);
rustc_wtx_mask_xor8_u32_batch(w_in, w_or, wmask, NB); if (memcmp(w_oz, w_or, N * 4) != 0) fail_parity("wtx_mask_xor8_u32_batch");
#if HAS_ZCC
zero_cc_wtx_mask_xor8_u32(w_in, w_oc, &wmask); if (memcmp(w_oz, w_oc, 32) != 0) fail_parity("wtx_mask_xor8_u32_zcc");
zero_cc_wtx_mask_xor8_u32_batch(w_in, w_oc, w_mb, NB); if (memcmp(w_oz, w_oc, N * 4) != 0) fail_parity("wtx_mask_xor8_u32_zcc_b");
#endif
RUN_0D_BOTH("wtx_mask_xor8_u32", zero_wtx_mask_xor8_u32(w_in, w_oz, wmask), rustc_wtx_mask_xor8_u32(w_in, w_or, wmask),
zero_cc_wtx_mask_xor8_u32(w_in, w_oc, &wmask), 1000000ULL, zero_wtx_mask_xor8_u32_batch(w_in, N, w_oz, N, wmask, NB),
rustc_wtx_mask_xor8_u32_batch(w_in, w_or, wmask, NB), zero_cc_wtx_mask_xor8_u32_batch(w_in, w_oc, w_mb, NB), ITERS_B, ITERS_B * NB);
g_sink ^= w_oz[0];
#if HAS_W8
/* 8. day_of_year_bits */ DECL_HDR_BUF(uint64_t, doy_in, 16384, N) DECL_HDR_BUF(uint16_t, doy_oz, 16384, N)
static _Alignas(32) uint16_t doy_or[16384], doy_oc[16384]; for (uint64_t i = 0; i < N; i++) doy_in[i] = i * 0x0123456789ABCDEFULL;
zero_day_of_year_bits(doy_in, doy_oz); rustc_day_of_year_bits(doy_in, doy_or);
if (memcmp(doy_oz, doy_or, 16) != 0) fail_parity("day_of_year_bits_1"); zero_day_of_year_bits_batch(doy_in, N, doy_oz, N, NB);
rustc_day_of_year_bits_batch(doy_in, doy_or, NB); if (memcmp(doy_oz, doy_or, N * 2) != 0) fail_parity("day_of_year_bits_batch");
#if HAS_ZCC
zero_cc_day_of_year_bits(doy_in, doy_oc); if (memcmp(doy_oz, doy_oc, 16) != 0) fail_parity("day_of_year_bits_zcc");
zero_cc_day_of_year_bits_batch(doy_in, doy_oc, NB); if (memcmp(doy_oz, doy_oc, N * 2) != 0) fail_parity("day_of_year_bits_zcc_b");
#endif
RUN_0D_BOTH("day_of_year_bits", zero_day_of_year_bits(doy_in, doy_oz), rustc_day_of_year_bits(doy_in, doy_or),
zero_cc_day_of_year_bits(doy_in, doy_oc), 1000000ULL, zero_day_of_year_bits_batch(doy_in, N, doy_oz, N, NB),
rustc_day_of_year_bits_batch(doy_in, doy_or, NB), zero_cc_day_of_year_bits_batch(doy_in, doy_oc, NB), ITERS_B, ITERS_B * NB);
g_sink ^= doy_oz[0];
#endif
/* 9. cyclic_slice_acc (N=8 0D & symmetric 256-call 0D_16K) */
_Alignas(32) int64_t cyc8_raw[12] = {0, 0, 0, 8, 10, -4, 7, 100, -25, 13, 0, -9}; int64_t *cyc8 = &cyc8_raw[4];
if (zero_cyclic_slice_acc(cyc8, 8, 8) != rustc_cyclic_slice_acc8(cyc8, 8)) fail_parity("cyclic_slice_acc_0d");
_Alignas(32) int64_t cyc8_b_raw[256 * 12]; for (int b = 0; b < 256; b++) { cyc8_b_raw[b * 12 + 3] = 8;
memcpy(&cyc8_b_raw[b * 12 + 4], cyc8, 64); } RUN3_PAIR("0d_1:cyclic_slice_acc", g_sink ^= (uint64_t)zero_cyclic_slice_acc(cyc8, 8, 8),
g_sink ^= (uint64_t)rustc_cyclic_slice_acc8(cyc8, 8), 500000ULL, 500000ULL); RUN3_PAIR("0d_16k:cyclic_slice_acc",
for (int b = 0; b < 256; b++) g_sink ^= (uint64_t)zero_cyclic_slice_acc(&cyc8_b_raw[b * 12 + 4], 8, 8),
for (int b = 0; b < 256; b++) g_sink ^= (uint64_t)rustc_cyclic_slice_acc8(&cyc8_b_raw[b * 12 + 4], 8), 2048ULL, 2048ULL * 256ULL); }
static void bench_1d(void) { DECL_HDR_BUF(int64_t, xs64, 4096, 4096) DECL_HDR_BUF(int32_t, xs32, 4096, 4096)
DECL_HDR_BUF(uint32_t, usrc, 4096, 4096) DECL_HDR_BUF(uint32_t, uoz, 4096, 4096) static _Alignas(32) uint32_t uor[4096];
static _Alignas(32) uint8_t u8l[4096], u8r[4096], u8oz[4096], u8or[4096]; for (int i = 0; i < 4096; i++) {
xs64[i] = ((int64_t)i * 17 ^ 0x55) - 19; xs32[i] = ((int32_t)i * 13 ^ 0x2B) - 7; usrc[i] = (uint32_t)i * 0x9E3779B9u ^ 0xA5A55A5Au;
u8l[i] = (uint8_t)((i * 29 + 3) & 0xFF); u8r[i] = (uint8_t)((i * 17 + 11) & 0xFF); }
if (zero_cyclic_slice_acc_1d(xs64, 4096, 4096) != rustc_cyclic_slice_acc_4096(xs64, 4096)) fail_parity("1d_cyclic_slice_acc");
if (zero_slice_acc_i32(xs32, 4096, 4096) != rustc_slice_acc_i32_4096(xs32, 4096)) fail_parity("1d_slice_acc_i32");
zero_slice_xor_map_u32(usrc, uoz, 4096, 0xA5A55A5Au); rustc_slice_xor_map_u32_4096(usrc, uor, 4096, 0xA5A55A5Au);
if (memcmp(uoz, uor, 4096 * sizeof(uint32_t)) != 0) fail_parity("1d_slice_xor_map_u32"); zero_u8_theta_map_xor(u8l, u8r, u8oz, 4096);
rustc_u8_theta_map_xor_4096(u8l, u8r, u8or, 4096); if (memcmp(u8oz, u8or, 4096) != 0) fail_parity("1d_u8_theta_map_xor");
RUN3_PAIR("1d:cyclic_slice_acc_4096", g_sink ^= (uint64_t)zero_cyclic_slice_acc_1d(xs64, 4096, 4096),
g_sink ^= (uint64_t)rustc_cyclic_slice_acc_4096(xs64, 4096), 20000ULL, 20000ULL); RUN3_PAIR("1d:slice_acc_i32_4096",
g_sink ^= (uint64_t)(uint32_t)zero_slice_acc_i32(xs32, 4096, 4096),
g_sink ^= (uint64_t)(uint32_t)rustc_slice_acc_i32_4096(xs32, 4096), 20000ULL, 20000ULL); RUN3_PAIR("1d:slice_xor_map_u32_4096",
zero_slice_xor_map_u32(usrc, uoz, 4096, 0xA5A55A5Au), rustc_slice_xor_map_u32_4096(usrc, uor, 4096, 0xA5A55A5Au), 20000ULL, 20000ULL);
RUN3_PAIR("1d:u8_theta_map_xor_4096", zero_u8_theta_map_xor(u8l, u8r, u8oz, 4096),
rustc_u8_theta_map_xor_4096(u8l, u8r, u8or, 4096), 20000ULL, 20000ULL); uint8_t b128_l[128], b128_r[128], b128_oz[128], b128_or[128];
for (int i = 0; i < 128; i++) { b128_l[i] = (uint8_t)((i * 13 + 5) & 0xFF); b128_r[i] = (i % 3 == 0) ? b128_l[i] : (uint8_t)(i * 7 + 1); }
zero_byte_cmp_ct_128(b128_l, b128_r, b128_oz); rustc_byte_cmp_ct_128(b128_l, b128_r, b128_or);
if (memcmp(b128_oz, b128_or, 128) != 0) fail_parity("1d_byte_cmp_ct_128"); RUN3_PAIR("1d_batch:byte_cmp_ct_128",
zero_byte_cmp_ct_128(b128_l, b128_r, b128_oz), rustc_byte_cmp_ct_128(b128_l, b128_r, b128_or), 500000ULL, 500000ULL);
uint64_t bd16_a[16], bd16_b[16], bd16_oz[16], bd16_or[16];
for (int i = 0; i < 16; i++) { bd16_a[i] = 100ULL + (uint64_t)i * 37ULL; bd16_b[i] = 500ULL + (uint64_t)(i % 5) * 19ULL; }
zero_backward_deque_idx_16(bd16_a, bd16_b, bd16_oz); rustc_backward_deque_idx_16(bd16_a, bd16_b, bd16_or);
if (memcmp(bd16_oz, bd16_or, sizeof(bd16_oz)) != 0) fail_parity("1d_backward_deque_idx_16");
RUN3_PAIR("1d_batch:backward_deque_idx_16", zero_backward_deque_idx_16(bd16_a, bd16_b, bd16_oz),
rustc_backward_deque_idx_16(bd16_a, bd16_b, bd16_or), 500000ULL, 500000ULL); uint32_t w32_s[32], w32_oz[32], w32_or[32];
for (int i = 0; i < 32; i++) w32_s[i] = 0x10203040u + (uint32_t)i * 0x01010007u; zero_wtx_mask_xor_32_u32(w32_s, w32_oz, 0xA5A55A5Au);
rustc_wtx_mask_xor_32_u32(w32_s, w32_or, 0xA5A55A5Au);
if (memcmp(w32_oz, w32_or, sizeof(w32_oz)) != 0) fail_parity("1d_wtx_mask_xor_32_u32"); RUN3_PAIR("1d_batch:wtx_mask_xor_32_u32",
zero_wtx_mask_xor_32_u32(w32_s, w32_oz, 0xA5A55A5Au), rustc_wtx_mask_xor_32_u32(w32_s, w32_or, 0xA5A55A5Au), 500000ULL, 500000ULL); }
static void bench_sgemm_dim( int dim, int z_iters, int r_iters, const char *key, sgemm_fn_t zfn, sgemm_fn_t rfn, scipy_sgemm_fn_t obfn
) { size_t elems = (size_t)dim * (size_t)dim; float *A = aligned_alloc(64, elems * sizeof(float));
float *B = aligned_alloc(64, elems * sizeof(float)); float *Cz = aligned_alloc(64, elems * sizeof(float));
float *Cr = aligned_alloc(64, elems * sizeof(float)); float *Co = aligned_alloc(64, elems * sizeof(float));
if (!A || !B || !Cz || !Cr || !Co) fail_parity("sgemm_oom"); for (size_t p = 0; p < elems; p++) {
A[p] = ((float)((p * 7) % 19) - 9.0f) * 0.125f; B[p] = ((float)((p * 11) % 17) - 8.0f) * 0.125f; }
memset(Cz, 0, elems * sizeof(float)); memset(Cr, 0, elems * sizeof(float)); memset(Co, 0, elems * sizeof(float)); zfn(A, B, Cz);
rfn(A, B, Cr); float max_err = 0.0f; for (size_t i = 0; i < elems; i++) { float er = fabsf(Cz[i] - Cr[i]);
if (er > max_err) max_err = er; if (er > 1e-4f) fail_parity(key); } if (obfn) {
obfn(101, 111, 111, dim, dim, dim, 1.0f, A, dim, B, dim, 0.0f, Co, dim); for (size_t i = 0; i < elems; i++) {
float eo = fabsf(Cz[i] - Co[i]); if (eo > max_err) max_err = eo; if (eo > 1e-4f) fail_parity(key); } } for (int w = 0; w < 4; w++) {
zfn(A, B, Cz); if (obfn) obfn(101, 111, 111, dim, dim, dim, 1.0f, A, dim, B, dim, 0.0f, Co, dim); } rfn(A, B, Cr);
double tz[7], to[7], tr[3], f_sum = 0.0; for (int r = 0; r < 7; r++) { if (r % 2 == 0) { uint64_t t0 = now_ns();
for (int it = 0; it < z_iters; it++) zfn(A, B, Cz); uint64_t t1 = now_ns(); tz[r] = (double)(t1 - t0) / (double)z_iters;
f_sum += read_cpu_ghz(); if (obfn) { uint64_t o0 = now_ns(); for (int it = 0; it < z_iters; it++)
obfn(101, 111, 111, dim, dim, dim, 1.0f, A, dim, B, dim, 0.0f, Co, dim); uint64_t o1 = now_ns();
to[r] = (double)(o1 - o0) / (double)z_iters; } else { to[r] = -1.0; } } else { if (obfn) { uint64_t o0 = now_ns();
for (int it = 0; it < z_iters; it++) obfn(101, 111, 111, dim, dim, dim, 1.0f, A, dim, B, dim, 0.0f, Co, dim); uint64_t o1 = now_ns();
to[r] = (double)(o1 - o0) / (double)z_iters; } else { to[r] = -1.0; } uint64_t t0 = now_ns();
for (int it = 0; it < z_iters; it++) zfn(A, B, Cz); uint64_t t1 = now_ns(); tz[r] = (double)(t1 - t0) / (double)z_iters;
f_sum += read_cpu_ghz(); } } for (int t = 0; t < 3; t++) { uint64_t r0 = now_ns(); for (int it = 0; it < r_iters; it++) rfn(A, B, Cr);
uint64_t r1 = now_ns(); tr[t] = (double)(r1 - r0) / (double)r_iters; } qsort(tz, 7, sizeof(double), cmp_double);
qsort(to, 7, sizeof(double), cmp_double); double z_med = tz[3], z_best = tz[0];
double o_med = obfn ? to[3] : -1.0, o_best = obfn ? to[0] : -1.0; double r_med = median_n(tr, 3); double f_meas = f_sum / 7.0;
printf("H2H %s %.4f %.4f -1.0\n", key, z_med, r_med); printf("H2H2D %s %.4f %.4f %.4f %.4f %.4f %.4f %.6e\n",
key, z_med, z_best, r_med, o_med, o_best, f_meas, (double)max_err); free(A); free(B); free(Cz); free(Cr); free(Co); }
static void bench_2d(void) { scipy_sgemm_fn_t obfn = NULL;
#if HAS_OPENBLAS
void *dl = dlopen(OPENBLAS_LIB_PATH, RTLD_NOW); if (dl) {
scipy_set_threads_fn_t set_th = (scipy_set_threads_fn_t)dlsym(dl, "scipy_openblas_set_num_threads"); if (set_th) set_th(1);
obfn = (scipy_sgemm_fn_t)dlsym(dl, "scipy_cblas_sgemm"); }
#endif
bench_sgemm_dim(64, 20000, 2000, "2d:sgemm_f32_64x64x64", zero_sgemm_f32_64x64x64, rustc_sgemm_ikj_64, obfn);
bench_sgemm_dim(128, 4000, 400, "2d:sgemm_f32_128x128x128", zero_sgemm_f32_128x128x128, rustc_sgemm_ikj_128, obfn);
bench_sgemm_dim(256, 600, 60, "2d:sgemm_f32_256x256x256", zero_sgemm_f32_256x256x256, rustc_sgemm_ikj_256, obfn);
#if HAS_W8
bench_sgemm_dim(512, 80, 10, "2d:sgemm_f32_512x512x512", zero_sgemm_f32_512x512x512, rustc_sgemm_ikj_512, obfn);
#endif
} int main(void) { bench_0d(); bench_1d(); bench_2d(); if (g_sink == 0x123456789ABCDEF0ULL) putchar('\0'); return 0; }
"#,
    );
    s
}
