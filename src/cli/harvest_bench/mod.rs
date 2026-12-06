//! Stratified `100+` Real-Crate Kernel Harvester & Symmetric `call reg` Benchmark.

#![forbid(unsafe_code)]

pub mod cli;
pub mod harness;
pub mod select;
pub mod taxonomy;
pub mod types;

pub use cli::{HarvestCliAction, run_harvest_cli_action, try_parse_harvest_cli};
pub use harness::{
    ExecutedKernelMetrics, compile_and_run_symmetric_harness, emit_symmetric_call_reg_driver,
};
pub use select::{
    ExclusionMembrane, canonical_spellings, harvest_stratified_kernels, normalize_crate_stem,
};
pub use taxonomy::{
    classify_kernel_gap, disassemble_symbol_stats, format_harvest_report,
    summarize_failure_taxonomy,
};
pub use types::{
    DEFAULT_EXCLUSIONS_TXT_PATH, DEFAULT_HOLDOUT_SHA256_PATH, FailureClass, HarvestBenchConfig,
    HarvestReport, HarvestRow, HarvestSelectionResult, HarvestedKernel, Stratum,
};

use crate::cli::bench_h2h::TempDirGuard;
use crate::cli::offload_tier::compile_and_classify_native_elf;
use crate::cli::scorecard::winsor::{
    DEFAULT_WINSOR_CAP, min_and_p10_ratio, raw_geomean, winsorized_geomean,
};
use crate::fe::parse_rust_kernel;

pub(super) const C_PREAMBLE: &str = r#"#define _GNU_SOURCE
#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
extern void *__real_malloc(size_t s); extern void *__real_calloc(size_t n, size_t s); extern void *__real_realloc(void *p, size_t s);
static _Atomic int g_alloc_armed = 0; static _Atomic size_t g_alloc_bytes = 0;
void *__wrap_malloc(size_t s) { if (atomic_load_explicit(&g_alloc_armed, memory_order_relaxed)) atomic_fetch_add_explicit(&g_alloc_bytes, s, memory_order_relaxed); return __real_malloc(s); }
void *__wrap_calloc(size_t n, size_t s) { if (atomic_load_explicit(&g_alloc_armed, memory_order_relaxed)) atomic_fetch_add_explicit(&g_alloc_bytes, n * s, memory_order_relaxed); return __real_calloc(n, s); }
void *__wrap_realloc(void *p, size_t s) { if (atomic_load_explicit(&g_alloc_armed, memory_order_relaxed)) atomic_fetch_add_explicit(&g_alloc_bytes, s, memory_order_relaxed); return __real_realloc(p, s); }
static inline uint64_t now_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC_RAW, &ts); return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec; }
static inline uint64_t splitmix64(uint64_t *x) { uint64_t z = (*x += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
static int cmp_d(const void *a, const void *b) { double da = *(const double *)a, db = *(const double *)b; return (da > db) - (da < db); }
static double median7(double *v) { qsort(v, 7, sizeof(double), cmp_d); return v[3]; }
static inline uint32_t f32_b(float v) { uint32_t u = 0; memcpy(&u, &v, 4); return u; }
static inline float b_f32(uint32_t u) { float v = 0.0f; memcpy(&v, &u, 4); return v; }
static inline int f32_ok(float a, float b) { uint32_t ba = f32_b(a), bb = f32_b(b); return ba == bb || (isnan(a) && isnan(b) && (ba & 0x7fc00000U) == 0x7fc00000U && (bb & 0x7fc00000U) == 0x7fc00000U); }
static const uint64_t EDGE_U64[] = { 0ULL, 1ULL, UINT64_MAX, (uint64_t)INT64_MIN, (uint64_t)INT64_MAX, 7ULL, 8ULL, 15ULL, 16ULL, 31ULL, 32ULL, 33ULL, 63ULL, 64ULL, 65ULL, 255ULL, 256ULL, 257ULL, 1024ULL };
static const uint32_t EDGE_F32[] = { 0U, 0x80000000U, 1U, 0x00400000U, 0x3f800000U, 0xbf800000U, 0x7f7fffffU, 0x7f800000U, 0xff800000U, 0x7fc00000U };
static const size_t EDGE_LEN[] = { 0, 1, 7, 8, 15, 16, 31, 32, 33, 255, 257, 1024 };
static volatile uint64_t g_sink = 0;
__attribute__((noinline)) static uint64_t probe_id(uint64_t x) { return x ^ 0x9E3779B97F4A7C15ULL; }
typedef uint64_t (*fn_probe_t)(uint64_t);
"#;

pub(super) fn parse_orig_sig_types(src: &str) -> (Vec<String>, String) {
    let Some(open) = src.find('(') else {
        return (Vec::new(), String::new());
    };
    let rest = &src[open + 1..];
    let (mut depth, mut close) = (1usize, None);
    for (i, ch) in rest.char_indices() {
        depth = match ch {
            '(' => depth + 1,
            ')' => depth - 1,
            _ => depth,
        };
        if depth == 0 {
            close = Some(i);
            break;
        }
    }
    let Some(ci) = close else {
        return (Vec::new(), String::new());
    };
    let after = &rest[ci + 1..];
    let ret = after.find("->").map_or_else(String::new, |a| {
        after[a + 2..after.find('{').unwrap_or(after.len())]
            .trim()
            .to_owned()
    });
    let (mut tys, mut cur, mut brk, mut par) = (Vec::new(), String::new(), 0usize, 0usize);
    for ch in rest[..ci].chars() {
        match ch {
            '[' => {
                brk += 1;
                cur.push(ch);
            }
            ']' => {
                brk = brk.saturating_sub(1);
                cur.push(ch);
            }
            '(' => {
                par += 1;
                cur.push(ch);
            }
            ')' => {
                par = par.saturating_sub(1);
                cur.push(ch);
            }
            ',' if brk == 0 && par == 0 => {
                if let Some((_, t)) = cur.split_once(':') {
                    tys.push(t.trim().to_owned());
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    if let Some((_, t)) = cur.split_once(':') {
        tys.push(t.trim().to_owned());
    }
    (tys, ret)
}

/// Runs the `--self-check` counterfactual probe over symmetric `call reg` dispatch.
/// When `inject_1bit_mutation` is `true`, flips 1 bit and MUST fail closed with `Err`.
pub fn run_harvest_self_check(seed: u64, inject_1bit_mutation: bool) -> Result<(), String> {
    let src_s = "pub fn self_check_mix(x: u64, y: u64) -> u64 { let t = x ^ y.wrapping_mul(3); (t << 7) | (t >> 57) }";
    let mut func_s = parse_rust_kernel(src_s).map_err(|e| format!("self-check parse: {e}"))?;
    func_s.name = "h000_self_check_mix".to_owned();
    let (bundle, _, assess) = compile_and_classify_native_elf(&func_s)?;
    let kernel = HarvestedKernel {
        id: "h000_self_check_mix".to_owned(),
        crate_name: "self_check".to_owned(),
        crate_rank: 0,
        fn_name: "self_check_mix".to_owned(),
        source_file: "<self_check>".to_owned(),
        line: 1,
        consts_source: String::new(),
        fn_source: src_s.to_owned(),
        stratum: Stratum::SmallScalar,
        structural_hash: 0x5E1F_C4EC_4000_0001u64,
        direct_insns: assess.direct_insns,
        has_theta: false,
        has_simd: false,
        hot_spills: bundle.opt.reg_map.hot_spills,
        moves: bundle
            .opt
            .reg_map
            .loop_back_edges
            .values()
            .map(Vec::len)
            .sum(),
        candidates_evaluated: 1,
        func: func_s,
        lowered: bundle.lowered,
    };
    let pid = std::process::id();
    let work_dir = std::env::temp_dir().join(format!(
        "zero_harv_sc_{pid}_{}",
        usize::from(inject_1bit_mutation)
    ));
    let _guard = TempDirGuard(work_dir.clone());
    compile_and_run_symmetric_harness(&[kernel], seed, &work_dir, inject_1bit_mutation).map(|_| ())
}

/// Evaluates hard gates and builds a `HarvestReport` from selected kernels and measured metrics.
#[must_use]
pub fn build_harvest_report(
    cfg: &HarvestBenchConfig,
    sel: &HarvestSelectionResult,
    overhead_delta_ns: f64,
    metrics: &[ExecutedKernelMetrics],
    self_check_passed: bool,
) -> HarvestReport {
    let mut rows = Vec::with_capacity(sel.kernels.len());
    let (mut s_ratios, mut m_ratios, mut l_ratios, mut all_ratios) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut total_alloc_bytes = 0usize;
    let mut total_parity_failures = 0usize;

    for (k, m) in sel.kernels.iter().zip(metrics.iter()) {
        let speedup = m.rustc_ns / m.zero_ns.max(1e-6);
        let failure_class =
            classify_kernel_gap(k, speedup, m.zero_insns, m.rustc_insns, m.rustc_has_ymm);
        total_alloc_bytes = total_alloc_bytes.saturating_add(m.alloc_bytes);
        total_parity_failures = total_parity_failures.saturating_add(m.parity_failures);
        all_ratios.push(speedup);
        match k.stratum {
            Stratum::SmallScalar => s_ratios.push(speedup),
            Stratum::MediumBranch => m_ratios.push(speedup),
            Stratum::LoopSimd => l_ratios.push(speedup),
        }
        rows.push(HarvestRow {
            id: k.id.clone(),
            crate_name: k.crate_name.clone(),
            fn_name: k.fn_name.clone(),
            stratum: k.stratum,
            zero_ns: m.zero_ns,
            rustc_ns: m.rustc_ns,
            speedup,
            zero_insns: m.zero_insns,
            rustc_insns: m.rustc_insns,
            rustc_has_ymm: m.rustc_has_ymm,
            alloc_bytes: m.alloc_bytes,
            parity_failures: m.parity_failures,
            failure_class,
        });
    }

    let (min_s_speedup, _) = min_and_p10_ratio(&s_ratios);
    let geomean_s = raw_geomean(&s_ratios);
    let geomean_m = raw_geomean(&m_ratios);
    let geomean_l = raw_geomean(&l_ratios);
    let raw_geomean_all = raw_geomean(&all_ratios);
    let winsorized_geomean_all = winsorized_geomean(&all_ratios, DEFAULT_WINSOR_CAP);
    let (min_all_speedup, p10_all_speedup) = min_and_p10_ratio(&all_ratios);
    let total_kernels = rows.len();

    let mut failure_reasons = Vec::new();
    if sel.count_s < cfg.min_s {
        failure_reasons.push(format!("count_s={} < min_s={}", sel.count_s, cfg.min_s));
    }
    if sel.count_m < cfg.min_m {
        failure_reasons.push(format!("count_m={} < min_m={}", sel.count_m, cfg.min_m));
    }
    if sel.count_l < cfg.min_l {
        failure_reasons.push(format!("count_l={} < min_l={}", sel.count_l, cfg.min_l));
    }
    if total_kernels < cfg.min_total {
        failure_reasons.push(format!(
            "total_kernels={total_kernels} < min_total={}",
            cfg.min_total
        ));
    }
    if total_parity_failures > 0 {
        failure_reasons.push(format!("parity_failures={total_parity_failures}"));
    }
    if total_alloc_bytes > 0 {
        failure_reasons.push(format!("alloc_bytes={total_alloc_bytes}"));
    }
    if !s_ratios.is_empty() && min_s_speedup < 0.99 {
        failure_reasons.push(format!("min_s_speedup={min_s_speedup:.4} < 0.99"));
    }
    if !l_ratios.is_empty() && geomean_l < 1.15 {
        failure_reasons.push(format!("geomean_l={geomean_l:.4} < 1.15"));
    }
    if !self_check_passed {
        failure_reasons.push("self_check_failed".to_owned());
    }

    let gate_pass = failure_reasons.is_empty();
    HarvestReport {
        corpus_dir: cfg.corpus_dir.display().to_string(),
        seed: cfg.seed,
        total_crates_scanned: sel.total_crates_scanned,
        excluded_e987_skipped: sel.excluded_e987_skipped,
        frontend_lowering_gaps: sel.frontend_lowering_gaps,
        duplicates_deduped: sel.duplicates_deduped,
        count_s: sel.count_s,
        count_m: sel.count_m,
        count_l: sel.count_l,
        total_kernels,
        min_s_speedup,
        geomean_s,
        geomean_m,
        geomean_l,
        raw_geomean_all,
        winsorized_geomean_all,
        min_all_speedup,
        p10_all_speedup,
        total_alloc_bytes,
        total_parity_failures,
        call_reg_overhead_delta_ns: overhead_delta_ns,
        self_check_passed,
        gate_pass,
        failure_reasons,
        rows,
    }
}

/// Runs the full stratified corpus harvest, symmetric `call reg` harness, and gate check.
pub fn run_harvest_bench(cfg: &HarvestBenchConfig) -> Result<HarvestReport, String> {
    let mut self_check_passed = true;
    if cfg.self_check {
        run_harvest_self_check(cfg.seed, false)?;
        if run_harvest_self_check(cfg.seed, true).is_ok() {
            self_check_passed = false;
        }
    }
    let sel = harvest_stratified_kernels(cfg)?;
    if sel.kernels.is_empty() {
        return Err(format!(
            "no harvestable pure kernels found under {}",
            cfg.corpus_dir.display()
        ));
    }
    let work_dir = cfg
        .out_dir
        .join(format!("run_{}_{}", std::process::id(), cfg.seed));
    let _guard = TempDirGuard(work_dir.clone());
    let (overhead_delta_ns, metrics) =
        compile_and_run_symmetric_harness(&sel.kernels, cfg.seed, &work_dir, false)?;
    Ok(build_harvest_report(
        cfg,
        &sel,
        overhead_delta_ns,
        &metrics,
        self_check_passed,
    ))
}
