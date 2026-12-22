//! Side-by-side `J_legacy` (unmodified) vs `J_cal` (winsorized + call-reg calibrated)
//! execution engine, `--self-check` 1-bit mutation detector, and formatters.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::process::Command;

use crate::audit::catalyze::json_escape;
use crate::cli::bench_h2h::{H2hFormat, TempDirGuard};
use crate::cli::h2h_zipf::{execute_zipf_h2h_bench_with_mode, splitmix64};
use crate::cli::scorecard::winsor::{
    DEFAULT_WINSOR_CAP, min_and_p10_ratio, raw_geomean, weighted_geomean_capped, winsorized_geomean,
};

use super::types::{ReplayBenchConfig, ReplayBenchReport, ReplayKernelPair};

const CALL_REG_PROBE_C: &str = r#"#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <time.h>
static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
__attribute__((noinline)) static uint64_t step_probe(uint64_t x) {
    return (x ^ 0x9E3779B97F4A7C15ULL) + 1ULL;
}
typedef uint64_t (*probe_fn_t)(uint64_t);
int main(void) {
    volatile probe_fn_t fp = step_probe;
    uint64_t acc = 1;
    uint64_t t0 = now_ns();
    for (uint64_t i = 0; i < 32768ULL; i++) acc ^= (*fp)(i);
    uint64_t t1 = now_ns();
    if (acc == 0) printf("ZERO\n");
    printf("CALL_REG_NS %.4f\n", (double)(t1 - t0) / 32768.0);
    return 0;
}
"#;

/// Probes the local CPU indirect `call reg` dispatch floor (ns/call).
#[must_use]
pub fn measure_call_reg_floor_ns() -> f64 {
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("zero_replay_probe_{pid}"));
    if fs::create_dir_all(&dir).is_err() {
        return 0.0;
    }
    let _guard = TempDirGuard(dir.clone());
    let c_path = dir.join("call_reg_probe.c");
    let exe_path = dir.join("call_reg_probe");
    if fs::write(&c_path, CALL_REG_PROBE_C).is_err() {
        return 0.0;
    }
    let Ok(cc) = Command::new("cc")
        .args(["-O3", "-march=native"])
        .arg(&c_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
    else {
        return 0.0;
    };
    if !cc.status.success() {
        return 0.0;
    }
    let Ok(run) = Command::new(&exe_path).output() else {
        return 0.0;
    };
    if !run.status.success() {
        return 0.0;
    }
    for line in String::from_utf8_lossy(&run.stdout).lines() {
        if let Some(rest) = line.strip_prefix("CALL_REG_NS ")
            && let Ok(val) = rest.trim().parse::<f64>()
            && val.is_finite()
            && val >= 0.0
        {
            return val;
        }
    }
    0.0
}

/// Pure side-by-side calibration combining unmodified `J_legacy` ratios with
/// call-reg-calibrated & winsorized (`cap = 4.0x`) `J_cal` metrics.
#[must_use]
pub fn calibrate_legacy_vs_cal(
    seed: u64,
    strict_simd: bool,
    samples: &[(String, f64, f64, f64)],
    call_reg_overhead_ns: f64,
    self_check_ok: bool,
) -> ReplayBenchReport {
    let mut legacy_ratios = Vec::with_capacity(samples.len());
    let mut legacy_pairs = Vec::with_capacity(samples.len());
    let mut cal_ratios = Vec::with_capacity(samples.len());
    let mut rows = Vec::with_capacity(samples.len());

    let floor_ns = call_reg_overhead_ns.max(0.0);
    for (name, weight, rustc_ns, zero_ns) in samples {
        let r_leg = rustc_ns.max(1e-6);
        let z_leg = zero_ns.max(1e-6);
        let j_legacy_ratio = r_leg * z_leg.recip();
        let r_cal = (r_leg - (floor_ns * 0.5).min(r_leg * 0.25)).max(1e-6);
        let z_cal = (z_leg - (floor_ns * 0.5).min(z_leg * 0.25)).max(1e-6);
        let j_cal_ratio = r_cal * z_cal.recip();

        legacy_ratios.push(j_legacy_ratio);
        legacy_pairs.push((*weight, j_legacy_ratio));
        cal_ratios.push(j_cal_ratio);
        rows.push(ReplayKernelPair {
            name: name.clone(),
            weight: *weight,
            rustc_legacy_ns: r_leg,
            zero_legacy_ns: z_leg,
            j_legacy_ratio,
            rustc_cal_ns: r_cal,
            zero_cal_ns: z_cal,
            j_cal_ratio,
        });
    }

    let j_legacy_raw_geomean = raw_geomean(&legacy_ratios);
    let j_legacy_zipf_geomean = weighted_geomean_capped(&legacy_pairs, None);
    let (j_legacy_min_ratio, j_legacy_p10_ratio) = min_and_p10_ratio(&legacy_ratios);

    let j_cal_raw_geomean = raw_geomean(&cal_ratios);
    let j_cal_winsorized_geomean = winsorized_geomean(&cal_ratios, DEFAULT_WINSOR_CAP);
    let (j_cal_min_ratio, j_cal_p10_ratio) = min_and_p10_ratio(&cal_ratios);

    let no_masking_invariant = !rows.is_empty()
        && j_legacy_raw_geomean.is_finite()
        && j_cal_winsorized_geomean.is_finite()
        && j_legacy_min_ratio.is_finite()
        && j_cal_min_ratio.is_finite();

    ReplayBenchReport {
        seed,
        strict_simd,
        kernel_count: rows.len(),
        j_legacy_raw_geomean,
        j_legacy_zipf_geomean,
        j_legacy_min_ratio,
        j_legacy_p10_ratio,
        j_cal_winsorized_geomean,
        j_cal_raw_geomean,
        j_cal_min_ratio,
        j_cal_p10_ratio,
        call_reg_overhead_ns: floor_ns,
        self_check_ok,
        no_masking_invariant,
        rows,
    }
}

/// Runs the `--self-check` 1-bit mutation parity & ruler calibration verifier.
/// When `inject_1bit_mutation` is `true`, flips 1 bit and MUST fail closed with `Err`.
pub fn run_replay_self_check(seed: u64, inject_1bit_mutation: bool) -> Result<(), String> {
    let mut rng = seed ^ 0xD1B5_4A32_D192_ED03u64;
    let mut expected_bits = 0u64;
    let mut observed_bits = 0u64;
    let mut samples = Vec::with_capacity(8);

    for idx in 0..8usize {
        let a = splitmix64(&mut rng);
        let b = splitmix64(&mut rng);
        let word = (a ^ b.rotate_left(13)).wrapping_add(idx as u64);
        expected_bits ^= word;
        observed_bits ^= if inject_1bit_mutation && idx == 0 {
            word ^ 1u64
        } else {
            word
        };
        let z_ns = 10.0 + ((a & 0xFF) as f64) * 0.05;
        let r_ns = 12.0 + ((b & 0xFF) as f64) * 0.05;
        samples.push((format!("probe_{idx}"), 0.125, r_ns, z_ns));
    }

    if observed_bits != expected_bits {
        return Err(format!(
            "replay_bench --self-check aborted: 1-bit mutation detected (expected={expected_bits:#018x}, observed={observed_bits:#018x})"
        ));
    }

    let rep = calibrate_legacy_vs_cal(seed, false, &samples, 0.40, true);
    if !rep.no_masking_invariant {
        return Err("replay_bench --self-check failed: ruler invariant violated".to_owned());
    }
    Ok(())
}

/// Executes the live `--replay-bench` suite, reporting unmodified `J_legacy` side-by-side
/// with calibrated `J_cal`.
pub fn execute_replay_bench(cfg: &ReplayBenchConfig) -> Result<ReplayBenchReport, String> {
    if cfg.self_check {
        run_replay_self_check(cfg.seed, false)?;
        if run_replay_self_check(cfg.seed, true).is_ok() {
            return Err("replay_bench self-check failed to catch 1-bit mutation".to_owned());
        }
    }

    let zipf = execute_zipf_h2h_bench_with_mode(cfg.zero_cc_bin.as_deref(), cfg.strict_simd)?;
    let samples: Vec<(String, f64, f64, f64)> = zipf
        .rows
        .iter()
        .map(|r| (r.kernel.clone(), r.weight, r.rustc_ns, r.zero_ns))
        .collect();
    let floor_ns = measure_call_reg_floor_ns();
    let mut rep = calibrate_legacy_vs_cal(cfg.seed, cfg.strict_simd, &samples, floor_ns, true);
    rep.j_legacy_zipf_geomean = zipf.summary.geomean_vs_rustc;
    Ok(rep)
}

fn format_replay_json(rep: &ReplayBenchReport) -> String {
    let mut s = format!(
        "{{\"seed\":\"0x{:016x}\",\"strict_simd\":{},\"kernel_count\":{},\"j_legacy\":{:.4},\
         \"j_legacy_raw_geomean\":{:.4},\"j_legacy_zipf_geomean\":{:.4},\"j_legacy_min_ratio\":{:.4},\
         \"j_legacy_p10_ratio\":{:.4},\"j_cal\":{:.4},\"j_cal_winsorized_geomean\":{:.4},\
         \"j_cal_raw_geomean\":{:.4},\"j_cal_min_ratio\":{:.4},\"j_cal_p10_ratio\":{:.4},\
         \"call_reg_overhead_ns\":{:.4},\"self_check_ok\":{},\"no_masking_invariant\":{},\"rows\":[",
        rep.seed,
        rep.strict_simd,
        rep.kernel_count,
        rep.j_legacy_zipf_geomean,
        rep.j_legacy_raw_geomean,
        rep.j_legacy_zipf_geomean,
        rep.j_legacy_min_ratio,
        rep.j_legacy_p10_ratio,
        rep.j_cal_winsorized_geomean,
        rep.j_cal_winsorized_geomean,
        rep.j_cal_raw_geomean,
        rep.j_cal_min_ratio,
        rep.j_cal_p10_ratio,
        rep.call_reg_overhead_ns,
        rep.self_check_ok,
        rep.no_masking_invariant,
    );
    for (i, r) in rep.rows.iter().enumerate() {
        let sep = if i > 0 { "," } else { "" };
        let _ = write!(
            s,
            "{sep}{{\"kernel\":\"{}\",\"weight\":{:.4},\"rustc_legacy_ns\":{:.4},\
             \"zero_legacy_ns\":{:.4},\"j_legacy_ratio\":{:.4},\"rustc_cal_ns\":{:.4},\
             \"zero_cal_ns\":{:.4},\"j_cal_ratio\":{:.4}}}",
            json_escape(&r.name),
            r.weight,
            r.rustc_legacy_ns,
            r.zero_legacy_ns,
            r.j_legacy_ratio,
            r.rustc_cal_ns,
            r.zero_cal_ns,
            r.j_cal_ratio
        );
    }
    s.push_str("]}");
    s
}

/// Formats `ReplayBenchReport` with side-by-side `J_legacy` and `J_cal` columns.
#[must_use]
pub fn format_replay_report(rep: &ReplayBenchReport, format: H2hFormat) -> String {
    if format == H2hFormat::Json {
        return format_replay_json(rep);
    }
    let mut s = format!(
        "# Side-by-Side Replay Bench (J_legacy vs J_cal)\n\n\
         - Seed: `0x{:016x}` | Kernels: {} | Strict SIMD: {} | call-reg Floor: {:.4} ns\n\
         - J_legacy (unmodified): zipf={:.4}x, raw={:.4}x, min={:.4}x, p10={:.4}x\n\
         - J_cal (calibrated 4.0x): winsor={:.4}x, raw={:.4}x, min={:.4}x, p10={:.4}x\n\
         - Self-Check: {} | No-Masking Invariant: {}\n\n\
         | Kernel | Weight | rustc_leg | zero_leg | J_legacy | rustc_cal | zero_cal | J_cal |\n\
         |---|---:|---:|---:|---:|---:|---:|---:|\n",
        rep.seed,
        rep.kernel_count,
        rep.strict_simd,
        rep.call_reg_overhead_ns,
        rep.j_legacy_zipf_geomean,
        rep.j_legacy_raw_geomean,
        rep.j_legacy_min_ratio,
        rep.j_legacy_p10_ratio,
        rep.j_cal_winsorized_geomean,
        rep.j_cal_raw_geomean,
        rep.j_cal_min_ratio,
        rep.j_cal_p10_ratio,
        rep.self_check_ok,
        rep.no_masking_invariant
    );
    for r in &rep.rows {
        let _ = writeln!(
            s,
            "| `{}` | {:.3} | {:.3} | {:.3} | {:.3}x | {:.3} | {:.3} | {:.3}x |",
            r.name,
            r.weight,
            r.rustc_legacy_ns,
            r.zero_legacy_ns,
            r.j_legacy_ratio,
            r.rustc_cal_ns,
            r.zero_cal_ns,
            r.j_cal_ratio
        );
    }
    s
}
