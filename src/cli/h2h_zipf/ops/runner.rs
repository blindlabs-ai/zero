//! Execution, `zero-tcb` certification, `zero-cc` probing, and Zipfian summary
//! aggregation for the 10-kernel `no_std`/systems H2H benchmark suite.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::cli::bench_h2h::{
    CompiledZeroObj, H2hFormat, TempDirGuard, compile_rustc_src_to_staticlib, compile_zero_obj,
};
use crate::cli::bench_multiblock::detect_zen2_ghz;
use crate::cli::scorecard::winsor::{
    DEFAULT_WINSOR_CAP, min_and_p10_ratio, weighted_geomean_capped,
};
use crate::ir::ProofTier;
use crate::opt::batch_lift_0d_to_1d;

use super::super::consts::{ZIPF_BENCHMARKED_DOMAIN_FNS, ZIPF_CORPUS_TOTAL_FNS, ZIPF_H2H_KERNELS};
use super::super::types::{
    ZipfH2hReport, ZipfH2hRow, ZipfH2hSummary, ZipfKernelShape, ZipfKernelSpec, ZipfSqFiberRow,
};
use super::driver_c::build_zipf_c_driver_source;
use super::driver_rustc::RUSTC_ZIPF_LIB_SRC;
use super::report::format_zipf_h2h_section;

static ZIPF_TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Deterministic SplitMix64 PRNG step for counterfactual and parity inputs.
#[must_use]
pub fn splitmix64(state: &mut u64) -> u64 {
    let mut rng = crate::tv::fuzz_rvsdg::SplitMix64::new(*state);
    let out = rng.next_u64();
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    out
}

fn compile_zipf_zero_kernel(
    work_dir: &Path,
    spec: &ZipfKernelSpec,
) -> Result<(CompiledZeroObj, f64), String> {
    let t0 = Instant::now();
    let module = if spec.use_mir_fe {
        crate::fe::compile_source_via_rustc_mir(spec.name, spec.source)
            .map_err(|e| format!("mir {}: {e}", spec.name))?
    } else {
        crate::fe::parse_rust_module(spec.source).map_err(|e| format!("fast {}: {e}", spec.name))?
    };
    let func = module
        .functions
        .first()
        .ok_or_else(|| format!("no function parsed for {}", spec.name))?;
    let compiled = match spec.shape {
        ZipfKernelShape::Batch8 => {
            let unbatched = compile_zero_obj(work_dir, spec.name, func)?;
            let lifted = batch_lift_0d_to_1d(&unbatched.optimized_func)
                .map_err(|e| format!("batch_lift {}: {e}", spec.name))?;
            let batch_tag = format!("{}_batch", spec.name);
            compile_zero_obj(work_dir, &batch_tag, &lifted)?
        }
        ZipfKernelShape::Batch8ZeroD | ZipfKernelShape::SliceLoop => {
            compile_zero_obj(work_dir, spec.name, func)?
        }
    };
    let compile_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
    Ok((compiled, compile_us))
}

fn has_zcc_symbol(obj_bytes: &[u8], kernel_name: &str, shape: ZipfKernelShape) -> bool {
    let sym = match shape {
        ZipfKernelShape::Batch8 => format!("zero_cc_{kernel_name}_batch"),
        ZipfKernelShape::Batch8ZeroD | ZipfKernelShape::SliceLoop => {
            format!("zero_cc_{kernel_name}")
        }
    };
    obj_bytes.windows(sym.len()).any(|w| w == sym.as_bytes())
}

fn write_atomic_private(dst: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = dst
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let seq = ZIPF_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".zipf_tmp_{}_{seq}", std::process::id()));
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts
        .open(&tmp)
        .map_err(|e| format!("create {}: {e}", tmp.display()))?;
    if let Err(e) = f.write_all(bytes) {
        drop(f);
        let _ = fs::remove_file(&tmp);
        return Err(format!("write {}: {e}", tmp.display()));
    }
    drop(f);
    if let Err(e) = fs::rename(&tmp, dst) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("rename {} -> {}: {e}", tmp.display(), dst.display()));
    }
    Ok(())
}

struct ZccProbeResult {
    objs: Vec<PathBuf>,
    flags: [bool; 10],
    notes: BTreeMap<String, String>,
    compile_us: BTreeMap<String, f64>,
}

fn probe_zipf_zero_cc(work_dir: &Path, zcc_bin: &Path) -> Result<ZccProbeResult, String> {
    let mut objs = Vec::new();
    let mut flags = [false; 10];
    let mut notes = BTreeMap::new();
    let mut compile_us = BTreeMap::new();
    for (idx, spec) in ZIPF_H2H_KERNELS.iter().enumerate() {
        // Only Batch8/Batch8ZeroD kernels whose C ABI matches `zero_cc_<name>[_batch]`
        // can be linked into the identical-ruler C driver.
        if spec.shape == ZipfKernelShape::SliceLoop {
            notes.insert(
                spec.name.to_owned(),
                "N/A (slice loop unsupported)".to_owned(),
            );
            continue;
        }
        let rs = work_dir.join(format!("zcc_zipf_{}.rs", spec.name));
        let obj = work_dir.join(format!("zcc_zipf_{}.o", spec.name));
        write_atomic_private(&rs, spec.source.as_bytes())?;
        let t0 = Instant::now();
        let out = match Command::new(zcc_bin)
            .arg(&rs)
            .arg("--emit-elf")
            .arg(&obj)
            .output()
        {
            Ok(o) => o,
            Err(e) if e.kind() == ErrorKind::NotFound => {
                return Ok(ZccProbeResult {
                    objs: Vec::new(),
                    flags: [false; 10],
                    notes: BTreeMap::new(),
                    compile_us: BTreeMap::new(),
                });
            }
            Err(e) => return Err(format!("spawn zero-cc {}: {e}", zcc_bin.display())),
        };
        let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        if out.status.success() {
            match fs::read(&obj) {
                Ok(bytes) => {
                    if has_zcc_symbol(&bytes, spec.name, spec.shape) {
                        objs.push(obj);
                        flags[idx] = true;
                        notes.insert(spec.name.to_owned(), "zen2_rome".to_owned());
                        compile_us.insert(spec.name.to_owned(), elapsed_us);
                        continue;
                    }
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(format!("read {}: {e}", obj.display())),
            }
        }
        notes.insert(spec.name.to_owned(), "N/A (unsupported)".to_owned());
    }
    Ok(ZccProbeResult {
        objs,
        flags,
        notes,
        compile_us,
    })
}

fn classify_outcome(speedup: f64) -> &'static str {
    if speedup > 1.05 {
        "WIN"
    } else if speedup < 0.95 {
        "LOSS"
    } else {
        "TIE"
    }
}

fn compute_phi_composite_summary(rows: &[ZipfH2hRow]) -> (f64, f64) {
    if rows.is_empty() {
        return (0.0, 0.0);
    }
    // Standalone ZipfH2hRow entries are uncomposed (boundary_mc = 0), so
    // composite metrics equal measured standalone row ratios with zero masking.
    let pairs: Vec<(f64, f64)> = rows
        .iter()
        .map(|r| (r.weight, r.rustc_ns / r.zero_ns.max(1e-6)))
        .collect();
    let ratios: Vec<f64> = pairs.iter().map(|&(_, ratio)| ratio).collect();
    let (comp_min, _) = min_and_p10_ratio(&ratios);
    let comp_geo = weighted_geomean_capped(&pairs, None);
    (comp_min, comp_geo)
}

/// Computes Zipfian-weighted geometric mean, winsorized geomean (`cap=4.0`),
/// worst-case edge ratios, and win/tie/loss summary across measured rows.
#[must_use]
pub fn compute_zipf_summary(rows: &[ZipfH2hRow]) -> ZipfH2hSummary {
    let total_weight_permille: u32 = rows.iter().map(|r| r.weight_permille).sum();
    let pairs: Vec<(f64, f64)> = rows
        .iter()
        .map(|r| (r.weight, r.rustc_ns / r.zero_ns.max(1e-6)))
        .collect();
    let ratios: Vec<f64> = pairs.iter().map(|&(_, ratio)| ratio).collect();
    let geomean_vs_rustc = weighted_geomean_capped(&pairs, None);
    let winsorized_geomean_vs_rustc = weighted_geomean_capped(&pairs, Some(DEFAULT_WINSOR_CAP));
    let (min_kernel_ratio, p10_kernel_ratio) = min_and_p10_ratio(&ratios);
    let (global_local_composite_min_ratio, global_local_composite_geomean) =
        compute_phi_composite_summary(rows);

    let (w_zcc, log_sum_zcc, zcc_supported_count) =
        rows.iter()
            .fold((0.0_f64, 0.0_f64, 0usize), |(ws, ls, cnt), r| {
                match r.zero_cc_ns {
                    Some(cns) if cns > 0.0 => (
                        ws + r.weight,
                        ls + r.weight * (cns / r.zero_ns.max(1e-6)).ln(),
                        cnt + 1,
                    ),
                    _ => (ws, ls, cnt),
                }
            });
    let geomean_vs_zcc = (w_zcc > 0.0).then(|| (log_sum_zcc / w_zcc).exp());

    let mut wins = 0usize;
    let mut ties = 0usize;
    let mut losses = 0usize;
    for r in rows {
        match r.outcome.as_str() {
            "WIN" => wins += 1,
            "TIE" => ties += 1,
            _ => losses += 1,
        }
    }

    let zero_total_compile_us: f64 = rows.iter().map(|r| r.zero_compile_us).sum();
    let (zcc_sum_us, zcc_cnt_us) =
        rows.iter()
            .fold((0.0_f64, 0usize), |(s, c), r| match r.zero_cc_compile_us {
                Some(us) => (s + us, c + 1),
                None => (s, c),
            });
    let zero_cc_total_compile_us = (zcc_cnt_us > 0).then_some(zcc_sum_us);

    ZipfH2hSummary {
        corpus_total_fns: ZIPF_CORPUS_TOTAL_FNS,
        benchmarked_domain_fns: ZIPF_BENCHMARKED_DOMAIN_FNS,
        total_weight_permille,
        geomean_vs_rustc,
        winsorized_geomean_vs_rustc,
        min_kernel_ratio,
        p10_kernel_ratio,
        pure_native_zero_min_ratio: min_kernel_ratio,
        pure_native_zero_geomean: geomean_vs_rustc,
        global_local_composite_min_ratio,
        global_local_composite_geomean,
        setup_ratio_s_zero_over_rustc: 0.0,
        memchr_vs_simd_peer: 0.0,
        strict_simd_geomean_vs_rustc: geomean_vs_rustc,
        strict_simd_winsorized_geomean: winsorized_geomean_vs_rustc,
        strict_simd: false,
        geomean_vs_zcc,
        zcc_supported_count,
        zero_total_compile_us,
        rustc_total_compile_us: 0.0,
        zero_cc_total_compile_us,
        wins,
        ties,
        losses,
        max_b_inner: 0,
        total_h_spill: rows.iter().map(|r| r.spills).sum(),
    }
}

/// Runs the 10-kernel Zipfian-weighted `no_std`/systems head-to-head benchmark
/// (`zero` certified `ET_REL` vs `rustc -O3 -C target-cpu=native` vs real `zero-cc`).
pub fn execute_zipf_h2h_bench(zero_cc_bin: Option<&Path>) -> Result<ZipfH2hReport, String> {
    execute_zipf_h2h_bench_with_mode(zero_cc_bin, false)
}

/// Runs the 10-kernel Zipfian-weighted H2H benchmark with optional `--strict-simd` mode
/// (substituting the fair early-exit `.iter().position(...)` SIMD peer for `nostd_memchr_u8`).
pub fn execute_zipf_h2h_bench_with_mode(
    zero_cc_bin: Option<&Path>,
    strict_simd: bool,
) -> Result<ZipfH2hReport, String> {
    let pid = std::process::id();
    let seq = ZIPF_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let work_dir = std::env::temp_dir().join(format!("zero_zipf_h2h_{pid}_{seq}"));
    fs::create_dir_all(&work_dir).map_err(|e| format!("mkdir {}: {e}", work_dir.display()))?;
    let _guard = TempDirGuard(work_dir.clone());

    let mut zero_objs = Vec::with_capacity(ZIPF_H2H_KERNELS.len());
    let mut zero_metas: Vec<(f64, f64, usize, bool, usize, ProofTier, u32, usize)> =
        Vec::with_capacity(ZIPF_H2H_KERNELS.len());
    for spec in ZIPF_H2H_KERNELS {
        let (compiled, compile_us) = compile_zipf_zero_kernel(&work_dir, spec)?;
        zero_metas.push((
            compile_us,
            compiled.tcb_us,
            compiled.insns,
            compiled.vex_c4,
            compiled.spills,
            compiled.proof_tier,
            compiled.b_inner,
            compiled.hot_spills,
        ));
        zero_objs.push(compiled.path);
    }

    let rustc_t0 = Instant::now();
    let rustc_lib = compile_rustc_src_to_staticlib(
        &work_dir,
        "rustc_zipf.rs",
        "librustc_zipf.a",
        RUSTC_ZIPF_LIB_SRC,
    )?;
    let rustc_total_compile_us = rustc_t0.elapsed().as_secs_f64() * 1_000_000.0;

    let zcc = if let Some(bin) = zero_cc_bin {
        probe_zipf_zero_cc(&work_dir, bin)?
    } else {
        ZccProbeResult {
            objs: Vec::new(),
            flags: [false; 10],
            notes: BTreeMap::new(),
            compile_us: BTreeMap::new(),
        }
    };
    let zcc_available = !zcc.objs.is_empty();

    let c_path = work_dir.join("zipf_h2h_driver.c");
    let exe_path = work_dir.join("zipf_h2h_driver");
    write_atomic_private(&c_path, build_zipf_c_driver_source(&zcc.flags).as_bytes())?;

    let cc_out = Command::new("cc")
        .args(["-O3", "-march=native"])
        .arg(&c_path)
        .args(&zero_objs)
        .args(&zcc.objs)
        .arg(&rustc_lib)
        .args(["-lm", "-o"])
        .arg(&exe_path)
        .output()
        .map_err(|e| format!("spawn cc: {e}"))?;
    if !cc_out.status.success() {
        return Err(format!(
            "zipf cc link failed: {}",
            String::from_utf8_lossy(&cc_out.stderr)
        ));
    }

    let run_out = Command::new(&exe_path)
        .output()
        .map_err(|e| format!("exec zipf_h2h_driver: {e}"))?;
    if !run_out.status.success() {
        return Err(format!(
            "zipf_h2h_driver failed: {}",
            String::from_utf8_lossy(&run_out.stderr)
        ));
    }

    let mut timings: BTreeMap<String, (f64, f64, Option<f64>)> = BTreeMap::new();
    for line in String::from_utf8_lossy(&run_out.stdout).lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.len() == 5 && p[0] == "ZIPF" {
            let z: f64 = p[2].parse().map_err(|e| format!("parse zero_ns: {e}"))?;
            let r: f64 = p[3].parse().map_err(|e| format!("parse rustc_ns: {e}"))?;
            let c: f64 = p[4].parse().map_err(|e| format!("parse zcc_ns: {e}"))?;
            timings.insert(
                p[1].to_owned(),
                (z, r, if c >= 0.0 { Some(c) } else { None }),
            );
        }
    }

    let simd_peer = timings.get("nostd_memchr_u8_simd_peer").copied();
    let memchr_vs_simd_peer = simd_peer.map_or(0.0, |(z_ns, r_ns, _)| r_ns / z_ns.max(1e-6));

    let mut rows = Vec::with_capacity(ZIPF_H2H_KERNELS.len());
    let mut fiber_metrics = Vec::with_capacity(ZIPF_H2H_KERNELS.len());
    let per_kernel_rustc_us = rustc_total_compile_us / (ZIPF_H2H_KERNELS.len().max(1) as f64);
    for (idx, spec) in ZIPF_H2H_KERNELS.iter().enumerate() {
        let &(z_ns, mut r_ns, c_ns) = timings
            .get(spec.name)
            .ok_or_else(|| format!("missing Zipf timing row for {}", spec.name))?;
        if strict_simd
            && spec.name == "nostd_memchr_u8"
            && let Some((_, peer_r_ns, _)) = simd_peer
        {
            r_ns = peer_r_ns;
        }
        let (zero_compile_us, tcb_us, insns, vex_c4, spills, proof_tier, b_inner, h_spill) =
            zero_metas[idx];
        let speedup = r_ns * z_ns.max(1e-6).recip();
        let note = zcc
            .notes
            .get(spec.name)
            .cloned()
            .unwrap_or_else(|| "N/A (not invoked)".to_owned());
        let zero_cc_compile_us = zcc.compile_us.get(spec.name).copied();
        fiber_metrics.push(ZipfSqFiberRow {
            kernel: spec.name.to_owned(),
            s_zero_us: zero_compile_us,
            s_rustc_us: per_kernel_rustc_us,
            q_vs_rustc: speedup,
            b_inner,
            h_spill,
            oracle_type: proof_tier.as_str(),
        });
        rows.push(ZipfH2hRow {
            domain: spec.domain.as_str().to_owned(),
            kernel: spec.name.to_owned(),
            weight_permille: spec.weight_permille,
            weight: spec.weight,
            elems: spec.elems,
            rustc_ns: r_ns,
            zero_ns: z_ns,
            speedup_vs_rustc: speedup,
            zero_cc_ns: c_ns,
            zero_cc_note: note,
            zero_compile_us,
            zero_cc_compile_us,
            tcb_us,
            insns,
            vex_c4,
            spills,
            proof_tier,
            outcome: classify_outcome(speedup).to_owned(),
        });
    }

    let mut summary = compute_zipf_summary(&rows);
    summary.rustc_total_compile_us = rustc_total_compile_us;
    summary.setup_ratio_s_zero_over_rustc = if rustc_total_compile_us > 0.0 {
        summary.zero_total_compile_us / rustc_total_compile_us
    } else {
        0.0
    };
    summary.memchr_vs_simd_peer = memchr_vs_simd_peer;
    summary.strict_simd = strict_simd;
    let strict_pairs: Vec<(f64, f64)> = rows
        .iter()
        .map(|r| {
            let ratio = if r.kernel == "nostd_memchr_u8" && memchr_vs_simd_peer > 0.0 {
                memchr_vs_simd_peer
            } else {
                r.rustc_ns / r.zero_ns.max(1e-6)
            };
            (r.weight, ratio)
        })
        .collect();
    summary.strict_simd_geomean_vs_rustc = weighted_geomean_capped(&strict_pairs, None);
    summary.strict_simd_winsorized_geomean =
        weighted_geomean_capped(&strict_pairs, Some(DEFAULT_WINSOR_CAP));
    summary.max_b_inner = fiber_metrics.iter().map(|f| f.b_inner).max().unwrap_or(0);
    summary.total_h_spill = fiber_metrics.iter().map(|f| f.h_spill).sum();
    Ok(ZipfH2hReport {
        nominal_ghz: detect_zen2_ghz(),
        zero_cc_available: zcc_available,
        rows,
        fiber_metrics,
        summary,
    })
}

/// Runs and formats only the Zipfian-weighted `no_std`/systems H2H benchmark (`--h2h-zipf`).
pub fn run_zipf_h2h_bench(zero_cc_bin: Option<&Path>, format: H2hFormat) -> Result<String, String> {
    run_zipf_h2h_bench_with_mode(zero_cc_bin, format, false)
}

/// Runs and formats `--h2h-zipf` with optional `--strict-simd` peer replacement.
pub fn run_zipf_h2h_bench_with_mode(
    zero_cc_bin: Option<&Path>,
    format: H2hFormat,
    strict_simd: bool,
) -> Result<String, String> {
    let rep = execute_zipf_h2h_bench_with_mode(zero_cc_bin, strict_simd)?;
    match format {
        H2hFormat::Json => {
            let frag = format_zipf_h2h_section(&rep, true);
            Ok(format!(
                "{{\"nominal_ghz\":{:.2},\"zero_cc_available\":{},{frag}}}",
                rep.nominal_ghz, rep.zero_cc_available
            ))
        }
        H2hFormat::Md | H2hFormat::Text => Ok(format_zipf_h2h_section(&rep, false)),
    }
}
