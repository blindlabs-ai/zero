//! Disassembly inspection (`objdump -d`), root-cause `FailureClass` taxonomy,
//! and report formatting for `zero --harvest-bench`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use crate::audit::catalyze::json_escape;
use crate::cli::bench_h2h::H2hFormat;
use crate::cli::scorecard::winsor::{
    DEFAULT_WINSOR_CAP, min_and_p10_ratio, raw_geomean, winsorized_geomean,
};
use crate::ir::{ElemTy, Function};

use super::parse_orig_sig_types;
use super::types::{
    ExecutedKernelMetrics, FailureClass, HarvestBenchConfig, HarvestReport, HarvestRow,
    HarvestSelectionResult, HarvestedKernel, Stratum,
};

/// Counts machine instructions and VEX `ymm` usage for `sym_name` via `objdump -d`.
#[must_use]
pub fn disassemble_symbol_stats(obj_or_lib: &Path, sym_name: &str) -> (usize, bool) {
    let Ok(out) = Command::new("objdump").arg("-d").arg(obj_or_lib).output() else {
        return (0, false);
    };
    if !out.status.success() {
        return (0, false);
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let needle = format!("<{sym_name}>:");
    let mut in_sym = false;
    let mut insns = 0usize;
    let mut has_ymm = false;
    for line in text.lines() {
        let t = line.trim();
        if t.ends_with(">:") {
            if in_sym {
                break;
            }
            in_sym = t.contains(&needle);
            continue;
        }
        if !in_sym {
            continue;
        }
        if t.is_empty() || t.starts_with("Disassembly ") {
            if insns > 0 {
                break;
            }
            continue;
        }
        if t.contains(':') {
            insns += 1;
            if t.contains("ymm") {
                has_ymm = true;
            }
        }
    }
    (insns, has_ymm)
}

/// Returns `true` when `ident` is an unmodeled libm/transcendental float intrinsic.
#[must_use]
pub fn is_unmodeled_transcendental(ident: &str) -> bool {
    matches!(
        ident,
        "sin"
            | "cos"
            | "tan"
            | "asin"
            | "acos"
            | "atan"
            | "atan2"
            | "sinh"
            | "cosh"
            | "tanh"
            | "asinh"
            | "acosh"
            | "atanh"
            | "exp"
            | "exp2"
            | "exp_m1"
            | "ln"
            | "log"
            | "log2"
            | "log10"
            | "ln_1p"
            | "cbrt"
            | "powf"
            | "powi"
            | "hypot"
            | "sin_cos"
            | "sincos"
    )
}

fn is_supported_scalar_ty(ty: &str) -> bool {
    matches!(
        ty,
        "i8" | "i16"
            | "i32"
            | "i64"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "usize"
            | "f32"
            | "bool"
    )
}

fn is_supported_param_ty(raw: &str) -> bool {
    let t: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if is_supported_scalar_ty(&t) {
        return true;
    }
    let Some(rest) = t
        .strip_prefix("&mut ")
        .or_else(|| t.strip_prefix("& "))
        .or_else(|| t.strip_prefix('&'))
    else {
        return false;
    };
    let rest = rest.trim();
    if let Some(inner) = rest.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        if let Some((elem, len)) = inner.split_once(';') {
            let l = len.trim();
            return is_supported_scalar_ty(elem.trim())
                && !l.is_empty()
                && (l.bytes().all(|b| b.is_ascii_digit() || b == b'_')
                    || l.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'));
        }
        return is_supported_scalar_ty(inner.trim());
    }
    false
}

/// Returns `true` when `fn_src` has only scalar/slice/fixed-array parameters and scalar/unit return
/// compatible with `harness.rs` and matches `func`'s lowered parameter count.
#[must_use]
pub fn is_supported_harvest_sig(fn_src: &str, func: &Function) -> bool {
    let (orig_tys, orig_ret) = parse_orig_sig_types(fn_src);
    let ir_params = func
        .params
        .iter()
        .filter(|p| p.buf.is_some() || !p.ty.is_mem_token())
        .count();
    if orig_tys.len() != ir_params || orig_tys.is_empty() {
        return false;
    }
    if !orig_tys.iter().all(|t| is_supported_param_ty(t)) {
        return false;
    }
    let ret = orig_ret.trim();
    ret.is_empty() || ret == "()" || is_supported_scalar_ty(ret)
}

/// Returns `true` when `func` takes a sub-64-bit signed scalar parameter (`i8`, `i16`, or `i32`).
#[must_use]
pub fn has_sub64_signed_scalar_param(func: &Function) -> bool {
    func.params
        .iter()
        .any(|p| p.buf.is_none() && matches!(p.ty, ElemTy::I8 | ElemTy::I16 | ElemTy::I32))
}

/// Classifies one executed kernel row, preserving timeouts, constant outputs, and sub-64 ABI bugs.
#[must_use]
pub fn classify_executed_kernel(
    k: &HarvestedKernel,
    m: &ExecutedKernelMetrics,
    speedup: f64,
) -> FailureClass {
    if m.timed_out {
        return FailureClass::PreconditionTimeout;
    }
    if m.parity_failures > 0 {
        return if has_sub64_signed_scalar_param(&k.func) {
            FailureClass::Sub64SignedAbiMismatch
        } else {
            FailureClass::ParityMismatch
        };
    }
    if m.alloc_bytes > 0 {
        return FailureClass::ParityMismatch;
    }
    if m.constant_output {
        return FailureClass::ConstantOutput;
    }
    classify_kernel_gap(k, speedup, m.zero_insns, m.rustc_insns, m.rustc_has_ymm)
}

/// Maps measured speedup, instruction counts, and IR/RA metadata to `FailureClass`.
#[must_use]
pub fn classify_kernel_gap(
    kernel: &HarvestedKernel,
    speedup: f64,
    zero_insns: usize,
    rustc_insns: usize,
    rustc_has_ymm: bool,
) -> FailureClass {
    if speedup < 1.00 && (kernel.hot_spills > 0 || (kernel.moves > 0 && kernel.has_theta)) {
        return FailureClass::ZeroLocalRegAllocSpill;
    }
    if kernel.stratum == Stratum::LoopSimd && !kernel.has_simd && rustc_has_ymm && speedup < 1.00 {
        return FailureClass::ZeroSimdVectorizeMiss;
    }
    if speedup >= 1.01 || (speedup >= 1.00 && zero_insns <= rustc_insns) {
        return FailureClass::Pass;
    }
    if zero_insns <= rustc_insns && (0.99..1.01).contains(&speedup) {
        return FailureClass::RustcIsaFloor;
    }
    if speedup < 1.00
        && kernel.func.nodes.len() < 20
        && rustc_insns > 0
        && zero_insns >= rustc_insns.saturating_add(2)
    {
        return FailureClass::ZeroAbiPrologueOverhead;
    }
    if speedup < 1.00 && kernel.candidates_evaluated > 1 {
        return FailureClass::ZeroGlobalWaterfillMiss;
    }
    if speedup >= 0.99 {
        FailureClass::Pass
    } else {
        FailureClass::ZeroAbiPrologueOverhead
    }
}

/// Aggregates row counts per `FailureClass`.
#[must_use]
pub fn summarize_failure_taxonomy(rows: &[HarvestRow]) -> BTreeMap<&'static str, usize> {
    let mut map = BTreeMap::new();
    for r in rows {
        *map.entry(r.failure_class.as_str()).or_insert(0) += 1;
    }
    map
}

/// Formats `HarvestReport` as Markdown, plain Text, or JSON.
#[must_use]
pub fn format_harvest_report(rep: &HarvestReport, format: H2hFormat) -> String {
    let tax = summarize_failure_taxonomy(&rep.rows);
    match format {
        H2hFormat::Json => {
            let mut s = format!(
                "{{\"corpus_dir\":\"{}\",\"seed\":\"0x{:016x}\",\"total_crates_scanned\":{},\"excluded_e987_skipped\":{},\"frontend_lowering_gaps\":{},\"duplicates_deduped\":{},\"count_s\":{},\"count_m\":{},\"count_l\":{},\"total_kernels\":{},\"min_s_speedup\":{:.4},\"geomean_s\":{:.4},\"geomean_m\":{:.4},\"geomean_l\":{:.4},\"raw_geomean_all\":{:.4},\"winsorized_geomean_all\":{:.4},\"min_all_speedup\":{:.4},\"p10_all_speedup\":{:.4},\"total_alloc_bytes\":{},\"total_parity_failures\":{},\"call_reg_overhead_delta_ns\":{:.4},\"self_check_passed\":{},\"gate_pass\":{},\"failure_reasons\":[",
                json_escape(&rep.corpus_dir),
                rep.seed,
                rep.total_crates_scanned,
                rep.excluded_e987_skipped,
                rep.frontend_lowering_gaps,
                rep.duplicates_deduped,
                rep.count_s,
                rep.count_m,
                rep.count_l,
                rep.total_kernels,
                rep.min_s_speedup,
                rep.geomean_s,
                rep.geomean_m,
                rep.geomean_l,
                rep.raw_geomean_all,
                rep.winsorized_geomean_all,
                rep.min_all_speedup,
                rep.p10_all_speedup,
                rep.total_alloc_bytes,
                rep.total_parity_failures,
                rep.call_reg_overhead_delta_ns,
                rep.self_check_passed,
                rep.gate_pass,
            );
            for (i, r) in rep.failure_reasons.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                let _ = write!(s, "\"{}\"", json_escape(r));
            }
            s.push_str("],\"taxonomy\":{");
            for (i, (k, v)) in tax.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                let _ = write!(s, "\"{k}\":{v}");
            }
            s.push_str("},\"rows\":[");
            for (i, r) in rep.rows.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                let _ = write!(
                    s,
                    "{{\"id\":\"{}\",\"crate\":\"{}\",\"fn\":\"{}\",\"stratum\":\"{}\",\"zero_ns\":{:.4},\"rustc_ns\":{:.4},\"speedup\":{:.4},\"zero_insns\":{},\"rustc_insns\":{},\"rustc_has_ymm\":{},\"alloc_bytes\":{},\"parity_failures\":{},\"failure_class\":\"{}\",\"detail\":\"{}\"}}",
                    json_escape(&r.id),
                    json_escape(&r.crate_name),
                    json_escape(&r.fn_name),
                    r.stratum.code(),
                    r.zero_ns,
                    r.rustc_ns,
                    r.speedup,
                    r.zero_insns,
                    r.rustc_insns,
                    r.rustc_has_ymm,
                    r.alloc_bytes,
                    r.parity_failures,
                    r.failure_class.as_str(),
                    json_escape(&r.detail)
                );
            }
            s.push_str("]}");
            s
        }
        H2hFormat::Md | H2hFormat::Text => {
            let valid_passing = rep
                .rows
                .iter()
                .filter(|r| {
                    !matches!(
                        r.failure_class,
                        FailureClass::PreconditionTimeout
                            | FailureClass::ConstantOutput
                            | FailureClass::Sub64SignedAbiMismatch
                            | FailureClass::ParityMismatch
                            | FailureClass::FrontendLoweringGap
                    )
                })
                .count();
            let tax_line = tax
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(", ");
            let mut s = format!(
                "# Harvest Bench Report (S={}, M={}, L={}, Total={}, 0-ULP Valid Passing={})\n\n\
                 - Corpus: `{}` (seed=`0x{:016x}`)\n\
                 - Crates Scanned: {}, E_987 Skipped: {}, Frontend Gaps: {}, Deduped: {}\n\
                 - Taxonomy: {}\n\
                 - Stratum S min speedup: {:.3}x (geomean {:.3}x) | M geomean: {:.3}x | L geomean: {:.3}x\n\
                 - Overall Raw Geomean: {:.3}x | Winsorized (4.0x): {:.3}x | Min: {:.3}x | P10: {:.3}x\n\
                 - Alloc Bytes: {} | Parity Failures: {} | call-reg Overhead Delta: {:.4} ns | Self-Check: {} | Gate Pass: {}\n\n",
                rep.count_s,
                rep.count_m,
                rep.count_l,
                rep.total_kernels,
                valid_passing,
                rep.corpus_dir,
                rep.seed,
                rep.total_crates_scanned,
                rep.excluded_e987_skipped,
                rep.frontend_lowering_gaps,
                rep.duplicates_deduped,
                tax_line,
                rep.min_s_speedup,
                rep.geomean_s,
                rep.geomean_m,
                rep.geomean_l,
                rep.raw_geomean_all,
                rep.winsorized_geomean_all,
                rep.min_all_speedup,
                rep.p10_all_speedup,
                rep.total_alloc_bytes,
                rep.total_parity_failures,
                rep.call_reg_overhead_delta_ns,
                rep.self_check_passed,
                rep.gate_pass
            );
            let _ = writeln!(
                s,
                "| Stratum | Crate | Fn | zero (ns) | rustc (ns) | Speedup | z_insns | r_insns | Alloc | ParityErr | Class |"
            );
            let _ = writeln!(s, "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|");
            for r in &rep.rows {
                let _ = writeln!(
                    s,
                    "| {} | `{}` | `{}` | {:.3} | {:.3} | {:.3}x | {} | {} | {} | {} | `{}` |",
                    r.stratum.code(),
                    r.crate_name,
                    r.fn_name,
                    r.zero_ns,
                    r.rustc_ns,
                    r.speedup,
                    r.zero_insns,
                    r.rustc_insns,
                    r.alloc_bytes,
                    r.parity_failures,
                    r.failure_class.as_str()
                );
            }
            let flagged: Vec<String> = rep
                .rows
                .iter()
                .filter(|r| !r.detail.is_empty())
                .map(|r| format!("{} (`{}`): {}", r.id, r.failure_class.as_str(), r.detail))
                .collect();
            if !flagged.is_empty() {
                let _ = writeln!(s, "\nDiagnostics:");
                for line in flagged {
                    let _ = writeln!(s, "- {line}");
                }
            }
            if !rep.failure_reasons.is_empty() {
                let _ = writeln!(s, "\nFailure Reasons: {}", rep.failure_reasons.join("; "));
            }
            s
        }
    }
}

/// Parses stdout from `harvest_call_reg_driver` into `(overhead_ns, metrics)`.
pub(super) fn parse_harvest_driver_stdout(
    stdout: &[u8],
    kernels: &[HarvestedKernel],
    z_insns: &[usize],
    r_lib: &Path,
) -> Result<(f64, Vec<ExecutedKernelMetrics>), String> {
    let (mut ovh, mut rows, mut timeouts, mut errs) = (
        0.0_f64,
        BTreeMap::new(),
        BTreeMap::<String, i32>::new(),
        BTreeMap::<String, String>::new(),
    );
    for line in String::from_utf8_lossy(stdout).lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.len() == 2 && p[0] == "HARV_OVERHEAD" {
            ovh = p[1].parse().unwrap_or(0.0);
        } else if p.len() == 3 && p[0] == "HARV_TIMEOUT" {
            timeouts.insert(p[1].to_owned(), p[2].parse().unwrap_or(14));
        } else if p.len() == 6 && p[0] == "HARV_ERR" {
            errs.insert(
                p[1].to_owned(),
                format!("v={} a0={} zero={} rustc={}", p[2], p[3], p[4], p[5]),
            );
        } else if p.len() == 7 && p[0] == "HARV_ROW" {
            let z: f64 = p[2].parse().map_err(|e| format!("zero_ns: {e}"))?;
            let r: f64 = p[3].parse().map_err(|e| format!("rustc_ns: {e}"))?;
            let ab: usize = p[4].parse().map_err(|e| format!("alloc: {e}"))?;
            let pe: usize = p[5].parse().map_err(|e| format!("parity: {e}"))?;
            let sd: i32 = p[6].parse().map_err(|e| format!("diff: {e}"))?;
            rows.insert(p[1].to_owned(), (z, r, ab, pe, sd));
        }
    }
    let mut out = Vec::with_capacity(kernels.len());
    for (i, k) in kernels.iter().enumerate() {
        let (rustc_insns, rustc_has_ymm) =
            disassemble_symbol_stats(r_lib, &format!("rustc_{}", k.id));
        if let Some(sig) = timeouts.get(&k.id) {
            out.push(ExecutedKernelMetrics {
                id: k.id.clone(),
                zero_ns: 0.0,
                rustc_ns: 0.0,
                alloc_bytes: 0,
                parity_failures: 0,
                zero_insns: z_insns[i],
                rustc_insns,
                rustc_has_ymm,
                timed_out: true,
                constant_output: false,
                first_err: format!("watchdog_2s sig={sig}"),
            });
            continue;
        }
        let &(zero_ns, rustc_ns, alloc_bytes, parity_failures, sd) = rows
            .get(&k.id)
            .ok_or_else(|| format!("missing HARV_ROW {}", k.id))?;
        let first_err = errs.remove(&k.id).unwrap_or_else(|| {
            if sd == 0 {
                "sdiff=0".to_owned()
            } else {
                String::new()
            }
        });
        out.push(ExecutedKernelMetrics {
            id: k.id.clone(),
            zero_ns,
            rustc_ns,
            alloc_bytes,
            parity_failures,
            zero_insns: z_insns[i],
            rustc_insns,
            rustc_has_ymm,
            timed_out: false,
            constant_output: sd == 0,
            first_err,
        });
    }
    Ok((ovh, out))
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
    let mut timeouts = 0usize;
    let mut constant_outputs = 0usize;

    for (k, m) in sel.kernels.iter().zip(metrics.iter()) {
        let valid =
            !m.timed_out && !m.constant_output && m.parity_failures == 0 && m.alloc_bytes == 0;
        let speedup = if valid {
            m.rustc_ns * m.zero_ns.max(1e-6).recip()
        } else {
            0.0
        };
        let failure_class = classify_executed_kernel(k, m, speedup);
        total_alloc_bytes = total_alloc_bytes.saturating_add(m.alloc_bytes);
        total_parity_failures = total_parity_failures.saturating_add(m.parity_failures);
        timeouts += usize::from(m.timed_out);
        constant_outputs += usize::from(m.constant_output);
        if valid {
            all_ratios.push(speedup);
            match k.stratum {
                Stratum::SmallScalar => s_ratios.push(speedup),
                Stratum::MediumBranch => m_ratios.push(speedup),
                Stratum::LoopSimd => l_ratios.push(speedup),
            }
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
            detail: m.first_err.clone(),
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
    if timeouts > 0 {
        failure_reasons.push(format!("precondition_timeouts={timeouts}"));
    }
    if constant_outputs > 0 {
        failure_reasons.push(format!("constant_outputs={constant_outputs}"));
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
