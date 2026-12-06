//! Disassembly inspection (`objdump -d`), root-cause `FailureClass` taxonomy,
//! and report formatting for `zero --harvest-bench`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use crate::audit::catalyze::json_escape;
use crate::cli::bench_h2h::H2hFormat;

use super::types::{FailureClass, HarvestReport, HarvestRow, HarvestedKernel, Stratum};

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
                    "{{\"id\":\"{}\",\"crate\":\"{}\",\"fn\":\"{}\",\"stratum\":\"{}\",\"zero_ns\":{:.4},\"rustc_ns\":{:.4},\"speedup\":{:.4},\"zero_insns\":{},\"rustc_insns\":{},\"rustc_has_ymm\":{},\"alloc_bytes\":{},\"parity_failures\":{},\"failure_class\":\"{}\"}}",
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
                    r.failure_class.as_str()
                );
            }
            s.push_str("]}");
            s
        }
        H2hFormat::Md | H2hFormat::Text => {
            let mut s = format!(
                "# Harvest Bench Report (S={}, M={}, L={}, Total={})\n\n\
                 - Corpus: `{}` (seed=`0x{:016x}`)\n\
                 - Crates Scanned: {}, E_987 Skipped: {}, Frontend Gaps: {}, Deduped: {}\n\
                 - Stratum S min speedup: {:.3}x (geomean {:.3}x) | M geomean: {:.3}x | L geomean: {:.3}x\n\
                 - Overall Raw Geomean: {:.3}x | Winsorized (4.0x): {:.3}x | Min: {:.3}x | P10: {:.3}x\n\
                 - Alloc Bytes: {} | Parity Failures: {} | call-reg Overhead Delta: {:.4} ns | Self-Check: {} | Gate Pass: {}\n\n",
                rep.count_s,
                rep.count_m,
                rep.count_l,
                rep.total_kernels,
                rep.corpus_dir,
                rep.seed,
                rep.total_crates_scanned,
                rep.excluded_e987_skipped,
                rep.frontend_lowering_gaps,
                rep.duplicates_deduped,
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
            if !rep.failure_reasons.is_empty() {
                let _ = writeln!(s, "\nFailure Reasons: {}", rep.failure_reasons.join("; "));
            }
            s
        }
    }
}
