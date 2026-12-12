//! v0.3.1 Tri-Regime Holdout accounting and formatting helpers.
//!
//! Independently re-verifies every `GuardedSafeBailout` function through unmodified
//! `crate::tcb::check_safety` and enforces zero Regime II -> Regime I inflation.

#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;

use crate::audit::scanner::{load_crate_sources, scan_module_items};
use crate::cli::bench_h2h::H2hFormat;
use crate::cli::scorecard::funnel::{build_mir_lookup, lower_fn_for_funnel};
use crate::cli::scorecard::types::{ScorecardSomaExec, ScorecardTriRegimeHoldout};
use crate::ir::{Function, Op, RvsdgModule};
use crate::opt::{
    GUARDED_BAILOUT_HOST_TAG, LEAN_GUARDED_BAILOUT_SHA256, VerificationRegime, analyze_function,
    synthesize_guarded_bailout,
};
use crate::tcb::{check_safety, sha256_hex};

/// Returns `true` iff `func` contains any `Op::HostEffect` with `GUARDED_BAILOUT_HOST_TAG`.
#[must_use]
pub fn function_has_guarded_bailout_tag(func: &Function) -> bool {
    func.nodes.iter().any(|n| {
        matches!(
            n.op,
            Op::HostEffect { op_tag, .. } if op_tag == GUARDED_BAILOUT_HOST_TAG
        )
    })
}

/// Independently verifies `func` via `analyze_function` + unmodified `check_safety`.
#[must_use]
pub fn verify_function_tcb_unmodified(func: &Function) -> bool {
    analyze_function(func)
        .and_then(|fix| {
            let m = RvsdgModule {
                name: func.name.clone(),
                functions: vec![func.clone()],
                entry: 0,
            };
            check_safety(&m, &fix.witness)
        })
        .is_ok()
}

/// Verifies `lean/ZeroGuardedBailoutSpec.lean` matches `LEAN_GUARDED_BAILOUT_SHA256`.
#[must_use]
pub fn verify_guarded_bailout_lean_digest(workspace_root: &Path) -> bool {
    let path = workspace_root
        .join("lean")
        .join("ZeroGuardedBailoutSpec.lean");
    let Ok(bytes) = fs::read(&path) else {
        return false;
    };
    sha256_hex(&bytes) == LEAN_GUARDED_BAILOUT_SHA256
}

/// Classifies lowered functions into disjoint Tri-Regime buckets with zero Regime II -> I inflation.
#[must_use]
pub fn classify_tri_regime_functions(
    funcs: &[Function],
    source_dir: String,
    lean_guarded_bailout_sha256_ok: bool,
) -> ScorecardTriRegimeHoldout {
    let mut r1 = 0usize;
    let mut r2 = 0usize;
    let mut r3 = 0usize;
    let mut r2_reverified = 0usize;
    let mut inflation = 0usize;

    for func in funcs {
        let has_tag = function_has_guarded_bailout_tag(func);
        if verify_function_tcb_unmodified(func) {
            if has_tag {
                inflation += 1;
                r2 += 1;
                r2_reverified += 1;
            } else {
                r1 += 1;
            }
            continue;
        }
        let rep = synthesize_guarded_bailout(func);
        match rep.regime {
            VerificationRegime::UncondProven => {
                inflation += 1;
                r3 += 1;
            }
            VerificationRegime::GuardedSafeBailout => {
                r2 += 1;
                if let Some(guarded_fn) = rep.guarded_fn.as_ref()
                    && verify_function_tcb_unmodified(guarded_fn)
                {
                    r2_reverified += 1;
                }
            }
            VerificationRegime::UnprovenOpaque => {
                r3 += 1;
            }
        }
    }

    let total_lowered_fns = funcs.len();
    let pass = total_lowered_fns > 0
        && (r1 + r2 + r3 == total_lowered_fns)
        && r2_reverified == r2
        && inflation == 0
        && lean_guarded_bailout_sha256_ok;

    ScorecardTriRegimeHoldout {
        source_dir,
        total_lowered_fns,
        regime1_uncond_proven: r1,
        regime2_guarded_safe_bailout: r2,
        regime3_unproven_opaque: r3,
        regime2_tcb_reverified: r2_reverified,
        regime2_to_regime1_inflation_count: inflation,
        lean_guarded_bailout_sha256_ok,
        pass,
    }
}

/// Scans `dir`, lowers eligible Rust functions, and computes [`ScorecardTriRegimeHoldout`].
pub fn evaluate_tri_regime_holdout(
    dir: &Path,
    workspace_root: &Path,
) -> Result<ScorecardTriRegimeHoldout, String> {
    let sources = load_crate_sources(dir, &[], true)?;
    let mir_map = build_mir_lookup(&sources);
    let mut lowered = Vec::new();
    for (file, src) in &sources {
        let (canon, mir, masked) = mir_map.file_context(file, src);
        let masked_lines: Vec<&str> = masked.lines().collect();
        let lines: Vec<&str> = src.lines().collect();
        let scanned = scan_module_items(src, true);
        for f in &scanned.fns {
            let start = f.doc_start_line.saturating_sub(1).min(lines.len());
            let end = f.end_line.min(lines.len());
            let fn_src = if start < end {
                lines[start..end].join("\n")
            } else {
                String::new()
            };
            if let Some(func) = lower_fn_for_funnel(&fn_src, f, &canon, &masked_lines, mir) {
                lowered.push(func);
            }
        }
    }
    let lean_ok = verify_guarded_bailout_lean_digest(workspace_root);
    Ok(classify_tri_regime_functions(
        &lowered,
        dir.display().to_string(),
        lean_ok,
    ))
}

fn format_kv_slice(format: H2hFormat, fields: &[(&str, String, bool)]) -> String {
    match format {
        H2hFormat::Json => {
            let mut out = String::from("{");
            for (idx, (k, v, is_str)) in fields.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push('"');
                out.push_str(k);
                out.push_str("\":");
                if *is_str {
                    out.push('"');
                    out.push_str(&v.replace('\\', "\\\\").replace('"', "\\\""));
                    out.push('"');
                } else {
                    out.push_str(v);
                }
            }
            out.push('}');
            out
        }
        H2hFormat::Md | H2hFormat::Text => fields
            .iter()
            .filter(|(k, _, _)| *k != "source_dir")
            .map(|(k, v, _)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(" "),
    }
}

/// Formats [`ScorecardSomaExec`] as JSON or Text/Md.
#[must_use]
pub fn format_soma_exec_slice(rep: &ScorecardSomaExec, format: H2hFormat) -> String {
    if matches!(format, H2hFormat::Json) {
        let dir = rep.source_dir.replace('\\', "\\\\").replace('"', "\\\"");
        return format!(
            "{{\"source_dir\":\"{dir}\",\"total_fns\":{},\"theta_fns\":{},\"tcb_verified_loops\":{},\"native_exec_loops\":{},\"real_monoid_hits\":{},\"parity_mismatches\":{},\"pass\":{}}}",
            rep.total_fns,
            rep.theta_fns,
            rep.tcb_verified_loops,
            rep.native_exec_loops,
            rep.real_monoid_hits,
            rep.parity_mismatches,
            rep.pass,
        );
    }
    format!(
        "pass={} total_fns={} theta_fns={} tcb_verified_loops={} native_exec_loops={} real_monoid_hits={} parity_mismatches={}",
        rep.pass,
        rep.total_fns,
        rep.theta_fns,
        rep.tcb_verified_loops,
        rep.native_exec_loops,
        rep.real_monoid_hits,
        rep.parity_mismatches,
    )
}

/// Formats [`ScorecardTriRegimeHoldout`] as JSON or Text/Md.
#[must_use]
pub fn format_tri_regime_slice(rep: &ScorecardTriRegimeHoldout, format: H2hFormat) -> String {
    format_kv_slice(
        format,
        &[
            ("source_dir", rep.source_dir.clone(), true),
            (
                "total_lowered_fns",
                rep.total_lowered_fns.to_string(),
                false,
            ),
            (
                "regime1_uncond_proven",
                rep.regime1_uncond_proven.to_string(),
                false,
            ),
            (
                "regime2_guarded_safe_bailout",
                rep.regime2_guarded_safe_bailout.to_string(),
                false,
            ),
            (
                "regime3_unproven_opaque",
                rep.regime3_unproven_opaque.to_string(),
                false,
            ),
            (
                "regime2_tcb_reverified",
                rep.regime2_tcb_reverified.to_string(),
                false,
            ),
            (
                "regime2_to_regime1_inflation_count",
                rep.regime2_to_regime1_inflation_count.to_string(),
                false,
            ),
            (
                "lean_guarded_bailout_sha256_ok",
                rep.lean_guarded_bailout_sha256_ok.to_string(),
                false,
            ),
            ("pass", rep.pass.to_string(), false),
        ],
    )
}
