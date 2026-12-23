//! Formatting helpers for `--deps`, `--perf`, and `--fuzz-tv` CLI reports.

use crate::audit::catalyze::{json_escape, md_cell};
use crate::audit::{CatalyzeReport, DepGraphReport, LintReport};
use crate::cli::bench_h2h::H2hFormat;
use crate::cli::closed_loop::ClosedLoopAuditReport;
use crate::cli::offload_tier::{AuditOffloadSummary, OffloadTier};
use crate::ir::LoopSelectorId;
use crate::tv::FuzzTvReport;
use std::collections::BTreeMap;
use std::fmt::Write as _;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OutputFormat {
    Text,
    Md,
    Json,
}

fn md_kv_table(title: &str, rows: &[(&str, String)]) -> String {
    let mut s = format!("# {title}\n\n| Metric | Value |\n| --- | --- |\n");
    for (k, v) in rows {
        let _ = writeln!(s, "| {k} | {v} |");
    }
    s
}

pub(crate) fn format_deps(
    r: &DepGraphReport,
    rc: Option<&CatalyzeReport>,
    fmt: OutputFormat,
) -> String {
    let sum = r.total_tcb_compiled_fns + r.total_static_prover_fns;
    let ratio = if sum > 0 {
        (r.total_tcb_compiled_fns * 1000) / sum
    } else {
        0
    };
    let (obs, mobs, zobs, ed, med) = rc.map_or((0, 0, 0, 0, 0), |c| {
        (
            c.obligations_checked,
            c.mir_obligations_checked,
            c.zero_obligation_mir_fns,
            c.effect_density_permille,
            c.mir_mean_effect_density_permille,
        )
    });
    match fmt {
        OutputFormat::Md => {
            let mk = format!(
                "| Overall M_obs (permille) | {} |\n",
                r.overall_m_obs_permille
            );
            let ex = format!(
                "{mk}| Obligations Checked | {obs} |\n| MIR Obligations Checked | {mobs} |\n\
                 | Zero-Obligation MIR Fns | {zobs} |\n| Effect Density (permille) | {ed} |\n\
                 | MIR Mean Effect Density (permille) | {med} |\n"
            );
            r.to_markdown().replacen(&mk, &ex, 1)
        }
        OutputFormat::Json => {
            let ex = format!(
                ",\"obligations_checked\":{obs},\"mir_obligations_checked\":{mobs},\
                 \"zero_obligation_mir_fns\":{zobs},\"effect_density_permille\":{ed},\
                 \"mir_mean_effect_density_permille\":{med},\"rows\":["
            );
            r.to_json().replacen(",\"rows\":[", &ex, 1)
        }
        OutputFormat::Text => {
            let (rt, tc, vt, tt, uc) = (
                &r.root_target,
                r.total_crates,
                r.verified_tarballs,
                r.tampered_tarballs,
                r.uncached_crates,
            );
            let (tcb, sp, am, hs, pr, cn) = (
                r.total_tcb_compiled_fns,
                r.total_static_prover_fns,
                r.total_async_mealy_fns,
                r.total_host_shell_fns,
                r.total_proven_fns,
                r.total_censored_fns,
            );
            let (spl, se, mo, us) = (
                r.total_spills,
                r.total_safety_errors,
                r.overall_m_obs_permille,
                r.elapsed_us,
            );
            let mut s = format!(
                "[ZERO-DEPS] target={rt} crates={tc} verified_tarballs={vt} tampered={tt} uncached={uc} tcb_compiled={tcb} static_prover={sp} async_mealy={am} host_shell={hs} proven={pr} censored={cn} tcb_mir_ratio_permille={ratio} obligations_checked={obs} mir_obligations_checked={mobs} zero_obligation_mir_fns={zobs} effect_density_permille={ed} mir_mean_effect_density_permille={med} spills={spl} hot_spills={spl} safety_errors={se} m_obs_permille={mo} wall={us}us\n"
            );
            for f in r.findings.iter().take(20) {
                let (cd, ci, fl, ln, dt) = (&f.code, &f.crate_id, &f.file, f.line, &f.detail);
                let _ = writeln!(s, "  [FINDING {cd}] {ci} {fl}:L{ln} -- {dt}");
            }
            s
        }
    }
}

pub(crate) fn format_fuzz_tv(r: &FuzzTvReport, fmt: OutputFormat) -> String {
    let (sd, gn, ok, tv, un, uk) = (
        r.seed,
        r.generated,
        r.compiled_ok,
        r.tcb_verified,
        r.z3_unsat,
        r.z3_unknown,
    );
    let (de, ep, so, rj, ms) = (
        r.z3_decode_errors,
        r.exec_parity_ok,
        r.sound_outliers,
        r.rejected_fail_closed,
        r.elapsed_ms,
    );
    match fmt {
        OutputFormat::Text => format!(
            "[ZERO-FUZZ-TV] seed=0x{sd:016x} generated={gn} compiled_ok={ok} tcb_verified={tv} z3_unsat={un} z3_unknown={uk} z3_decode_errors={de} exec_parity_ok={ep} sound_outliers={so} rejected_fail_closed={rj} elapsed_ms={ms}"
        ),
        OutputFormat::Md => md_kv_table(
            "Zero Blind Fuzz TV Report",
            &[
                ("Seed", format!("`0x{sd:016x}`")),
                ("Generated", gn.to_string()),
                ("Compiled OK", ok.to_string()),
                ("TCB Verified", tv.to_string()),
                ("Z3 UNSAT", un.to_string()),
                ("Z3 Unknown", uk.to_string()),
                ("Z3 Decode Errors", de.to_string()),
                ("Exec Parity OK", ep.to_string()),
                ("Sound Outliers", so.to_string()),
                ("Rejected Fail-Closed", rj.to_string()),
                ("Elapsed (ms)", ms.to_string()),
            ],
        ),
        OutputFormat::Json => format!(
            "{{\"seed\":{sd},\"seed_hex\":\"0x{sd:016x}\",\"generated\":{gn},\"compiled_ok\":{ok},\"tcb_verified\":{tv},\"z3_unsat\":{un},\"z3_unknown\":{uk},\"z3_decode_errors\":{de},\"exec_parity_ok\":{ep},\"sound_outliers\":{so},\"rejected_fail_closed\":{rj},\"elapsed_ms\":{ms}}}"
        ),
    }
}

pub(crate) fn format_perf(r: &LintReport, fmt: OutputFormat) -> String {
    let (fs, ls, bs, ec, wc) = (
        r.files_scanned,
        r.lines_scanned,
        r.bytes_scanned,
        r.error_count(),
        r.warning_count(),
    );
    let (pf, ph, us) = (r.perf_findings.len(), r.perf_high_count(), r.elapsed_us);
    match fmt {
        OutputFormat::Text => {
            let mut s = format!(
                "[ZERO-PERF] files={fs} lines={ls} bytes={bs} safety_errors={ec} safety_warnings={wc} perf_findings={pf} perf_high={ph} wall={us}us\n"
            );
            for f in &r.perf_findings {
                let (rc, sv, fl, l1, l2) = (
                    f.rule.code(),
                    f.severity.as_str(),
                    &f.file,
                    f.line,
                    f.end_line,
                );
                let (fnm, pc, sm, sg) = (&f.fn_name, f.penalty_cycles, &f.summary, &f.suggestion);
                let _ = writeln!(
                    s,
                    "  [{rc} {sv}] {fl}:L{l1}-L{l2} fn={fnm} penalty={pc}c -- {sm} | {sg}"
                );
            }
            s
        }
        OutputFormat::Md => {
            let mut s = md_kv_table(
                "Zero Audit Performance Report",
                &[
                    ("Files Scanned", fs.to_string()),
                    ("Lines Scanned", ls.to_string()),
                    ("Safety Errors", ec.to_string()),
                    ("Safety Warnings", wc.to_string()),
                    ("Perf Findings", pf.to_string()),
                    ("Perf High Severity", ph.to_string()),
                ],
            );
            if !r.perf_findings.is_empty() {
                s.push_str("\n| Rule | Severity | Location | Function | Penalty (cycles) | Summary |\n| --- | --- | --- | --- | --- | --- |\n");
                for f in &r.perf_findings {
                    let loc = md_cell(&format!("{}:L{}", f.file, f.line));
                    let (rc, sv, fnm, sm) = (
                        md_cell(f.rule.code()),
                        md_cell(f.severity.as_str()),
                        md_cell(&f.fn_name),
                        md_cell(&f.summary),
                    );
                    let _ = writeln!(
                        s,
                        "| `{rc}` | `{sv}` | `{loc}` | `{fnm}` | {} | {sm} |",
                        f.penalty_cycles
                    );
                }
            }
            s
        }
        OutputFormat::Json => {
            let mut s = format!(
                "{{\"files_scanned\":{fs},\"lines_scanned\":{ls},\"bytes_scanned\":{bs},\"safety_errors\":{ec},\"safety_warnings\":{wc},\"perf_findings_count\":{pf},\"perf_high_count\":{ph},\"elapsed_us\":{us},\"perf_findings\":["
            );
            for (idx, f) in r.perf_findings.iter().enumerate() {
                if idx > 0 {
                    s.push(',');
                }
                let (fl, fnm, rc, sv) = (
                    json_escape(&f.file),
                    json_escape(&f.fn_name),
                    json_escape(f.rule.code()),
                    json_escape(f.severity.as_str()),
                );
                let (sm, sg, l1, l2, pc) = (
                    json_escape(&f.summary),
                    json_escape(&f.suggestion),
                    f.line,
                    f.end_line,
                    f.penalty_cycles,
                );
                let _ = write!(
                    s,
                    "{{\"file\":{fl},\"line\":{l1},\"end_line\":{l2},\"fn_name\":{fnm},\"rule\":{rc},\"severity\":{sv},\"penalty_cycles\":{pc},\"summary\":{sm},\"suggestion\":{sg}}}"
                );
            }
            s.push_str("]}");
            s
        }
    }
}

fn strip_mir_impl_spans(name: &str) -> String {
    let bytes = name.as_bytes();
    let mut out = String::with_capacity(name.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let mut depth = 1usize;
            let mut j = i + 1;
            while j < bytes.len() && depth > 0 {
                if bytes[j] == b'<' {
                    depth += 1;
                } else if bytes[j] == b'>' && !(j > i + 1 && matches!(bytes[j - 1], b'-' | b'=')) {
                    depth -= 1;
                }
                j += 1;
            }
            if depth == 0 {
                let inner_low = name[i + 1..j - 1].to_ascii_lowercase();
                let is_span = inner_low.starts_with("impl at ")
                    || inner_low.contains(" at /")
                    || (inner_low.contains(" at ") && inner_low.contains(".rs:"));
                if is_span {
                    i = j;
                    continue;
                }
            }
        }
        let ch = name[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

pub fn has_crypto_name_token(low: &str) -> bool {
    const EXACT: [&str; 12] = [
        "sha", "sha1", "sha2", "sha3", "sha256", "sha384", "sha512", "aes", "gcm", "subtle",
        "salsa", "salsa20",
    ];
    const PFX: [&str; 19] = [
        "sha1",
        "sha2",
        "sha3",
        "sha512",
        "chacha",
        "poly1305",
        "blake",
        "aes1",
        "aes2",
        "hmac",
        "hkdf",
        "pbkdf",
        "ed25519",
        "edwards25519",
        "x25519",
        "curve25519",
        "keccak",
        "argon2",
        "scrypt",
    ];
    let norm = strip_mir_impl_spans(low).to_ascii_lowercase();
    for id in norm.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        let segs: Vec<&str> = id.split('_').filter(|s| !s.is_empty()).collect();
        if segs
            .iter()
            .any(|&s| EXACT.contains(&s) || PFX.iter().any(|p| s.starts_with(p)))
            || segs.windows(2).any(|w| {
                matches!(
                    (w[0], w[1]),
                    ("constant", "time")
                        | ("ct", "eq")
                        | ("verify", "tag")
                        | ("utf8", "ascii")
                        | ("hex", "encode")
                )
            })
        {
            return true;
        }
    }
    false
}

fn closed_loop_scalar_rows(rep: &ClosedLoopAuditReport) -> [(&'static str, u64); 24] {
    [
        ("crate_count", rep.crate_count as u64),
        ("total_fns", rep.total_fns as u64),
        ("fe_lowered_fns", rep.fe_lowered_fns as u64),
        ("compiled_fns", rep.compiled_fns as u64),
        ("rejected_fns", rep.rejected_fns as u64),
        ("recursive_sccs", rep.recursive_sccs as u64),
        (
            "total_multi_version_bytes",
            rep.total_multi_version_bytes as u64,
        ),
        (
            "total_cold_bailout_bytes",
            rep.total_cold_bailout_bytes as u64,
        ),
        (
            "tier0_baseline_evictions",
            rep.tier0_baseline_evictions as u64,
        ),
        ("ct_auto_audited", rep.ct_auto_audited as u64),
        ("ct_auto_audit_pass", rep.ct_auto_audit_pass as u64),
        ("ct_pgo_blocked_count", rep.ct_pgo_blocked_count as u64),
        ("total_lines", rep.total_lines as u64),
        ("wall_us", rep.wall_us),
        ("mir_extract_us", rep.mir_extract_us),
        ("zero_compile_us", rep.zero_compile_us),
        ("compile_loc_per_sec", rep.compile_loc_per_sec),
        ("zero_compile_loc_per_sec", rep.zero_compile_loc_per_sec),
        ("zero_compile_us_per_fn", rep.zero_compile_us_per_fn),
        ("leaf_calls_inlined", rep.leaf_calls_inlined as u64),
        (
            "leaf_host_effects_dissolved",
            rep.leaf_host_effects_dissolved as u64,
        ),
        ("total_code_bytes", rep.total_code_bytes as u64),
        ("total_insns", rep.total_insns as u64),
        ("total_energy_pj", rep.total_energy_pj),
    ]
}

fn push_selector_map_json(dst: &mut String, counts: &BTreeMap<LoopSelectorId, usize>) {
    dst.push('{');
    let mut first = true;
    for (sel, cnt) in counts {
        if !first {
            dst.push(',');
        }
        first = false;
        let _ = write!(dst, "\"{}\":{cnt}", sel.as_str());
    }
    dst.push('}');
}

/// Formats `ClosedLoopAuditReport` with Tier-0 immunity, cold bailout bytes,
/// CT-PGO blocking, energy telemetry, and compile-throughput speedometers (`text`, `md`, or `json`).
#[must_use]
pub fn format_closed_loop_audit_report(rep: &ClosedLoopAuditReport, format: H2hFormat) -> String {
    let rows = closed_loop_scalar_rows(rep);
    match format {
        H2hFormat::Json => {
            let mut out = format!("{{\"source_dir\":{}", json_escape(&rep.source_dir));
            for &(key, val) in &rows {
                let _ = write!(out, ",\"{key}\":{val}");
            }
            let _ = write!(
                out,
                ",\"compile_us_per_fn\":{},\"l1i_cap_respected\":{},\"energy_source\":{},\"active_profile_sha256\":{}",
                rep.compile_us_per_fn,
                rep.l1i_cap_respected,
                json_escape(&rep.energy_source),
                json_escape(&rep.active_profile_sha256)
            );
            out.push_str(",\"selector_win_counts\":");
            push_selector_map_json(&mut out, &rep.selector_win_counts);
            out.push_str(",\"selector_unique_wins\":");
            push_selector_map_json(&mut out, &rep.selector_unique_wins);
            out.push_str(",\"apoptosis_eligible\":[");
            for (idx, sel) in rep.apoptosis_eligible.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let _ = write!(out, "\"{}\"", sel.as_str());
            }
            out.push_str("]}");
            out
        }
        H2hFormat::Md => {
            let mut kv: Vec<(&str, String)> =
                rows.iter().map(|&(k, v)| (k, v.to_string())).collect();
            kv.push(("compile_us_per_fn", rep.compile_us_per_fn.to_string()));
            kv.push(("l1i_cap_respected", rep.l1i_cap_respected.to_string()));
            kv.push(("energy_source", rep.energy_source.clone()));
            kv.push(("active_profile_sha256", rep.active_profile_sha256.clone()));
            md_kv_table(&format!("Closed-Loop Audit ({})", rep.source_dir), &kv)
        }
        H2hFormat::Text => {
            let mut out = format!("[CLOSED-LOOP-AUDIT] dir={}", rep.source_dir);
            for &(key, val) in &rows {
                let _ = write!(out, " {key}={val}");
            }
            let _ = writeln!(
                out,
                " compile_us_per_fn={} l1i_cap={} energy_source={} profile_sha256={}",
                rep.compile_us_per_fn,
                rep.l1i_cap_respected,
                rep.energy_source,
                rep.active_profile_sha256
            );
            for (sel, cnt) in &rep.selector_win_counts {
                let uniq = rep.selector_unique_wins.get(sel).copied().unwrap_or(0);
                let _ = writeln!(
                    out,
                    "  selector={} wins={cnt} unique_wins={uniq}",
                    sel.as_str()
                );
            }
            if !rep.apoptosis_eligible.is_empty() {
                let names: Vec<&str> = rep.apoptosis_eligible.iter().map(|s| s.as_str()).collect();
                let _ = writeln!(out, "  apoptosis_eligible={}", names.join(","));
            }
            for finding in &rep.ct_auto_audit_findings {
                let _ = writeln!(out, "  ct_finding={finding}");
            }
            out
        }
    }
}

/// Formats [`AuditOffloadSummary`] as developer text or structured JSON.
#[must_use]
pub fn format_honest_audit(s: &AuditOffloadSummary, json: bool) -> String {
    if json {
        let ct: Vec<String> = s.ct_findings.iter().map(|x| json_escape(x)).collect();
        let zb: Vec<String> = s
            .zipf_blockers
            .iter()
            .map(|b| {
                format!(
                    "{{\"kind\":{},\"count\":{},\"weight\":{}}}",
                    json_escape(b.code),
                    b.count,
                    b.total_weight
                )
            })
            .collect();
        let recs: Vec<String> = s
            .records
            .iter()
            .filter_map(|r| {
                r.assessment
                    .as_ref()
                    .filter(|a| {
                        matches!(
                            a.tier,
                            OffloadTier::NativeElf | OffloadTier::Avx2OffloadRecommended
                        )
                    })
                    .map(|a| {
                        format!(
                            "{{\"file\":{},\"fn_name\":{},\"line\":{},\"tier\":{},\"predicted_speedup\":{:.2},\"direct_insns\":{},\"code_len\":{},\"reason\":{}}}",
                            json_escape(&r.file),
                            json_escape(&r.fn_name),
                            r.line,
                            json_escape(r.tier.as_str()),
                            a.predicted_speedup,
                            a.direct_insns,
                            a.code_len,
                            json_escape(a.reason)
                        )
                    })
            })
            .collect();
        return format!(
            "{{\"path\":{},\"files\":{},\"loc\":{},\"loc_per_sec\":{},\"wall_us\":{},\"total_fns\":{},\"fe_lowered_fns\":{},\"audited_safe\":{},\"native_elf\":{},\"avx2_offload_recommended\":{},\"eligible_avx2_kernels\":{},\"host_shell\":{},\"rejected_fns\":{},\"censored_fns\":{},\"safety_discharged\":{},\"safety_flagged\":{},\"safety_errors\":{},\"safety_warnings\":{},\"ct_audited\":{},\"ct_passed\":{},\"ct_blocked\":{},\"ct_alerts\":{},\"l1i_cap_respected\":{},\"ct_findings\":[{}],\"zipf_blockers\":[{}],\"offload_records\":[{}]}}",
            json_escape(&s.path),
            s.files,
            s.loc,
            s.loc_per_sec,
            s.wall_us,
            s.total_fns,
            s.fe_lowered_fns,
            s.audited_safe,
            s.native_elf,
            s.avx2_offload_recommended,
            s.avx2_offload_recommended,
            s.host_shell,
            s.rejected_fns,
            s.censored_fns,
            s.safety_discharged,
            s.safety_flagged,
            s.safety_errors,
            s.safety_warnings,
            s.ct_audited,
            s.ct_passed,
            s.ct_blocked,
            s.ct_alerts,
            s.l1i_cap_respected,
            ct.join(","),
            zb.join(","),
            recs.join(",")
        );
    }
    let mut out = format!(
        "zero audit: path={} files={} loc={} loc_per_sec={} wall_ms={:.2}\n\
         safety: discharged={} flagged={} (errors={} warnings={} censored={}) l1i_cap={}\n\
         ct: audited={} passed={} blocked={} alerts={}\n\
         offload: audited_safe={} native_elf={} avx2_offload_recommended={} eligible_avx2_kernels={} host_shell={} total_fns={} fe_lowered={} rejected={}",
        s.path,
        s.files,
        s.loc,
        s.loc_per_sec,
        s.wall_us as f64 / 1_000.0,
        s.safety_discharged,
        s.safety_flagged,
        s.safety_errors,
        s.safety_warnings,
        s.censored_fns,
        s.l1i_cap_respected,
        s.ct_audited,
        s.ct_passed,
        s.ct_blocked,
        s.ct_alerts,
        s.audited_safe,
        s.native_elf,
        s.avx2_offload_recommended,
        s.avx2_offload_recommended,
        s.host_shell,
        s.total_fns,
        s.fe_lowered_fns,
        s.rejected_fns
    );
    if !s.zipf_blockers.is_empty() {
        let p: Vec<String> = s
            .zipf_blockers
            .iter()
            .map(|b| format!("{}={}(w={})", b.code, b.count, b.total_weight))
            .collect();
        let _ = write!(out, "\nzipf_blockers: {}", p.join(" "));
    }
    for x in &s.ct_findings {
        let _ = write!(out, "\n  ct_alert: {x}");
    }
    out
}
