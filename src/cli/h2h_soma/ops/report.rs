//! Markdown/Text and JSON formatting for `--h2h-soma-replay` reports.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::path::Path;

use crate::cli::bench_h2h::H2hFormat;

use super::super::types::SomaReplayReport;
use super::replay::execute_soma_replay;

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

/// Formats a [`SomaReplayReport`] as Markdown/Text or JSON.
#[must_use]
pub fn format_soma_replay_report(rep: &SomaReplayReport, format: H2hFormat) -> String {
    match format {
        H2hFormat::Json => {
            let mut s = format!(
                "{{\"source_dir\":\"{}\",\"used_fallback\":{},\"candidates_discovered\":{},\"replayed_count\":{},\"total_fns_scanned\":{},\"total_loop_fns\":{},\"monoid_hits\":{},\"monoid_hit_rate\":{:.6},\"total_s_zero_us\":{:.2},\"total_tcb_us\":{:.2},\"rows\":[",
                json_escape(&rep.source_dir),
                rep.used_fallback,
                rep.candidates_discovered,
                rep.replayed_count,
                rep.total_fns_scanned,
                rep.total_loop_fns,
                rep.monoid_hits,
                rep.monoid_hit_rate,
                rep.total_s_zero_us,
                rep.total_tcb_us
            );
            for (idx, r) in rep.rows.iter().enumerate() {
                if idx > 0 {
                    s.push(',');
                }
                let _ = write!(
                    s,
                    "{{\"fn_name\":\"{}\",\"source_file\":\"{}\",\"line\":{},\"frontend\":\"{}\",\"s_zero_us\":{:.2},\"tcb_us\":{:.2},\"b_inner\":{},\"h_spill\":{},\"insns\":{},\"code_bytes\":{},\"proof_tier\":\"{}\",\"s1_out\":\"{:#x}\",\"s2_out\":\"{:#x}\"}}",
                    json_escape(&r.fn_name),
                    json_escape(&r.source_file),
                    r.line,
                    json_escape(&r.frontend),
                    r.s_zero_us,
                    r.tcb_us,
                    r.b_inner,
                    r.h_spill,
                    r.insns,
                    r.code_bytes,
                    r.proof_tier.as_str(),
                    r.s1_out,
                    r.s2_out
                );
            }
            s.push_str("]}");
            s
        }
        H2hFormat::Md | H2hFormat::Text => {
            let mut s = String::new();
            let _ = writeln!(
                s,
                "## Unmodified SOMA native_elf Live Replay (dir={}, fallback={}, replayed={})\n",
                rep.source_dir, rep.used_fallback, rep.replayed_count
            );
            let _ = writeln!(
                s,
                "| Function | Source | S_zero (us) | TCB (us) | B_inner | H_spill | Insns | Proof Tier | S1 != S2 |"
            );
            let _ = writeln!(s, "|---|---|---:|---:|---:|---:|---:|---|---|");
            for r in &rep.rows {
                let _ = writeln!(
                    s,
                    "| `{}` | `{}:{}` | {:.1} | {:.1} | {} | {} | {} | `{}` | `{:#x} != {:#x}` |",
                    r.fn_name,
                    r.source_file,
                    r.line,
                    r.s_zero_us,
                    r.tcb_us,
                    r.b_inner,
                    r.h_spill,
                    r.insns,
                    r.proof_tier.as_str(),
                    r.s1_out,
                    r.s2_out
                );
            }
            let _ = writeln!(
                s,
                "\nSoma Replay Summary: replayed={}/{}, total_fns_scanned={}, total_loop_fns={}, monoid_hits={}, monoid_hit_rate={:.4}, total_s_zero_us={:.1} us, total_tcb_us={:.1} us",
                rep.replayed_count,
                rep.candidates_discovered,
                rep.total_fns_scanned,
                rep.total_loop_fns,
                rep.monoid_hits,
                rep.monoid_hit_rate,
                rep.total_s_zero_us,
                rep.total_tcb_us
            );
            s
        }
    }
}

/// Runs `--h2h-soma-replay` on `dir` (or default SOMA/fallback path) and formats the report.
pub fn run_soma_replay_cli(dir: Option<&Path>, format: H2hFormat) -> Result<String, String> {
    let rep = execute_soma_replay(dir, None)?;
    Ok(format_soma_replay_report(&rep, format))
}
