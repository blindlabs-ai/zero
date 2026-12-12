//! Deterministic pure 7-bit ASCII `text`, `md`, and `json` renderers for `ZipfProfileReport`.

use std::fmt::Write as _;

use crate::audit::catalyze::report::{json_escape, md_cell};

use super::super::types::ZipfProfileReport;

fn fmt_pct(permille: u32) -> String {
    format!("{}.{}%", permille / 10, permille % 10)
}

fn fmt_ratio(ratio_permille: u64) -> String {
    format!(
        "{}.{:02}x",
        ratio_permille / 1000,
        (ratio_permille % 1000) / 10
    )
}

fn push_bucket_json(s: &mut String, b: &crate::audit::zipf::types::ZipfBucket) {
    let (key, kind, tmpl) = (
        json_escape(&b.key),
        json_escape(&b.kind),
        json_escape(&b.template),
    );
    let (sf, sfn) = (json_escape(&b.sample_file), json_escape(&b.sample_fn));
    let _ = write!(
        s,
        "{{\"rank\":{},\"key\":{key},\"kind\":{kind},\"template\":{tmpl},\"fn_count\":{},\"total_weight\":{},\"share_permille\":{},\"cum_permille\":{},\"sample_file\":{sf},\"sample_fn\":{sfn},\"sample_line\":{}}}",
        b.rank, b.fn_count, b.total_weight, b.share_permille, b.cum_permille, b.sample_line
    );
}

impl ZipfProfileReport {
    /// Deterministic plain-text report.
    #[must_use]
    pub fn format_text(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(
            s,
            "[ZERO-ZIPF] paths={} external={} files={} lines={} fns={} proven={} censored={} conserved={} m_obs_permille={} count_permille={} censored_weight={} buckets={} wall={}us",
            self.paths.len(),
            self.audit_external,
            self.files_scanned,
            self.lines_scanned,
            self.total_fns,
            self.proven_fns,
            self.censored_fns,
            self.conserved,
            self.m_obs_permille,
            self.count_permille,
            self.total_censored_weight,
            self.total_buckets,
            self.elapsed_us
        );
        let _ = writeln!(
            s,
            "[ZERO-ZIPF-TIERS] native_elf={} mir_barrier_tcb={} fe_fallback_tcb={} static_prover={} async_mealy={} host_shell={} censored={}",
            self.native_elf_fns,
            self.mir_barrier_tcb_fns,
            self.fe_fallback_tcb_fns,
            self.static_prover_fns,
            self.async_mealy_fns,
            self.host_shell_fns,
            self.censored_fns
        );
        let _ = writeln!(
            s,
            "[ZERO-ZIPF-SPECTRAL] max_wall_us={} median_wall_us={} lambda_max_over_median={}",
            self.max_wall_us,
            self.median_wall_us,
            fmt_ratio(self.spectral_ratio_permille)
        );
        for b in &self.buckets {
            let (sh, cu) = (fmt_pct(b.share_permille), fmt_pct(b.cum_permille));
            let _ = writeln!(
                s,
                "  #{:<2} {} fns={} weight={} share={sh} cum={cu} sample={}:L{}({})",
                b.rank,
                b.key,
                b.fn_count,
                b.total_weight,
                b.sample_file,
                b.sample_line,
                b.sample_fn
            );
        }
        for t in &self.tail_files {
            let _ = writeln!(
                s,
                "  [TAIL #{:<2}] wall={}us fns={} censored={} file={}",
                t.rank, t.wall_us, t.fns_scanned, t.censored_fns, t.file
            );
        }
        s
    }

    /// Deterministic Markdown report with non-blank pipe-safe cells.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut s = String::from(
            "# Zero Zipfian Narrow-Body Profile\n\n\
             ## 7-Way Conservation & Spectral Summary\n\n\
             | Metric | Value |\n| --- | ---: |\n",
        );
        let (cw, lr) = (
            self.total_censored_weight.to_string(),
            fmt_ratio(self.spectral_ratio_permille),
        );
        let rows: [(&str, String); 22] = [
            ("Paths", md_cell(&self.paths.join(", "))),
            ("Audit External", self.audit_external.to_string()),
            ("Files Scanned", self.files_scanned.to_string()),
            ("Lines Scanned", self.lines_scanned.to_string()),
            ("Total Functions", self.total_fns.to_string()),
            ("TCB Compiled (Total)", self.tcb_compiled_fns.to_string()),
            ("Native ELF64", self.native_elf_fns.to_string()),
            ("MIR Barrier TCB", self.mir_barrier_tcb_fns.to_string()),
            ("FE Fallback TCB", self.fe_fallback_tcb_fns.to_string()),
            ("Static Prover", self.static_prover_fns.to_string()),
            ("Async Mealy", self.async_mealy_fns.to_string()),
            ("Host Shell", self.host_shell_fns.to_string()),
            ("Censored", self.censored_fns.to_string()),
            ("7-Way Conserved", self.conserved.to_string()),
            ("M_obs (permille)", self.m_obs_permille.to_string()),
            ("Count (permille)", self.count_permille.to_string()),
            ("Total Censored Weight", cw),
            ("Distinct Blocker Buckets", self.total_buckets.to_string()),
            ("Max File Wall (us)", self.max_wall_us.to_string()),
            ("Median File Wall (us)", self.median_wall_us.to_string()),
            ("Lambda_max / median", lr),
            ("Total Profile Wall (us)", self.elapsed_us.to_string()),
        ];
        for (k, v) in rows {
            let _ = writeln!(s, "| {k} | {v} |");
        }
        s.push_str(
            "\n## Zipfian Blocker Histogram\n\n\
             | Rank | Blocker Bucket | Fns | Weight | Share | Cum % | Sample Site |\n\
             | ---: | --- | ---: | ---: | ---: | ---: | --- |\n",
        );
        if self.buckets.is_empty() {
            s.push_str("| 1 | none | 0 | 0 | 0.0% | 0.0% | - |\n");
        } else {
            for b in &self.buckets {
                let site = md_cell(&format!(
                    "{}:L{} ({})",
                    b.sample_file, b.sample_line, b.sample_fn
                ));
                let (key, sh, cu) = (
                    md_cell(&b.key),
                    fmt_pct(b.share_permille),
                    fmt_pct(b.cum_permille),
                );
                let _ = writeln!(
                    s,
                    "| {} | {key} | {} | {} | {sh} | {cu} | {site} |",
                    b.rank, b.fn_count, b.total_weight
                );
            }
        }
        s.push_str(
            "\n## Spectral-Edge Tail Latency Top Files\n\n\
             | Rank | File | Fns | Censored | Wall (us) |\n\
             | ---: | --- | ---: | ---: | ---: |\n",
        );
        if self.tail_files.is_empty() {
            s.push_str("| 1 | - | 0 | 0 | 0 |\n");
        } else {
            for t in &self.tail_files {
                let f = md_cell(&t.file);
                let _ = writeln!(
                    s,
                    "| {} | {f} | {} | {} | {} |",
                    t.rank, t.fns_scanned, t.censored_fns, t.wall_us
                );
            }
        }
        s
    }

    /// Deterministic JSON report.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut s = String::from("{");
        let paths_json: Vec<String> = self.paths.iter().map(|p| json_escape(p)).collect();
        let _ = write!(
            s,
            "\"paths\":[{}],\"audit_external\":{},\"conserved\":{},",
            paths_json.join(","),
            self.audit_external,
            self.conserved
        );
        let nums: [(&str, u64); 21] = [
            ("files_scanned", self.files_scanned as u64),
            ("lines_scanned", self.lines_scanned as u64),
            ("total_fns", self.total_fns as u64),
            ("tcb_compiled_fns", self.tcb_compiled_fns as u64),
            ("native_elf_fns", self.native_elf_fns as u64),
            ("mir_barrier_tcb_fns", self.mir_barrier_tcb_fns as u64),
            ("fe_fallback_tcb_fns", self.fe_fallback_tcb_fns as u64),
            ("static_prover_fns", self.static_prover_fns as u64),
            ("async_mealy_fns", self.async_mealy_fns as u64),
            ("host_shell_fns", self.host_shell_fns as u64),
            ("proven_fns", self.proven_fns as u64),
            ("censored_fns", self.censored_fns as u64),
            ("proven_weight", self.proven_weight),
            ("total_censored_weight", self.total_censored_weight),
            ("m_obs_permille", u64::from(self.m_obs_permille)),
            ("count_permille", u64::from(self.count_permille)),
            ("max_wall_us", self.max_wall_us),
            ("median_wall_us", self.median_wall_us),
            ("spectral_ratio_permille", self.spectral_ratio_permille),
            ("elapsed_us", self.elapsed_us),
            ("total_buckets", self.total_buckets as u64),
        ];
        for (k, v) in nums {
            let _ = write!(s, "\"{k}\":{v},");
        }
        s.push_str("\"buckets\":[");
        for (i, b) in self.buckets.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            push_bucket_json(&mut s, b);
        }
        s.push_str("],\"tail_files\":[");
        for (i, t) in self.tail_files.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"rank\":{},\"file\":{},\"fns_scanned\":{},\"censored_fns\":{},\"wall_us\":{}}}",
                t.rank,
                json_escape(&t.file),
                t.fns_scanned,
                t.censored_fns,
                t.wall_us
            );
        }
        s.push_str("]}");
        s
    }
}
