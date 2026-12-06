//! Deterministic plain-text, Markdown, and JSON formatters for `CatalyzeReport`.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::CatalyzeReport;

/// Sanitizes a Markdown table cell so it is never blank and never breaks pipe delimiters.
#[must_use]
pub(crate) fn md_cell(s: &str) -> String {
    let cleaned = s.replace('|', "/").replace(['\n', '\r'], " ");
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        "-".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Escapes a string literal as a JSON string.
#[must_use]
pub(crate) fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn write_kv_u64(s: &mut String, tag: &str, pairs: &[(&str, u64)], suffix: &str) {
    let _ = write!(s, "[{tag}]");
    for (k, v) in pairs {
        let _ = write!(s, " {k}={v}");
    }
    s.push_str(suffix);
    s.push('\n');
}

impl CatalyzeReport {
    /// Checks exact 5-tier conservation:
    /// `tcb_compiled_fns + static_prover_fns + async_mealy_fns + host_shell_fns == proven_fns`
    /// and `proven_fns + censored_fns == fns_scanned`.
    #[must_use]
    pub fn tiers_conserved(&self) -> bool {
        let proven_sum = self.tcb_compiled_fns
            + self.static_prover_fns
            + self.async_mealy_fns
            + self.host_shell_fns;
        let evidence_sum =
            self.native_elf_fns + self.mir_barrier_tcb_fns + self.fe_fallback_tcb_fns;
        proven_sum == self.proven_fns
            && self.proven_fns + self.censored_fns == self.fns_scanned
            && evidence_sum == self.tcb_compiled_fns
    }

    /// Deterministic plain-text report.
    #[must_use]
    pub fn format_text(&self) -> String {
        let mut s = String::new();
        write_kv_u64(
            &mut s,
            "ZERO-CATALYZE",
            &[
                ("files", self.files_scanned as u64),
                ("lines", self.lines_scanned as u64),
                ("fns", self.fns_scanned as u64),
                ("proven", self.proven_fns as u64),
                ("censored", self.censored_fns as u64),
                ("compiled_kernels", self.compiled_kernels as u64),
                ("m_obs_permille", u64::from(self.m_obs_permille)),
                ("count_permille", u64::from(self.count_permille)),
                (
                    "tcb_mir_ratio_permille",
                    u64::from(self.tcb_mir_ratio_permille),
                ),
                ("obligations_checked", self.obligations_checked as u64),
                (
                    "mir_obligations_checked",
                    self.mir_obligations_checked as u64,
                ),
                (
                    "zero_obligation_mir_fns",
                    self.zero_obligation_mir_fns as u64,
                ),
                (
                    "effect_density_permille",
                    u64::from(self.effect_density_permille),
                ),
                (
                    "mir_mean_effect_density_permille",
                    u64::from(self.mir_mean_effect_density_permille),
                ),
                ("spills", self.spill_count as u64),
                ("hot_spills", self.hot_spills as u64),
                ("cold_spills", self.cold_spills as u64),
                ("safety_errors", self.safety_errors as u64),
                ("perf_findings", self.perf_findings_count as u64),
                ("wall", self.elapsed_us),
            ],
            "us",
        );
        let _ = writeln!(
            s,
            "[ZERO-TIERS] tcb_compiled={} (native_elf={} mir_barrier_tcb={} fe_fallback_tcb={} mir_fns_indexed={}) static_prover={} async_mealy={} host_shell={} censored={} conserved={}",
            self.tcb_compiled_fns,
            self.native_elf_fns,
            self.mir_barrier_tcb_fns,
            self.fe_fallback_tcb_fns,
            self.mir_fns_indexed,
            self.static_prover_fns,
            self.async_mealy_fns,
            self.host_shell_fns,
            self.censored_fns,
            self.tiers_conserved()
        );
        write_kv_u64(
            &mut s,
            "ZERO-TISSUE",
            &[
                ("host_shell", self.tissue_host_shell_fns as u64),
                ("async_fsm", self.tissue_async_fns as u64),
                ("numeric_kernel", self.numeric_kernel_fns as u64),
                ("cyclic_slice", self.cyclic_slice_fns as u64),
            ],
            "",
        );
        write_kv_u64(
            &mut s,
            "ZERO-EFFECTS",
            &[
                ("native_ops", self.effect_summary.native_ops as u64),
                (
                    "unlowered_pure_ops",
                    self.effect_summary.unlowered_pure_ops as u64,
                ),
                (
                    "capability_call_ops",
                    self.effect_summary.capability_call_ops as u64,
                ),
                (
                    "unsafe_obligation_ops",
                    self.effect_summary.unsafe_obligation_ops as u64,
                ),
                ("tcb_unlowered_pure_fns", self.tcb_unlowered_pure_fns as u64),
                (
                    "tcb_capability_call_fns",
                    self.tcb_capability_call_fns as u64,
                ),
                (
                    "tcb_unsafe_obligation_fns",
                    self.tcb_unsafe_obligation_fns as u64,
                ),
            ],
            "",
        );
        for b in self.blockers.iter().take(20) {
            let _ = writeln!(
                s,
                "  [BLOCKER {}] {}:L{} fn={} weight={} -- {}",
                b.kind.code(),
                b.file,
                b.line,
                b.fn_name,
                b.weight,
                b.detail
            );
        }
        s
    }

    /// Deterministic Markdown report with zero blank table cells.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut blocker_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
        for b in &self.blockers {
            *blocker_counts.entry(b.kind.code()).or_insert(0) += 1;
        }

        let mut s = String::new();
        let _ = writeln!(s, "# Zero Audit Catalyze Report");
        let _ = writeln!(s);
        let _ = writeln!(s, "| Metric | Value |");
        let _ = writeln!(s, "| --- | --- |");
        let _ = writeln!(s, "| Files Scanned | {} |", self.files_scanned);
        let _ = writeln!(s, "| Lines Scanned | {} |", self.lines_scanned);
        let _ = writeln!(s, "| Functions Scanned | {} |", self.fns_scanned);
        let _ = writeln!(s, "| TCB Compiled Fns | {} |", self.tcb_compiled_fns);
        let _ = writeln!(
            s,
            "| Native ELF Fns (0 HostEffect) | {} |",
            self.native_elf_fns
        );
        let _ = writeln!(s, "| MIR Barrier TCB Fns | {} |", self.mir_barrier_tcb_fns);
        let _ = writeln!(s, "| FE Fallback TCB Fns | {} |", self.fe_fallback_tcb_fns);
        let _ = writeln!(s, "| MIR Fns Indexed | {} |", self.mir_fns_indexed);
        let _ = writeln!(s, "| Static Prover Fns | {} |", self.static_prover_fns);
        let _ = writeln!(s, "| Async Mealy Fns | {} |", self.async_mealy_fns);
        let _ = writeln!(s, "| Host Shell Fns | {} |", self.host_shell_fns);
        let _ = writeln!(s, "| Proven Functions | {} |", self.proven_fns);
        let _ = writeln!(s, "| Censored Functions | {} |", self.censored_fns);
        let _ = writeln!(s, "| Compiled TCB Kernels | {} |", self.compiled_kernels);
        let _ = writeln!(s, "| M_obs (permille) | {} |", self.m_obs_permille);
        let _ = writeln!(s, "| Count (permille) | {} |", self.count_permille);
        let _ = writeln!(
            s,
            "| TCB MIR Ratio (permille) | {} |",
            self.tcb_mir_ratio_permille
        );
        let _ = writeln!(s, "| Obligations Checked | {} |", self.obligations_checked);
        let _ = writeln!(
            s,
            "| MIR Obligations Checked | {} |",
            self.mir_obligations_checked
        );
        let _ = writeln!(
            s,
            "| Zero-Obligation MIR Fns | {} |",
            self.zero_obligation_mir_fns
        );
        let _ = writeln!(
            s,
            "| Effect Density (permille) | {} |",
            self.effect_density_permille
        );
        let _ = writeln!(
            s,
            "| MIR Mean Effect Density (permille) | {} |",
            self.mir_mean_effect_density_permille
        );
        let _ = writeln!(
            s,
            "| Effect Ops (NativePure) | {} |",
            self.effect_summary.native_ops
        );
        let _ = writeln!(
            s,
            "| Effect Ops (UnloweredPure) | {} |",
            self.effect_summary.unlowered_pure_ops
        );
        let _ = writeln!(
            s,
            "| Effect Ops (CapabilityCall) | {} |",
            self.effect_summary.capability_call_ops
        );
        let _ = writeln!(
            s,
            "| Effect Ops (UnsafeObligation) | {} |",
            self.effect_summary.unsafe_obligation_ops
        );
        let _ = writeln!(
            s,
            "| TCB UnloweredPure Fns | {} |",
            self.tcb_unlowered_pure_fns
        );
        let _ = writeln!(
            s,
            "| TCB CapabilityCall Fns | {} |",
            self.tcb_capability_call_fns
        );
        let _ = writeln!(
            s,
            "| TCB UnsafeObligation Fns | {} |",
            self.tcb_unsafe_obligation_fns
        );
        let _ = writeln!(s, "| Register Spills | {} |", self.spill_count);
        let _ = writeln!(s, "| Hot Spills | {} |", self.hot_spills);
        let _ = writeln!(s, "| Cold Spills | {} |", self.cold_spills);
        let _ = writeln!(s, "| Safety Errors | {} |", self.safety_errors);
        let _ = writeln!(s, "| Perf Findings | {} |", self.perf_findings_count);
        let _ = writeln!(s);
        let _ = writeln!(s, "| Tissue Class | Functions |");
        let _ = writeln!(s, "| --- | --- |");
        let _ = writeln!(s, "| HostShell | {} |", self.tissue_host_shell_fns);
        let _ = writeln!(s, "| AsyncStateMachine | {} |", self.tissue_async_fns);
        let _ = writeln!(s, "| NumericKernel | {} |", self.numeric_kernel_fns);
        let _ = writeln!(s, "| CyclicSliceKernel | {} |", self.cyclic_slice_fns);

        if !blocker_counts.is_empty() {
            let _ = writeln!(s);
            let _ = writeln!(s, "| Blocker Kind | Count |");
            let _ = writeln!(s, "| --- | --- |");
            for (code, cnt) in blocker_counts {
                let _ = writeln!(s, "| `{}` | {} |", md_cell(code), cnt);
            }
        }
        s
    }

    /// Deterministic JSON report.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut s = String::new();
        let _ = write!(
            s,
            "{{\"files_scanned\":{},\"lines_scanned\":{},\"fns_scanned\":{},\"tcb_compiled_fns\":{},\"native_elf_fns\":{},\"mir_barrier_tcb_fns\":{},\"fe_fallback_tcb_fns\":{},\"mir_fns_indexed\":{},\"static_prover_fns\":{},\"async_mealy_fns\":{},\"host_shell_fns\":{},\"tissue_host_shell_fns\":{},\"tissue_async_fns\":{},\"numeric_kernel_fns\":{},\"cyclic_slice_fns\":{},\"proven_fns\":{},\"censored_fns\":{},\"compiled_kernels\":{},\"proven_weight\":{},\"censored_weight\":{},\"m_obs_permille\":{},\"count_permille\":{},\"tcb_mir_ratio_permille\":{},\"obligations_checked\":{},\"mir_obligations_checked\":{},\"zero_obligation_mir_fns\":{},\"effect_density_permille\":{},\"mir_mean_effect_density_permille\":{},\"effect_summary\":{{\"native_ops\":{},\"unlowered_pure_ops\":{},\"capability_call_ops\":{},\"unsafe_obligation_ops\":{}}},\"tcb_unlowered_pure_fns\":{},\"tcb_capability_call_fns\":{},\"tcb_unsafe_obligation_fns\":{},\"safety_errors\":{},\"safety_warnings\":{},\"perf_findings_count\":{},\"spill_count\":{},\"hot_spills\":{},\"cold_spills\":{},\"elapsed_us\":{},\"blockers\":[",
            self.files_scanned,
            self.lines_scanned,
            self.fns_scanned,
            self.tcb_compiled_fns,
            self.native_elf_fns,
            self.mir_barrier_tcb_fns,
            self.fe_fallback_tcb_fns,
            self.mir_fns_indexed,
            self.static_prover_fns,
            self.async_mealy_fns,
            self.host_shell_fns,
            self.tissue_host_shell_fns,
            self.tissue_async_fns,
            self.numeric_kernel_fns,
            self.cyclic_slice_fns,
            self.proven_fns,
            self.censored_fns,
            self.compiled_kernels,
            self.proven_weight,
            self.censored_weight,
            self.m_obs_permille,
            self.count_permille,
            self.tcb_mir_ratio_permille,
            self.obligations_checked,
            self.mir_obligations_checked,
            self.zero_obligation_mir_fns,
            self.effect_density_permille,
            self.mir_mean_effect_density_permille,
            self.effect_summary.native_ops,
            self.effect_summary.unlowered_pure_ops,
            self.effect_summary.capability_call_ops,
            self.effect_summary.unsafe_obligation_ops,
            self.tcb_unlowered_pure_fns,
            self.tcb_capability_call_fns,
            self.tcb_unsafe_obligation_fns,
            self.safety_errors,
            self.safety_warnings,
            self.perf_findings_count,
            self.spill_count,
            self.hot_spills,
            self.cold_spills,
            self.elapsed_us
        );
        for (idx, b) in self.blockers.iter().enumerate() {
            if idx > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"file\":{},\"fn_name\":{},\"line\":{},\"kind\":{},\"weight\":{},\"detail\":{}}}",
                json_escape(&b.file),
                json_escape(&b.fn_name),
                b.line,
                json_escape(b.kind.code()),
                b.weight,
                json_escape(&b.detail)
            );
        }
        s.push_str("]}");
        s
    }
}
