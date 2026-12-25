//! Unified `--catalyze` driver routing `NumericKernel` / `CyclicSliceKernel`
//! items through the three-tier universal frontend (`kernel_fe` -> batch `rustc` MIR ->
//! permissive source) and the real `zero-opt -> zero-asm -> zero-tcb::verify_all`
//! pipeline, computing honest Wald-censored `M_obs` permille and `Count_Permille`.

pub mod effects;
pub(crate) mod prover;
pub(crate) mod report;
pub(crate) mod shift_prover;
pub(crate) mod tiers;

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::fe::kernel_fe::parse_rust_fn_permissive_with_consts;
use crate::fe::parse_rust_kernel;
use crate::ir::{ArchProfile, ElemTy, ProofTier, TrustBoundary};

pub use effects::AuditEffectSummary;
pub(crate) use report::{json_escape, md_cell};
pub use tiers::FrontendTier;
use tiers::{CrateMirMap, MirIndex, PipelineCtx, build_crate_mir_map, lower_with_tiers};

use crate::audit::lint::{
    LintFinding, LintOptions, PerfFinding, Severity, scan_rust_source_with_opts,
};
use crate::audit::poll_mealy::{PollFinding, verify_poll_mealy_source};
use crate::audit::scanner::{
    ModuleScan, ScannedFn, load_crate_sources, mask_rust_source, parallel_map_indexed,
    scan_module_items,
};
use crate::audit::tissue::{TissueKind, classify_function};

use prover::prove_non_kernel_fn;

/// Reason a function or kernel could not be certified.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BlockerKind {
    PipelineRejected,
    RegisterSpill,
    SafetyLint,
    PollMealyError,
    UnsafeHazard,
    UnguardedIndex,
    UnguardedDiv,
    UnguardedShift,
}

const BLOCKER_KIND_CODES: [&str; 8] = [
    "PIPELINE-REJECTED",
    "REG-SPILL",
    "SAFETY-LINT",
    "POLL-MEALY-ERR",
    "UNSAFE-HAZARD",
    "UNGUARDED-INDEX",
    "UNGUARDED-DIV",
    "UNGUARDED-SHIFT",
];

impl BlockerKind {
    #[must_use]
    pub const fn code(self) -> &'static str {
        BLOCKER_KIND_CODES[self as usize]
    }
}

/// Censored function or kernel blocker record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockerEntry {
    pub file: String,
    pub fn_name: String,
    pub line: usize,
    pub kind: BlockerKind,
    pub weight: u64,
    pub detail: String,
}

/// Proof-carrying certificate emitted when a kernel completes `zero-fe -> zero-opt -> zero-asm -> zero-tcb`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledKernelCert {
    pub file: String,
    pub fn_name: String,
    pub line: usize,
    pub tissue: TissueKind,
    pub arch: ArchProfile,
    pub code_bytes: usize,
    pub obligations_checked: usize,
    pub rewrite_steps_checked: usize,
    pub spill_count: usize,
    pub hot_spills: usize,
    pub cold_spills: usize,
    pub frontend: FrontendTier,
    pub host_effects: usize,
    pub total_nodes: usize,
    pub effect_density_permille: u32,
    pub effects: AuditEffectSummary,
    pub proof_tier: ProofTier,
    pub trust_boundary: TrustBoundary,
}

/// Options configuring `catalyze_source` and `catalyze_dir`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalyzeOptions {
    pub arch: ArchProfile,
    pub exclude_cfg_test: bool,
    pub audit_external: bool,
    pub include_perf: bool,
    pub skip_files: Vec<String>,
}

impl Default for CatalyzeOptions {
    fn default() -> Self {
        Self::self_audit()
    }
}

impl CatalyzeOptions {
    /// Strict first-party crate audit (`zero/*`, `zero-cc`, `zero-check`).
    #[must_use]
    pub fn self_audit() -> Self {
        Self {
            arch: ArchProfile::X86_64Avx2,
            exclude_cfg_test: true,
            audit_external: false,
            include_perf: true,
            skip_files: Vec::new(),
        }
    }

    /// External third-party crate audit (e.g. `wtx` / Cargo dependencies).
    #[must_use]
    pub fn external_audit() -> Self {
        Self {
            arch: ArchProfile::X86_64Avx2,
            exclude_cfg_test: true,
            audit_external: true,
            include_perf: true,
            skip_files: Vec::new(),
        }
    }
}

/// Complete audit + kernel certification report.
///
/// Five mutually disjoint outcome tiers partition `fns_scanned`:
/// - `tcb_compiled_fns + static_prover_fns + async_mealy_fns + host_shell_fns == proven_fns`
/// - `proven_fns + censored_fns == fns_scanned`
///
/// `tcb_compiled_fns` splits into three orthogonal evidence classes:
/// `native_elf_fns + mir_barrier_tcb_fns + fe_fallback_tcb_fns == tcb_compiled_fns`.
#[derive(Clone, Debug, Default)]
pub struct CatalyzeReport {
    pub arch: ArchProfile,
    pub files_scanned: usize,
    pub lines_scanned: usize,
    pub fns_scanned: usize,
    pub tcb_compiled_fns: usize,
    /// Zero `Op::HostEffect` nodes, from `kernel_fe` or `rustc` MIR: standalone executable ELF64.
    pub native_elf_fns: usize,
    /// `rustc` MIR with >= 1 `Op::HostEffect` barrier: abstractly TCB-verified, not standalone.
    pub mir_barrier_tcb_fns: usize,
    /// Tier-C unexpanded-source permissive lowering (separate from compiler-resolved MIR).
    pub fe_fallback_tcb_fns: usize,
    /// Number of batch `rustc` MIR functions indexed across discovered crate roots.
    pub mir_fns_indexed: usize,
    pub static_prover_fns: usize,
    pub async_mealy_fns: usize,
    pub host_shell_fns: usize,
    pub censored_fns: usize,
    pub tissue_host_shell_fns: usize,
    pub tissue_async_fns: usize,
    pub numeric_kernel_fns: usize,
    pub cyclic_slice_fns: usize,
    pub proven_fns: usize,
    pub compiled_kernels: usize,
    pub proven_weight: u64,
    pub censored_weight: u64,
    pub m_obs_permille: u32,
    pub count_permille: u32,
    pub tcb_mir_ratio_permille: u32,
    pub obligations_checked: usize,
    pub mir_obligations_checked: usize,
    pub zero_obligation_mir_fns: usize,
    pub effect_density_permille: u32,
    pub mir_mean_effect_density_permille: u32,
    pub effect_summary: AuditEffectSummary,
    pub tcb_unlowered_pure_fns: usize,
    pub tcb_capability_call_fns: usize,
    pub tcb_unsafe_obligation_fns: usize,
    pub safety_errors: usize,
    pub safety_warnings: usize,
    pub perf_findings_count: usize,
    pub spill_count: usize,
    pub hot_spills: usize,
    pub cold_spills: usize,
    pub elapsed_us: u64,
    pub certs: Vec<CompiledKernelCert>,
    pub blockers: Vec<BlockerEntry>,
    pub lint_findings: Vec<LintFinding>,
    pub perf_findings: Vec<PerfFinding>,
    pub poll_findings: Vec<PollFinding>,
    pub trust_boundaries: Vec<TrustBoundary>,
}

#[must_use]
pub(crate) fn compute_tcb_mir_ratio_permille(
    tcb_compiled_fns: usize,
    static_prover_fns: usize,
) -> u32 {
    let denom = tcb_compiled_fns.saturating_add(static_prover_fns).max(1);
    ((tcb_compiled_fns as u128 * 1000) / denom as u128) as u32
}

#[must_use]
pub(crate) fn weighted_m_obs_permille(
    proven_w: u64,
    censored_w: u64,
    proven_cnt: usize,
    censored_cnt: usize,
) -> u32 {
    let total = proven_w.saturating_add(censored_w);
    if total > 0 {
        ((proven_w.min(total) as u128 * 1000) / total as u128) as u32
    } else if proven_cnt > 0 && censored_cnt == 0 {
        1000
    } else {
        0
    }
}

fn lower_with_tiers_with_consts(
    fn_src: &str,
    mir_fn: Option<&crate::ir::Function>,
    mod_consts: &std::collections::BTreeMap<String, i64>,
) -> Option<(crate::ir::Function, FrontendTier)> {
    if mod_consts.is_empty() {
        return lower_with_tiers(fn_src, mir_fn);
    }
    if let Ok(f) = parse_rust_kernel(fn_src)
        && f.validate().is_ok()
    {
        return Some((f, FrontendTier::KernelFe));
    }
    if let Some(f) = mir_fn.filter(|f| f.validate().is_ok()) {
        return Some((f.clone(), FrontendTier::RustcMir));
    }
    let typed_consts: std::collections::BTreeMap<String, (i64, ElemTy)> = mod_consts
        .iter()
        .map(|(k, &v)| {
            let ty = if v >= 0 { ElemTy::U64 } else { ElemTy::I64 };
            (k.clone(), (v, ty))
        })
        .collect();
    parse_rust_fn_permissive_with_consts(fn_src, &typed_consts)
        .ok()
        .filter(|f| f.validate().is_ok())
        .map(|f| (f, FrontendTier::PermissiveSource))
}

fn sanitize_ascii_src(fn_src: &str) -> Cow<'_, str> {
    if fn_src.is_ascii() {
        Cow::Borrowed(fn_src)
    } else {
        Cow::Owned(
            fn_src
                .chars()
                .map(|c| if c.is_ascii() { c } else { ' ' })
                .collect(),
        )
    }
}

fn fn_lines_slice(lines: &[&str], func: &ScannedFn) -> String {
    let s = func.doc_start_line.saturating_sub(1).min(lines.len());
    let e = func.end_line.min(lines.len());
    if s >= e {
        return String::new();
    }
    lines[s..e].join("\n")
}

fn record_tcb_cert(
    rep: &mut CatalyzeReport,
    cert: CompiledKernelCert,
    weight: u64,
    has_unsafe_or_raw: bool,
) {
    rep.tcb_compiled_fns += 1;
    match (cert.frontend, cert.host_effects) {
        (FrontendTier::PermissiveSource, _) => rep.fe_fallback_tcb_fns += 1,
        (FrontendTier::RustcMir, n) if n > 0 => rep.mir_barrier_tcb_fns += 1,
        _ => rep.native_elf_fns += 1,
    }
    rep.effect_summary.merge(cert.effects);
    if cert.effects.has_unlowered_pure() {
        rep.tcb_unlowered_pure_fns += 1;
    }
    if cert.effects.has_capability_call() {
        rep.tcb_capability_call_fns += 1;
    }
    if cert.effects.has_unsafe_obligation() || has_unsafe_or_raw {
        rep.tcb_unsafe_obligation_fns += 1;
    }
    rep.obligations_checked = rep
        .obligations_checked
        .saturating_add(cert.obligations_checked);
    if cert.frontend == FrontendTier::RustcMir {
        rep.mir_obligations_checked = rep
            .mir_obligations_checked
            .saturating_add(cert.obligations_checked);
        if cert.obligations_checked == 0 {
            rep.zero_obligation_mir_fns += 1;
        }
    }
    rep.compiled_kernels += 1;
    rep.proven_fns += 1;
    rep.proven_weight = rep.proven_weight.saturating_add(weight);
    rep.spill_count += cert.hot_spills;
    rep.hot_spills += cert.hot_spills;
    rep.cold_spills += cert.cold_spills;
    rep.trust_boundaries.push(cert.trust_boundary.clone());
    rep.certs.push(cert);
}

fn finalize_catalyze_telemetry(rep: &mut CatalyzeReport) {
    let (fx_sum, node_sum) = rep.certs.iter().fold((0u128, 0u128), |(fx, ns), c| {
        (fx + c.host_effects as u128, ns + c.total_nodes as u128)
    });
    rep.effect_density_permille = if node_sum > 0 {
        ((fx_sum * 1000) / node_sum) as u32
    } else {
        0
    };
    let (mir_cnt, mir_dens_sum) = rep
        .certs
        .iter()
        .filter(|c| c.frontend == FrontendTier::RustcMir)
        .fold((0u128, 0u128), |(cnt, sum), c| {
            (cnt + 1, sum + u128::from(c.effect_density_permille))
        });
    rep.mir_mean_effect_density_permille = if mir_cnt > 0 {
        (mir_dens_sum / mir_cnt) as u32
    } else {
        0
    };
}

fn record_censored(
    rep: &mut CatalyzeReport,
    file: &str,
    fn_name: String,
    line: usize,
    kind: BlockerKind,
    weight: u64,
    hot_spills: usize,
    detail: String,
) {
    rep.censored_fns += 1;
    rep.spill_count += hot_spills;
    rep.hot_spills += hot_spills;
    rep.censored_weight = rep.censored_weight.saturating_add(weight);
    rep.blockers.push(BlockerEntry {
        file: file.to_owned(),
        fn_name,
        line,
        kind,
        weight,
        detail,
    });
}

fn audit_single_file(
    file: &str,
    src: &str,
    opts: &CatalyzeOptions,
    mir_map: Option<&CrateMirMap>,
    crate_consts: &std::collections::BTreeMap<String, i64>,
) -> CatalyzeReport {
    let canon: PathBuf = std::fs::canonicalize(file).unwrap_or_else(|_| PathBuf::from(file));
    let mir: Option<&MirIndex> = mir_map.and_then(|m| m.for_file(&canon));
    let t0 = Instant::now();
    let lint_opts = LintOptions {
        exclude_cfg_test: opts.exclude_cfg_test,
        audit_external: opts.audit_external,
        include_perf: opts.include_perf,
        no_ledger: false,
    };
    let lint_rep = scan_rust_source_with_opts(file, src, lint_opts);
    let poll_rep = verify_poll_mealy_source(file, src, opts.exclude_cfg_test);
    let scan: ModuleScan = scan_module_items(src, opts.exclude_cfg_test);
    let merged_consts: std::collections::BTreeMap<String, i64> = if crate_consts.is_empty() {
        scan.consts.clone()
    } else {
        let mut m = crate_consts.clone();
        for (k, &v) in &scan.consts {
            m.insert(k.clone(), v);
        }
        m
    };
    let lines: Vec<&str> = src.lines().collect();
    let masked_str = mir.map(|_| {
        let masked_bytes = mask_rust_source(src.as_bytes());
        String::from_utf8_lossy(&masked_bytes).into_owned()
    });
    let masked_lines: Vec<&str> = masked_str
        .as_deref()
        .map(|s| s.lines().collect())
        .unwrap_or_default();

    let mut rep = CatalyzeReport {
        arch: opts.arch,
        files_scanned: 1,
        lines_scanned: lines.len(),
        fns_scanned: scan.fns.len(),
        safety_errors: lint_rep.error_count(),
        safety_warnings: lint_rep.warning_count(),
        perf_findings_count: lint_rep.perf_findings.len(),
        lint_findings: lint_rep.findings,
        perf_findings: lint_rep.perf_findings,
        poll_findings: poll_rep.findings,
        ..CatalyzeReport::default()
    };

    let mut poll_err_fns = BTreeSet::new();
    for pf in &rep.poll_findings {
        if pf.is_error {
            poll_err_fns.insert((pf.fn_name.clone(), pf.line));
        }
    }

    // Track safety errors that fall outside any scanned function so they still depress M_obs.
    let mut unmatched_lint_errors = 0usize;
    for lf in &rep.lint_findings {
        if lf.severity != Severity::Error {
            continue;
        }
        let in_fn = scan
            .fns
            .iter()
            .any(|f| lf.line >= f.doc_start_line && lf.line <= f.end_line);
        if !in_fn {
            unmatched_lint_errors += 1;
            rep.censored_weight = rep.censored_weight.saturating_add(4);
            rep.blockers.push(BlockerEntry {
                file: file.to_owned(),
                fn_name: "<module>".to_owned(),
                line: lf.line,
                kind: BlockerKind::SafetyLint,
                weight: 4,
                detail: format!("{}: {}", lf.kind.as_str(), lf.snippet),
            });
        }
    }

    for func in &scan.fns {
        let tc = classify_function(file, &scan.toks, func, &scan.consts);
        let weight = (func.end_line.saturating_sub(func.line) + 1).max(1) as u64;

        match tc.kind {
            TissueKind::HostShell => rep.tissue_host_shell_fns += 1,
            TissueKind::AsyncStateMachine => rep.tissue_async_fns += 1,
            TissueKind::NumericKernel => rep.numeric_kernel_fns += 1,
            TissueKind::CyclicSliceKernel => rep.cyclic_slice_fns += 1,
        }

        let fn_lint_err = rep
            .lint_findings
            .iter()
            .find(|lf| {
                lf.severity == Severity::Error
                    && lf.line >= func.doc_start_line
                    && lf.line <= func.end_line
            })
            .map(|lf| (lf.line, format!("{}: {}", lf.kind.as_str(), lf.snippet)));

        if let Some((err_line, detail)) = fn_lint_err {
            record_censored(
                &mut rep,
                file,
                func.full_name.clone(),
                err_line,
                BlockerKind::SafetyLint,
                weight,
                0,
                detail,
            );
            continue;
        }

        if !opts.audit_external && tc.has_unsafe_or_raw {
            record_censored(
                &mut rep,
                file,
                func.full_name.clone(),
                func.line,
                BlockerKind::UnsafeHazard,
                weight,
                0,
                "unsafe block/fn or raw-pointer operation censored".to_owned(),
            );
            continue;
        }

        match tc.kind {
            TissueKind::HostShell => {
                let mir_fn = mir.and_then(|idx| idx.lookup_masked(&canon, &masked_lines, func));
                let lowered = if opts.audit_external {
                    let fn_src = fn_lines_slice(&lines, func);
                    let ascii_src = sanitize_ascii_src(&fn_src);
                    lower_with_tiers_with_consts(&ascii_src, mir_fn, &merged_consts)
                } else {
                    mir_fn
                        .filter(|f| f.validate().is_ok())
                        .map(|f| (f.clone(), FrontendTier::RustcMir))
                };
                if let Some((ir_func, tier)) = lowered {
                    let ctx = PipelineCtx {
                        file,
                        fn_name: &func.full_name,
                        line: func.line,
                        tissue: tc.kind,
                        arch: opts.arch,
                    };
                    if let Ok(cert) = tiers::run_real_pipeline(&ctx, ir_func, tier) {
                        record_tcb_cert(&mut rep, cert, weight, tc.has_unsafe_or_raw);
                        continue;
                    }
                }
                rep.host_shell_fns += 1;
                rep.proven_fns += 1;
                rep.proven_weight = rep.proven_weight.saturating_add(weight);
            }
            TissueKind::AsyncStateMachine => {
                let has_poll_err = poll_err_fns.iter().any(|(nm, ln)| {
                    nm == &func.full_name && *ln >= func.line && *ln <= func.end_line
                });
                if has_poll_err {
                    record_censored(
                        &mut rep,
                        file,
                        func.full_name.clone(),
                        func.line,
                        BlockerKind::PollMealyError,
                        weight,
                        0,
                        "async/.await or Future::poll verification error".to_owned(),
                    );
                } else if let Err((bk, detail)) =
                    prove_non_kernel_fn(&scan.toks, func, &scan.consts)
                {
                    record_censored(
                        &mut rep,
                        file,
                        func.full_name.clone(),
                        func.line,
                        bk,
                        weight,
                        0,
                        detail,
                    );
                } else {
                    rep.async_mealy_fns += 1;
                    rep.proven_fns += 1;
                    rep.proven_weight = rep.proven_weight.saturating_add(weight);
                }
            }
            TissueKind::NumericKernel | TissueKind::CyclicSliceKernel => {
                let fn_src = fn_lines_slice(&lines, func);
                let ascii_src = sanitize_ascii_src(&fn_src);
                let mir_fn = mir.and_then(|idx| idx.lookup_masked(&canon, &masked_lines, func));
                let Some((ir_func, tier)) =
                    lower_with_tiers_with_consts(&ascii_src, mir_fn, &merged_consts)
                else {
                    // No frontend tier produced an RVSDG: only now may the fail-closed
                    // lexical prover be consulted.
                    match prove_non_kernel_fn(&scan.toks, func, &scan.consts) {
                        Ok(()) => {
                            rep.static_prover_fns += 1;
                            rep.proven_fns += 1;
                            rep.proven_weight = rep.proven_weight.saturating_add(weight);
                        }
                        Err((bk, detail)) => record_censored(
                            &mut rep,
                            file,
                            func.full_name.clone(),
                            func.line,
                            bk,
                            weight,
                            0,
                            detail,
                        ),
                    }
                    continue;
                };
                let ctx = PipelineCtx {
                    file,
                    fn_name: &func.full_name,
                    line: func.line,
                    tissue: tc.kind,
                    arch: opts.arch,
                };
                match tiers::run_real_pipeline(&ctx, ir_func, tier) {
                    Ok(cert) => {
                        record_tcb_cert(&mut rep, cert, weight, tc.has_unsafe_or_raw);
                    }
                    Err((bk, spills, detail)) => {
                        // Polly Matzinger law: a zero-fe RVSDG rejected by zero-opt/asm/tcb
                        // stays censored -- NO fallback to another tier or to prover.rs.
                        record_censored(
                            &mut rep,
                            file,
                            func.full_name.clone(),
                            func.line,
                            bk,
                            weight,
                            spills,
                            format!("[{}] {detail}", tier.as_str()),
                        );
                    }
                }
            }
        }
    }

    debug_assert!(
        rep.tiers_conserved(),
        "5-tier conservation violated on {file}"
    );
    let eff_censored = rep.censored_fns.saturating_add(unmatched_lint_errors);
    rep.m_obs_permille = weighted_m_obs_permille(
        rep.proven_weight,
        rep.censored_weight,
        rep.proven_fns,
        eff_censored,
    );
    rep.count_permille = if rep.proven_fns + eff_censored > 0 {
        ((rep.proven_fns as u128 * 1000) / (rep.proven_fns + eff_censored) as u128) as u32
    } else {
        0
    };
    rep.tcb_mir_ratio_permille =
        compute_tcb_mir_ratio_permille(rep.tcb_compiled_fns, rep.static_prover_fns);
    finalize_catalyze_telemetry(&mut rep);
    rep.elapsed_us = t0.elapsed().as_micros() as u64;
    rep
}

/// Audits and catalyzes a single in-memory Rust source file.
#[must_use]
pub fn catalyze_source(file: &str, src: &str, opts: &CatalyzeOptions) -> CatalyzeReport {
    let empty = std::collections::BTreeMap::new();
    audit_single_file(file, src, opts, None, &empty)
}

/// Audits and catalyzes a slice of `(path, source)` pairs deterministically in parallel.
#[must_use]
pub fn catalyze_sources(files: &[(String, String)], opts: &CatalyzeOptions) -> CatalyzeReport {
    catalyze_sources_with_mir(files, opts, None)
}

fn catalyze_sources_with_mir(
    files: &[(String, String)],
    opts: &CatalyzeOptions,
    mir_map: Option<&CrateMirMap>,
) -> CatalyzeReport {
    let t0 = Instant::now();
    // Collect crate-wide integer consts across sibling modules (local module consts win).
    // Ambiguous names with conflicting values across sibling files are excluded (fail closed).
    let mut crate_consts: std::collections::BTreeMap<String, i64> =
        std::collections::BTreeMap::new();
    let mut conflicts: BTreeSet<String> = BTreeSet::new();
    for (_, src) in files {
        let sc = scan_module_items(src, opts.exclude_cfg_test);
        for (k, v) in sc.consts {
            if conflicts.contains(&k) {
                continue;
            }
            if let Some(&prev) = crate_consts.get(&k) {
                if prev != v {
                    crate_consts.remove(&k);
                    conflicts.insert(k);
                }
            } else {
                crate_consts.insert(k, v);
            }
        }
    }
    let per_file = parallel_map_indexed(files, |_, (path, src)| {
        audit_single_file(path, src, opts, mir_map, &crate_consts)
    });

    let mut total = CatalyzeReport {
        arch: opts.arch,
        ..CatalyzeReport::default()
    };

    let mut unmatched_err_cnt = 0usize;
    for sub in per_file {
        total.files_scanned += sub.files_scanned;
        total.lines_scanned += sub.lines_scanned;
        total.fns_scanned += sub.fns_scanned;
        total.tcb_compiled_fns += sub.tcb_compiled_fns;
        total.native_elf_fns += sub.native_elf_fns;
        total.mir_barrier_tcb_fns += sub.mir_barrier_tcb_fns;
        total.fe_fallback_tcb_fns += sub.fe_fallback_tcb_fns;
        total.static_prover_fns += sub.static_prover_fns;
        total.async_mealy_fns += sub.async_mealy_fns;
        total.host_shell_fns += sub.host_shell_fns;
        total.censored_fns += sub.censored_fns;
        total.tissue_host_shell_fns += sub.tissue_host_shell_fns;
        total.tissue_async_fns += sub.tissue_async_fns;
        total.numeric_kernel_fns += sub.numeric_kernel_fns;
        total.cyclic_slice_fns += sub.cyclic_slice_fns;
        total.proven_fns += sub.proven_fns;
        total.compiled_kernels += sub.compiled_kernels;
        total.proven_weight = total.proven_weight.saturating_add(sub.proven_weight);
        total.censored_weight = total.censored_weight.saturating_add(sub.censored_weight);
        total.obligations_checked = total
            .obligations_checked
            .saturating_add(sub.obligations_checked);
        total.mir_obligations_checked = total
            .mir_obligations_checked
            .saturating_add(sub.mir_obligations_checked);
        total.zero_obligation_mir_fns += sub.zero_obligation_mir_fns;
        total.effect_summary.merge(sub.effect_summary);
        total.tcb_unlowered_pure_fns += sub.tcb_unlowered_pure_fns;
        total.tcb_capability_call_fns += sub.tcb_capability_call_fns;
        total.tcb_unsafe_obligation_fns += sub.tcb_unsafe_obligation_fns;
        total.safety_errors += sub.safety_errors;
        total.safety_warnings += sub.safety_warnings;
        total.perf_findings_count += sub.perf_findings_count;
        total.spill_count += sub.spill_count;
        total.hot_spills += sub.hot_spills;
        total.cold_spills += sub.cold_spills;
        unmatched_err_cnt += sub
            .blockers
            .iter()
            .filter(|b| b.fn_name == "<module>")
            .count();
        total.certs.extend(sub.certs);
        total.blockers.extend(sub.blockers);
        total.lint_findings.extend(sub.lint_findings);
        total.perf_findings.extend(sub.perf_findings);
        total.poll_findings.extend(sub.poll_findings);
        total.trust_boundaries.extend(sub.trust_boundaries);
    }

    total.certs.sort_by(|a, b| {
        a.file
            .cmp(&b.file)
            .then_with(|| a.line.cmp(&b.line))
            .then_with(|| a.fn_name.cmp(&b.fn_name))
    });
    total.blockers.sort_by(|a, b| {
        b.weight
            .cmp(&a.weight)
            .then_with(|| a.file.cmp(&b.file))
            .then_with(|| a.line.cmp(&b.line))
            .then_with(|| a.fn_name.cmp(&b.fn_name))
    });

    debug_assert!(total.tiers_conserved(), "5-tier conservation violated");
    let eff_censored = total.censored_fns.saturating_add(unmatched_err_cnt);
    total.m_obs_permille = weighted_m_obs_permille(
        total.proven_weight,
        total.censored_weight,
        total.proven_fns,
        eff_censored,
    );
    total.count_permille = if total.proven_fns + eff_censored > 0 {
        ((total.proven_fns as u128 * 1000) / (total.proven_fns + eff_censored) as u128) as u32
    } else {
        0
    };
    total.tcb_mir_ratio_permille =
        compute_tcb_mir_ratio_permille(total.tcb_compiled_fns, total.static_prover_fns);
    total.mir_fns_indexed = mir_map.map_or(0, CrateMirMap::mir_fn_count);
    finalize_catalyze_telemetry(&mut total);
    total.elapsed_us = t0.elapsed().as_micros() as u64;
    total
}

/// Recursively audits and catalyzes all `.rs` files under `dir`.
///
/// Discovers Cargo crate roots, runs ONE batch cached `rustc --emit=mir` lowering per
/// locked crate root (Tier A), and falls back to `kernel_fe` / permissive source lowering.
pub fn catalyze_dir(dir: &Path, opts: &CatalyzeOptions) -> Result<CatalyzeReport, String> {
    let exclude_tests = opts.exclude_cfg_test || opts.audit_external;
    let files = load_crate_sources(dir, &opts.skip_files, exclude_tests)?;
    let mir_map = build_crate_mir_map(&files);
    Ok(catalyze_sources_with_mir(&files, opts, Some(&mir_map)))
}
