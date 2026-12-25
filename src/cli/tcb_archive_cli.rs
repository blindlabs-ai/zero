// Copyright 2026 BlindLabs
//! TCB check, audit-summary, and `emit-archive` helpers split from `bin_main.rs`.

#![forbid(unsafe_code)]

use super::archive::{
    EmitArchiveConfig, WholeModuleArchiveConfig, emit_archive_bundle, emit_whole_module_archive,
};
use super::audit_fmt::format_honest_audit;
use super::offload_tier::audit_crate_offload;
use crate::audit::lint::debt_baseline::emit_debt_baseline_tsv;
use crate::audit::lint::soc2_gate::{
    evaluate_soc2_controls, format_soc2_json, format_soc2_sql, format_soc2_text,
    publish_soc2_to_endpoint,
};
use crate::audit::{LintOptions, LintReport, scan_crate_dir_with_opts};
use crate::cli::bench_kernels::{H2H_BENCH_KERNELS, build_cyclic_slice_acc_ir};
use crate::cli::scorecard::{verify_host_call_trampoline_gate, verify_workspace_lean_digests};
use crate::cli::{
    CompileTarget, audit_tcb, compile_and_verify_function, format_trust_boundary,
};
use crate::ir::ArchProfile;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

macro_rules! bail_if {
    ($c:expr, $($t:tt)*) => { if $c { return Err(format!($($t)*)); } };
}

pub(crate) fn run_check_tcb(root: &Path) -> Result<(), String> {
    let r = audit_tcb(root)?;
    bail_if!(
        !r.forbidden_lean_tokens.is_empty(),
        "forbidden Lean tokens in {}: {:?}",
        r.lean_path.display(),
        r.forbidden_lean_tokens
    );
    bail_if!(
        !r.tcb_forbidden_rust_tokens.is_empty(),
        "forbidden Rust tokens in src/tcb: {:?}",
        r.tcb_forbidden_rust_tokens
    );
    bail_if!(
        !r.tcb_forbidden_imports.is_empty(),
        "forbidden non-TCB imports in src/tcb: {:?}",
        r.tcb_forbidden_imports
    );
    bail_if!(
        !r.tcb_all_files_under_40kib,
        "src/tcb file exceeds 40 KiB cap (max={} bytes)",
        r.tcb_max_file_bytes
    );
    bail_if!(!r.pass, "src/tcb structural audit failed");
    verify_workspace_lean_digests(root)?;
    let cyc = build_cyclic_slice_acc_ir();
    cyc.validate()
        .map_err(|e| format!("cyclic IR validation failed: {e}"))?;
    let b = compile_and_verify_function(&cyc, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)?;
    let hc = verify_host_call_trampoline_gate();
    bail_if!(!hc, "host_call trampoline [0x90] knockout gate failed");
    let tb = &b.proof.trust_boundary;
    let (lp, ls, ts, nf, nl) = (
        r.lean_path.display(),
        &r.lean_sha256_hex,
        &tb.tcb_spec_sha256,
        r.tcb_src_files,
        r.tcb_loc,
    );
    let (u40, mb, bk, rb, pt, vx) = (
        r.tcb_all_files_under_40kib,
        r.tcb_max_file_bytes,
        H2H_BENCH_KERNELS.len(),
        crate::asm::isle::rule_basis_bytes(),
        tb.proof_tier.as_str(),
        tb.vex_opcode_checked,
    );
    println!(
        "TCB_AUDIT lean={lp} sha256={ls} tcb_spec_sha256={ts} forbidden=0 tcb_files={nf} tcb_loc={nl} all_files_under_40kib={u40} max_file_bytes={mb} bench_kernels={bk} rule_basis_bytes={rb} proof_tier={pt} vex_opcode_checked={vx} host_call_trampoline_checked={hc}"
    );
    println!("{}", format_trust_boundary(&cyc.name, tb));
    Ok(())
}

/// Parses `zero emit-archive` arguments.
pub fn parse_emit_archive_args(args: &[String]) -> Result<EmitArchiveConfig, String> {
    parse_emit_flags(args).map(|(c, _)| c)
}

/// Parses `zero emit-archive` arguments and returns `(config, whole_module)`.
pub(crate) fn parse_emit_flags(args: &[String]) -> Result<(EmitArchiveConfig, bool), String> {
    let (mut src, mut out_dir, mut lib) = (None, None, "zero_kernels".to_owned());
    let (mut tv, mut cargo, mut wm, mut fns, mut i) = (false, false, false, Vec::new(), 2usize);
    while let Some(a) = args.get(i).map(String::as_str) {
        match a {
            "--src" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| "missing <path> after `--src`".to_owned())?;
                src = Some(PathBuf::from(v));
                i += 2;
            }
            "--out" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| "missing <dir> after `--out`".to_owned())?;
                out_dir = Some(PathBuf::from(v));
                i += 2;
            }
            "--lib-name" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| "missing <name> after `--lib-name`".to_owned())?;
                lib = v.clone();
                i += 2;
            }
            "--fn" => {
                let v = args
                    .get(i + 1)
                    .ok_or_else(|| "missing <names> after `--fn`".to_owned())?;
                for s in v.split(',').map(str::trim) {
                    if !s.is_empty() {
                        fns.push(s.to_owned());
                    }
                }
                i += 2;
            }
            "--tv" => {
                tv = true;
                i += 1;
            }
            "--cargo-directives" => {
                cargo = true;
                i += 1;
            }
            "--whole-module" => {
                wm = true;
                i += 1;
            }
            o => return Err(format!("unknown flag `{o}`")),
        }
    }
    let src = src.ok_or("emit-archive requires --src <path>")?;
    let out_dir = out_dir.ok_or("emit-archive requires --out <dir>")?;
    super::archive::check_ident(&lib)?;
    let cfg = EmitArchiveConfig {
        src,
        out_dir,
        lib_name: lib,
        verify_tv: tv,
        cargo_directives: cargo,
        fn_filter: fns,
    };
    Ok((cfg, wm))
}

/// CLI options for `zero audit` (unifying crate offload audit and `debt_baseline.tsv` emission).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AuditCliOptions {
    pub paths: Vec<PathBuf>,
    pub json: bool,
    pub no_ledger: bool,
    pub quiet: bool,
    pub exclude_cfg_test: bool,
    pub audit_external: bool,
    pub emit_debt_baseline: Option<PathBuf>,
    pub soc2: bool,
    pub maat_lint_js: Option<PathBuf>,
    pub emit_soc2_sql: Option<PathBuf>,
    pub publish_soc2: Option<String>,
}

/// Runs `zero audit <path>` and formats crisp developer text or structured JSON.
pub fn run_audit_summary_cli(path: &Path, json: bool) -> Result<String, String> {
    Ok(format_honest_audit(&audit_crate_offload(path)?, json))
}

/// Runs `zero audit` with full `debt_baseline.tsv` emission, SOC 2 CC6/CC7/CC8 checks,
/// and `zero-check`-compatible flags. Returns `(formatted_stdout, error_count)`.
pub fn run_audit_cli(opts: &AuditCliOptions) -> Result<(String, usize), String> {
    let first = opts
        .paths
        .first()
        .ok_or("audit requires at least one <path>")?;
    let soc2_mode = opts.soc2 || opts.emit_soc2_sql.is_some() || opts.publish_soc2.is_some();
    let use_lint_mode = soc2_mode
        || opts.paths.len() > 1
        || opts.no_ledger
        || opts.quiet
        || opts.exclude_cfg_test
        || opts.audit_external
        || opts.emit_debt_baseline.is_some();
    if !use_lint_mode {
        if crate::fe::rattle::is_rattle_file(first) {
            let rep = crate::fe::rattle::prove_and_audit_rattle_file(first, true)?;
            let errs = rep.errors.len()
                + rep.lint_findings
                + rep.unsafe_count
                + usize::from(!rep.dialect_verified)
                + usize::from(rep.fn_proofs.is_empty());
            let out = crate::fe::rattle::format_rattle_e2e_reports(&[rep], opts.json);
            return Ok((out, errs));
        }
        return Ok((run_audit_summary_cli(first, opts.json)?, 0));
    }
    let lint_opts = LintOptions {
        include_perf: false,
        exclude_cfg_test: opts.exclude_cfg_test,
        audit_external: opts.audit_external,
        no_ledger: opts.no_ledger,
    };
    let mut merged = LintReport::default();
    for path in &opts.paths {
        let sub = scan_crate_dir_with_opts(path, &[], lint_opts)?;
        merged.files_scanned += sub.files_scanned;
        merged.lines_scanned += sub.lines_scanned;
        merged.bytes_scanned += sub.bytes_scanned;
        merged.elapsed_us += sub.elapsed_us;
        merged.findings.extend(sub.findings);
        merged.perf_findings.extend(sub.perf_findings);
    }
    let root = if first.is_dir() {
        first.as_path()
    } else {
        first.parent().unwrap_or(Path::new("."))
    };
    let emitted_rows = if let Some(ref out_tsv) = opts.emit_debt_baseline {
        Some(emit_debt_baseline_tsv(&merged, root, out_tsv)?)
    } else {
        None
    };
    if soc2_mode {
        let mut soc2 = evaluate_soc2_controls(&merged, root, opts.maat_lint_js.as_deref());
        if let Some(ref out_sql) = opts.emit_soc2_sql {
            if let Some(parent) = out_sql.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
            }
            fs::write(out_sql, format_soc2_sql(&soc2).as_bytes())
                .map_err(|e| format!("write {}: {e}", out_sql.display()))?;
        }
        if let Some(ref url) = opts.publish_soc2 {
            soc2.published_rows = publish_soc2_to_endpoint(&soc2, url, None)?;
        }
        let fails = soc2.fail_count();
        let out = if opts.quiet {
            String::new()
        } else if opts.json {
            format_soc2_json(&soc2)
        } else {
            format_soc2_text(&soc2).trim_end().to_owned()
        };
        return Ok((out, fails));
    }
    let errs = merged.error_count();
    let warns = merged.warning_count();
    let out = if opts.quiet {
        String::new()
    } else if opts.json {
        format!(
            "{{\"files\":{},\"lines\":{},\"errors\":{},\"warnings\":{},\"wall_us\":{},\"emitted_debt_rows\":{}}}",
            merged.files_scanned,
            merged.lines_scanned,
            errs,
            warns,
            merged.elapsed_us,
            emitted_rows.unwrap_or(0)
        )
    } else {
        let mut s = format!(
            "[ZERO-AUDIT] files={} lines={} errors={} warnings={} wall_ms={:.2}",
            merged.files_scanned,
            merged.lines_scanned,
            errs,
            warns,
            merged.elapsed_us as f64 / 1000.0
        );
        if let Some(rows) = emitted_rows {
            let _ = write!(s, " emitted_debt_rows={rows}");
        }
        s
    };
    Ok((out, errs))
}

/// Runs `zero emit-archive` and returns stdout status lines.
pub fn run_emit_archive_cli(cfg: &EmitArchiveConfig) -> Result<String, String> {
    run_emit_mode(cfg, false)
}

/// Runs `zero emit-archive` in single-kernel or whole-module mode.
pub(crate) fn run_emit_mode(cfg: &EmitArchiveConfig, wm: bool) -> Result<String, String> {
    let res = if wm {
        emit_whole_module_archive(&WholeModuleArchiveConfig::from_base(cfg.clone()))?.bundle
    } else {
        emit_archive_bundle(cfg)?
    };
    let mut out = String::new();
    if cfg.cargo_directives {
        let abs = fs::canonicalize(&cfg.out_dir).unwrap_or_else(|_| cfg.out_dir.clone());
        let _ = writeln!(out, "cargo:rustc-link-search=native={}", abs.display());
        let _ = writeln!(out, "cargo:rustc-link-lib=static={}", cfg.lib_name);
        let _ = writeln!(out, "cargo:rerun-if-changed={}", cfg.src.display());
    }
    let _ = write!(
        out,
        "EMIT_ARCHIVE lib={} kernels={} archive={} wrapper={} manifest={} sha256={}",
        cfg.lib_name,
        res.kernels.len(),
        res.archive_path.display(),
        res.wrapper_path.display(),
        res.manifest_path.display(),
        res.archive_sha256
    );
    Ok(out)
}
