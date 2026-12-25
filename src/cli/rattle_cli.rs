// Copyright 2026 BlindLabs
//! Seamless `zero rattle` / `rattle` argv[0] alias CLI driver for `.rt` and `.agda` contracts.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};

use super::agx_target::run_compile_agx;
use crate::fe::agda::is_agda_file;
use crate::fe::parse_rust_module;
use crate::fe::rattle::{
    RattleAgdaCommuteReport, RattleE2eReport, format_agda_commute_report,
    format_rattle_e2e_reports, prove_and_audit_agda_rattle_commute, prove_and_audit_rattle_path,
    stage_rattle_source,
};
use crate::opt::symplectic_color::{
    IsaId, VacuumParetoReport, audit_rattle_simd_opt_path, certify_basin16,
    emit_basin_agda_and_rattle, format_vacuum_reports,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Usage text for `zero rattle` and the `rattle` argv[0] alias.
pub const RATTLE_USAGE: &str = "Usage:\n  \
 zero rattle [prove|audit|verify|check] <path.rt|path.agda|dir> [--no-tv] [--emit-rattle <out.rt>] [--emit-agx <out.agx|.binarch|.metal>] [--json]\n  \
 zero rattle simd-opt <path.rt|path.rs|dir> [--isa <all|x86_64|avx512|arm64|agx|wasm32|sbpf>] [--no-tv] [--emit-basin-agda <out.agda>] [--emit-basin-rattle <out.rt>] [--json]\n  \
 rattle [prove|audit|verify|check] <path.rt|path.agda|dir> [--no-tv] [--emit-rattle <out.rt>] [--emit-agx <out.agx|.binarch|.metal>] [--json]\n  \
 rattle simd-opt <path.rt|path.rs|dir> [--isa <all|x86_64|avx512|arm64|agx|wasm32|sbpf>] [--no-tv] [--emit-basin-agda <out.agda>] [--emit-basin-rattle <out.rt>] [--json]\n  \
 rattle --help | --version";

#[derive(Clone, Debug, PartialEq, Eq)]
struct RattleCliArgs {
    simd_opt: bool,
    path: PathBuf,
    isas: Vec<IsaId>,
    verify_z3: bool,
    json: bool,
    emit_rattle: Option<PathBuf>,
    emit_agx: Option<PathBuf>,
    emit_basin_agda: Option<PathBuf>,
    emit_basin_rattle: Option<PathBuf>,
}

enum ParsedRattle {
    Help,
    Version,
    Run(RattleCliArgs),
}

fn is_rattle_argv0(argv0: &str) -> bool {
    Path::new(argv0).file_name().and_then(|n| n.to_str()) == Some("rattle")
}

/// Dispatches `zero rattle ...` or an invocation whose `argv[0]` basename is `"rattle"`.
#[must_use]
pub fn try_handle_rattle_cli(args: &[String]) -> Option<Result<ExitCode, String>> {
    let tail = if args.first().map(String::as_str).is_some_and(is_rattle_argv0) {
        &args[1..]
    } else if args.get(1).map(String::as_str) == Some("rattle") {
        &args[2..]
    } else {
        return None;
    };
    Some(dispatch_rattle(tail))
}

fn parse_isa_token(raw: &str) -> Option<IsaId> {
    match raw {
        "x86_64" => Some(IsaId::X86_64Avx2),
        "arm64" => Some(IsaId::Arm64Neon),
        "wasm32" => Some(IsaId::Wasm32Simd128),
        other => IsaId::from_str_name(other),
    }
}

fn parse_isa_list(spec: &str) -> Result<Vec<IsaId>, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(format!("empty `--isa` value\n{RATTLE_USAGE}"));
    }
    if trimmed == "all" {
        return Ok(IsaId::ALL.to_vec());
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            return Err(format!("empty ISA entry in `--isa {spec}`\n{RATTLE_USAGE}"));
        }
        if tok == "all" {
            for isa in IsaId::ALL {
                if !out.contains(&isa) {
                    out.push(isa);
                }
            }
            continue;
        }
        let isa = parse_isa_token(tok)
            .ok_or_else(|| format!("unknown ISA `{tok}` for `--isa`\n{RATTLE_USAGE}"))?;
        if !out.contains(&isa) {
            out.push(isa);
        }
    }
    Ok(out)
}

fn take_flag_val(tail: &[String], i: &mut usize, flag: &str) -> Result<Option<String>, String> {
    let a = tail[*i].as_str();
    if a == flag {
        let v = tail.get(*i + 1).ok_or_else(|| format!("missing value after `{flag}`"))?;
        *i += 2;
        return Ok(Some(v.clone()));
    }
    if let Some(rest) = a.strip_prefix(flag).and_then(|s| s.strip_prefix('=')) {
        if rest.is_empty() {
            return Err(format!("empty value for `{flag}=`"));
        }
        *i += 1;
        return Ok(Some(rest.to_owned()));
    }
    Ok(None)
}

fn parse_rattle_tail(tail: &[String]) -> Result<ParsedRattle, String> {
    if tail.is_empty() {
        return Ok(ParsedRattle::Help);
    }
    let mut i = 0usize;
    let mut simd_opt = false;
    if tail[0].as_str() == "simd-opt" {
        simd_opt = true;
        i = 1;
        if i >= tail.len() {
            return Err(format!("missing <path.rt|path.rs|dir>\n{RATTLE_USAGE}"));
        }
    } else if matches!(
        tail[0].as_str(),
        "prove" | "audit" | "verify" | "check"
    ) {
        i = 1;
        if i >= tail.len() {
            return Err(format!("missing <path.rt|path.agda|dir>\n{RATTLE_USAGE}"));
        }
    }
    let mut path: Option<PathBuf> = None;
    let mut isa_spec: Option<String> = None;
    let mut verify_z3 = true;
    let mut json = false;
    let mut emit_rattle: Option<PathBuf> = None;
    let mut emit_agx: Option<PathBuf> = None;
    let mut emit_basin_agda: Option<PathBuf> = None;
    let mut emit_basin_rattle: Option<PathBuf> = None;
    let mut positional_only = false;

    while i < tail.len() {
        let a = tail[i].as_str();
        if !positional_only {
            match a {
                "-h" | "--help" | "help" => return Ok(ParsedRattle::Help),
                "-V" | "--version" | "version" => return Ok(ParsedRattle::Version),
                "--no-tv" => { verify_z3 = false; i += 1; continue; }
                "--tv" => { verify_z3 = true; i += 1; continue; }
                "--json" => { json = true; i += 1; continue; }
                "--" => { positional_only = true; i += 1; continue; }
                _ => {}
            }
            if let Some(v) = take_flag_val(tail, &mut i, "--isa")? {
                isa_spec = Some(v);
                continue;
            }
            if let Some(v) = take_flag_val(tail, &mut i, "--emit-rattle")? {
                emit_rattle = Some(PathBuf::from(v));
                continue;
            }
            if let Some(v) = take_flag_val(tail, &mut i, "--emit-agx")? {
                emit_agx = Some(PathBuf::from(v));
                continue;
            }
            if let Some(v) = take_flag_val(tail, &mut i, "--emit-basin-agda")? {
                emit_basin_agda = Some(PathBuf::from(v));
                continue;
            }
            if let Some(v) = take_flag_val(tail, &mut i, "--emit-basin-rattle")? {
                emit_basin_rattle = Some(PathBuf::from(v));
                continue;
            }
            if a.starts_with('-') {
                return Err(format!("unknown rattle flag `{a}`\n{RATTLE_USAGE}"));
            }
        }
        if path.is_some() {
            return Err(format!(
                "unexpected extra positional argument `{a}`\n{RATTLE_USAGE}"
            ));
        }
        path = Some(PathBuf::from(a));
        i += 1;
    }

    if (isa_spec.is_some() || emit_basin_agda.is_some() || emit_basin_rattle.is_some())
        && !simd_opt
    {
        return Err(format!(
            "`--isa`/`--emit-basin-*` are only valid with `rattle simd-opt`\n{RATTLE_USAGE}"
        ));
    }
    let isas = match isa_spec {
        Some(ref s) => parse_isa_list(s)?,
        None => IsaId::ALL.to_vec(),
    };
    let path = path.ok_or_else(|| format!("missing <path.rt|path.agda|dir>\n{RATTLE_USAGE}"))?;
    Ok(ParsedRattle::Run(RattleCliArgs {
        simd_opt,
        path,
        isas,
        verify_z3,
        json,
        emit_rattle,
        emit_agx,
        emit_basin_agda,
        emit_basin_rattle,
    }))
}

fn write_file_with_dirs(out: &Path, bytes: &[u8]) -> Result<(), String> {
    write_file_atomic(out, bytes)
}

fn summarize_rattle_failures(reports: &[RattleE2eReport]) -> String {
    let mut msg = String::new();
    let mut fail_count = 0usize;
    for r in reports {
        if r.all_passed() {
            continue;
        }
        fail_count += 1;
        let _ = write!(
            msg,
            "\n  - {}: dialect_verified={} unsafe_count={} lint_findings={}",
            r.path.display(),
            r.dialect_verified,
            r.unsafe_count,
            r.lint_findings
        );
        for lm in &r.lint_messages {
            let _ = write!(msg, " [lint: {lm}]");
        }
        for e in &r.errors {
            let _ = write!(msg, " [err: {e}]");
        }
    }
    format!("rattle prove/audit failed for {fail_count} file(s):{msg}")
}

fn summarize_agda_commute_failure(rep: &RattleAgdaCommuteReport) -> String {
    let mut msg = format!(
        "rattle agda commute failed for {}: agda_verified={} fn_proofs={}",
        rep.agda_path.display(),
        rep.agda_verified,
        rep.fn_proofs.len()
    );
    for e in &rep.errors {
        let _ = write!(msg, " [err: {e}]");
    }
    msg
}

fn emit_agx_from_rattle_file(path: &Path, out: &Path, verify_z3: bool) -> Result<(), String> {
    let staged = stage_rattle_source(path).map_err(|e| format!("rattle staging failed: {e}"))?;
    let src = fs::read_to_string(&staged.staged_path)
        .map_err(|e| format!("read {}: {e}", staged.staged_path.display()))?;
    let module = parse_rust_module(&src).map_err(|e| format!("rattle parse failed: {e}"))?;
    module
        .validate()
        .map_err(|e| format!("RVSDG validation failed: {e}"))?;
    run_compile_agx(&module, path, "metal", Some(out), verify_z3)
}

fn run_agda_commute(cfg: &RattleCliArgs) -> Result<ExitCode, String> {
    let rep = prove_and_audit_agda_rattle_commute(&cfg.path, cfg.verify_z3)?;
    let ok = rep.all_passed();
    println!("{}", format_agda_commute_report(&rep, cfg.json));
    if !ok {
        return Err(summarize_agda_commute_failure(&rep));
    }
    if let Some(ref out_rt) = cfg.emit_rattle {
        if rep.emitted_rattle_src.is_empty() {
            return Err(format!(
                "agda commute produced empty Rattle source for {}",
                cfg.path.display()
            ));
        }
        write_file_with_dirs(out_rt, rep.emitted_rattle_src.as_bytes())?;
    }
    if let Some(ref out_agx) = cfg.emit_agx {
        if let Some(ref out_rt) = cfg.emit_rattle {
            emit_agx_from_rattle_file(out_rt, out_agx, cfg.verify_z3)?;
        } else {
            if rep.emitted_rattle_src.is_empty() {
                return Err(format!(
                    "agda commute produced empty Rattle source for {}",
                    cfg.path.display()
                ));
            }
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_rt = std::env::temp_dir().join(format!(
                "zero_rattle_agda_emit_{}_{seq}.rt",
                std::process::id()
            ));
            write_file_with_dirs(&tmp_rt, rep.emitted_rattle_src.as_bytes())?;
            let res = emit_agx_from_rattle_file(&tmp_rt, out_agx, cfg.verify_z3);
            let _ = fs::remove_file(&tmp_rt);
            res?;
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn run_rattle_path(cfg: &RattleCliArgs) -> Result<ExitCode, String> {
    if cfg.emit_rattle.is_some() {
        return Err("`--emit-rattle` is only valid for `.agda` input files".to_owned());
    }
    let reports = prove_and_audit_rattle_path(&cfg.path, cfg.verify_z3)?;
    if reports.is_empty() {
        return Err(format!(
            "no `.rt` Rattle files found at {}",
            cfg.path.display()
        ));
    }
    println!("{}", format_rattle_e2e_reports(&reports, cfg.json));
    if reports.iter().any(|r| !r.all_passed()) {
        return Err(summarize_rattle_failures(&reports));
    }
    if let Some(ref out_agx) = cfg.emit_agx {
        if !cfg.path.is_file() {
            return Err("`--emit-agx` requires a single `.rt` file, not a directory".to_owned());
        }
        emit_agx_from_rattle_file(&cfg.path, out_agx, cfg.verify_z3)?;
    }
    Ok(ExitCode::SUCCESS)
}

fn summarize_simd_opt_uncertified(reports: &[VacuumParetoReport]) -> String {
    let mut msg = String::new();
    for r in reports {
        if r.oracle_certified_count == 0 {
            let _ = write!(msg, " {}:{}", r.fn_name, r.isa.as_str());
        }
    }
    format!("rattle simd-opt oracle certification failed for:{msg}")
}

fn write_file_atomic(out: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = out.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(p) = parent {
        fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {e}", p.display()))?;
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{}.tmp.{}.{seq}", out.file_name().and_then(|n| n.to_str()).unwrap_or("out"), std::process::id());
    let tmp = parent.map_or_else(|| PathBuf::from(&tmp_name), |p| p.join(&tmp_name));
    fs::write(&tmp, bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    if let Err(e) = fs::rename(&tmp, out) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("rename {} -> {}: {e}", tmp.display(), out.display()));
    }
    Ok(())
}

fn pascal_module_name(path: &Path) -> String {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("Basin16");
    let mut out = String::new();
    for seg in stem.split(|c: char| !c.is_ascii_alphanumeric()) {
        let mut chars = seg.chars();
        if let Some(first) = chars.next() {
            out.push(first.to_ascii_uppercase());
            out.extend(chars.filter(|c| c.is_ascii_alphanumeric()));
        }
    }
    if out.is_empty() || out.as_bytes()[0].is_ascii_digit() {
        format!("Basin{out}")
    } else {
        out
    }
}

fn select_best_report(reports: &[VacuumParetoReport]) -> Option<&VacuumParetoReport> {
    reports.iter().min_by_key(|r| {
        let l1 = r.frontier.first().map_or(u64::MAX, |s| s.color.scalar_l1());
        (std::cmp::Reverse(r.oracle_certified_count), r.best_comm_defect, l1, &r.fn_name, r.isa)
    })
}

fn run_rattle_simd_opt(cfg: &RattleCliArgs) -> Result<ExitCode, String> {
    if cfg.emit_rattle.is_some() || cfg.emit_agx.is_some() {
        return Err("`--emit-rattle` and `--emit-agx` are not valid with `simd-opt`".to_owned());
    }
    let reports = audit_rattle_simd_opt_path(&cfg.path, &cfg.isas, cfg.verify_z3)?;
    if reports.is_empty() {
        return Err(format!("no functions found for simd-opt at {}", cfg.path.display()));
    }
    println!("{}", format_vacuum_reports(&reports, cfg.json));
    if cfg.verify_z3 {
        if cfg.isas.len() == 1 {
            if reports.iter().any(|r| r.oracle_certified_count == 0) {
                return Err(summarize_simd_opt_uncertified(&reports));
            }
        } else {
            let mut by_fn: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
            for r in &reports {
                *by_fn.entry(r.fn_name.as_str()).or_insert(0) += r.oracle_certified_count;
            }
            if by_fn.values().any(|&c| c == 0) {
                return Err(summarize_simd_opt_uncertified(&reports));
            }
        }
    }
    if cfg.emit_basin_agda.is_some() || cfg.emit_basin_rattle.is_some() {
        let best = select_best_report(&reports)
            .ok_or_else(|| "no functions found for basin16 emission".to_owned())?;
        let mod_src = cfg.emit_basin_agda.as_deref().unwrap_or(&cfg.path);
        let mod_name = pascal_module_name(mod_src);
        let basin = certify_basin16(best, 128);
        let (agda_src, rt_src) = emit_basin_agda_and_rattle(&basin, &mod_name);
        if let Some(ref p) = cfg.emit_basin_agda {
            write_file_atomic(p, agda_src.as_bytes())?;
            if !cfg.json {
                println!("BASIN16_EMIT fn={} isa={} emitted_basin_agda={}", best.fn_name, best.isa.as_str(), p.display());
            }
        }
        if let Some(ref p) = cfg.emit_basin_rattle {
            write_file_atomic(p, rt_src.as_bytes())?;
            if !cfg.json {
                println!("BASIN16_EMIT fn={} isa={} emitted_basin_rattle={}", best.fn_name, best.isa.as_str(), p.display());
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn dispatch_rattle(tail: &[String]) -> Result<ExitCode, String> {
    match parse_rattle_tail(tail)? {
        ParsedRattle::Help => {
            println!("{RATTLE_USAGE}");
            Ok(ExitCode::SUCCESS)
        }
        ParsedRattle::Version => {
            println!("rattle {} (zero {})", env!("CARGO_PKG_VERSION"), env!("CARGO_PKG_VERSION"));
            Ok(ExitCode::SUCCESS)
        }
        ParsedRattle::Run(cfg) => {
            if cfg.simd_opt {
                run_rattle_simd_opt(&cfg)
            } else if is_agda_file(&cfg.path) {
                run_agda_commute(&cfg)
            } else {
                run_rattle_path(&cfg)
            }
        }
    }
}
