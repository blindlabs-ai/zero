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

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Usage text for `zero rattle` and the `rattle` argv[0] alias.
pub const RATTLE_USAGE: &str = "Usage:\n  \
 zero rattle [prove|audit|verify|check] <path.rt|path.agda|dir> [--no-tv] [--emit-rattle <out.rt>] [--emit-agx <out.agx|.binarch|.metal>] [--json]\n  \
 rattle [prove|audit|verify|check] <path.rt|path.agda|dir> [--no-tv] [--emit-rattle <out.rt>] [--emit-agx <out.agx|.binarch|.metal>] [--json]\n  \
 rattle --help | --version";

#[derive(Clone, Debug, PartialEq, Eq)]
struct RattleCliArgs {
    path: PathBuf,
    verify_z3: bool,
    json: bool,
    emit_rattle: Option<PathBuf>,
    emit_agx: Option<PathBuf>,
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

fn parse_rattle_tail(tail: &[String]) -> Result<ParsedRattle, String> {
    if tail.is_empty() {
        return Ok(ParsedRattle::Help);
    }
    let mut i = 0usize;
    if matches!(
        tail[0].as_str(),
        "prove" | "audit" | "verify" | "check"
    ) {
        i = 1;
        if i >= tail.len() {
            return Err(format!("missing <path.rt|path.agda|dir>\n{RATTLE_USAGE}"));
        }
    }
    let mut path: Option<PathBuf> = None;
    let mut verify_z3 = true;
    let mut json = false;
    let mut emit_rattle: Option<PathBuf> = None;
    let mut emit_agx: Option<PathBuf> = None;
    let mut positional_only = false;

    while i < tail.len() {
        let a = tail[i].as_str();
        if !positional_only {
            match a {
                "-h" | "--help" | "help" => return Ok(ParsedRattle::Help),
                "-V" | "--version" | "version" => return Ok(ParsedRattle::Version),
                "--no-tv" => {
                    verify_z3 = false;
                    i += 1;
                    continue;
                }
                "--tv" => {
                    verify_z3 = true;
                    i += 1;
                    continue;
                }
                "--json" => {
                    json = true;
                    i += 1;
                    continue;
                }
                "--emit-rattle" => {
                    let v = tail
                        .get(i + 1)
                        .ok_or_else(|| "missing <out.rt> after `--emit-rattle`".to_owned())?;
                    emit_rattle = Some(PathBuf::from(v));
                    i += 2;
                    continue;
                }
                "--emit-agx" => {
                    let v = tail.get(i + 1).ok_or_else(|| {
                        "missing <out.agx|.binarch|.metal> after `--emit-agx`".to_owned()
                    })?;
                    emit_agx = Some(PathBuf::from(v));
                    i += 2;
                    continue;
                }
                "--" => {
                    positional_only = true;
                    i += 1;
                    continue;
                }
                _ if a.starts_with("--emit-rattle=") => {
                    let v = &a["--emit-rattle=".len()..];
                    if v.is_empty() {
                        return Err("empty path for `--emit-rattle=`".to_owned());
                    }
                    emit_rattle = Some(PathBuf::from(v));
                    i += 1;
                    continue;
                }
                _ if a.starts_with("--emit-agx=") => {
                    let v = &a["--emit-agx=".len()..];
                    if v.is_empty() {
                        return Err("empty path for `--emit-agx=`".to_owned());
                    }
                    emit_agx = Some(PathBuf::from(v));
                    i += 1;
                    continue;
                }
                _ if a.starts_with('-') => {
                    return Err(format!("unknown rattle flag `{a}`\n{RATTLE_USAGE}"));
                }
                _ => {}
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

    let path = path.ok_or_else(|| format!("missing <path.rt|path.agda|dir>\n{RATTLE_USAGE}"))?;
    Ok(ParsedRattle::Run(RattleCliArgs {
        path,
        verify_z3,
        json,
        emit_rattle,
        emit_agx,
    }))
}

fn write_file_with_dirs(out: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    fs::write(out, bytes).map_err(|e| format!("write {}: {e}", out.display()))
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
            if is_agda_file(&cfg.path) {
                run_agda_commute(&cfg)
            } else {
                run_rattle_path(&cfg)
            }
        }
    }
}
