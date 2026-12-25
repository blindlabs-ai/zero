// Copyright 2026 BlindLabs
//! Seamless `zero rattle` / `rattle` argv[0] alias CLI driver for `.rs`, `.rt`, and `.agda`.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};

use super::agx_target::run_compile_agx;
use super::fp_contract::FpContractMode;
use super::native_build::{NativePolicy, try_handle_native_build_with_policy};
use super::{CertifiedArtifact, CompileTarget, compile_and_verify_function, verify_x86_bundle_bytes};
use crate::asm::agx::{AGX_GRID_DEFAULT_SEED, compile_grid_rvsdg_to_agx_g14x, verify_agx_grid_full};
use crate::fe::agda::emit_rattle_grid::emit_module_to_rattle;
use crate::fe::agda::is_agda_file;
use crate::fe::parse_rust_module;
use crate::fe::rattle::{
    RattleAgdaCommuteReport, RattleE2eReport, default_rattle_stage_dir,
    format_agda_commute_report, format_rattle_e2e_reports, is_rattle_file,
    module_uses_gpu_hardware, prove_and_audit_agda_rattle_commute, prove_and_audit_rattle_path,
    rewrite_rattle_source, stage_rattle_source, stage_rattle_source_in,
};
use crate::ir::util::sha256_hex;
use crate::ir::{ArchProfile, RvsdgModule};
use crate::opt::symplectic_color::{
    IsaId, VacuumParetoReport, audit_rattle_simd_opt_path, certify_basin16,
    emit_basin_agda_and_rattle, format_vacuum_reports, optimize_function_via_color_waist,
};
use crate::opt::try_auto_lift_plain_loop_to_gpu;
use crate::tv::smt2::TvVerdict;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Usage text for `zero rattle` and the `rattle` argv[0] alias.
pub const RATTLE_USAGE: &str = "Usage (also `zero rattle <subcmd>`):\n\
 rattle compile <file.rs|file.rt|dir> [--target auto|x86_64|metal|agx] [--emit-elf <o>] [--emit-agx <p>] [--emit-rattle <rt>] [--fp-contract=tree-fma-bound|strict] [--no-tv] [--json]\n\
 rattle run <file.rt|file.rs> [--target auto|metal|agx|x86_64] [--fp-contract=strict|fast-fma|fast-approx] [--uniforms <k=v,...>] [--inputs <csv>] [--emit-agx <binarch>] [--grid <u32>] [--tg <u32>] [--live-metal --dispatch-bin <abs>] [--json]\n\
 rattle build <dir> [--dev|--release] [--portable]\n\
 rattle [prove|audit|verify|check] <path.rt|path.agda|dir> [--no-tv] [--emit-rattle <rt>] [--emit-agx <p>] [--json]\n\
 rattle simd-opt <path.rt|path.rs|dir> [--isa <all|x86_64|avx512|arm64|agx|wasm32|sbpf>] [--no-tv] [--emit-basin-agda <p>] [--emit-basin-rattle <p>] [--json]\n\
 rattle --help | --version";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RattleVerb { Audit, SimdOpt, Compile }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TargetChoice { Auto, X86_64, Agx }

#[derive(Clone, Debug, PartialEq, Eq)]
struct RattleCliArgs {
    verb: RattleVerb,
    path: PathBuf,
    isas: Vec<IsaId>,
    target: TargetChoice,
    fp_contract: FpContractMode,
    verify_z3: bool,
    json: bool,
    emit_elf: Option<PathBuf>,
    emit_rattle: Option<PathBuf>,
    emit_agx: Option<PathBuf>,
    emit_basin_agda: Option<PathBuf>,
    emit_basin_rattle: Option<PathBuf>,
}

struct CompileReceipt {
    fn_name: String,
    target: &'static str,
    fma_fusions: usize,
    dce_pruned: usize,
    before_l1: u64,
    after_l1: u64,
    code_bytes: usize,
    spills: usize,
    peak_gprs: u8,
    z3_icf: bool,
    proof_tier: String,
    emitted_path: String,
}

enum ParsedRattle { Help, Version, Build(Vec<String>), RunStandalone(Vec<String>), Run(RattleCliArgs) }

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

pub(crate) fn parse_target_choice(raw: &str) -> Result<TargetChoice, String> {
    match raw.trim() {
        "auto" => Ok(TargetChoice::Auto),
        "x86_64" => Ok(TargetChoice::X86_64),
        "metal" | "agx" | "metal-agx" | "apple-m2-max-agx" => Ok(TargetChoice::Agx),
        other => Err(format!("unknown `--target` `{other}` (auto|x86_64|metal|agx)\n{RATTLE_USAGE}")),
    }
}

fn parse_isa_list(spec: &str) -> Result<Vec<IsaId>, String> {
    let t = spec.trim();
    if t.is_empty() { return Err(format!("empty `--isa`\n{RATTLE_USAGE}")); }
    if t == "all" { return Ok(IsaId::ALL.to_vec()); }
    let mut out = Vec::new();
    for tok in t.split(',').map(str::trim) {
        if tok.is_empty() { return Err(format!("empty ISA in `{spec}`")); }
        if tok == "all" {
            for x in IsaId::ALL { if !out.contains(&x) { out.push(x); } }
            continue;
        }
        let isa = match tok {
            "x86_64" => Some(IsaId::X86_64Avx2),
            "arm64" => Some(IsaId::Arm64Neon),
            "wasm32" => Some(IsaId::Wasm32Simd128),
            o => IsaId::from_str_name(o),
        }.ok_or_else(|| format!("unknown ISA `{tok}`"))?;
        if !out.contains(&isa) { out.push(isa); }
    }
    Ok(out)
}

pub(crate) fn take_flag_val(tail: &[String], i: &mut usize, flag: &str) -> Result<Option<String>, String> {
    let a = tail[*i].as_str();
    if a == flag {
        let v = tail.get(*i + 1).ok_or_else(|| format!("missing value after `{flag}`"))?;
        *i += 2;
        return Ok(Some(v.clone()));
    }
    if let Some(rest) = a.strip_prefix(flag).and_then(|s| s.strip_prefix('=')) {
        if rest.is_empty() { return Err(format!("empty value for `{flag}=`")); }
        *i += 1;
        return Ok(Some(rest.to_owned()));
    }
    Ok(None)
}

fn parse_rattle_tail(tail: &[String]) -> Result<ParsedRattle, String> {
    if tail.is_empty() { return Ok(ParsedRattle::Help); }
    let (mut i, verb) = match tail[0].as_str() {
        "build" => return Ok(ParsedRattle::Build(tail[1..].to_vec())),
        "run" => return Ok(ParsedRattle::RunStandalone(tail[1..].to_vec())),
        "compile" => (1, RattleVerb::Compile),
        "simd-opt" => (1, RattleVerb::SimdOpt),
        "prove" | "audit" | "verify" | "check" => (1, RattleVerb::Audit),
        _ => (0, RattleVerb::Audit),
    };
    if i > 0 && i >= tail.len() { return Err(format!("missing input path\n{RATTLE_USAGE}")); }
    let (mut path, mut isa_s, mut tgt_s, mut fp_s) = (None, None, None, None);
    let (mut emit_elf, mut emit_rt, mut emit_agx, mut emit_ba, mut emit_br) = (None, None, None, None, None);
    let (mut verify_z3, mut json, mut pos_only) = (true, false, false);
    while i < tail.len() {
        let a = tail[i].as_str();
        if !pos_only {
            match a {
                "-h" | "--help" | "help" => return Ok(ParsedRattle::Help),
                "-V" | "--version" | "version" => return Ok(ParsedRattle::Version),
                "--no-tv" => { verify_z3 = false; i += 1; continue; }
                "--tv" => { verify_z3 = true; i += 1; continue; }
                "--json" => { json = true; i += 1; continue; }
                "--" => { pos_only = true; i += 1; continue; }
                _ => {}
            }
            if let Some(v) = take_flag_val(tail, &mut i, "--isa")? { isa_s = Some(v); continue; }
            if let Some(v) = take_flag_val(tail, &mut i, "--target")? { tgt_s = Some(v); continue; }
            if let Some(v) = take_flag_val(tail, &mut i, "--fp-contract")? { fp_s = Some(v); continue; }
            let mut hit = false;
            for (f, s) in [
                ("--emit-elf", &mut emit_elf),
                ("--emit-rattle", &mut emit_rt),
                ("--emit-agx", &mut emit_agx),
                ("--emit-basin-agda", &mut emit_ba),
                ("--emit-basin-rattle", &mut emit_br),
            ] {
                if let Some(v) = take_flag_val(tail, &mut i, f)? { *s = Some(PathBuf::from(v)); hit = true; break; }
            }
            if hit { continue; }
            if a.starts_with('-') { return Err(format!("unknown flag `{a}`\n{RATTLE_USAGE}")); }
        }
        if path.is_some() { return Err(format!("unexpected extra arg `{a}`\n{RATTLE_USAGE}")); }
        path = Some(PathBuf::from(a));
        i += 1;
    }
    if (isa_s.is_some() || emit_ba.is_some() || emit_br.is_some()) && verb != RattleVerb::SimdOpt {
        return Err(format!("`--isa`/`--emit-basin-*` require `simd-opt`\n{RATTLE_USAGE}"));
    }
    if (tgt_s.is_some() || fp_s.is_some() || emit_elf.is_some()) && verb != RattleVerb::Compile {
        return Err(format!("`--target`/`--fp-contract`/`--emit-elf` require `compile`\n{RATTLE_USAGE}"));
    }
    Ok(ParsedRattle::Run(RattleCliArgs {
        verb,
        path: path.ok_or_else(|| format!("missing input path\n{RATTLE_USAGE}"))?,
        isas: match isa_s { Some(ref s) => parse_isa_list(s)?, None => IsaId::ALL.to_vec() },
        target: match tgt_s { Some(ref s) => parse_target_choice(s)?, None => TargetChoice::Auto },
        fp_contract: match fp_s { Some(ref s) => FpContractMode::parse(s)?, None => FpContractMode::StrictIeee },
        verify_z3, json, emit_elf, emit_rattle: emit_rt, emit_agx,
        emit_basin_agda: emit_ba, emit_basin_rattle: emit_br,
    }))
}

fn summarize_rattle_failures(reports: &[RattleE2eReport]) -> String {
    let (mut msg, mut n) = (String::new(), 0usize);
    for r in reports.iter().filter(|r| !r.all_passed()) {
        n += 1;
        let _ = write!(msg, "\n - {}: d={} u={} l={}", r.path.display(), r.dialect_verified, r.unsafe_count, r.lint_findings);
        for lm in &r.lint_messages { let _ = write!(msg, " [{lm}]"); }
        for e in &r.errors { let _ = write!(msg, " [{e}]"); }
    }
    format!("rattle prove/audit failed for {n} file(s):{msg}")
}

fn summarize_agda_commute_failure(rep: &RattleAgdaCommuteReport) -> String {
    let mut msg = format!("rattle agda commute failed for {}: agda={} fns={}", rep.agda_path.display(), rep.agda_verified, rep.fn_proofs.len());
    for e in &rep.errors { let _ = write!(msg, " [err: {e}]"); }
    msg
}

fn emit_agx_from_rattle_file(path: &Path, out: &Path, verify_z3: bool) -> Result<(), String> {
    let staged = stage_rattle_source(path).map_err(|e| format!("rattle staging: {e}"))?;
    let src = fs::read_to_string(&staged.staged_path).map_err(|e| format!("read {}: {e}", staged.staged_path.display()))?;
    let module = parse_rust_module(&src).map_err(|e| format!("rattle parse: {e}"))?;
    module.validate().map_err(|e| format!("RVSDG invalid: {e}"))?;
    run_compile_agx(&module, path, "metal", Some(out), verify_z3)
}

pub(crate) fn read_rs_or_rt(path: &Path) -> Result<(Vec<u8>, String), String> {
    let raw = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let src = if is_rattle_file(path) {
        let staged = stage_rattle_source_in(path, &default_rattle_stage_dir())
            .map_err(|e| format!("rattle staging: {e}"))?;
        fs::read_to_string(&staged.staged_path).map_err(|e| format!("read {}: {e}", staged.staged_path.display()))?
    } else {
        String::from_utf8(raw.clone()).map_err(|e| format!("non-UTF8 {}: {e}", path.display()))?
    };
    Ok((raw, src))
}

pub(crate) fn parse_rs_or_rt_module(path: &Path, src: &str) -> Result<RvsdgModule, String> {
    match parse_rust_module(src) {
        Ok(m) => Ok(m),
        Err(strict_err) if !is_rattle_file(path) => {
            let f = crate::fe::parse_rust_fn_permissive(src)
                .map_err(|perm_err| format!("parse failed: {strict_err} (permissive: {perm_err})"))?;
            Ok(RvsdgModule { name: f.name.clone(), functions: vec![f], entry: 0 })
        }
        Err(strict_err) => Err(format!("parse failed: {strict_err}")),
    }
}

pub(crate) fn write_agx_by_ext(p: &Path, art: &crate::asm::agx::CompiledAgxGridArtifact, default_binarch: bool) -> Result<String, String> {
    let data: &[u8] = match p.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "binarch" => &art.binarch_bytes,
        "metal" | "msl" => art.msl.as_bytes(),
        "agx" => &art.agx_code,
        _ if default_binarch => &art.binarch_bytes,
        _ => &art.agx_code,
    };
    write_file_atomic(p, data)?;
    Ok(p.display().to_string())
}

fn mk_receipt(
    name: &str, target: &'static str, plan: &crate::opt::symplectic_color::ColorWaistPlan,
    code_bytes: usize, spills: usize, peak_gprs: u8, z3_icf: bool, proof_tier: String, emitted_path: String,
) -> CompileReceipt {
    CompileReceipt {
        fn_name: name.to_owned(), target, fma_fusions: plan.fma_fusions, dce_pruned: plan.dce_pruned,
        before_l1: plan.before_color.scalar_l1(), after_l1: plan.after_color.scalar_l1(),
        code_bytes, spills, peak_gprs, z3_icf, proof_tier, emitted_path,
    }
}

fn compile_one_x86(f: &crate::ir::Function, plan: &crate::opt::symplectic_color::ColorWaistPlan, cfg: &RattleCliArgs, multi: bool) -> Result<(CompileReceipt, Vec<u8>), String> {
    let mut b = compile_and_verify_function(&plan.opt_func, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)?;
    let spills = b.opt.reg_map.spills;
    if spills > 0 { return Err(format!("{}: spilled {spills} slot(s)", f.name)); }
    let z3_icf = if cfg.verify_z3 {
        let rep = verify_x86_bundle_bytes(&mut b, 15_000)?;
        if !matches!(rep.verdict, TvVerdict::ProvenEquivalent) { return Err(format!("{}: Z3 TV {:?}", f.name, rep.verdict)); }
        true
    } else { false };
    let (cb, elf) = match &b.artifact {
        CertifiedArtifact::X86Object(c) | CertifiedArtifact::X86Exec(c) => (c.witness.layout.code_len, c.elf_bytes.as_slice()),
        _ => return Err(format!("{}: expected x86-64 artifact", f.name)),
    };
    let ep = match cfg.emit_elf {
        Some(ref base) => { let p = emit_path_for_fn(base, &f.name, multi, "o"); write_file_atomic(&p, elf)?; p.display().to_string() }
        None => "none".to_owned(),
    };
    Ok((mk_receipt(&f.name, "x86_64", plan, cb, spills, 0, z3_icf, b.proof.trust_boundary.proof_tier.as_str().to_owned(), ep), elf.to_vec()))
}

fn compile_one_agx(f: &crate::ir::Function, plan: &crate::opt::symplectic_color::ColorWaistPlan, allow_fma: bool, raw: &[u8], cfg: &RattleCliArgs, multi: bool) -> Result<(CompileReceipt, Vec<u8>), String> {
    let art = compile_grid_rvsdg_to_agx_g14x(&plan.opt_func)?;
    if art.peak_live_gprs > 30 { return Err(format!("{}: peak_live_gprs {} > 30", f.name, art.peak_live_gprs)); }
    let tv_target = if allow_fma { &plan.opt_func } else { f };
    let rec = verify_agx_grid_full(tv_target, &art, raw, AGX_GRID_DEFAULT_SEED, cfg.verify_z3)?;
    if cfg.verify_z3 && !rec.z3_icf { return Err(format!("{}: Z3 raw-byte ICF false", f.name)); }
    if rec.parity_lanes < 64 { return Err(format!("{}: parity_lanes {} < 64", f.name, rec.parity_lanes)); }
    let ep = match cfg.emit_agx {
        Some(ref base) => write_agx_by_ext(&emit_path_for_fn(base, &f.name, multi, "agx"), &art, false)?,
        None => "none".to_owned(),
    };
    Ok((mk_receipt(&f.name, "metal", plan, art.agx_code.len(), 0, art.peak_live_gprs, rec.z3_icf, rec.proof_tier().to_owned(), ep), art.agx_code))
}

fn run_agda_commute(cfg: &RattleCliArgs) -> Result<ExitCode, String> {
    let rep = prove_and_audit_agda_rattle_commute(&cfg.path, cfg.verify_z3)?;
    let ok = rep.all_passed();
    println!("{}", format_agda_commute_report(&rep, cfg.json));
    if !ok { return Err(summarize_agda_commute_failure(&rep)); }
    if let Some(ref out_rt) = cfg.emit_rattle {
        if rep.emitted_rattle_src.is_empty() { return Err(format!("empty Rattle source for {}", cfg.path.display())); }
        write_file_atomic(out_rt, rep.emitted_rattle_src.as_bytes())?;
    }
    if let Some(ref out_agx) = cfg.emit_agx {
        if let Some(ref out_rt) = cfg.emit_rattle {
            emit_agx_from_rattle_file(out_rt, out_agx, cfg.verify_z3)?;
        } else {
            if rep.emitted_rattle_src.is_empty() { return Err(format!("empty Rattle source for {}", cfg.path.display())); }
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp = std::env::temp_dir().join(format!("zero_rattle_agda_emit_{}_{seq}.rt", std::process::id()));
            write_file_atomic(&tmp, rep.emitted_rattle_src.as_bytes())?;
            let res = emit_agx_from_rattle_file(&tmp, out_agx, cfg.verify_z3);
            let _ = fs::remove_file(&tmp);
            res?;
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn run_rattle_path(cfg: &RattleCliArgs) -> Result<ExitCode, String> {
    if cfg.emit_rattle.is_some() { return Err("`--emit-rattle` requires `.agda` or `compile`".to_owned()); }
    let reports = prove_and_audit_rattle_path(&cfg.path, cfg.verify_z3)?;
    if reports.is_empty() { return Err(format!("no `.rt` files at {}", cfg.path.display())); }
    println!("{}", format_rattle_e2e_reports(&reports, cfg.json));
    if reports.iter().any(|r| !r.all_passed()) { return Err(summarize_rattle_failures(&reports)); }
    if let Some(ref out_agx) = cfg.emit_agx {
        if !cfg.path.is_file() { return Err("`--emit-agx` requires a single `.rt` file".to_owned()); }
        emit_agx_from_rattle_file(&cfg.path, out_agx, cfg.verify_z3)?;
    }
    Ok(ExitCode::SUCCESS)
}

pub(crate) fn write_file_atomic(out: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = out.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(p) = parent { fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {e}", p.display()))?; }
    let tmp_name = format!(".{}.tmp.{}.{}", out.file_name().and_then(|n| n.to_str()).unwrap_or("out"), std::process::id(), TMP_SEQ.fetch_add(1, Ordering::Relaxed));
    let tmp = parent.map_or_else(|| PathBuf::from(&tmp_name), |p| p.join(&tmp_name));
    fs::write(&tmp, bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, out).map_err(|e| { let _ = fs::remove_file(&tmp); format!("rename {}: {e}", out.display()) })
}

fn emit_path_for_fn(base: &Path, fn_name: &str, multi: bool, ext_def: &str) -> PathBuf {
    if !multi { return base.to_path_buf(); }
    if base.is_dir() { return base.join(format!("{fn_name}.{ext_def}")); }
    let stem = base.file_stem().and_then(|s| s.to_str()).unwrap_or("kernel");
    let ext = base.extension().and_then(|e| e.to_str()).unwrap_or(ext_def);
    base.parent().unwrap_or_else(|| Path::new("")).join(format!("{stem}.{fn_name}.{ext}"))
}

pub(crate) fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_ascii_control() => { let _ = write!(out, "\\u{:04x}", c as u32); }
            c if c.is_ascii() => out.push(c),
            _ => out.push('?'),
        }
    }
    out
}

fn format_compile_receipts(receipts: &[CompileReceipt], json: bool) -> String {
    let mut out = if json { "[".to_owned() } else { String::new() };
    for (idx, r) in receipts.iter().enumerate() {
        if idx > 0 { out.push(if json { ',' } else { '\n' }); }
        let (fn_n, tier, ep) = (json_esc(&r.fn_name), json_esc(&r.proof_tier), json_esc(&r.emitted_path));
        if json {
            let _ = write!(out, "{{\"fn\":\"{fn_n}\",\"target\":\"{}\",\"fma_fusions\":{},\"dce_pruned\":{},\"before_l1\":{},\"after_l1\":{},\"code_bytes\":{},\"spills\":{},\"peak_gprs\":{},\"z3_icf\":{},\"proof_tier\":\"{tier}\",\"emitted_path\":\"{ep}\"}}", r.target, r.fma_fusions, r.dce_pruned, r.before_l1, r.after_l1, r.code_bytes, r.spills, r.peak_gprs, r.z3_icf);
        } else {
            let _ = write!(out, "RATTLE_COMPILE fn={} target={} fma_fusions={} dce_pruned={} before_l1={} after_l1={} code_bytes={} spills={} peak_gprs={} z3_icf={} proof_tier={} emitted_path={}", r.fn_name, r.target, r.fma_fusions, r.dce_pruned, r.before_l1, r.after_l1, r.code_bytes, r.spills, r.peak_gprs, r.z3_icf, r.proof_tier, r.emitted_path);
        }
    }
    if json { out.push(']'); }
    out
}

fn run_rattle_build(tail: &[String]) -> Result<ExitCode, String> {
    if tail.is_empty() || matches!(tail[0].as_str(), "-h" | "--help" | "help") {
        println!("{RATTLE_USAGE}");
        return Ok(ExitCode::SUCCESS);
    }
    let (mut synth, mut has_manifest, mut i) = (vec!["zero".to_owned(), "build".to_owned()], false, 0usize);
    while i < tail.len() {
        let a = tail[i].as_str();
        if a == "--manifest-path" || a.starts_with("--manifest-path=") {
            has_manifest = true;
            synth.push(tail[i].clone());
            if a == "--manifest-path" {
                if let Some(v) = tail.get(i + 1) { synth.push(v.clone()); i += 1; }
            }
        } else if !a.starts_with('-') && !has_manifest {
            let p = Path::new(a);
            let m = if p.is_dir() { p.join("Cargo.toml") } else { p.to_path_buf() };
            synth.push("--manifest-path".to_owned());
            synth.push(m.display().to_string());
            has_manifest = true;
        } else {
            synth.push(tail[i].clone());
        }
        i += 1;
    }
    let (cleaned, policy) = NativePolicy::parse_universal_flags(&synth)?;
    try_handle_native_build_with_policy(&cleaned, &policy)
        .ok_or_else(|| format!("failed to dispatch `rattle build`\n{RATTLE_USAGE}"))?
}

fn run_rattle_compile(cfg: &RattleCliArgs) -> Result<ExitCode, String> {
    if cfg.path.is_dir() && cfg.path.join("Cargo.toml").is_file() {
        let bt = vec![cfg.path.display().to_string(), format!("--fp-contract={}", cfg.fp_contract.as_cli_str())];
        return run_rattle_build(&bt);
    }
    let (raw_bytes, src) = read_rs_or_rt(&cfg.path)?;
    let module = parse_rs_or_rt_module(&cfg.path, &src)?;
    module.validate().map_err(|e| format!("RVSDG validation failed: {e}"))?;
    let target_isa = match cfg.target {
        TargetChoice::Auto => if module_uses_gpu_hardware(&module) { IsaId::AppleAgxG14x } else { IsaId::X86_64Avx2 },
        TargetChoice::X86_64 => IsaId::X86_64Avx2,
        TargetChoice::Agx => IsaId::AppleAgxG14x,
    };
    let allow_fma = matches!(cfg.fp_contract, FpContractMode::TreeFmaBound);
    let multi = module.functions.len() > 1;
    let (mut receipts, mut opt_funcs, mut last_bytes) = (Vec::new(), Vec::new(), Vec::new());
    for f in &module.functions {
        let auto_lift = if matches!(target_isa, IsaId::AppleAgxG14x) {
            try_auto_lift_plain_loop_to_gpu(f)
        } else {
            None
        };
        let target_f = auto_lift.as_ref().map_or(f, |lift| &lift.lifted);
        let plan = optimize_function_via_color_waist(target_f, target_isa, allow_fma)?;
        let (r, out_bytes) = match target_isa {
            IsaId::X86_64Avx2 => compile_one_x86(f, &plan, cfg, multi)?,
            IsaId::AppleAgxG14x => compile_one_agx(target_f, &plan, allow_fma, &raw_bytes, cfg, multi)?,
            other => return Err(format!("unsupported compile target {}", other.as_str())),
        };
        last_bytes = out_bytes;
        opt_funcs.push(plan.opt_func);
        receipts.push(r);
    }
    if let Some(ref out_rt) = cfg.emit_rattle {
        let (src_sha, out_sha) = (sha256_hex(&raw_bytes), sha256_hex(&last_bytes));
        let opt_mod = RvsdgModule { name: module.name.clone(), functions: opt_funcs, entry: 0 };
        let rt_src = emit_module_to_rattle(&opt_mod, &src_sha, &out_sha).unwrap_or_else(|_| {
            format!("#![dialect(Rust)]\n#![no_std]\n// zero-color-waist src_sha256={src_sha} out_sha256={out_sha}\n{}", rewrite_rattle_source(&src).0)
        });
        write_file_atomic(out_rt, rt_src.as_bytes())?;
    }
    println!("{}", format_compile_receipts(&receipts, cfg.json));
    Ok(ExitCode::SUCCESS)
}

fn summarize_simd_opt_uncertified(reports: &[VacuumParetoReport]) -> String {
    let mut msg = String::new();
    for r in reports.iter().filter(|r| r.oracle_certified_count == 0) {
        let _ = write!(msg, " {}:{}", r.fn_name, r.isa.as_str());
    }
    format!("rattle simd-opt oracle certification failed for:{msg}")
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
    if out.is_empty() || out.as_bytes()[0].is_ascii_digit() { format!("Basin{out}") } else { out }
}

fn select_best_report(reports: &[VacuumParetoReport]) -> Option<&VacuumParetoReport> {
    reports.iter().min_by_key(|r| {
        let l1 = r.frontier.first().map_or(u64::MAX, |s| s.color.scalar_l1());
        (std::cmp::Reverse(r.oracle_certified_count), r.best_comm_defect, l1, &r.fn_name, r.isa)
    })
}

fn run_rattle_simd_opt(cfg: &RattleCliArgs) -> Result<ExitCode, String> {
    if cfg.emit_rattle.is_some() || cfg.emit_agx.is_some() {
        return Err("`--emit-rattle`/`--emit-agx` are invalid with `simd-opt`".to_owned());
    }
    let reports = audit_rattle_simd_opt_path(&cfg.path, &cfg.isas, cfg.verify_z3)?;
    if reports.is_empty() { return Err(format!("no functions at {}", cfg.path.display())); }
    println!("{}", format_vacuum_reports(&reports, cfg.json));
    if cfg.verify_z3 {
        if cfg.isas.len() == 1 {
            if reports.iter().any(|r| r.oracle_certified_count == 0) {
                return Err(summarize_simd_opt_uncertified(&reports));
            }
        } else {
            let mut by_fn: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
            for r in &reports { *by_fn.entry(r.fn_name.as_str()).or_insert(0) += r.oracle_certified_count; }
            if by_fn.values().any(|&c| c == 0) { return Err(summarize_simd_opt_uncertified(&reports)); }
        }
    }
    if cfg.emit_basin_agda.is_some() || cfg.emit_basin_rattle.is_some() {
        let best = select_best_report(&reports).ok_or_else(|| "no basin16 candidate".to_owned())?;
        let mod_name = pascal_module_name(cfg.emit_basin_agda.as_deref().unwrap_or(&cfg.path));
        let (agda_src, rt_src) = emit_basin_agda_and_rattle(&certify_basin16(best, 128), &mod_name);
        if let Some(ref p) = cfg.emit_basin_agda {
            write_file_atomic(p, agda_src.as_bytes())?;
            if !cfg.json { println!("BASIN16_EMIT fn={} isa={} emitted_basin_agda={}", best.fn_name, best.isa.as_str(), p.display()); }
        }
        if let Some(ref p) = cfg.emit_basin_rattle {
            write_file_atomic(p, rt_src.as_bytes())?;
            if !cfg.json { println!("BASIN16_EMIT fn={} isa={} emitted_basin_rattle={}", best.fn_name, best.isa.as_str(), p.display()); }
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn dispatch_rattle(tail: &[String]) -> Result<ExitCode, String> {
    match parse_rattle_tail(tail)? {
        ParsedRattle::Help => { println!("{RATTLE_USAGE}"); Ok(ExitCode::SUCCESS) }
        ParsedRattle::Version => { println!("rattle {} (zero {})", env!("CARGO_PKG_VERSION"), env!("CARGO_PKG_VERSION")); Ok(ExitCode::SUCCESS) }
        ParsedRattle::Build(btail) => run_rattle_build(&btail),
        ParsedRattle::RunStandalone(rtail) => super::rattle_run::dispatch_rattle_run(&rtail),
        ParsedRattle::Run(cfg) => match cfg.verb {
            RattleVerb::Compile => run_rattle_compile(&cfg),
            RattleVerb::SimdOpt => run_rattle_simd_opt(&cfg),
            RattleVerb::Audit => if is_agda_file(&cfg.path) { run_agda_commute(&cfg) } else { run_rattle_path(&cfg) },
        },
    }
}
