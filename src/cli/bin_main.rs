//! Unified `zero` CLI driver.

#![forbid(unsafe_code)]

use super::archive::{EmitArchiveConfig, emit_archive_bundle};
use super::audit_fmt::{self, OutputFormat};
use super::offload_tier::{AuditOffloadSummary, OffloadTier, audit_crate_offload};
use crate::asm::ExecSpec;
use crate::audit::catalyze::json_escape;
use crate::audit::{
    CatalyzeOptions, DepAuditOptions, LintOptions, ZipfConfig, audit_dep_graph, catalyze_dir,
    dep_graph_exit_code, run_zipf_profile, scan_crate_dir_with_opts,
};
use crate::cli::bench_h2h::{H2hFormat, run_h2h_bench};
use crate::cli::bench_kernels::{H2H_BENCH_KERNELS, build_cyclic_slice_acc_ir};
use crate::cli::closed_loop::format_closed_loop_audit_report;
use crate::cli::h2h_soma::run_soma_replay_cli;
use crate::cli::h2h_zipf::run_zipf_h2h_bench;
use crate::cli::scorecard::{
    ScorecardCliAction, run_scorecard_cli_action, try_parse_scorecard_cli,
    verify_host_call_trampoline_gate, verify_workspace_lean_digests,
};
use crate::cli::soma_exec::{
    format_soma_exec_report, run_soma_closed_loop_audit, run_soma_native_exec,
};
use crate::cli::{
    CertifiedArtifact, CompileTarget, audit_tcb, compile_and_verify_function,
    format_trust_boundary, parse_u64_seed_str, run_elf_exec_atomic, verify_x86_bundle_bytes,
};
use crate::ir::{ArchProfile, Function, Op, RvsdgModule, TrustBoundary};
use crate::tv::ByteTvReport;
use std::fmt::Write as _;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::{env, fs};

macro_rules! bail_if {
    ($c:expr, $($t:tt)*) => { if $c { return Err(format!($($t)*)); } };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrontendMode {
    Fast,
    Mir,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AuditMode {
    Catalyze,
    Deps,
    Perf,
}

#[derive(Debug, PartialEq, Eq)]
enum CliAction {
    Verify(PathBuf, FrontendMode, bool),
    Compile(PathBuf, FrontendMode, [Option<PathBuf>; 3], bool, bool),
    Mir(PathBuf),
    Audit(AuditMode, PathBuf, bool, OutputFormat),
    ZipfProfile(Vec<PathBuf>, bool, OutputFormat),
    FuzzTv(u64, usize, u64, OutputFormat),
    H2hBench(Option<PathBuf>, OutputFormat, bool),
    H2hSomaReplay(Option<PathBuf>, OutputFormat),
    SomaExec(PathBuf, OutputFormat, bool),
    ClosedLoopAudit(Option<PathBuf>, OutputFormat),
    AuditSummary(PathBuf, bool),
    EmitArchive(EmitArchiveConfig),
    ScorecardExt(ScorecardCliAction),
    CheckTcb,
    Version,
    Help,
}

const USAGE: &str = "Usage:\n  \
 zero verify <file.rs> [--frontend fast|mir] [--tv]\n  \
 zero compile <file.rs> [--frontend fast|mir] [--emit-elf <out.o>] [--emit-exec <out>] [--emit-wasm <out.wasm>] [--bench] [--tv]\n  \
 zero mir <file.rs>\n  \
 zero audit <path> [--json]\n  \
 zero emit-archive --src <path> --out <dir> [--lib-name <name>] [--tv] [--cargo-directives] [--fn <name>]\n  \
 zero check-tcb [--full-chain] [--format md|json|text]\n  \
 zero --catalyze <dir> [--audit-external] [--format md|json|text]\n  \
 zero --deps <crate_dir> [--audit-external] [--format md|json|text]\n  \
 zero --audit-external <dir> [--format md|json|text]\n  \
 zero --perf <dir> [--audit-external] [--format md|json|text]\n  \
 zero --zipf-profile <path1> [path2...] [--audit-external] [--format md|text|json]\n  \
 zero --fuzz-tv --seed <u64|0xhex> --count <N> [--z3-timeout-ms <ms>] [--format md|json|text]\n  \
 zero --h2h-bench [--zero-cc-bin <path>] [--format md|json|text]\n  \
 zero --h2h-zipf [--strict-simd] [--zero-cc-bin <path>] [--format md|json|text]\n  \
 zero --h2h-soma-replay [<dir>] [--format md|json|text]\n  \
 zero --soma-exec <dir> [--closed-loop-audit] [--format md|json|text]\n  \
 zero --closed-loop-audit [<dir>] [--format md|json|text]\n  \
 zero --scorecard [--corpus <dir>] [--zero-cc-bin <path>] [--seed <u64|0xhex>] [--count <N>] [--format md|json|text]\n  \
 zero --corpus-funnel <dir> [--format md|json|text]\n  \
 zero --fuzz-monoid-tv --seed <u64|0xhex> [--count <N>] [--format md|json|text]\n  \
 zero --commutator-audit [--seed <u64|0xhex>] [--format md|json|text]\n  \
 zero --version";

struct ArgCur<'a>(&'a [String], usize);

impl<'a> ArgCur<'a> {
    fn cur(&self) -> Option<&'a str> {
        self.0.get(self.1).map(String::as_str)
    }
    fn val(&mut self, k: &str, m: &str) -> Result<&'a str, String> {
        let v = self
            .0
            .get(self.1 + 1)
            .ok_or_else(|| format!("{k} requires {m}"))?;
        self.1 += 2;
        Ok(v.as_str())
    }
    fn pos(&mut self, k: &str, m: &str) -> Result<PathBuf, String> {
        let p = self.0.get(self.1 + 1).filter(|s| !s.starts_with('-'));
        let v = p.ok_or_else(|| format!("{k} requires {m}"))?;
        self.1 += 2;
        Ok(PathBuf::from(v))
    }
    fn fmt(&mut self) -> Result<OutputFormat, String> {
        let v = self.val("--format", "md|json|text")?;
        Ok(match H2hFormat::parse(v)? {
            H2hFormat::Text => OutputFormat::Text,
            H2hFormat::Md => OutputFormat::Md,
            H2hFormat::Json => OutputFormat::Json,
        })
    }
    fn fe(&mut self) -> Result<FrontendMode, String> {
        let v = self.val("--frontend", "`fast` or `mir`")?;
        if v == "fast" {
            Ok(FrontendMode::Fast)
        } else if v == "mir" {
            Ok(FrontendMode::Mir)
        } else {
            Err(format!("unknown frontend `{v}`"))
        }
    }
    fn nz_u64(&mut self, k: &str, m: &str, lbl: &str) -> Result<u64, String> {
        let v = self.val(k, m)?;
        let n: u64 = v.parse().map_err(|e| format!("invalid {lbl} `{v}`: {e}"))?;
        bail_if!(n == 0, "{k} must be >= 1");
        Ok(n)
    }
}

fn to_h2h(f: OutputFormat) -> H2hFormat {
    match f {
        OutputFormat::Text => H2hFormat::Text,
        OutputFormat::Md => H2hFormat::Md,
        OutputFormat::Json => H2hFormat::Json,
    }
}

fn parse_fuzz_tv(args: &[String]) -> Result<CliAction, String> {
    let (mut c, mut seed, mut count, mut fmt) =
        (ArgCur(args, 2), None, 32usize, OutputFormat::Text);
    let mut tmo = crate::tv::fuzz_rvsdg::DEFAULT_FUZZ_Z3_TIMEOUT_MS;
    while let Some(a) = c.cur() {
        match a {
            "--seed" => seed = Some(parse_u64_seed_str(c.val("--seed", "<u64|0xhex>")?)?),
            "--count" => count = c.nz_u64("--count", "<N>", "count")? as usize,
            "--z3-timeout-ms" => tmo = c.nz_u64("--z3-timeout-ms", "<ms>", "--z3-timeout-ms")?,
            "--format" => fmt = c.fmt()?,
            o => return Err(format!("unknown flag `{o}` for --fuzz-tv")),
        }
    }
    let s = seed.ok_or("--fuzz-tv requires --seed <u64|0xhex>")?;
    Ok(CliAction::FuzzTv(s, count, tmo, fmt))
}

fn parse_dir_fmt(
    args: &[String],
    def: OutputFormat,
    cmd: &str,
) -> Result<(Option<PathBuf>, OutputFormat), String> {
    let (mut c, mut dir, mut fmt) = (ArgCur(args, 2), None, def);
    while let Some(a) = c.cur() {
        if a == "--format" {
            fmt = c.fmt()?;
        } else if !a.starts_with('-') && dir.is_none() {
            dir = Some(PathBuf::from(a));
            c.1 += 1;
        } else {
            return Err(format!("unknown flag `{a}` for {cmd}"));
        }
    }
    Ok((dir, fmt))
}

fn parse_audit(args: &[String]) -> Result<CliAction, String> {
    let (mut c, mut mode, mut tgt, mut ext) = (ArgCur(args, 1), None, None, false);
    let mut fmt = OutputFormat::Text;
    while let Some(a) = c.cur() {
        match a {
            "--catalyze" | "catalyze" => {
                tgt = Some(c.pos("--catalyze", "<dir>")?);
                mode = Some(AuditMode::Catalyze);
            }
            "--deps" | "deps" => {
                tgt = Some(c.pos("--deps", "<crate_dir>")?);
                mode = Some(AuditMode::Deps);
            }
            "--perf" | "perf" => {
                tgt = Some(c.pos("--perf", "<dir>")?);
                mode = Some(AuditMode::Perf);
            }
            "--audit-external" | "audit-external" => {
                ext = true;
                let nxt = args.get(c.1 + 1).filter(|s| !s.starts_with('-'));
                if tgt.is_none() && nxt.is_some() {
                    mode = Some(AuditMode::Catalyze);
                    tgt = nxt.map(PathBuf::from);
                    c.1 += 2;
                    continue;
                }
                c.1 += 1;
            }
            "--format" => fmt = c.fmt()?,
            o => return Err(format!("unknown subcommand or flag `{o}`")),
        }
    }
    let dir = tgt.ok_or("missing audit target directory")?;
    Ok(CliAction::Audit(
        mode.unwrap_or(AuditMode::Catalyze),
        dir,
        ext,
        fmt,
    ))
}

fn parse_args(args: &[String]) -> Result<CliAction, String> {
    if args.len() < 2 {
        return Ok(CliAction::Help);
    }
    if let Some(ext) = try_parse_scorecard_cli(args)? {
        return Ok(CliAction::ScorecardExt(ext));
    }
    match args[1].as_str() {
        "-h" | "--help" | "help" => Ok(CliAction::Help),
        "-V" | "--version" | "version" => Ok(CliAction::Version),
        "check-tcb" => Ok(CliAction::CheckTcb),
        "mir" => {
            let f = args.get(2).ok_or("missing <file.rs> for `mir`")?;
            Ok(CliAction::Mir(PathBuf::from(f)))
        }
        "audit" => {
            let (mut p, mut json) = (None, false);
            for a in args.iter().skip(2) {
                if a == "--json" {
                    json = true;
                } else if !a.starts_with('-') && p.is_none() {
                    p = Some(PathBuf::from(a));
                } else {
                    return Err(format!("unknown flag `{a}` for audit"));
                }
            }
            Ok(CliAction::AuditSummary(
                p.ok_or("audit requires <path> [--json]")?,
                json,
            ))
        }
        "emit-archive" => Ok(CliAction::EmitArchive(parse_emit_archive_args(args)?)),
        "verify" => {
            let f = PathBuf::from(args.get(2).ok_or("missing <file.rs> for `verify`")?);
            let (mut c, mut fe, mut tv) = (ArgCur(args, 3), FrontendMode::Fast, false);
            while let Some(a) = c.cur() {
                match a {
                    "--frontend" => fe = c.fe()?,
                    "--tv" => {
                        tv = true;
                        c.1 += 1;
                    }
                    o => return Err(format!("unknown flag `{o}`")),
                }
            }
            Ok(CliAction::Verify(f, fe, tv))
        }
        "compile" => {
            let f = PathBuf::from(args.get(2).ok_or("missing <file.rs> for `compile`")?);
            let (mut c, mut fe, mut bench, mut tv) =
                (ArgCur(args, 3), FrontendMode::Fast, false, false);
            let mut out: [Option<PathBuf>; 3] = [None, None, None];
            while let Some(a) = c.cur() {
                match a {
                    "--frontend" => fe = c.fe()?,
                    "--emit-elf" => out[0] = Some(PathBuf::from(c.val(a, "output path")?)),
                    "--emit-exec" => out[1] = Some(PathBuf::from(c.val(a, "output path")?)),
                    "--emit-wasm" => out[2] = Some(PathBuf::from(c.val(a, "output path")?)),
                    "--bench" => {
                        bench = true;
                        c.1 += 1;
                    }
                    "--tv" => {
                        tv = true;
                        c.1 += 1;
                    }
                    o => return Err(format!("unknown flag `{o}`")),
                }
            }
            Ok(CliAction::Compile(f, fe, out, bench, tv))
        }
        "--fuzz-tv" | "fuzz-tv" => parse_fuzz_tv(args),
        "--h2h-bench" | "h2h-bench" | "--h2h-zipf" | "h2h-zipf" => {
            let zipf = args[1].contains("zipf");
            let (mut c, mut cc, mut fmt) = (ArgCur(args, 2), None, OutputFormat::Md);
            while let Some(a) = c.cur() {
                match a {
                    "--zero-cc-bin" => cc = Some(PathBuf::from(c.val(a, "<path>")?)),
                    "--format" => fmt = c.fmt()?,
                    o => return Err(format!("unknown flag `{o}` for --h2h-bench")),
                }
            }
            Ok(CliAction::H2hBench(cc, fmt, zipf))
        }
        "--h2h-soma-replay" | "h2h-soma-replay" => {
            let (d, f) = parse_dir_fmt(args, OutputFormat::Md, "--h2h-soma-replay")?;
            Ok(CliAction::H2hSomaReplay(d, f))
        }
        "--soma-exec" | "soma-exec" => {
            let (mut c, mut dir, mut fmt, mut cl) =
                (ArgCur(args, 2), None, OutputFormat::Text, false);
            while let Some(a) = c.cur() {
                if a == "--format" {
                    fmt = c.fmt()?;
                } else if a == "--closed-loop-audit" {
                    cl = true;
                    c.1 += 1;
                } else if !a.starts_with('-') && dir.is_none() {
                    dir = Some(PathBuf::from(a));
                    c.1 += 1;
                } else {
                    return Err(format!("unknown flag `{a}` for --soma-exec"));
                }
            }
            Ok(CliAction::SomaExec(
                dir.ok_or("--soma-exec requires <dir>")?,
                fmt,
                cl,
            ))
        }
        "--closed-loop-audit" | "closed-loop-audit" => {
            let (d, f) = parse_dir_fmt(args, OutputFormat::Text, "--closed-loop-audit")?;
            Ok(CliAction::ClosedLoopAudit(d, f))
        }
        "--zipf-profile" | "zipf-profile" => {
            let (mut c, mut ps, mut ext, mut fmt) =
                (ArgCur(args, 1), Vec::new(), false, OutputFormat::Text);
            while let Some(a) = c.cur() {
                match a {
                    "--zipf-profile" | "zipf-profile" => c.1 += 1,
                    "--audit-external" | "audit-external" => {
                        ext = true;
                        c.1 += 1;
                    }
                    "--format" => fmt = c.fmt()?,
                    o if !o.starts_with('-') => {
                        ps.push(PathBuf::from(o));
                        c.1 += 1;
                    }
                    o => return Err(format!("unknown flag `{o}`")),
                }
            }
            bail_if!(ps.is_empty(), "--zipf-profile requires at least one <path>");
            Ok(CliAction::ZipfProfile(ps, ext, fmt))
        }
        "--catalyze" | "catalyze" | "--deps" | "deps" | "--perf" | "perf" | "--audit-external"
        | "audit-external" | "--format" => parse_audit(args),
        other => Err(format!("unknown subcommand `{other}`")),
    }
}

fn ws_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn print_tv_tb(nm: &str, tv: Option<ByteTvReport>, tb: &TrustBoundary) {
    if let Some(r) = tv {
        let (v, sc, di, lu, ms) = (
            r.verdict,
            r.proof_scope,
            r.decoded_insns,
            r.loop_unrolls,
            r.z3_ms,
        );
        println!(
            "TV_BYTES fn={nm} verdict={v:?} scope={sc:?} decoded_insns={di} loop_unrolls={lu} z3_ms={ms}"
        );
    }
    println!("{}", format_trust_boundary(nm, tb));
}

fn run_check_tcb() -> Result<(), String> {
    let root = ws_root();
    let r = audit_tcb(&root)?;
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
    verify_workspace_lean_digests(&root)?;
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

fn load_mod(file: &Path, fe: FrontendMode) -> Result<RvsdgModule, String> {
    let m = match fe {
        FrontendMode::Fast => {
            let s =
                fs::read_to_string(file).map_err(|e| format!("read {}: {e}", file.display()))?;
            crate::fe::parse_rust_module(&s).map_err(|e| format!("fast frontend failed: {e}"))?
        }
        FrontendMode::Mir => crate::fe::compile_via_rustc_mir(file)
            .map_err(|e| format!("mir lowering failed: {e}"))?,
    };
    m.validate()
        .map_err(|e| format!("RVSDG validation failed: {e}"))?;
    Ok(m)
}

fn def_exec_spec(f: &Function, bench: bool) -> ExecSpec {
    let bi = f
        .bufs
        .iter()
        .map(|b| {
            vec![0u8; b.known_len().unwrap_or(8).max(1) * usize::from(b.elem_ty.bytes()).max(1)]
        })
        .collect();
    let po = f
        .bufs
        .iter()
        .rfind(|b| !matches!(b.access, crate::ir::BufAccess::ReadOnly))
        .map(|b| b.id);
    ExecSpec {
        buf_inputs: bi,
        scalar_args: vec![0i64; f.params.len()],
        primary_out_buf: po,
        bench_iters: if bench { 10_000 } else { 1 },
        exit_checksum: false,
        batch_blocks: 1,
    }
}

fn run_verify(file: &Path, fe: FrontendMode, tv: bool) -> Result<(), String> {
    verify_workspace_lean_digests(&ws_root())?;
    for f in &load_mod(file, fe)?.functions {
        if let Err(sig) = crate::opt::prove_and_optimize(f, ArchProfile::X86_64Avx2) {
            let poc = crate::opt::synthesize_poc(f, &sig).ok();
            return Err(match poc {
                Some(p) => format!(
                    "verification failed for {}: {sig}\n{}",
                    f.name, p.rust_test_source
                ),
                None => format!("verification failed for {}: {sig}", f.name),
            });
        }
        let mut b =
            compile_and_verify_function(f, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)?;
        let tv_r = tv
            .then(|| verify_x86_bundle_bytes(&mut b, 15_000))
            .transpose()?;
        let (nm, pt, ob, rw, sp) = (
            &f.name,
            b.proof.trust_boundary.proof_tier.as_str(),
            b.proof.obligations_checked,
            b.proof.rewrite_steps_checked,
            b.opt.reg_map.spills,
        );
        println!(
            "VERIFIED fn={nm} frontend={fe:?} proof_tier={pt} obligations={ob} rewrites={rw} spills={sp}"
        );
        print_tv_tb(nm, tv_r, &b.proof.trust_boundary);
    }
    Ok(())
}

fn run_compile(
    file: &Path,
    fe: FrontendMode,
    out: [Option<PathBuf>; 3],
    bench: bool,
    tv: bool,
) -> Result<(), String> {
    verify_workspace_lean_digests(&ws_root())?;
    let [elf, exec, wasm] = out;
    let m = load_mod(file, fe)?;
    let f = m.functions.first().ok_or("module contains no functions")?;
    let want_exec = exec.is_some() || (elf.is_none() && wasm.is_none());
    bail_if!(
        tv && elf.is_none() && !want_exec,
        "--tv requires x86_64 emission (--emit-elf or --emit-exec)"
    );
    let nm = &f.name;
    if let Some(p) = elf {
        let mut b =
            compile_and_verify_function(f, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)?;
        let tv_r = tv
            .then(|| verify_x86_bundle_bytes(&mut b, 15_000))
            .transpose()?;
        if let CertifiedArtifact::X86Object(o) = b.artifact {
            fs::write(&p, &o.elf_bytes).map_err(|e| format!("write {}: {e}", p.display()))?;
            let (pd, ins, nb, ns, pt) = (
                p.display(),
                o.direct_insns,
                o.elf_bytes.len(),
                b.tcb_check_ns,
                b.proof.trust_boundary.proof_tier.as_str(),
            );
            println!(
                "COMPILED_ELF fn={nm} path={pd} insns={ins} bytes={nb} tcb_ns={ns} proof_tier={pt}"
            );
        }
        print_tv_tb(nm, tv_r, &b.proof.trust_boundary);
    }
    if let Some(p) = wasm {
        let b = compile_and_verify_function(f, ArchProfile::Wasm32Simd128, &CompileTarget::Wasm32)?;
        if let CertifiedArtifact::Wasm32(w) = b.artifact {
            fs::write(&p, &w.wasm_bytes).map_err(|e| format!("write {}: {e}", p.display()))?;
            let (pd, nb, ns, pt) = (
                p.display(),
                w.wasm_bytes.len(),
                b.tcb_check_ns,
                b.proof.trust_boundary.proof_tier.as_str(),
            );
            println!("COMPILED_WASM fn={nm} path={pd} bytes={nb} tcb_ns={ns} proof_tier={pt}");
        }
    }
    if want_exec {
        let tgt = CompileTarget::X86Exec(def_exec_spec(f, bench));
        let mut b = compile_and_verify_function(f, ArchProfile::X86_64Avx2, &tgt)?;
        let tv_r = tv
            .then(|| verify_x86_bundle_bytes(&mut b, 15_000))
            .transpose()?;
        let mut bb = None;
        if let CertifiedArtifact::X86Exec(e) = b.artifact {
            let (ins, nb, ns, pt) = (
                e.direct_insns,
                e.elf_bytes.len(),
                b.tcb_check_ns,
                b.proof.trust_boundary.proof_tier.as_str(),
            );
            if let Some(p) = exec {
                fs::write(&p, &e.elf_bytes)
                    .map_err(|err| format!("write {}: {err}", p.display()))?;
                let perms = fs::Permissions::from_mode(0o755);
                fs::set_permissions(&p, perms)
                    .map_err(|err| format!("chmod {}: {err}", p.display()))?;
                println!(
                    "COMPILED_EXEC fn={nm} path={} insns={ins} bytes={nb} tcb_ns={ns} proof_tier={pt}",
                    p.display()
                );
            } else {
                println!(
                    "COMPILED_EXEC fn={nm} insns={ins} bytes={nb} tcb_ns={ns} proof_tier={pt}"
                );
            }
            if bench {
                bb = Some(e.elf_bytes);
            }
        }
        print_tv_tb(nm, tv_r, &b.proof.trust_boundary);
        if let Some(bytes) = bb {
            let (out, el) = run_elf_exec_atomic(nm, &bytes)?;
            let (ms, ob) = (el.as_secs_f64() * 1000.0, out.len());
            println!("BENCH_EXEC fn={nm} iters=10000 wall_ms={ms:.3} out_bytes={ob}");
        }
    }
    Ok(())
}

fn run_mir(file: &Path) -> Result<(), String> {
    for f in &load_mod(file, FrontendMode::Mir)?.functions {
        let (mut th, mut gm) = (0usize, 0usize);
        for n in &f.nodes {
            match n.op {
                Op::Theta { .. } => th += 1,
                Op::Gamma { .. } => gm += 1,
                _ => {}
            }
        }
        let (nm, np, nb, nr, nn) = (
            &f.name,
            f.params.len(),
            f.bufs.len(),
            f.regions.len(),
            f.nodes.len(),
        );
        println!(
            "MIR_RVSDG fn={nm} params={np} bufs={nb} regions={nr} nodes={nn} gamma={gm} theta={th}"
        );
    }
    Ok(())
}

fn emit_conserved(
    f: OutputFormat,
    txt: String,
    md: String,
    js: String,
    ok: bool,
) -> Result<(), String> {
    let out = match f {
        OutputFormat::Text => txt,
        OutputFormat::Md => md,
        OutputFormat::Json => js,
    };
    println!("{out}");
    bail_if!(!ok, "7-way tier conservation violated");
    Ok(())
}

fn run_audit(
    mode: AuditMode,
    dir: &Path,
    ext: bool,
    fmt: OutputFormat,
) -> Result<ExitCode, String> {
    let co = || {
        if ext {
            CatalyzeOptions::external_audit()
        } else {
            CatalyzeOptions::self_audit()
        }
    };
    match mode {
        AuditMode::Catalyze => {
            let r = catalyze_dir(dir, &co())?;
            emit_conserved(
                fmt,
                r.format_text(),
                r.to_markdown(),
                r.to_json(),
                r.tiers_conserved(),
            )?;
            bail_if!(
                r.hot_spills > 0,
                "{} hot-loop register spills detected",
                r.hot_spills
            );
            bail_if!(
                r.safety_errors > 0,
                "{} safety errors detected",
                r.safety_errors
            );
            Ok(ExitCode::SUCCESS)
        }
        AuditMode::Deps => {
            let o = DepAuditOptions {
                audit_external: ext,
                ..Default::default()
            };
            let r = audit_dep_graph(dir, &o)?;
            let sd = ["crates", "src"]
                .iter()
                .map(|s| dir.join(s))
                .find(|p| p.is_dir());
            let sd = sd.unwrap_or_else(|| dir.to_path_buf());
            let rc = catalyze_dir(&sd, &co()).ok();
            println!("{}", audit_fmt::format_deps(&r, rc.as_ref(), fmt));
            Ok(ExitCode::from(
                u8::try_from(dep_graph_exit_code(&r)).unwrap_or(1),
            ))
        }
        AuditMode::Perf => {
            let o = if ext {
                LintOptions::external_audit()
            } else {
                LintOptions::self_audit()
            };
            let r = scan_crate_dir_with_opts(dir, &[], o)?;
            println!("{}", audit_fmt::format_perf(&r, fmt));
            bail_if!(
                !ext && r.error_count() > 0,
                "{} safety errors detected",
                r.error_count()
            );
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn exit_of(tag: &str, res: Result<ExitCode, String>) -> ExitCode {
    res.unwrap_or_else(|e| {
        eprintln!("{tag} failed: {e}");
        ExitCode::from(1)
    })
}

pub(super) fn main_entry() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let act = match parse_args(&args) {
        Ok(a) => a,
        Err(m) => {
            eprintln!("error: {m}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let ok = |r: Result<(), String>| r.map(|()| ExitCode::SUCCESS);
    match act {
        CliAction::Help => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        CliAction::Version => {
            println!("zero {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        CliAction::CheckTcb => exit_of("check-tcb", ok(run_check_tcb())),
        CliAction::Verify(f, fe, tv) => exit_of("verify", ok(run_verify(&f, fe, tv))),
        CliAction::Compile(f, fe, o, b, tv) => {
            exit_of("compile", ok(run_compile(&f, fe, o, b, tv)))
        }
        CliAction::Mir(f) => exit_of("mir", ok(run_mir(&f))),
        CliAction::Audit(m, d, e, f) => {
            let t = match m {
                AuditMode::Catalyze => "catalyze",
                AuditMode::Deps => "deps",
                AuditMode::Perf => "perf",
            };
            exit_of(t, run_audit(m, &d, e, f))
        }
        CliAction::ZipfProfile(ps, e, f) => exit_of(
            "zipf-profile",
            ok((|| {
                let c = if e {
                    ZipfConfig::external_audit()
                } else {
                    ZipfConfig::self_audit()
                };
                let r = run_zipf_profile(&ps, &c)?;
                emit_conserved(
                    f,
                    r.format_text(),
                    r.to_markdown(),
                    r.to_json(),
                    r.conserved,
                )
            })()),
        ),
        CliAction::FuzzTv(s, n, t, f) => exit_of(
            "fuzz-tv",
            ok((|| {
                let r =
                    crate::tv::run_fuzz_tv_campaign_with_timeout(s, n, ArchProfile::X86_64Avx2, t);
                println!("{}", audit_fmt::format_fuzz_tv(&r, f));
                let (so, de, sd) = (r.sound_outliers, r.z3_decode_errors, r.seed);
                bail_if!(
                    so > 0 || de > 0,
                    "blind fuzz TV failed closed: sound_outliers={so} z3_decode_errors={de} (seed=0x{sd:016x})"
                );
                Ok(())
            })()),
        ),
        CliAction::H2hBench(cc, f, z) => exit_of(
            "h2h-bench",
            ok((|| {
                let env_cc = env::var_os("ZERO_CC_BIN")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from);
                let (cc, hf) = (cc.or(env_cc), to_h2h(f));
                let o = if z {
                    run_zipf_h2h_bench(cc.as_deref(), hf)?
                } else {
                    run_h2h_bench(cc.as_deref(), hf)?
                };
                println!("{o}");
                Ok(())
            })()),
        ),
        CliAction::H2hSomaReplay(d, f) => {
            let r = run_soma_replay_cli(d.as_deref(), to_h2h(f)).map(|o| println!("{o}"));
            exit_of("h2h-soma-replay", ok(r))
        }
        CliAction::SomaExec(d, f, cl) => exit_of(
            "soma-exec",
            run_soma_native_exec(&d).and_then(|r| {
                let hf = to_h2h(f);
                println!("{}", format_soma_exec_report(&r, hf));
                if cl {
                    let cl_rep = run_soma_closed_loop_audit(&d)?;
                    println!("{}", format_closed_loop_audit_report(&cl_rep, hf));
                }
                if r.parity_mismatches == 0 && r.worker_panics == 0 {
                    Ok(ExitCode::SUCCESS)
                } else {
                    Ok(ExitCode::from(1))
                }
            }),
        ),
        CliAction::ClosedLoopAudit(d, f) => exit_of(
            "closed-loop-audit",
            ok((|| {
                let target = d.unwrap_or_else(|| ws_root().join("src"));
                let rep = run_soma_closed_loop_audit(&target)?;
                println!("{}", format_closed_loop_audit_report(&rep, to_h2h(f)));
                bail_if!(
                    !rep.l1i_cap_respected,
                    "L1i multi-versioning cap violated: {} B",
                    rep.total_multi_version_bytes
                );
                Ok(())
            })()),
        ),
        CliAction::AuditSummary(p, j) => exit_of(
            "audit",
            ok(run_audit_summary_cli(&p, j).map(|s| println!("{s}"))),
        ),
        CliAction::EmitArchive(cfg) => exit_of(
            "emit-archive",
            ok(run_emit_archive_cli(&cfg).map(|s| println!("{s}"))),
        ),
        CliAction::ScorecardExt(x) => {
            exit_of("scorecard", ok(run_scorecard_cli_action(x, &ws_root())))
        }
    }
}

/// Parses `zero emit-archive` arguments.
pub fn parse_emit_archive_args(args: &[String]) -> Result<EmitArchiveConfig, String> {
    let (mut src, mut out_dir, mut lib) = (None, None, "zero_kernels".to_owned());
    let (mut tv, mut cargo, mut fns, mut c) = (false, false, Vec::new(), ArgCur(args, 2));
    while let Some(a) = c.cur() {
        match a {
            "--src" => src = Some(PathBuf::from(c.val(a, "<path>")?)),
            "--out" => out_dir = Some(PathBuf::from(c.val(a, "<dir>")?)),
            "--lib-name" => lib = c.val(a, "<name>")?.to_owned(),
            "--fn" => {
                for s in c.val(a, "<names>")?.split(',').map(str::trim) {
                    if !s.is_empty() {
                        fns.push(s.to_owned());
                    }
                }
            }
            "--tv" => (tv, c.1) = (true, c.1 + 1),
            "--cargo-directives" => (cargo, c.1) = (true, c.1 + 1),
            o => return Err(format!("unknown flag `{o}`")),
        }
    }
    let src = src.ok_or("emit-archive requires --src <path>")?;
    let out_dir = out_dir.ok_or("emit-archive requires --out <dir>")?;
    super::archive::check_ident(&lib)?;
    Ok(EmitArchiveConfig {
        src,
        out_dir,
        lib_name: lib,
        verify_tv: tv,
        cargo_directives: cargo,
        fn_filter: fns,
    })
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

/// Runs `zero audit <path>` and formats crisp developer text or structured JSON.
pub fn run_audit_summary_cli(path: &Path, json: bool) -> Result<String, String> {
    Ok(format_honest_audit(&audit_crate_offload(path)?, json))
}

/// Runs `zero emit-archive` and returns stdout status lines.
pub fn run_emit_archive_cli(cfg: &EmitArchiveConfig) -> Result<String, String> {
    let res = emit_archive_bundle(cfg)?;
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
