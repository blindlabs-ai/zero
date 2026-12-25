//! `zero-cli`: Unified CLI driver, TCB integrity audit helpers, and benchmark harnesses.

#![forbid(unsafe_code)]

pub mod agda_cli;
pub mod agda_fuzzer_gen;
pub mod agda_sync;
pub mod agx_target;
pub mod archive;
mod audit_fmt;
pub mod bench_h2h;
mod bench_h2h_driver;
pub mod bench_kernels;
pub mod bench_multiblock;
pub mod bench_stability;
mod bin_main;
pub mod cargo_wrap;
pub mod closed_loop;
pub mod fp_contract;
pub mod h2h_soma;
pub mod h2h_zipf;
pub mod harvest_bench;
pub mod icf_cli;
pub mod native_build;
pub mod offload_tier;
pub mod rattle_cli;
pub(crate) mod rattle_run;
pub mod replay_bench;
pub mod scorecard;
pub mod soma_exec;
pub mod spill_audit;
mod tcb_archive_cli;

pub use closed_loop::*;

/// Entrypoint for the `zero-cli` binary.
pub fn main_entry() -> std::process::ExitCode {
    bin_main::main_entry()
}

use std::fs;
use std::io::{ErrorKind, Read};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::asm::{
    CompiledAarch64, CompiledSbpf, CompiledWasm32, CompiledX86, ExecSpec, LoweredFunction,
    compile_aarch64_object, compile_sbpf_so, compile_wasm32, compile_x86_64_exec,
    compile_x86_64_object, select_function, verify_elf64_executable, verify_sbpf_elf,
};
use crate::ir::{ArchProfile, Function, ProofTier, RvsdgModule, TrustBoundary};
use crate::opt::{VerifiedOptResult, prove_and_optimize, prove_and_optimize_strip_mined};
use crate::tcb::{
    TcbVerifiedProof, ZERO_AXIOMS_SHA256, ZERO_TCB_SPEC_SHA256, check_rewrites, check_safety,
    verify_all,
};
use crate::tv::{ByteTvReport, TvVerdict, verify_emitted_kernel_bytes};

static EXEC_TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Target output format for the unified `zero` pipeline.
#[derive(Clone, Debug)]
pub enum CompileTarget {
    X86Object,
    X86Exec(ExecSpec),
    Aarch64Object,
    Wasm32,
    SbpfObject(u16),
}

/// Emitted target artifact alongside its `zero-tcb` proof summary.
#[derive(Clone, Debug)]
pub enum CertifiedArtifact {
    X86Object(CompiledX86),
    X86Exec(CompiledX86),
    Aarch64Object(CompiledAarch64),
    Wasm32(CompiledWasm32),
    SbpfObject(CompiledSbpf),
}

/// Complete in-memory verified compilation bundle (`zero-opt -> zero-asm -> zero-tcb`).
#[derive(Clone, Debug)]
pub struct CertifiedFunctionBundle {
    pub opt: VerifiedOptResult,
    pub lowered: LoweredFunction,
    pub proof: TcbVerifiedProof,
    pub tcb_check_ns: u64,
    pub artifact: CertifiedArtifact,
}

/// Runs `zero-opt -> zero-asm -> zero-tcb::verify_all` strictly in memory for one `Function`.
pub fn compile_and_verify_function(
    func: &Function,
    profile: ArchProfile,
    target: &CompileTarget,
) -> Result<CertifiedFunctionBundle, String> {
    let opt = prove_and_optimize(func, profile)
        .map_err(|sig| format!("verify/optimize failed for {}: {sig}", func.name))?;
    compile_and_verify_with_opt(func, profile, target, opt)
}

/// Runs `zero-opt` strip-mined optimization (`vec_lanes` lanes), ISLE lowering,
/// target emission, and `zero-tcb::verify_all` strictly in memory for one `Function`.
pub fn compile_and_verify_strip_mined(
    func: &Function,
    profile: ArchProfile,
    target: &CompileTarget,
    vec_lanes: usize,
) -> Result<CertifiedFunctionBundle, String> {
    let opt = prove_and_optimize_strip_mined(func, profile, vec_lanes).map_err(|sig| {
        format!(
            "strip-mined verify/optimize failed for {}: {sig}",
            func.name
        )
    })?;
    compile_and_verify_with_opt(func, profile, target, opt)
}

fn compile_and_verify_with_opt(
    func: &Function,
    profile: ArchProfile,
    target: &CompileTarget,
    opt: VerifiedOptResult,
) -> Result<CertifiedFunctionBundle, String> {
    let lowered = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        profile,
    )
    .map_err(|sig| format!("ISLE lowering failed for {}: {sig}", func.name))?;

    if let CompileTarget::SbpfObject(em) = *target {
        let compiled = compile_sbpf_so(&lowered, em)
            .map_err(|sig| format!("sBPF emit failed for {}: {sig}", func.name))?;
        let in_mod = RvsdgModule::single(func.clone());
        let opt_mod = RvsdgModule::single(opt.optimized.func.clone());
        let t0 = Instant::now();
        in_mod.validate().map_err(|s| format!("input IR invalid: {s}"))?;
        opt_mod.validate().map_err(|s| format!("opt IR invalid: {s}"))?;
        let obligations_checked = check_safety(&in_mod, &opt.pre_fixpoint.witness)
            .map_err(|sig| format!("TCB check_safety failed for {}: {sig}", func.name))?;
        let rewrite_steps_checked = check_rewrites(
            &in_mod,
            &opt_mod,
            &opt.pre_fixpoint.witness,
            &opt.trace,
        )
        .map_err(|sig| format!("TCB check_rewrites failed for {}: {sig}", func.name))?;
        let vr = verify_sbpf_elf(&compiled.elf_bytes, compiled.frame_bytes)
            .map_err(|sig| format!("sBPF verifier rejected {}: {sig}", func.name))?;
        let tcb_check_ns = t0.elapsed().as_nanos() as u64;
        let proof = TcbVerifiedProof {
            obligations_checked,
            rewrite_steps_checked,
            blocks_checked: lowered.blocks.len(),
            code_bytes_checked: compiled.code_bytes.len(),
            axioms_sha256: ZERO_AXIOMS_SHA256,
            proof_tier: ProofTier::BitExactQFBV,
            trust_boundary: TrustBoundary {
                tcb_def_init_checked: true,
                no_opcode_punning: true,
                packed_dbm_active: true,
                requires_caller_noalias: !func.bufs.is_empty(),
                max_gprs_certified: 10,
                byte_tv_domain: format!("sbpf_elf64_em{}_cu{}", compiled.e_machine, vr.cu_upper_bound),
                lean_refinement_mode: "spec_sha256_plus_agda_sbpf_subspace".to_owned(),
                axioms_sha256: ZERO_AXIOMS_SHA256.to_owned(),
                tcb_spec_sha256: ZERO_TCB_SPEC_SHA256.to_owned(),
                proof_tier: ProofTier::BitExactQFBV,
                vex_opcode_checked: false,
                host_effect_count: vr.syscall_count,
                float_ops_present: false,
            },
        };
        return Ok(CertifiedFunctionBundle {
            opt,
            lowered,
            proof,
            tcb_check_ns,
            artifact: CertifiedArtifact::SbpfObject(compiled),
        });
    }

    let (artifact, equiv) = match target {
        CompileTarget::X86Object => {
            let compiled = compile_x86_64_object(&lowered)
                .map_err(|sig| format!("x86_64 object emit failed for {}: {sig}", func.name))?;
            let w = compiled.witness.clone();
            (CertifiedArtifact::X86Object(compiled), w)
        }
        CompileTarget::X86Exec(spec) => {
            let compiled = compile_x86_64_exec(&lowered, spec)
                .map_err(|sig| format!("x86_64 exec emit failed for {}: {sig}", func.name))?;
            let w = compiled.witness.clone();
            (CertifiedArtifact::X86Exec(compiled), w)
        }
        CompileTarget::Aarch64Object => {
            let compiled = compile_aarch64_object(&lowered)
                .map_err(|sig| format!("aarch64 object emit failed for {}: {sig}", func.name))?;
            let w = compiled.witness.clone();
            (CertifiedArtifact::Aarch64Object(compiled), w)
        }
        CompileTarget::Wasm32 => {
            let compiled = compile_wasm32(&lowered)
                .map_err(|sig| format!("wasm32 emit failed for {}: {sig}", func.name))?;
            let w = compiled.witness.clone();
            (CertifiedArtifact::Wasm32(compiled), w)
        }
        CompileTarget::SbpfObject(_) => unreachable!(),
    };

    let in_mod = RvsdgModule::single(func.clone());
    let opt_mod = RvsdgModule::single(opt.optimized.func.clone());
    let t0 = Instant::now();
    let proof = verify_all(
        &in_mod,
        &opt_mod,
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &equiv,
    )
    .map_err(|sig| format!("TCB verify_all failed for {}: {sig}", func.name))?;
    let tcb_check_ns = t0.elapsed().as_nanos() as u64;

    Ok(CertifiedFunctionBundle {
        opt,
        lowered,
        proof,
        tcb_check_ns,
        artifact,
    })
}

/// Runs Z3 `QF_BV` byte-level translation validation (`zero-tv`) on an emitted x86-64 artifact.
///
/// Fails closed on any solver counterexample, timeout/unknown verdict, or decoder error, and
/// upgrades `bundle.proof.trust_boundary.byte_tv_domain` to `"z3_qf_bv_emitted_bytes_unsat"`
/// upon `TvVerdict::ProvenEquivalent`.
pub fn verify_x86_bundle_bytes(
    bundle: &mut CertifiedFunctionBundle,
    timeout_ms: u64,
) -> Result<ByteTvReport, String> {
    let compiled = match &bundle.artifact {
        CertifiedArtifact::X86Object(c) | CertifiedArtifact::X86Exec(c) => c,
        _ => {
            return Err(
                "byte-level Z3 translation validation requires an x86_64 artifact".to_owned(),
            );
        }
    };
    let kernel_len = compiled
        .witness
        .layout
        .code_len
        .saturating_add(compiled.witness.layout.const_pool_len)
        .min(compiled.code_bytes.len());
    let kernel_bytes = &compiled.code_bytes[..kernel_len];
    let report = verify_emitted_kernel_bytes(
        &bundle.opt.optimized.func,
        &compiled.witness,
        kernel_bytes,
        None,
        timeout_ms,
    )
    .map_err(|e| {
        format!(
            "Z3 byte-level TV failed for {}: {e}",
            bundle.opt.optimized.func.name
        )
    })?;

    match &report.verdict {
        TvVerdict::ProvenEquivalent => {
            bundle.proof.trust_boundary.byte_tv_domain = "z3_qf_bv_emitted_bytes_unsat".to_owned();
            Ok(report)
        }
        TvVerdict::Counterexample(model) => Err(format!(
            "Z3 byte-level TV found counterexample for {}: {model}",
            bundle.opt.optimized.func.name
        )),
        TvVerdict::Unknown(reason) => Err(format!(
            "Z3 byte-level TV returned unknown for {}: {reason}",
            bundle.opt.optimized.func.name
        )),
    }
}

/// Formats a `TrustBoundary` certificate as a single machine-readable `key=value` line.
#[must_use]
pub fn format_trust_boundary(fn_name: &str, tb: &TrustBoundary) -> String {
    format!(
        "TRUST_BOUNDARY fn={fn_name} proof_tier={} def_init={} no_opcode_punning={} \
         vex_opcode_checked={} host_effect_count={} float_ops_present={} packed_dbm={} \
         requires_caller_noalias={} max_gprs_certified={} byte_tv_domain={} \
         lean_refinement_mode={} axioms_sha256={} tcb_spec_sha256={}",
        tb.proof_tier.as_str(),
        tb.tcb_def_init_checked,
        tb.no_opcode_punning,
        tb.vex_opcode_checked,
        tb.host_effect_count,
        tb.float_ops_present,
        tb.packed_dbm_active,
        tb.requires_caller_noalias,
        tb.max_gprs_certified,
        tb.byte_tv_domain,
        tb.lean_refinement_mode,
        tb.axioms_sha256,
        tb.tcb_spec_sha256,
    )
}

const MAX_EXEC_STDOUT_BYTES: usize = 64 * 1024 * 1024;
const MAX_EXEC_STDERR_BYTES: usize = 4 * 1024 * 1024;

struct ExecFileGuard<'a> {
    tmp_path: &'a Path,
    run_path: &'a Path,
}

impl Drop for ExecFileGuard<'_> {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.tmp_path);
        let _ = fs::remove_file(self.run_path);
    }
}

fn spawn_pipe_reader<R: Read + Send + 'static>(
    pipe: Option<R>,
    cap: usize,
) -> std::thread::JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let Some(mut reader) = pipe else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            match reader.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    let remaining = cap.saturating_sub(out.len());
                    if remaining > 0 {
                        out.extend_from_slice(&chunk[..n.min(remaining)]);
                    }
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        out
    })
}

fn reap_and_join(
    child: &mut std::process::Child,
    out_handle: std::thread::JoinHandle<Vec<u8>>,
    err_handle: std::thread::JoinHandle<Vec<u8>>,
) {
    let _ = child.kill();
    let _ = child.wait();
    let _ = out_handle.join();
    let _ = err_handle.join();
}

/// Verifies `W^X` ELF64 invariants, stages atomically via rename, and executes `elf_bytes`
/// with concurrent stdout/stderr pipe draining and a strict wall-clock watchdog timeout
/// (`child.try_wait()` + `child.kill()`).
pub fn run_elf_exec_with_timeout(
    tag: &str,
    elf_bytes: &[u8],
    timeout: Duration,
) -> Result<(Vec<u8>, Duration), String> {
    verify_elf64_executable(elf_bytes)
        .map_err(|sig| format!("ELF64 pre-exec verify failed for {tag}: {sig}"))?;

    let id = EXEC_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir();
    let tmp_path = dir.join(format!("zero_cli_{tag}_{pid}_{id}.tmp"));
    let run_path = dir.join(format!("zero_cli_{tag}_{pid}_{id}"));
    let exec_guard = ExecFileGuard {
        tmp_path: &tmp_path,
        run_path: &run_path,
    };

    fs::write(&tmp_path, elf_bytes).map_err(|e| format!("write {}: {e}", tmp_path.display()))?;
    fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o755))
        .map_err(|e| format!("chmod {}: {e}", tmp_path.display()))?;
    fs::rename(&tmp_path, &run_path).map_err(|e| format!("rename {}: {e}", run_path.display()))?;

    let mut attempt = 0u8;
    let mut child = loop {
        match Command::new(&run_path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(child) => break child,
            Err(e) if e.kind() == ErrorKind::ExecutableFileBusy && attempt < 5 => {
                attempt += 1;
                std::thread::yield_now();
            }
            Err(e) => {
                return Err(format!("exec {}: {e}", run_path.display()));
            }
        }
    };

    // Drain both pipes concurrently before waiting so >64 KiB output cannot deadlock
    // and an infinite-loop child holding pipes open cannot block timeout enforcement.
    let out_handle = spawn_pipe_reader(child.stdout.take(), MAX_EXEC_STDOUT_BYTES);
    let err_handle = spawn_pipe_reader(child.stderr.take(), MAX_EXEC_STDERR_BYTES);

    let t0 = Instant::now();
    let mut spins = 0u32;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if t0.elapsed() >= timeout {
                    reap_and_join(&mut child, out_handle, err_handle);
                    return Err(format!("exec_timeout:{tag}"));
                }
                if spins < 32 {
                    spins += 1;
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            Err(e) => {
                reap_and_join(&mut child, out_handle, err_handle);
                return Err(format!("wait {tag}: {e}"));
            }
        }
    };
    let elapsed = t0.elapsed();
    let stdout = out_handle.join().unwrap_or_default();
    let stderr = err_handle.join().unwrap_or_default();
    drop(exec_guard);

    if !status.success() {
        return Err(format!(
            "binary `{tag}` exited {status:?}: {}",
            String::from_utf8_lossy(&stderr)
        ));
    }
    Ok((stdout, elapsed))
}

/// Verifies `W^X` ELF64 invariants, stages atomically via rename, and executes `elf_bytes`.
pub fn run_elf_exec_atomic(tag: &str, elf_bytes: &[u8]) -> Result<(Vec<u8>, Duration), String> {
    run_elf_exec_with_timeout(tag, elf_bytes, Duration::from_secs(10))
}

/// Maximum permitted byte size per Rust source file in `src/tcb/**`.
pub const TCB_MAX_FILE_BYTES: usize = 40_960;

/// Summary of `lean/ZeroAxioms.lean` theorem hygiene and `src/tcb` structural audit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TcbAuditReport {
    pub lean_path: PathBuf,
    pub lean_sha256_hex: String,
    pub forbidden_lean_tokens: Vec<String>,
    pub tcb_src_files: usize,
    pub tcb_loc: usize,
    pub tcb_max_file_bytes: usize,
    pub tcb_all_files_under_40kib: bool,
    pub tcb_forbidden_rust_tokens: Vec<String>,
    pub tcb_forbidden_imports: Vec<String>,
    pub pass: bool,
}

/// Parses a decimal or `0x`-prefixed hexadecimal `u64` seed (allowing `_` separators).
pub fn parse_u64_seed_str(raw: &str) -> Result<u64, String> {
    let clean = raw.trim().replace('_', "");
    if let Some(hex) = clean
        .strip_prefix("0x")
        .or_else(|| clean.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex seed `{raw}`: {e}"))
    } else {
        clean
            .parse::<u64>()
            .map_err(|e| format!("invalid seed `{raw}`: {e}"))
    }
}

/// Scans `lean_file` outside comments for forbidden proof escapes
/// (`sorry`, `axiom`, `native_decide`, `ofReduceBool`, `ofReduceNat`).
#[must_use]
pub fn find_forbidden_lean_tokens(src: &str) -> Vec<String> {
    let mut hits = Vec::new();
    let mut in_block_comment = 0usize;
    for (line_idx, raw_line) in src.lines().enumerate() {
        let bytes = raw_line.as_bytes();
        let mut clean = String::with_capacity(raw_line.len());
        let mut i = 0;
        while i < bytes.len() {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'-' {
                in_block_comment += 1;
                i += 2;
                continue;
            }
            if in_block_comment > 0
                && i + 1 < bytes.len()
                && bytes[i] == b'-'
                && bytes[i + 1] == b'/'
            {
                in_block_comment -= 1;
                i += 2;
                continue;
            }
            if in_block_comment == 0
                && i + 1 < bytes.len()
                && bytes[i] == b'-'
                && bytes[i + 1] == b'-'
            {
                break;
            }
            if in_block_comment == 0 {
                clean.push(bytes[i] as char);
            }
            i += 1;
        }
        for tok in clean.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
            if matches!(
                tok,
                "sorry" | "axiom" | "native_decide" | "ofReduceBool" | "ofReduceNat"
            ) {
                hits.push(format!("line {}: `{tok}`", line_idx + 1));
            }
        }
    }
    hits
}

/// Strips Rust `//` line comments, nested `/* */` block comments, and string literals
/// so structural keyword scans avoid false positives inside docs or literals.
fn strip_rust_comments_and_strings(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0usize;
    let mut block_depth = 0usize;
    while i < bytes.len() {
        if block_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                block_depth += 1;
                i += 2;
            } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                block_depth -= 1;
                i += 2;
            } else {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            block_depth = 1;
            i += 2;
            continue;
        }
        if bytes[i] == b'r'
            && let Some(end_raw) = skip_raw_string_literal(bytes, i, &mut out)
        {
            i = end_raw;
            continue;
        }
        if bytes[i] == b'"' {
            i += 1;
            out.push(' ');
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(bytes.len());
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn skip_raw_string_literal(bytes: &[u8], start: usize, out: &mut String) -> Option<usize> {
    let mut j = start + 1;
    let mut hashes = 0usize;
    while j < bytes.len() && bytes[j] == b'#' {
        hashes += 1;
        j += 1;
    }
    if j >= bytes.len() || bytes[j] != b'"' {
        return None;
    }
    j += 1;
    out.push(' ');
    while j < bytes.len() {
        if bytes[j] == b'"'
            && j + hashes < bytes.len()
            && bytes[j + 1..=j + hashes].iter().all(|&b| b == b'#')
        {
            return Some(j + hashes + 1);
        }
        if bytes[j] == b'\n' {
            out.push('\n');
        }
        j += 1;
    }
    Some(bytes.len())
}

/// Scans Rust source outside comments/strings for forbidden clean-code escapes
/// (`unsafe`, `#[allow(`, `#![allow(`, `.clamp(`, `todo!`, `unimplemented!`).
#[must_use]
pub fn find_forbidden_rust_tokens(src: &str, rel_path: &str) -> Vec<String> {
    let stripped = strip_rust_comments_and_strings(src);
    let mut hits = Vec::new();
    for (line_idx, raw_line) in stripped.lines().enumerate() {
        let compact: String = raw_line
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect();
        for pat in ["#[allow(", "#![allow(", ".clamp("] {
            if compact.contains(pat) {
                hits.push(format!("{rel_path}:{}: `{pat}`", line_idx + 1));
            }
        }
        let mut rest = raw_line;
        while let Some(pos) = rest.find(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
            let tok = &rest[..pos];
            let after = &rest[pos..];
            if tok == "unsafe" {
                hits.push(format!("{rel_path}:{}: `unsafe`", line_idx + 1));
            } else if (tok == "todo" || tok == "unimplemented") && after.starts_with('!') {
                hits.push(format!("{rel_path}:{}: `{tok}!`", line_idx + 1));
            }
            rest = &after[1..];
        }
        if rest == "unsafe" {
            hits.push(format!("{rel_path}:{}: `unsafe`", line_idx + 1));
        }
    }
    hits
}

fn has_ident_bounded_pattern(haystack: &str, pat: &str) -> bool {
    let bytes = haystack.as_bytes();
    let check_prev = pat.starts_with("zero_");
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(pat) {
        let idx = start + rel;
        let end = idx + pat.len();
        let prev_ok = !check_prev
            || idx == 0
            || !(bytes[idx - 1].is_ascii_alphanumeric() || bytes[idx - 1] == b'_');
        let next_ok =
            end == bytes.len() || !(bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_');
        if prev_ok && next_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

fn scan_crate_brace_groups(
    compact: &str,
    forbidden_submods: &[&str],
    rel_path: &str,
    line_num: usize,
    hits: &mut Vec<String>,
) {
    let mut rest = compact;
    while let Some(brace_pos) = rest.find("crate::{") {
        let after = &rest[brace_pos + "crate::{".len()..];
        let mut depth = 1usize;
        let mut end = after.len();
        for (idx, ch) in after.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = idx;
                        break;
                    }
                }
                _ => {}
            }
        }
        let group = &after[..end];
        let mut sub_depth = 0usize;
        let mut item_start = 0usize;
        for (idx, ch) in group.char_indices() {
            match ch {
                '{' => sub_depth += 1,
                '}' => sub_depth = sub_depth.saturating_sub(1),
                ',' if sub_depth == 0 => {
                    let sub = &group[item_start..idx];
                    let ident = sub.split("::").next().unwrap_or(sub).trim();
                    if forbidden_submods.contains(&ident) {
                        hits.push(format!("{rel_path}:{line_num}: `crate::{{{ident}}}`"));
                    }
                    item_start = idx + 1;
                }
                _ => {}
            }
        }
        let tail = &group[item_start..];
        let ident = tail.split("::").next().unwrap_or(tail).trim();
        if forbidden_submods.contains(&ident) {
            hits.push(format!("{rel_path}:{line_num}: `crate::{{{ident}}}`"));
        }
        rest = &after[end..];
    }
}

/// Scans `src/tcb/**` outside comments/strings for forbidden non-TCB imports or paths.
#[must_use]
pub fn find_forbidden_tcb_imports(src: &str, rel_path: &str) -> Vec<String> {
    const FORBIDDEN_PATHS: [&str; 13] = [
        "crate::opt",
        "crate::asm",
        "crate::fe",
        "crate::tv",
        "crate::audit",
        "crate::cli",
        "crate::monoid",
        "zero_opt",
        "zero_asm",
        "zero_fe",
        "zero_tv",
        "zero_audit",
        "zero_cli",
    ];
    const FORBIDDEN_SUBMODS: [&str; 7] = ["opt", "asm", "fe", "tv", "audit", "cli", "monoid"];
    let stripped = strip_rust_comments_and_strings(src);
    let mut hits = Vec::new();
    for (line_idx, raw_line) in stripped.lines().enumerate() {
        let compact: String = raw_line
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect();
        for pat in FORBIDDEN_PATHS {
            if has_ident_bounded_pattern(&compact, pat) {
                hits.push(format!("{rel_path}:{}: `{pat}`", line_idx + 1));
            }
        }
        scan_crate_brace_groups(
            &compact,
            &FORBIDDEN_SUBMODS,
            rel_path,
            line_idx + 1,
            &mut hits,
        );
    }
    if hits.is_empty() {
        let all_compact: String = stripped
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect();
        for pat in FORBIDDEN_PATHS {
            if has_ident_bounded_pattern(&all_compact, pat) {
                hits.push(format!("{rel_path}:1: `{pat}`"));
            }
        }
        scan_crate_brace_groups(&all_compact, &FORBIDDEN_SUBMODS, rel_path, 1, &mut hits);
    }
    hits
}

struct TcbSourceScan {
    files: usize,
    lines: usize,
    max_file_bytes: usize,
    all_files_under_40kib: bool,
    forbidden_rust_tokens: Vec<String>,
    forbidden_imports: Vec<String>,
}

fn scan_tcb_rust_sources(dir: &Path) -> Result<TcbSourceScan, String> {
    if !dir.exists() {
        return Ok(TcbSourceScan {
            files: 0,
            lines: 0,
            max_file_bytes: 0,
            all_files_under_40kib: true,
            forbidden_rust_tokens: Vec::new(),
            forbidden_imports: Vec::new(),
        });
    }
    let mut stack = vec![dir.to_path_buf()];
    let mut files = 0usize;
    let mut lines = 0usize;
    let mut max_file_bytes = 0usize;
    let mut all_files_under_40kib = true;
    let mut forbidden_rust_tokens = Vec::new();
    let mut forbidden_imports = Vec::new();
    while let Some(cur) = stack.pop() {
        let entries = fs::read_dir(&cur).map_err(|e| format!("read {}: {e}", cur.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("dir entry: {e}"))?;
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|e| e == "rs") {
                let text =
                    fs::read_to_string(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
                let bytes = text.len();
                max_file_bytes = max_file_bytes.max(bytes);
                if bytes >= TCB_MAX_FILE_BYTES {
                    all_files_under_40kib = false;
                }
                let rel = p.strip_prefix(dir).unwrap_or(&p).display().to_string();
                forbidden_rust_tokens.extend(find_forbidden_rust_tokens(&text, &rel));
                forbidden_imports.extend(find_forbidden_tcb_imports(&text, &rel));
                files += 1;
                lines += text.lines().count();
            }
        }
    }
    Ok(TcbSourceScan {
        files,
        lines,
        max_file_bytes,
        all_files_under_40kib,
        forbidden_rust_tokens,
        forbidden_imports,
    })
}

/// Compile-time embedded `lean/ZeroAxioms.lean` bytes for standalone installed binaries.
pub const EMBEDDED_ZERO_AXIOMS_LEAN: &[u8] = include_bytes!("../../lean/ZeroAxioms.lean");

/// Compile-time embedded `src/tcb/**/*.rs` sources for standalone installed binaries.
const EMBEDDED_TCB_SOURCES: [(&str, &str); 23] = [
    ("mod.rs", include_str!("../tcb/mod.rs")),
    (
        "check_lowering/binary.rs",
        include_str!("../tcb/check_lowering/binary.rs"),
    ),
    (
        "check_lowering/def_init.rs",
        include_str!("../tcb/check_lowering/def_init.rs"),
    ),
    (
        "check_lowering/host_call.rs",
        include_str!("../tcb/check_lowering/host_call.rs"),
    ),
    (
        "check_lowering/mod.rs",
        include_str!("../tcb/check_lowering/mod.rs"),
    ),
    (
        "check_lowering/reg_alloc.rs",
        include_str!("../tcb/check_lowering/reg_alloc.rs"),
    ),
    (
        "check_lowering/scratch_bounds.rs",
        include_str!("../tcb/check_lowering/scratch_bounds.rs"),
    ),
    (
        "check_lowering/scratch_frame.rs",
        include_str!("../tcb/check_lowering/scratch_frame.rs"),
    ),
    (
        "check_lowering/scratch_frame/check.rs",
        include_str!("../tcb/check_lowering/scratch_frame/check.rs"),
    ),
    (
        "check_lowering/scratch_frame/decode.rs",
        include_str!("../tcb/check_lowering/scratch_frame/decode.rs"),
    ),
    (
        "check_lowering/scratch_frame/mod.rs",
        include_str!("../tcb/check_lowering/scratch_frame/mod.rs"),
    ),
    (
        "check_lowering/vex.rs",
        include_str!("../tcb/check_lowering/vex.rs"),
    ),
    (
        "check_lowering/vex_alu.rs",
        include_str!("../tcb/check_lowering/vex_alu.rs"),
    ),
    (
        "check_lowering/vex_basis_gen.rs",
        include_str!("../tcb/check_lowering/vex_basis_gen.rs"),
    ),
    (
        "check_lowering/vex_group.rs",
        include_str!("../tcb/check_lowering/vex_group.rs"),
    ),
    (
        "check_lowering/vex_mem.rs",
        include_str!("../tcb/check_lowering/vex_mem.rs"),
    ),
    (
        "check_rewrites/alias_slice.rs",
        include_str!("../tcb/check_rewrites/alias_slice.rs"),
    ),
    (
        "check_rewrites/conditions.rs",
        include_str!("../tcb/check_rewrites/conditions.rs"),
    ),
    (
        "check_rewrites/inline_check.rs",
        include_str!("../tcb/check_rewrites/inline_check.rs"),
    ),
    (
        "check_rewrites/mod.rs",
        include_str!("../tcb/check_rewrites/mod.rs"),
    ),
    (
        "check_rewrites/specs.rs",
        include_str!("../tcb/check_rewrites/specs.rs"),
    ),
    (
        "check_safety/mod.rs",
        include_str!("../tcb/check_safety/mod.rs"),
    ),
    (
        "check_safety/ops.rs",
        include_str!("../tcb/check_safety/ops.rs"),
    ),
];

fn is_strictly_not_found(path: &Path) -> bool {
    matches!(fs::symlink_metadata(path), Err(e) if e.kind() == ErrorKind::NotFound)
}

/// Resolves `lean/ZeroAxioms.lean` from disk or compile-time rodata when `lean/` is absent.
///
/// Returns `(provenance_path, raw_bytes, used_embedded)`.
/// Falls back to `EMBEDDED_ZERO_AXIOMS_LEAN` strictly when both `lean/` and
/// `lean/ZeroAxioms.lean` report `ErrorKind::NotFound` via `symlink_metadata`.
/// Existing files, partial deletes inside `lean/`, broken symlinks, and `PermissionDenied`
/// fail closed immediately without fallback.
pub fn resolve_zero_axioms_bytes(workspace_root: &Path) -> Result<(PathBuf, Vec<u8>, bool), String> {
    let lean_dir = workspace_root.join("lean");
    let lean_disk_path = lean_dir.join("ZeroAxioms.lean");
    if !is_strictly_not_found(&lean_disk_path) || !is_strictly_not_found(&lean_dir) {
        let bytes = fs::read(&lean_disk_path)
            .map_err(|e| format!("read {}: {e}", lean_disk_path.display()))?;
        return Ok((lean_disk_path, bytes, false));
    }
    Ok((
        PathBuf::from("<embedded:ZeroAxioms.lean>"),
        EMBEDDED_ZERO_AXIOMS_LEAN.to_vec(),
        true,
    ))
}

fn scan_tcb_embedded_sources() -> TcbSourceScan {
    let mut files = 0usize;
    let mut lines = 0usize;
    let mut max_file_bytes = 0usize;
    let mut all_files_under_40kib = true;
    let mut forbidden_rust_tokens = Vec::new();
    let mut forbidden_imports = Vec::new();
    for (rel, text) in EMBEDDED_TCB_SOURCES {
        let bytes = text.len();
        max_file_bytes = max_file_bytes.max(bytes);
        if bytes >= TCB_MAX_FILE_BYTES {
            all_files_under_40kib = false;
        }
        forbidden_rust_tokens.extend(find_forbidden_rust_tokens(text, rel));
        forbidden_imports.extend(find_forbidden_tcb_imports(text, rel));
        files += 1;
        lines += text.lines().count();
    }
    TcbSourceScan {
        files,
        lines,
        max_file_bytes,
        all_files_under_40kib,
        forbidden_rust_tokens,
        forbidden_imports,
    }
}

/// Counts lines across all `.rs` files recursively under `dir`.
pub fn count_rs_lines(dir: &Path) -> Result<(usize, usize), String> {
    let scan = scan_tcb_rust_sources(dir)?;
    Ok((scan.files, scan.lines))
}

/// Audits `lean/ZeroAxioms.lean` and `src/tcb` under `workspace_root`.
///
/// Fails closed if on-disk files exist and are tampered, unreadable, broken symlinks,
/// or partially deleted inside an existing `lean/` or `src/` directory.
/// When `lean/` or `src/` is completely absent (standalone installed binary on a remote
/// peer), falls back to compile-time embedded bytes and still enforces full SHA-256,
/// forbidden-token, import-firewall, and file-size verification.
pub fn audit_tcb(workspace_root: &Path) -> Result<TcbAuditReport, String> {
    let (lean_path, lean_bytes, _) = resolve_zero_axioms_bytes(workspace_root)?;
    let lean_text = String::from_utf8(lean_bytes.clone())
        .map_err(|e| format!("non-UTF8 {}: {e}", lean_path.display()))?;
    let forbidden_lean_tokens = find_forbidden_lean_tokens(&lean_text);
    let lean_sha256_hex = crate::ir::sha256_hex(&lean_bytes);
    crate::tcb::verify_zero_axioms_digest(&lean_bytes)
        .map_err(|e| format!("Lean digest mismatch vs zero-tcb: {e}"))?;
    if !crate::tv::is_compiled_from::ct_eq_bytes(
        lean_sha256_hex.as_bytes(),
        ZERO_AXIOMS_SHA256.as_bytes(),
    ) {
        return Err(format!(
            "Lean constant-time digest mismatch for {}",
            lean_path.display()
        ));
    }
    let src_dir = workspace_root.join("src");
    let tcb_src = src_dir.join("tcb");
    let scan = if !is_strictly_not_found(&tcb_src) || !is_strictly_not_found(&src_dir) {
        if !tcb_src.is_dir() {
            return Err(format!("missing TCB source dir: {}", tcb_src.display()));
        }
        scan_tcb_rust_sources(&tcb_src)?
    } else {
        scan_tcb_embedded_sources()
    };
    let pass = forbidden_lean_tokens.is_empty()
        && scan.files > 0
        && scan.all_files_under_40kib
        && scan.forbidden_rust_tokens.is_empty()
        && scan.forbidden_imports.is_empty();
    Ok(TcbAuditReport {
        lean_path,
        lean_sha256_hex,
        forbidden_lean_tokens,
        tcb_src_files: scan.files,
        tcb_loc: scan.lines,
        tcb_max_file_bytes: scan.max_file_bytes,
        tcb_all_files_under_40kib: scan.all_files_under_40kib,
        tcb_forbidden_rust_tokens: scan.forbidden_rust_tokens,
        tcb_forbidden_imports: scan.forbidden_imports,
        pass,
    })
}
