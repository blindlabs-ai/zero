//! Automatic Cubical Agda (`--cubical --safe --guardedness`) proof & fuzzer compiler
//! (`zero agda-sync [--check]`).
//!
//! Type-checks all `agda/*.agda` modules in an isolated temporary directory (leaving
//! zero `.agdai` artifacts in the repository), extracts the three verified Rust tables
//! directly from Agda's own kernel normalizer (`--interaction-json`), and executes the
//! 130-vector Agda-compiled positive + adversarial VEX/EVEX fuzzer live against the TCB.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::cli::agda_fuzzer_gen::{
    AGDA_FUZZ_ADVERSARIAL_COUNT, AGDA_FUZZ_POSITIVE_COUNT, AGDA_VEX_FUZZ_VECTORS,
};
use crate::cli::scorecard::dudect::AGDA_4_SHA256_LOCKS;
use crate::tcb::check_lowering::check_vex_basis_probe;
use crate::tcb::sha256_hex;

static AGDA_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct IsoTempDir {
    path: PathBuf,
}

impl IsoTempDir {
    fn new(tag: &str) -> Result<Self, String> {
        let seq = AGDA_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!(
            "zero_agda_sync_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).map_err(|e| format!("create temp dir: {e}"))?;
        Ok(Self { path })
    }
}

impl Drop for IsoTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Result of executing the Agda-compiled VEX/EVEX fuzzer live against `zero::tcb`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaFuzzerSummary {
    pub positive_passed: usize,
    pub adversarial_rejected: usize,
    pub total_vectors: usize,
    pub elapsed_us: u64,
}

/// Summary returned by [`run_agda_sync`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaSyncReport {
    pub check_only: bool,
    pub agda_modules_checked: usize,
    pub rust_targets_verified: usize,
    pub rust_targets_updated: usize,
    pub fuzzer: AgdaFuzzerSummary,
    pub elapsed_ms: u64,
    pub target_sha256s: Vec<(String, String)>,
}

/// Resolves the local `agda` binary portably (`ZERO_AGDA_BIN` -> `PATH` -> `$HOME/.local/bin/agda`).
#[must_use]
pub fn resolve_agda_bin() -> Option<PathBuf> {
    if let Some(p) = env::var_os("ZERO_AGDA_BIN").map(PathBuf::from)
        && p.is_file()
    {
        return Some(p);
    }
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            let cand = dir.join("agda");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Some(home) = env::var_os("HOME").map(PathBuf::from) {
        let cand = home.join(".local/bin/agda");
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// Executes all 130 Agda-compiled positive + adversarial VEX/EVEX vectors live against the TCB.
pub fn run_agda_vex_fuzzer() -> Result<AgdaFuzzerSummary, String> {
    let t0 = Instant::now();
    let mut pos = 0usize;
    let mut adv = 0usize;
    for (idx, v) in AGDA_VEX_FUZZ_VECTORS.iter().enumerate() {
        let actual = check_vex_basis_probe(
            v.cls_tag, v.map, v.pp, v.l, v.w, v.opc, v.evex, v.rm, v.vd,
        );
        if actual != v.expect_accept {
            return Err(format!(
                "Agda VEX fuzzer mismatch at vector #{idx} ({}): expected accept={}, got {actual} \
                 [cls={} map={} pp={} l={} w={} opc={} evex={} rm={} vd={}]",
                v.tag,
                v.expect_accept,
                v.cls_tag,
                v.map,
                v.pp,
                v.l,
                v.w,
                v.opc,
                v.evex,
                v.rm,
                v.vd
            ));
        }
        if v.expect_accept {
            pos += 1;
        } else {
            adv += 1;
        }
    }
    if pos != AGDA_FUZZ_POSITIVE_COUNT || adv != AGDA_FUZZ_ADVERSARIAL_COUNT {
        return Err(format!(
            "Agda VEX fuzzer cardinality drift: pos={pos} (expected {AGDA_FUZZ_POSITIVE_COUNT}), \
             adv={adv} (expected {AGDA_FUZZ_ADVERSARIAL_COUNT})"
        ));
    }
    Ok(AgdaFuzzerSummary {
        positive_passed: pos,
        adversarial_rejected: adv,
        total_vectors: AGDA_VEX_FUZZ_VECTORS.len(),
        elapsed_us: t0.elapsed().as_micros() as u64,
    })
}

fn unescape_json_string(s: &str) -> Result<String, String> {
    let bytes = s.as_bytes();
    if bytes.len() < 2 || bytes[0] != b'"' || bytes[bytes.len() - 1] != b'"' {
        return Err("malformed JSON string token from agda".to_owned());
    }
    let mut out = String::with_capacity(s.len());
    let mut i = 1usize;
    while i + 1 < bytes.len() {
        if bytes[i] == b'\\' {
            i += 1;
            match bytes[i] {
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                other => return Err(format!("unexpected JSON escape \\{}", other as char)),
            }
        } else {
            out.push(bytes[i] as char);
        }
        i += 1;
    }
    Ok(out)
}

fn extract_normal_form_expr(line: &str) -> Result<Option<String>, String> {
    if !line.contains("\"kind\":\"NormalForm\"") {
        return Ok(None);
    }
    let key = "\"expr\":\"";
    let Some(start) = line.find(key).map(|k| k + key.len()) else {
        return Ok(None);
    };
    let rest = &line[start..];
    let bytes = rest.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == b'"' {
            let outer = format!("\"{}\"", &rest[..i]);
            let inner = unescape_json_string(&outer)?;
            return Ok(Some(unescape_json_string(&inner)?));
        }
        i += 1;
    }
    Err("unterminated NormalForm JSON expr from agda".to_owned())
}

fn run_agda_interaction(
    agda_bin: &Path,
    iso_dir: &Path,
    commands: &[String],
) -> Result<Vec<String>, String> {
    let mut child = Command::new(agda_bin)
        .arg("--interaction-json")
        .arg(format!("--include-path={}", iso_dir.display()))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn agda '{}': {e}", agda_bin.display()))?;
    {
        let stdin = child
            .stdin
            .as_mut()
            .ok_or_else(|| "open agda stdin".to_owned())?;
        for c in commands {
            writeln!(stdin, "{c}").map_err(|e| format!("write agda cmd: {e}"))?;
        }
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("wait agda: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        return Err(format!("agda failed ({}):\n{stderr}", out.status));
    }
    let mut normal_forms = Vec::new();
    for line in stdout.lines() {
        if line.contains("\"kind\":\"Error\"") {
            return Err(format!("agda typecheck error: {line}"));
        }
        if let Some(nf) = extract_normal_form_expr(line)? {
            normal_forms.push(nf);
        }
    }
    Ok(normal_forms)
}

/// Type-checks all Cubical Agda specs in an isolated temp dir, extracts or verifies
/// all 3 generated Rust files byte-for-byte, and runs the 130-vector live TCB fuzzer.
pub fn run_agda_sync(root: &Path, check_only: bool) -> Result<AgdaSyncReport, String> {
    let t0 = Instant::now();
    let agda_bin = resolve_agda_bin()
        .ok_or_else(|| "agda binary not found (set ZERO_AGDA_BIN or install agda)".to_owned())?;
    let iso = IsoTempDir::new("compile")?;
    let agda_dir = root.join("agda");

    for &(file_name, _) in &AGDA_4_SHA256_LOCKS {
        let src = agda_dir.join(file_name);
        let bytes = fs::read(&src).map_err(|e| format!("read {}: {e}", src.display()))?;
        if !bytes.iter().all(|&b| b < 128) {
            return Err(format!("non-ASCII byte in {}", src.display()));
        }
        let dst = iso.path.join(file_name);
        fs::write(&dst, &bytes).map_err(|e| format!("copy {}: {e}", dst.display()))?;
    }

    let mut cmds = Vec::new();
    for &(file_name, _) in &AGDA_4_SHA256_LOCKS {
        let p = iso.path.join(file_name);
        let ps = p
            .to_str()
            .ok_or_else(|| format!("non-UTF8 temp path: {}", p.display()))?;
        cmds.push(format!(
            "IOTCM \"{ps}\" None Direct (Cmd_load \"{ps}\" [])"
        ));
        if file_name == "ZeroTcbBasis.agda" {
            cmds.push(format!(
                "IOTCM \"{ps}\" None Direct (Cmd_compute_toplevel DefaultCompute \"renderVexBasisRust\")"
            ));
            cmds.push(format!(
                "IOTCM \"{ps}\" None Direct (Cmd_compute_toplevel DefaultCompute \"renderIsleBasisRust\")"
            ));
        } else if file_name == "ZeroProofFuzzer.agda" {
            cmds.push(format!(
                "IOTCM \"{ps}\" None Direct (Cmd_compute_toplevel DefaultCompute \"renderAgdaFuzzerRust\")"
            ));
        }
    }

    let extracted = run_agda_interaction(&agda_bin, &iso.path, &cmds)?;
    if extracted.len() != 3 {
        return Err(format!(
            "expected 3 Agda-extracted Rust modules, got {}",
            extracted.len()
        ));
    }

    let targets = [
        ("src/tcb/check_lowering/vex_basis_gen.rs", &extracted[0]),
        ("src/asm/isle/basis_gen.rs", &extracted[1]),
        ("src/cli/agda_fuzzer_gen.rs", &extracted[2]),
    ];

    let mut updated = 0usize;
    let mut target_sha256s = Vec::with_capacity(targets.len());
    for (rel, content) in targets {
        if !content.is_ascii() {
            return Err(format!("non-ASCII content extracted for {rel}"));
        }
        let dst = root.join(rel);
        let existing = fs::read_to_string(&dst).unwrap_or_default();
        if existing != *content {
            if check_only {
                return Err(format!(
                    "{rel} drifted from Cubical Agda SSOT (run `zero agda-sync` to regenerate)"
                ));
            }
            fs::write(&dst, content.as_bytes())
                .map_err(|e| format!("write {}: {e}", dst.display()))?;
            updated += 1;
        }
        target_sha256s.push((rel.to_owned(), sha256_hex(content.as_bytes())));
    }

    let fuzzer = run_agda_vex_fuzzer()?;
    Ok(AgdaSyncReport {
        check_only,
        agda_modules_checked: AGDA_4_SHA256_LOCKS.len(),
        rust_targets_verified: targets.len(),
        rust_targets_updated: updated,
        fuzzer,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        target_sha256s,
    })
}

/// Dispatches `zero agda-sync [--check] [--root <dir>]`.
#[must_use]
pub fn try_handle_agda_sync(args: &[String], default_root: &Path) -> Option<Result<ExitCode, String>> {
    if args.get(1).map(String::as_str) != Some("agda-sync") {
        return None;
    }
    Some(parse_and_run_agda_sync(&args[2..], default_root))
}

fn parse_and_run_agda_sync(tail: &[String], default_root: &Path) -> Result<ExitCode, String> {
    let mut check_only = false;
    let mut root = default_root.to_path_buf();
    let mut i = 0usize;
    while i < tail.len() {
        match tail[i].as_str() {
            "--check" => check_only = true,
            "--root" => {
                let v = tail.get(i + 1).ok_or("--root requires <dir>")?;
                root = PathBuf::from(v);
                i += 1;
            }
            other => return Err(format!("unknown flag `{other}` for agda-sync")),
        }
        i += 1;
    }
    let rep = run_agda_sync(&root, check_only)?;
    let mode = if rep.check_only { "check" } else { "sync" };
    println!(
        "AGDA_SYNC mode={mode} modules={} targets={} updated={} fuzz_pos={}/{} fuzz_adv={}/{} fuzz_us={} elapsed_ms={}",
        rep.agda_modules_checked,
        rep.rust_targets_verified,
        rep.rust_targets_updated,
        rep.fuzzer.positive_passed,
        AGDA_FUZZ_POSITIVE_COUNT,
        rep.fuzzer.adversarial_rejected,
        AGDA_FUZZ_ADVERSARIAL_COUNT,
        rep.fuzzer.elapsed_us,
        rep.elapsed_ms,
    );
    Ok(ExitCode::SUCCESS)
}
