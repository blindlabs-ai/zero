// Copyright 2026 BlindLabs
//! Parallel Kahn-DAG Cubical Agda driver, content-addressed warm SHA-256 cache,
//! `--interaction-json` evaluator, generalized extractor, and portable `agda.lock` verifier.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{ErrorKind, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::ir::util::sha256_hex;

use super::hygiene::audit_agda_source;
use super::quotient::{AgdaSccUnit, build_agda_scc_condensation, compute_interface_quotient};
use super::{
    AGDA_SAFE_FLAGS, AgdaCheckOptions, AgdaCheckReport, AgdaExtractReceipt, AgdaFileReport,
    agda_version_fingerprint, is_agda_file, resolve_agda_bin,
};

#[path = "manifest.rs"]
mod manifest;
pub use manifest::*;

static AGDA_ISO_SEQ: AtomicU64 = AtomicU64::new(1);

/// Private `0o700` isolated temporary directory (RAII cleanup, zero `.agdai` left in repo).
pub(crate) struct PrivateAgdaTempDir {
    pub(crate) path: PathBuf,
}

impl PrivateAgdaTempDir {
    pub(crate) fn new(tag: &str) -> Result<Self, String> {
        let pid = std::process::id();
        let base = env::temp_dir();
        for _ in 0..64 {
            let seq = AGDA_ISO_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = base.join(format!("zero_agda_{tag}_{pid}_{seq}"));
            match DirBuilder::new().mode(0o700).create(&path) {
                Ok(()) => return Ok(Self { path }),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("create private agda temp dir: {e}")),
            }
        }
        Err("exhausted unique private agda temp dir attempts".to_owned())
    }
}

impl Drop for PrivateAgdaTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Ensures a private `0o700` directory exists without TOCTOU check-then-create races.
fn ensure_private_dir(dir: &Path) -> Result<(), String> {
    match DirBuilder::new().recursive(true).mode(0o700).create(dir) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::AlreadyExists => Ok(()),
        Err(e) => Err(format!("create private dir {}: {e}", dir.display())),
    }
}

/// Atomically writes `bytes` to `dst` using `create_new(true)` + `mode(0o600)` + `fs::rename`.
pub(crate) fn write_atomic_private(dst: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = dst.parent().unwrap_or_else(|| Path::new("."));
    ensure_private_dir(parent)?;
    let fname = dst
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = AGDA_ISO_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(".{fname}.tmp.{pid}.{seq}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)
        {
            Ok(mut f) => {
                if let Err(e) = f.write_all(bytes).and_then(|()| f.flush()) {
                    let _ = fs::remove_file(&tmp);
                    return Err(format!("write temp {}: {e}", tmp.display()));
                }
                drop(f);
                if let Err(e) = fs::rename(&tmp, dst) {
                    let _ = fs::remove_file(&tmp);
                    return Err(format!("rename {} -> {}: {e}", tmp.display(), dst.display()));
                }
                return Ok(());
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("open temp {}: {e}", tmp.display())),
        }
    }
    Err(format!("exhausted atomic temp paths for {}", dst.display()))
}

/// Resolves the persistent content-addressed Agda proof cache directory (`$ZERO_AGDA_CACHE` ->
/// `$XDG_CACHE_HOME/zero/agda` -> `$HOME/.cache/zero/agda` -> `$TMPDIR/zero-agda-cache`).
#[must_use]
pub fn default_agda_cache_dir() -> PathBuf {
    if let Ok(explicit) = env::var("ZERO_AGDA_CACHE") {
        let t = explicit.trim();
        if !t.is_empty() {
            return PathBuf::from(t);
        }
    }
    if let Ok(xdg) = env::var("XDG_CACHE_HOME") {
        let t = xdg.trim();
        if !t.is_empty() {
            return PathBuf::from(t).join("zero").join("agda");
        }
    }
    if let Ok(home) = env::var("HOME") {
        let t = home.trim();
        if !t.is_empty() {
            return PathBuf::from(t).join(".cache").join("zero").join("agda");
        }
    }
    env::temp_dir().join("zero-agda-cache")
}

fn cache_entry_path(cache_root: &Path, merkle_key: &str) -> PathBuf {
    cache_root.join("v1").join(format!("{merkle_key}.ok"))
}

fn read_cache_hit(cache_root: &Path, merkle_key: &str, expected_src_sha: &str) -> bool {
    let p = cache_entry_path(cache_root, merkle_key);
    let Ok(txt) = fs::read_to_string(&p) else {
        return false;
    };
    let mut key_ok = false;
    let mut sha_ok = false;
    for line in txt.lines() {
        if let Some(v) = line.strip_prefix("merkle=") {
            key_ok = v == merkle_key;
        } else if let Some(v) = line.strip_prefix("source_sha256=") {
            sha_ok = v == expected_src_sha;
        }
    }
    key_ok && sha_ok
}

fn write_cache_hit(
    cache_root: &Path,
    scc: &AgdaSccUnit,
    src_sha: &str,
    agda_version: &str,
) -> Result<(), String> {
    let p = cache_entry_path(cache_root, &scc.check_key);
    let mods: Vec<&str> = scc.members.iter().map(|m| m.module_name.as_str()).collect();
    let payload = format!(
        "zero-agda-cache-v2\nmodules={}\nsource_sha256={}\nmerkle={}\niface_merkle={}\nagda_version={}\n",
        mods.join(","),
        src_sha,
        scc.check_key,
        scc.interface_merkle,
        agda_version,
    );
    write_atomic_private(&p, payload.as_bytes())
}

/// Collects all `.agda` files under `target` (single file + transitive local sibling imports,
/// or recursive sorted walk for a directory).
fn collect_agda_files(target: &Path) -> Result<(PathBuf, Vec<PathBuf>), String> {
    let meta = fs::metadata(target)
        .map_err(|e| format!("stat Agda path {}: {e}", target.display()))?;
    if meta.is_file() {
        if !is_agda_file(target) {
            return Err(format!("expected .agda file, got {}", target.display()));
        }
        let root = target
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let mut collected = BTreeSet::new();
        let mut queue = vec![target.to_path_buf()];
        while let Some(cur) = queue.pop() {
            if !collected.insert(cur.clone()) {
                continue;
            }
            if let Ok(raw) = fs::read(&cur) {
                let m = super::hygiene::parse_agda_meta(cur, &raw);
                for imp in m.imports {
                    let rel = imp.replace('.', "/") + ".agda";
                    let cand = root.join(rel);
                    if !collected.contains(&cand) && fs::read(&cand).is_ok() {
                        queue.push(cand);
                    }
                }
            }
        }
        return Ok((root, collected.into_iter().collect()));
    }
    let mut out = Vec::new();
    let mut stack = vec![target.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let rd = fs::read_dir(&dir)
            .map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
        let mut children: Vec<PathBuf> = Vec::new();
        for ent in rd {
            let ent = ent.map_err(|e| format!("dir entry {}: {e}", dir.display()))?;
            children.push(ent.path());
        }
        children.sort();
        for p in children {
            let Ok(m) = fs::symlink_metadata(&p) else {
                continue;
            };
            if m.file_type().is_symlink() {
                continue;
            }
            if m.is_dir() {
                let skip = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n == ".git" || n == "target" || n.starts_with("bazel-"));
                if !skip {
                    stack.push(p);
                }
            } else if m.is_file() && is_agda_file(&p) {
                out.push(p);
            }
        }
    }
    out.sort();
    if out.is_empty() {
        return Err(format!("no .agda files found under {}", target.display()));
    }
    Ok((target.to_path_buf(), out))
}

fn copy_module_into_iso(iso_dir: &Path, module_name: &str, raw: &[u8]) -> Result<PathBuf, String> {
    let rel_parts: Vec<&str> = module_name.split('.').collect();
    let mut dst = iso_dir.to_path_buf();
    for part in &rel_parts[..rel_parts.len().saturating_sub(1)] {
        dst.push(part);
    }
    ensure_private_dir(&dst)?;
    let leaf = rel_parts.last().copied().unwrap_or("Module");
    dst.push(format!("{leaf}.agda"));
    write_atomic_private(&dst, raw)?;
    Ok(dst)
}

fn gather_scc_transitive_deps(
    scc_id: usize,
    units: &[AgdaSccUnit],
    seen_sccs: &mut BTreeSet<usize>,
    out_modules: &mut Vec<String>,
) {
    if !seen_sccs.insert(scc_id) {
        return;
    }
    for &dep_scc in &units[scc_id].external_dep_sccs {
        gather_scc_transitive_deps(dep_scc, units, seen_sccs, out_modules);
    }
    for m in &units[scc_id].members {
        out_modules.push(m.module_name.clone());
    }
}

fn typecheck_scc_unit(
    agda_bin: &Path,
    scc: &AgdaSccUnit,
    all_units: &[AgdaSccUnit],
    raw_by_name: &BTreeMap<String, Vec<u8>>,
) -> Result<u64, String> {
    let t0 = Instant::now();
    let iso = PrivateAgdaTempDir::new("chk")?;
    let mut seen = BTreeSet::new();
    let mut ordered = Vec::new();
    gather_scc_transitive_deps(scc.scc_id, all_units, &mut seen, &mut ordered);

    let mut staged_paths: BTreeMap<String, PathBuf> = BTreeMap::new();
    for m in &ordered {
        let bytes = raw_by_name
            .get(m)
            .ok_or_else(|| format!("missing bytes for Agda module `{m}`"))?;
        let p = copy_module_into_iso(&iso.path, m, bytes)?;
        staged_paths.insert(m.clone(), p);
    }

    for member in &scc.members {
        let target_path = staged_paths
            .get(&member.module_name)
            .ok_or_else(|| format!("missing staged path for `{}`", member.module_name))?;
        let out = Command::new(agda_bin)
            .args(AGDA_SAFE_FLAGS)
            .arg("-i")
            .arg(&iso.path)
            .arg(target_path)
            .output()
            .map_err(|e| format!("spawn agda '{}': {e}", agda_bin.display()))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let stdout = String::from_utf8_lossy(&out.stdout);
            return Err(format!(
                "agda typecheck failed for {} ({}):\n{stdout}{stderr}",
                member.path.display(),
                out.status
            ));
        }
    }
    Ok(t0.elapsed().as_millis() as u64)
}

/// Fail-closed Cubical Agda checker with Tarjan SCC condensation, sound Early-Cutoff
/// Interface-Quotient caching, and parallel wave execution.
pub fn check_agda_path(
    target: &Path,
    opts: &AgdaCheckOptions,
) -> Result<AgdaCheckReport, String> {
    let (root, paths) = collect_agda_files(target)?;
    check_agda_files(&root, &paths, opts)
}

/// Checks an explicit list of `.agda` files under `root` as one condensed SCC quotient graph.
pub fn check_agda_files(
    root: &Path,
    paths: &[PathBuf],
    opts: &AgdaCheckOptions,
) -> Result<AgdaCheckReport, String> {
    let t0 = Instant::now();
    let root = root.to_path_buf();
    let agda_bin = resolve_agda_bin()
        .ok_or_else(|| "agda binary not found (set ZERO_AGDA_BIN or install agda)".to_owned())?;
    let agda_version = agda_version_fingerprint(&agda_bin)?;
    let cache_root = opts
        .cache_dir
        .clone()
        .unwrap_or_else(default_agda_cache_dir);

    let mut raw_by_name: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut iface_sha_by_name: BTreeMap<String, String> = BTreeMap::new();
    let mut metas = Vec::with_capacity(paths.len());
    let mut all_violations = Vec::new();

    for p in paths {
        let raw = fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))?;
        let audit = audit_agda_source(
            p.clone(),
            &raw,
            opts.require_safe_options,
            opts.max_file_bytes,
        );
        if !audit.violations.is_empty() {
            all_violations.extend(audit.violations);
        } else {
            let src_txt = String::from_utf8_lossy(&raw);
            let iq = compute_interface_quotient(&src_txt);
            iface_sha_by_name.insert(audit.meta.module_name.clone(), iq.interface_sha256);
            raw_by_name.insert(audit.meta.module_name.clone(), raw);
            metas.push(audit.meta);
        }
    }

    if !all_violations.is_empty() {
        return Err(format!(
            "Agda static soundness/hygiene gate failed ({} violation(s)):\n{}",
            all_violations.len(),
            all_violations.join("\n")
        ));
    }

    let flags_tag = AGDA_SAFE_FLAGS.join(" ");
    let sccs = build_agda_scc_condensation(metas, &iface_sha_by_name, &agda_version, &flags_tag)?;
    let scc_count = sccs.len();
    let cyclic_scc_count = sccs.iter().filter(|s| s.is_cyclic).count();
    let max_wave = sccs.iter().map(|s| s.wave).max().unwrap_or(0);

    let mut results: BTreeMap<String, AgdaFileReport> = BTreeMap::new();
    let mut cache_hits = 0usize;
    let mut cold_checked = 0usize;
    let jobs = opts.jobs.max(1);

    for wave in 0..=max_wave {
        let wave_sccs: Vec<&AgdaSccUnit> = sccs.iter().filter(|s| s.wave == wave).collect();
        let mut to_run: Vec<(&AgdaSccUnit, String)> = Vec::new();
        for scc in wave_sccs {
            let combined_src_sha = if scc.members.len() == 1 {
                scc.members[0].source_sha256.clone()
            } else {
                let mut buf = String::new();
                for m in &scc.members {
                    buf.push_str(&m.source_sha256);
                    buf.push('\n');
                }
                sha256_hex(buf.as_bytes())
            };
            if opts.use_cache && read_cache_hit(&cache_root, &scc.check_key, &combined_src_sha) {
                for m in &scc.members {
                    cache_hits += 1;
                    let isha = iface_sha_by_name
                        .get(&m.module_name)
                        .cloned()
                        .unwrap_or_else(|| m.source_sha256.clone());
                    let local_deps = scc
                        .external_dep_sccs
                        .iter()
                        .flat_map(|&d| sccs[d].members.iter().map(|dm| dm.module_name.clone()))
                        .collect();
                    results.insert(
                        m.module_name.clone(),
                        AgdaFileReport {
                            path: m.path.clone(),
                            module_name: m.module_name.clone(),
                            source_sha256: m.source_sha256.clone(),
                            interface_sha256: isha,
                            merkle_key: scc.check_key.clone(),
                            bytes: m.bytes,
                            lines: m.lines,
                            theorem_count: m.theorem_count,
                            local_deps,
                            scc_id: scc.scc_id,
                            is_cyclic_scc: scc.is_cyclic,
                            cache_hit: true,
                            elapsed_ms: 0,
                        },
                    );
                }
            } else {
                to_run.push((scc, combined_src_sha));
            }
        }

        for chunk in to_run.chunks(jobs) {
            let chunk_res: Vec<Result<(&AgdaSccUnit, String, u64), String>> =
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(chunk.len());
                    for (scc, combined_sha) in chunk {
                        let agda_bin_ref = &agda_bin;
                        let scc_ref = *scc;
                        let all_ref = &sccs;
                        let rbn_ref = &raw_by_name;
                        let csha = combined_sha.clone();
                        handles.push(s.spawn(move || {
                            let ms = typecheck_scc_unit(agda_bin_ref, scc_ref, all_ref, rbn_ref)?;
                            Ok((scc_ref, csha, ms))
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|h| {
                            h.join()
                                .map_err(|_| "agda worker thread panicked".to_owned())?
                        })
                        .collect()
                });

            for item in chunk_res {
                let (scc, combined_sha, ms) = item?;
                if opts.use_cache {
                    let _ = write_cache_hit(&cache_root, scc, &combined_sha, &agda_version);
                }
                for m in &scc.members {
                    cold_checked += 1;
                    let isha = iface_sha_by_name
                        .get(&m.module_name)
                        .cloned()
                        .unwrap_or_else(|| m.source_sha256.clone());
                    let local_deps = scc
                        .external_dep_sccs
                        .iter()
                        .flat_map(|&d| sccs[d].members.iter().map(|dm| dm.module_name.clone()))
                        .collect();
                    results.insert(
                        m.module_name.clone(),
                        AgdaFileReport {
                            path: m.path.clone(),
                            module_name: m.module_name.clone(),
                            source_sha256: m.source_sha256.clone(),
                            interface_sha256: isha,
                            merkle_key: scc.check_key.clone(),
                            bytes: m.bytes,
                            lines: m.lines,
                            theorem_count: m.theorem_count,
                            local_deps,
                            scc_id: scc.scc_id,
                            is_cyclic_scc: scc.is_cyclic,
                            cache_hit: false,
                            elapsed_ms: ms,
                        },
                    );
                }
            }
        }
    }

    let files: Vec<AgdaFileReport> = results.into_values().collect();
    Ok(AgdaCheckReport {
        root,
        agda_version,
        modules_checked: files.len(),
        cache_hits,
        cold_checked,
        wave_count: max_wave + 1,
        scc_count,
        cyclic_scc_count,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        files,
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
            return Ok(Some(unescape_json_string(&outer)?));
        }
        i += 1;
    }
    Err("unterminated NormalForm JSON expr from agda".to_owned())
}

fn escape_agda_iotcm_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out
}

/// Evaluates `expr` inside `agda_file` using Agda's own `--interaction-json` kernel normalizer.
pub fn eval_agda_expr(agda_file: &Path, expr: &str) -> Result<String, String> {
    let raw = fs::read(agda_file).map_err(|e| format!("read {}: {e}", agda_file.display()))?;
    let audit = audit_agda_source(agda_file.to_path_buf(), &raw, true, None);
    if !audit.violations.is_empty() {
        return Err(format!(
            "Agda hygiene failed before eval:\n{}",
            audit.violations.join("\n")
        ));
    }
    let agda_bin = resolve_agda_bin()
        .ok_or_else(|| "agda binary not found (set ZERO_AGDA_BIN or install agda)".to_owned())?;
    let iso = PrivateAgdaTempDir::new("eval")?;
    // Copy sibling .agda files from the same directory so local imports resolve cleanly.
    let parent = agda_file.parent().unwrap_or_else(|| Path::new("."));
    if let Ok(rd) = fs::read_dir(parent) {
        for ent in rd.flatten() {
            let p = ent.path();
            if is_agda_file(&p) {
                if let Ok(b) = fs::read(&p) {
                    let sib_meta = super::hygiene::parse_agda_meta(p.clone(), &b);
                    let _ = copy_module_into_iso(&iso.path, &sib_meta.module_name, &b);
                }
            }
        }
    }
    let iso_file = copy_module_into_iso(&iso.path, &audit.meta.module_name, &raw)?;
    let ps = iso_file
        .to_str()
        .ok_or_else(|| format!("non-UTF8 temp path {}", iso_file.display()))?;
    let esc_expr = escape_agda_iotcm_str(expr);
    let cmds = [
        format!("IOTCM \"{ps}\" None Direct (Cmd_load \"{ps}\" [])"),
        format!("IOTCM \"{ps}\" None Direct (Cmd_compute_toplevel DefaultCompute \"{esc_expr}\")"),
    ];

    let mut child = Command::new(&agda_bin)
        .arg("--interaction-json")
        .arg(format!("--include-path={}", iso.path.display()))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn agda: {e}"))?;
    {
        let stdin = child.stdin.as_mut().ok_or("open agda stdin")?;
        for c in &cmds {
            writeln!(stdin, "{c}").map_err(|e| format!("write agda cmd: {e}"))?;
        }
    }
    let out = child.wait_with_output().map_err(|e| format!("wait agda: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() {
        return Err(format!("agda eval failed ({}):\n{stderr}", out.status));
    }
    for line in stdout.lines() {
        if line.contains("\"kind\":\"Error\"") {
            return Err(format!("agda eval error: {line}"));
        }
        if let Some(nf) = extract_normal_form_expr(line)? {
            return Ok(nf);
        }
    }
    Err(format!("agda returned no NormalForm for `{expr}`"))
}

/// Evaluates a string-producing Agda normal form and writes or `--check`-verifies `out_path`.
pub fn extract_agda_expr(
    agda_file: &Path,
    expr: &str,
    out_path: &Path,
    check_only: bool,
) -> Result<AgdaExtractReceipt, String> {
    let t0 = Instant::now();
    let nf = eval_agda_expr(agda_file, expr)?;
    let content = if nf.starts_with('"') && nf.ends_with('"') {
        unescape_json_string(&nf)?
    } else {
        nf
    };
    if !content.is_ascii() {
        return Err(format!(
            "extracted Agda content for `{expr}` contains non-ASCII bytes"
        ));
    }
    let sha = sha256_hex(content.as_bytes());
    let existing = fs::read_to_string(out_path).ok();
    let mut updated = false;
    if existing.as_deref() != Some(content.as_str()) {
        if check_only {
            return Err(format!(
                "{} drifted from Cubical Agda `{}` (`{expr}`)",
                out_path.display(),
                agda_file.display()
            ));
        }
        write_atomic_private(out_path, content.as_bytes())?;
        updated = true;
    }
    Ok(AgdaExtractReceipt {
        agda_file: agda_file.to_path_buf(),
        expr: expr.to_owned(),
        out_path: out_path.to_path_buf(),
        check_only,
        updated,
        output_bytes: content.len(),
        output_sha256: sha,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}


