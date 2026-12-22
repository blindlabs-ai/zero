// Copyright 2026 BlindLabs
//! Declarative `agda.lock` and `# zero-agda-extract v1` manifest parser and fail-closed runner.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use crate::ir::util::sha256_hex;
use crate::tv::is_compiled_from::ct_eq_bytes;

use super::super::{
    AGDA_LOCK_HEADER, AgdaCheckOptions, AgdaCheckReport, AgdaExtractReceipt, AgdaLockEntry,
    AgdaLockReport,
};
use super::{
    check_agda_files, check_agda_path, collect_agda_files, eval_agda_expr, unescape_json_string,
    write_atomic_private,
};

/// Manifest header tag for declarative `# zero-agda-extract v1` extraction manifests.
pub const AGDA_EXTRACT_HEADER: &str = "# zero-agda-extract v1";

/// Single entry inside a declarative `# zero-agda-extract v1` extraction manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaExtractEntry {
    pub agda_rel_path: String,
    pub expr: String,
    pub out_rel_path: String,
    pub expected_sha256: String,
}

/// Receipt returned by [`run_agda_extract_manifest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaExtractManifestReport {
    pub root: PathBuf,
    pub manifest_path: PathBuf,
    pub check_only: bool,
    pub entries: Vec<AgdaExtractEntry>,
    pub receipts: Vec<AgdaExtractReceipt>,
    pub updated_count: usize,
    pub elapsed_ms: u64,
}

fn validate_safe_rel_path(rel: &str, label: &str) -> Result<(), String> {
    if rel.is_empty() || !rel.is_ascii() || rel.contains('\0') || rel.contains('\\') {
        return Err(format!("invalid {label} path `{rel}`"));
    }
    let p = Path::new(rel);
    if p.is_absolute() {
        return Err(format!("absolute {label} path disallowed: `{rel}`"));
    }
    for comp in p.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("path traversal disallowed in {label}: `{rel}`"));
            }
        }
    }
    Ok(())
}

fn resolve_contained_existing(base: &Path, rel: &str, label: &str) -> Result<PathBuf, String> {
    validate_safe_rel_path(rel, label)?;
    let canon_base =
        fs::canonicalize(base).map_err(|e| format!("canonicalize base {}: {e}", base.display()))?;
    let joined = base.join(rel);
    let canon_target = fs::canonicalize(&joined)
        .map_err(|e| format!("canonicalize {} {}: {e}", label, joined.display()))?;
    if !canon_target.starts_with(&canon_base) {
        return Err(format!(
            "symlink escape disallowed in {label}: `{rel}` resolves outside {}",
            canon_base.display()
        ));
    }
    Ok(canon_target)
}

fn resolve_contained_output(base: &Path, rel: &str, label: &str) -> Result<PathBuf, String> {
    validate_safe_rel_path(rel, label)?;
    let canon_base =
        fs::canonicalize(base).map_err(|e| format!("canonicalize base {}: {e}", base.display()))?;
    let mut cur = canon_base.clone();
    let mut deepest_existing = canon_base.clone();
    let mut missing_seen = false;
    for comp in Path::new(rel).components() {
        match comp {
            Component::CurDir => continue,
            Component::Normal(seg) => {
                cur.push(seg);
                if !missing_seen {
                    match fs::symlink_metadata(&cur) {
                        Ok(meta) => {
                            if meta.file_type().is_symlink() {
                                return Err(format!(
                                    "symlink output component disallowed in {label}: `{}`",
                                    cur.display()
                                ));
                            }
                            deepest_existing = cur.clone();
                        }
                        Err(e) if e.kind() == ErrorKind::NotFound => {
                            missing_seen = true;
                        }
                        Err(e) => {
                            return Err(format!("stat {label} {}: {e}", cur.display()));
                        }
                    }
                }
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("path traversal disallowed in {label}: `{rel}`"));
            }
        }
    }
    let canon_deepest = fs::canonicalize(&deepest_existing)
        .map_err(|e| format!("canonicalize {}: {e}", deepest_existing.display()))?;
    if !canon_deepest.starts_with(&canon_base) {
        return Err(format!(
            "symlink escape disallowed in {label}: `{rel}` resolves outside {}",
            canon_base.display()
        ));
    }
    Ok(cur)
}

/// Parses a `# zero-agda-extract v1` manifest with lines:
/// `<agda_rel_path> | <expr> | <out_rel_path> | <expected_sha256>`.
pub fn parse_agda_extract_manifest(raw: &str) -> Result<Vec<AgdaExtractEntry>, String> {
    let mut lines = raw.lines();
    let first = lines.next().unwrap_or("").trim();
    if first != AGDA_EXTRACT_HEADER {
        return Err(format!(
            "invalid extract manifest header: expected `{AGDA_EXTRACT_HEADER}`, got `{first}`"
        ));
    }
    let mut entries = Vec::new();
    let mut seen_out = BTreeSet::new();
    for (idx, line) in lines.enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = t.split('|').map(str::trim).collect();
        if parts.len() != 4 {
            return Err(format!(
                "malformed extract manifest line {}: expected 4 `|`-separated fields, got {}",
                idx + 2,
                parts.len()
            ));
        }
        let (agda_rel, expr, out_rel, sha) = (parts[0], parts[1], parts[2], parts[3]);
        validate_safe_rel_path(agda_rel, "agda_rel_path")?;
        validate_safe_rel_path(out_rel, "out_rel_path")?;
        if expr.is_empty() || !expr.is_ascii() || expr.bytes().any(|b| b.is_ascii_control()) {
            return Err(format!("invalid expr on extract manifest line {}", idx + 2));
        }
        if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!(
                "invalid sha256 on extract manifest line {}",
                idx + 2
            ));
        }
        if !seen_out.insert(out_rel.to_owned()) {
            return Err(format!(
                "duplicate out_rel_path `{out_rel}` on extract manifest line {}",
                idx + 2
            ));
        }
        entries.push(AgdaExtractEntry {
            agda_rel_path: agda_rel.to_owned(),
            expr: expr.to_owned(),
            out_rel_path: out_rel.to_owned(),
            expected_sha256: sha.to_ascii_lowercase(),
        });
    }
    if entries.is_empty() {
        return Err("empty agda extract manifest: expected >= 1 entry".to_owned());
    }
    Ok(entries)
}

/// Evaluates or `--check`-verifies every entry in a `# zero-agda-extract v1` manifest fail-closed.
/// Never writes a mismatched SHA-256 artifact to disk and avoids TOCTOU `.exists()` checks.
pub fn run_agda_extract_manifest(
    root: &Path,
    manifest_path: &Path,
    check_only: bool,
) -> Result<AgdaExtractManifestReport, String> {
    let t0 = Instant::now();
    let raw = fs::read_to_string(manifest_path)
        .map_err(|e| format!("read extract manifest {}: {e}", manifest_path.display()))?;
    let entries = parse_agda_extract_manifest(&raw)?;
    let mut receipts = Vec::with_capacity(entries.len());
    let mut updated_count = 0usize;

    for entry in &entries {
        let et0 = Instant::now();
        let agda_file = resolve_contained_existing(root, &entry.agda_rel_path, "agda_rel_path")?;
        let out_path = resolve_contained_output(root, &entry.out_rel_path, "out_rel_path")?;
        let existing_bytes = match fs::read(&out_path) {
            Ok(b) => Some(b),
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            Err(e) => return Err(format!("read {}: {e}", out_path.display())),
        };
        if check_only {
            let disk = existing_bytes.as_deref().ok_or_else(|| {
                format!(
                    "missing extracted artifact {} declared in {}",
                    out_path.display(),
                    manifest_path.display()
                )
            })?;
            let disk_sha = sha256_hex(disk);
            if !ct_eq_bytes(disk_sha.as_bytes(), entry.expected_sha256.as_bytes()) {
                return Err(format!(
                    "extracted artifact drift for {}: expected {}, got {disk_sha}",
                    entry.out_rel_path, entry.expected_sha256
                ));
            }
        }
        let nf = eval_agda_expr(&agda_file, &entry.expr)?;
        let content = if nf.starts_with('"') && nf.ends_with('"') {
            unescape_json_string(&nf)?
        } else {
            nf
        };
        if !content.is_ascii() {
            return Err(format!(
                "extracted Agda content for `{}` contains non-ASCII bytes",
                entry.expr
            ));
        }
        let sha = sha256_hex(content.as_bytes());
        if !ct_eq_bytes(sha.as_bytes(), entry.expected_sha256.as_bytes()) {
            return Err(format!(
                "agda extract sha256 mismatch for {} (`{}`): expected {}, got {sha}",
                entry.out_rel_path, entry.expr, entry.expected_sha256
            ));
        }
        let mut updated = false;
        let matches_disk = existing_bytes.as_deref() == Some(content.as_bytes());
        if !matches_disk {
            if check_only {
                return Err(format!(
                    "{} drifted from Cubical Agda `{}` (`{}`)",
                    out_path.display(),
                    agda_file.display(),
                    entry.expr
                ));
            }
            write_atomic_private(&out_path, content.as_bytes())?;
            updated = true;
            updated_count += 1;
        }
        receipts.push(AgdaExtractReceipt {
            agda_file,
            expr: entry.expr.clone(),
            out_path,
            check_only,
            updated,
            output_bytes: content.len(),
            output_sha256: sha,
            elapsed_ms: et0.elapsed().as_millis() as u64,
        });
    }

    Ok(AgdaExtractManifestReport {
        root: root.to_path_buf(),
        manifest_path: manifest_path.to_path_buf(),
        check_only,
        entries,
        receipts,
        updated_count,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}

fn render_agda_lock(entries: &[AgdaLockEntry]) -> String {
    let mut out = String::new();
    out.push_str(AGDA_LOCK_HEADER);
    out.push('\n');
    for e in entries {
        out.push_str(&e.sha256);
        out.push_str("  ");
        out.push_str(&e.rel_path);
        out.push('\n');
    }
    out
}

/// Parses a `# zero-agda-lock v1` manifest with duplicate and path-traversal rejection.
pub fn parse_agda_lock_str(raw: &str) -> Result<Vec<AgdaLockEntry>, String> {
    parse_agda_lock(raw)
}

fn parse_agda_lock(raw: &str) -> Result<Vec<AgdaLockEntry>, String> {
    let mut lines = raw.lines();
    let first = lines.next().unwrap_or("").trim();
    if first != AGDA_LOCK_HEADER {
        return Err(format!(
            "invalid agda.lock header: expected `{AGDA_LOCK_HEADER}`, got `{first}`"
        ));
    }
    let mut entries = Vec::new();
    let mut seen = BTreeSet::new();
    for (idx, line) in lines.enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let Some((sha, rel)) = t.split_once("  ") else {
            return Err(format!("malformed agda.lock line {}: `{t}`", idx + 2));
        };
        if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("invalid sha256 on agda.lock line {}", idx + 2));
        }
        let rel_trim = rel.trim();
        validate_safe_rel_path(rel_trim, "agda.lock")?;
        if !seen.insert(rel_trim.to_owned()) {
            return Err(format!(
                "duplicate path `{rel_trim}` on agda.lock line {}",
                idx + 2
            ));
        }
        entries.push(AgdaLockEntry {
            rel_path: rel_trim.to_owned(),
            sha256: sha.to_ascii_lowercase(),
        });
    }
    if entries.is_empty() {
        return Err("empty agda.lock manifest: expected >= 1 entry".to_owned());
    }
    Ok(entries)
}

fn build_lock_entries(dir: &Path, report: &AgdaCheckReport) -> Vec<AgdaLockEntry> {
    let mut entries: Vec<AgdaLockEntry> = report
        .files
        .iter()
        .map(|f| {
            let rel = f
                .path
                .strip_prefix(dir)
                .unwrap_or(&f.path)
                .to_string_lossy()
                .replace('\\', "/");
            AgdaLockEntry {
                rel_path: rel,
                sha256: f.source_sha256.clone(),
            }
        })
        .collect();
    entries.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    entries
}

/// Type-checks `dir` under `--cubical --safe --guardedness` and writes a deterministic `agda.lock`.
pub fn lock_agda_dir(
    dir: &Path,
    manifest_path: &Path,
    opts: &AgdaCheckOptions,
) -> Result<AgdaLockReport, String> {
    let check_report = check_agda_path(dir, opts)?;
    let entries = build_lock_entries(dir, &check_report);
    let rendered = render_agda_lock(&entries);
    write_atomic_private(manifest_path, rendered.as_bytes())?;
    Ok(AgdaLockReport {
        dir: dir.to_path_buf(),
        manifest_path: manifest_path.to_path_buf(),
        check_only: false,
        entries,
        check_report,
    })
}

/// Verifies `manifest_path` (`agda.lock`) byte-for-byte against `dir` and confirms every locked
/// module passes `--cubical --safe --guardedness` (using the content-addressed warm cache).
pub fn verify_agda_lock(
    dir: &Path,
    manifest_path: &Path,
    opts: &AgdaCheckOptions,
) -> Result<AgdaLockReport, String> {
    let raw = fs::read_to_string(manifest_path)
        .map_err(|e| format!("read agda.lock {}: {e}", manifest_path.display()))?;
    verify_agda_lock_contents(dir, manifest_path, &raw, opts)
}

/// Single-open variant used by `zero build`/`zero test`: returns `Ok(None)` when `agda.lock`
/// does not exist, avoiding any check-then-open TOCTOU window.
pub fn verify_agda_lock_if_present(
    dir: &Path,
    manifest_path: &Path,
    opts: &AgdaCheckOptions,
) -> Result<Option<AgdaLockReport>, String> {
    match fs::read_to_string(manifest_path) {
        Ok(raw) => verify_agda_lock_contents(dir, manifest_path, &raw, opts).map(Some),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("read agda.lock {}: {e}", manifest_path.display())),
    }
}

/// Verifies an explicit slice of [`AgdaLockEntry`] items against `dir` using `check_agda_files`.
/// When `strict_dir` is `true`, any unlocked `.agda` file under `dir` also fails verification.
pub fn verify_agda_lock_entries(
    dir: &Path,
    manifest_path: &Path,
    expected: &[AgdaLockEntry],
    opts: &AgdaCheckOptions,
    strict_dir: bool,
) -> Result<AgdaLockReport, String> {
    if expected.is_empty() {
        return Err(format!(
            "empty agda.lock entries in {}",
            manifest_path.display()
        ));
    }
    let canon_dir =
        fs::canonicalize(dir).map_err(|e| format!("canonicalize {}: {e}", dir.display()))?;
    let mut expected_sorted = expected.to_vec();
    expected_sorted.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    let mut seen = BTreeSet::new();
    let mut locked_paths = Vec::with_capacity(expected_sorted.len());
    for e in &expected_sorted {
        validate_safe_rel_path(&e.rel_path, "agda.lock")?;
        if !seen.insert(e.rel_path.as_str()) {
            return Err(format!(
                "duplicate path `{}` in {}",
                e.rel_path,
                manifest_path.display()
            ));
        }
        let p = resolve_contained_existing(&canon_dir, &e.rel_path, "agda.lock")?;
        let bytes = fs::read(&p).map_err(|err| format!("read {}: {err}", p.display()))?;
        let actual_sha = sha256_hex(&bytes);
        if !ct_eq_bytes(actual_sha.as_bytes(), e.sha256.as_bytes()) {
            return Err(format!(
                "agda.lock mismatch for {}: expected {}, got {actual_sha}",
                e.rel_path, e.sha256
            ));
        }
        locked_paths.push(p);
    }
    if strict_dir {
        let (root, all_paths) = collect_agda_files(&canon_dir)?;
        for p in all_paths {
            let rel = p
                .strip_prefix(&root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            if !seen.contains(rel.as_str()) {
                return Err(format!(
                    "unlocked agda file `{rel}` in {} under --strict-dir",
                    canon_dir.display()
                ));
            }
        }
    }
    let check_report = check_agda_files(&canon_dir, &locked_paths, opts)?;
    let actual = build_lock_entries(&canon_dir, &check_report);
    let entries_match = expected_sorted.len() == actual.len()
        && expected_sorted
            .iter()
            .zip(actual.iter())
            .all(|(e, a)| e.rel_path == a.rel_path && ct_eq_bytes(e.sha256.as_bytes(), a.sha256.as_bytes()));
    if !entries_match {
        return Err(format!(
            "agda.lock drift in {} (expected {} entries, found {} actual entries; run `zero agda lock` to refresh)",
            manifest_path.display(),
            expected_sorted.len(),
            actual.len()
        ));
    }
    Ok(AgdaLockReport {
        dir: dir.to_path_buf(),
        manifest_path: manifest_path.to_path_buf(),
        check_only: true,
        entries: actual,
        check_report,
    })
}

/// Strict variant of [`verify_agda_lock`] that rejects any unlocked `.agda` files under `dir`.
pub fn verify_agda_lock_strict(
    dir: &Path,
    manifest_path: &Path,
    opts: &AgdaCheckOptions,
) -> Result<AgdaLockReport, String> {
    let raw = fs::read_to_string(manifest_path)
        .map_err(|e| format!("read agda.lock {}: {e}", manifest_path.display()))?;
    let expected = parse_agda_lock(&raw)?;
    verify_agda_lock_entries(dir, manifest_path, &expected, opts, true)
}

fn verify_agda_lock_contents(
    dir: &Path,
    manifest_path: &Path,
    raw: &str,
    opts: &AgdaCheckOptions,
) -> Result<AgdaLockReport, String> {
    let expected = parse_agda_lock(raw)?;
    verify_agda_lock_entries(dir, manifest_path, &expected, opts, false)
}
