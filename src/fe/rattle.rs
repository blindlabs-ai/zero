// Copyright 2026 BlindLabs
//! Native `.rt` Rattle source staging and cross-target compilation helpers.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

use crate::fe::FrontendError;
use crate::ir::util::sha256_hex;

/// Leading dialect attribute emitted by Rattle for Rust-dialect source files.
pub const RATTLE_DIALECT_ATTR: &str = "#![dialect(Rust)]";

/// Line-preserving replacement written to staged `.rs` copies (keeps line numbers 1:1).
pub const RATTLE_COMMENTED_ATTR: &str = "// #![dialect(Rust)]";

/// Cross-compilation target triples supported natively for `.rt` Rattle sources.
pub const RATTLE_SUPPORTED_TARGETS: &[&str] = &[
    "x86_64-unknown-linux-musl",
    "aarch64-unknown-linux-musl",
    "aarch64-apple-darwin",
    "wasm32-unknown-unknown",
    "x86_64-unknown-none",
    "aarch64-unknown-none",
];

static STAGE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Receipt returned when staging a `.rt` Rattle source file into a temporary `.rs` copy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedRattle {
    pub original_path: PathBuf,
    pub staged_path: PathBuf,
    pub directive_stripped: bool,
    pub orig_lines: usize,
    pub staged_lines: usize,
    pub orig_sha256: String,
    pub staged_sha256: String,
}

/// Artifact receipt returned by [`compile_rattle_for_target`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RattleTargetArtifact {
    pub staged: StagedRattle,
    pub target_triple: String,
    pub output_path: PathBuf,
    pub crate_type: String,
    pub emit_kind: String,
    pub output_bytes: usize,
    pub output_sha256: String,
}

/// Returns `true` when `path` uses the `.rt` Rattle source extension.
#[must_use]
pub fn is_rattle_file(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()) == Some("rt")
}

/// Returns `true` when `path` uses either `.rs` or `.rt`.
#[must_use]
pub fn is_rust_or_rattle_file(path: &Path) -> bool {
    matches!(path.extension().and_then(|e| e.to_str()), Some("rs" | "rt"))
}

/// Returns `true` when `triple` is in [`RATTLE_SUPPORTED_TARGETS`].
#[must_use]
pub fn is_supported_rattle_target(triple: &str) -> bool {
    RATTLE_SUPPORTED_TARGETS.contains(&triple)
}

/// Resolves the directory used for staged `.rt` -> `.rs` copies without mutating source trees.
#[must_use]
pub fn default_rattle_stage_dir() -> PathBuf {
    if let Ok(explicit) = env::var("ZERO_RATTLE_STAGE_DIR") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(target_dir) = env::var("CARGO_TARGET_DIR") {
        let trimmed = target_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("zero-rattle-stage");
        }
    }
    env::temp_dir().join("zero-rattle-stage")
}

/// Resolves a crate source entry, preferring `rs_rel` and falling back to `rt_rel`.
#[must_use]
pub fn resolve_crate_entry_with_rattle(dir: &Path, rs_rel: &str, rt_rel: &str) -> Option<PathBuf> {
    let rs = dir.join(rs_rel);
    if rs.is_file() {
        return Some(rs);
    }
    let rt = dir.join(rt_rel);
    rt.is_file().then_some(rt)
}

/// Replaces a line-1 `#![dialect(Rust)]` attribute with `// #![dialect(Rust)]`.
///
/// Preserves exact line endings and line counts so compiler diagnostics map 1:1 back
/// to the original `.rt` source file. Lines 2 and onward are never modified.
#[must_use]
pub fn rewrite_rattle_source(src: &str) -> (String, bool) {
    let (first, rest) = match src.find('\n') {
        Some(idx) => (&src[..idx], &src[idx..]),
        None => (src, ""),
    };
    let no_cr = first.strip_suffix('\r').unwrap_or(first);
    let cr = &first[no_cr.len()..];
    if no_cr.trim() != RATTLE_DIALECT_ATTR {
        return (src.to_owned(), false);
    }
    let replaced = no_cr.replacen(RATTLE_DIALECT_ATTR, RATTLE_COMMENTED_ATTR, 1);
    let mut out = String::with_capacity(replaced.len() + cr.len() + rest.len());
    out.push_str(&replaced);
    out.push_str(cr);
    out.push_str(rest);
    (out, true)
}

/// Zero-I/O fast path: stages `.rt` files to a clean `.rs` copy and returns `.rs` paths untouched.
pub fn stage_path_if_rattle(src_path: &Path) -> Result<PathBuf, FrontendError> {
    if !is_rattle_file(src_path) {
        return Ok(src_path.to_path_buf());
    }
    Ok(stage_rattle_source(src_path)?.staged_path)
}

/// Stages a `.rt` file into [`default_rattle_stage_dir`] without mutating the original file.
pub fn stage_rattle_source(src_path: &Path) -> Result<StagedRattle, FrontendError> {
    stage_rattle_source_in(src_path, &default_rattle_stage_dir())
}

/// Stages a `.rt` file into `stage_dir` without mutating the original file.
///
/// Non-`.rt` files are not copied; their metadata is returned pointing at `src_path`.
pub fn stage_rattle_source_in(
    src_path: &Path,
    stage_dir: &Path,
) -> Result<StagedRattle, FrontendError> {
    stage_rattle_source_mode_in(src_path, stage_dir, false)
}

fn stage_rattle_source_mode_in(
    src_path: &Path,
    stage_dir: &Path,
    no_std: bool,
) -> Result<StagedRattle, FrontendError> {
    let orig = fs::read_to_string(src_path)
        .map_err(|e| FrontendError::new(format!("read rattle source {}: {e}", src_path.display())))?;
    let orig_lines = orig.lines().count();
    let orig_sha256 = sha256_hex(orig.as_bytes());
    if !is_rattle_file(src_path) {
        return Ok(StagedRattle {
            original_path: src_path.to_path_buf(),
            staged_path: src_path.to_path_buf(),
            directive_stripped: false,
            orig_lines,
            staged_lines: orig_lines,
            orig_sha256: orig_sha256.clone(),
            staged_sha256: orig_sha256,
        });
    }
    let (mut staged_src, directive_stripped) = rewrite_rattle_source(&orig);
    if no_std && directive_stripped {
        staged_src = inject_nostd_on_first_line(&staged_src);
    }
    let staged_lines = staged_src.lines().count();
    if staged_lines != orig_lines {
        return Err(FrontendError::new(format!(
            "rattle line-count invariant violated for {}: {orig_lines} -> {staged_lines}",
            src_path.display()
        )));
    }
    let staged_sha256 = sha256_hex(staged_src.as_bytes());
    let stem = sanitize_ident(
        src_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("rattle_src"),
    );
    let suffix = if no_std { "_nostd" } else { "" };
    let staged_path = stage_dir.join(format!("{stem}_{}{suffix}.rs", &orig_sha256[..16]));
    write_atomic_if_changed(&staged_path, staged_src.as_bytes())?;
    Ok(StagedRattle {
        original_path: src_path.to_path_buf(),
        staged_path,
        directive_stripped,
        orig_lines,
        staged_lines,
        orig_sha256,
        staged_sha256,
    })
}

/// Stages a single `.rt` file or a directory containing `.rt` files into [`default_rattle_stage_dir`].
pub fn stage_rattle_tree(root: &Path) -> Result<PathBuf, FrontendError> {
    stage_rattle_tree_in(root, &default_rattle_stage_dir())
}

/// Stages a single `.rt` file or a directory tree containing `.rt` files into `stage_dir`.
///
/// If `root` is a directory with zero `.rt` files (or a non-`.rt` file), returns `root` directly.
pub fn stage_rattle_tree_in(root: &Path, stage_dir: &Path) -> Result<PathBuf, FrontendError> {
    if root.is_file() {
        if is_rattle_file(root) {
            return Ok(stage_rattle_source_in(root, stage_dir)?.staged_path);
        }
        return Ok(root.to_path_buf());
    }
    let mut files = Vec::new();
    collect_source_files_skip_generated(root, &mut files)?;
    if !files.iter().any(|p| is_rattle_file(p)) {
        return Ok(root.to_path_buf());
    }
    let canon = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let root_hash = sha256_hex(canon.to_string_lossy().as_bytes());
    let out_root = stage_dir.join(format!("tree_{}", &root_hash[..16]));
    let stamp_path = stage_dir.join(format!("tree_{}.stamp", &root_hash[..16]));
    let (stamp_mtime_ns, prev_stamps) = load_tree_stamp(&stamp_path);
    let mut next_stamps = HashMap::with_capacity(files.len());
    let mut stamp_dirty = files.len() != prev_stamps.len();
    for src in files {
        let rel = src.strip_prefix(root).unwrap_or(src.as_path());
        let is_rt = is_rattle_file(&src);
        let dst = if is_rt {
            out_root.join(rel).with_extension("rs")
        } else {
            out_root.join(rel)
        };
        let rel_key = sha256_hex(rel.to_string_lossy().as_bytes());
        let src_stat = fs::metadata(&src)
            .ok()
            .and_then(|m| Some((m.len(), mtime_ns(&m)?)));
        if let (Some(stamp_t), Some((src_len, src_t)), Some(prev)) =
            (stamp_mtime_ns, src_stat, prev_stamps.get(&rel_key))
            && src_t < stamp_t
            && prev.src_len == src_len
            && prev.src_mtime_ns == src_t
            && let Ok(dst_meta) = fs::symlink_metadata(&dst)
            && dst_meta.is_file()
            && dst_meta.len() == prev.dst_len
            && mtime_ns(&dst_meta) == Some(prev.dst_mtime_ns)
        {
            next_stamps.insert(rel_key, *prev);
            continue;
        }
        let wrote = if is_rt {
            let orig = fs::read_to_string(&src)
                .map_err(|e| FrontendError::new(format!("read {}: {e}", src.display())))?;
            let (staged_src, _) = rewrite_rattle_source(&orig);
            if staged_src.lines().count() != orig.lines().count() {
                return Err(FrontendError::new(format!(
                    "rattle line-count invariant violated for {}",
                    src.display()
                )));
            }
            write_atomic_if_changed(&dst, staged_src.as_bytes())?
        } else {
            let bytes = fs::read(&src)
                .map_err(|e| FrontendError::new(format!("read {}: {e}", src.display())))?;
            write_atomic_if_changed(&dst, &bytes)?
        };
        if let Some((src_len, src_t)) = src_stat
            && let Ok(dst_meta) = fs::symlink_metadata(&dst)
            && let Some(dst_t) = mtime_ns(&dst_meta)
        {
            let entry = FileStamp {
                src_len,
                src_mtime_ns: src_t,
                dst_len: dst_meta.len(),
                dst_mtime_ns: dst_t,
            };
            if wrote || prev_stamps.get(&rel_key) != Some(&entry) {
                stamp_dirty = true;
            }
            next_stamps.insert(rel_key, entry);
        }
    }
    if stamp_dirty && !next_stamps.is_empty() {
        save_tree_stamp(&stamp_path, &next_stamps)?;
    }
    Ok(out_root)
}

/// Compiles a `.rt` (or `.rs`) source file natively for one of [`RATTLE_SUPPORTED_TARGETS`].
///
/// Selects `--crate-type=cdylib` for `.wasm` outputs, `--crate-type=lib --emit=obj` for
/// `.o`/`.obj` outputs, and `--crate-type=rlib` otherwise.
pub fn compile_rattle_for_target(
    src_path: &Path,
    target_triple: &str,
    out_path: Option<&Path>,
    edition: &str,
) -> Result<RattleTargetArtifact, FrontendError> {
    if !is_supported_rattle_target(target_triple) {
        return Err(FrontendError::new(format!(
            "unsupported rattle target `{target_triple}` (expected one of: {})",
            RATTLE_SUPPORTED_TARGETS.join(", ")
        )));
    }
    let staged = stage_rattle_source_mode_in(
        src_path,
        &default_rattle_stage_dir(),
        target_triple.ends_with("-none"),
    )?;
    let stem = sanitize_ident(
        src_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("rattle_crate"),
    );
    let output_path = match out_path {
        Some(p) => p.to_path_buf(),
        None => default_rattle_stage_dir()
            .join("out")
            .join(format!("{stem}_{}_{target_triple}.rlib", &staged.orig_sha256[..16])),
    };
    let ext = output_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("rlib");
    let (crate_type, emit_kind, emit_flag) = match ext {
        "wasm" => {
            if target_triple != "wasm32-unknown-unknown" {
                return Err(FrontendError::new(format!(
                    ".wasm output requires target wasm32-unknown-unknown, got `{target_triple}`"
                )));
            }
            ("cdylib", "wasm", None)
        }
        "o" | "obj" => ("lib", "obj", Some("--emit=obj")),
        _ => ("rlib", "rlib", None),
    };
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| FrontendError::new(format!("mkdir {}: {e}", parent.display())))?;
    }
    let work_dir = src_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(env::temp_dir);
    let tmp_dir_guard = {
        let parent = output_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let mut created = None;
        for _ in 0..64 {
            let seq = STAGE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_dir = parent.join(format!(".tmp.{}.{seq}", std::process::id()));
            let mut dir_builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                dir_builder.mode(0o700);
            }
            match dir_builder.create(&tmp_dir) {
                Ok(()) => {
                    created = Some(TempDirCleanup(tmp_dir));
                    break;
                }
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(FrontendError::new(format!(
                        "mkdir {}: {e}",
                        tmp_dir.display()
                    )));
                }
            }
        }
        created.ok_or_else(|| {
            FrontendError::new("failed to allocate unique rattle temp dir after retries")
        })?
    };
    let compile_out_path = tmp_dir_guard.0.join(
        output_path
            .file_name()
            .unwrap_or_else(|| std::ffi::OsStr::new("out.rlib")),
    );
    let mut cmd = super::mir_bridge::tool_command_for_dir(false, &work_dir);
    cmd.args([
        "--edition",
        edition,
        "--target",
        target_triple,
        "--crate-type",
        crate_type,
        "--crate-name",
        &stem,
        "-C",
        "opt-level=3",
    ]);
    if let Some(ef) = emit_flag {
        cmd.arg(ef);
    }
    cmd.arg("-o").arg(&compile_out_path).arg(&staged.staged_path);
    let out = cmd
        .output()
        .map_err(|e| FrontendError::new(format!("spawn rustc for {target_triple}: {e}")))?;
    if !out.status.success() {
        return Err(FrontendError::new(format!(
            "rustc --target {target_triple} failed for {}: {}",
            src_path.display(),
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    let bytes = fs::read(&compile_out_path)
        .map_err(|e| FrontendError::new(format!("read {}: {e}", compile_out_path.display())))?;
    if let Err(e) = fs::rename(&compile_out_path, &output_path) {
        return Err(FrontendError::new(format!(
            "rename {} -> {}: {e}",
            compile_out_path.display(),
            output_path.display()
        )));
    }
    drop(tmp_dir_guard);
    let output_sha256 = sha256_hex(&bytes);
    Ok(RattleTargetArtifact {
        staged,
        target_triple: target_triple.to_owned(),
        output_path,
        crate_type: crate_type.to_owned(),
        emit_kind: emit_kind.to_owned(),
        output_bytes: bytes.len(),
        output_sha256,
    })
}

fn collect_source_files_skip_generated(
    dir: &Path,
    out: &mut Vec<PathBuf>,
) -> Result<(), FrontendError> {
    let entries = fs::read_dir(dir)
        .map_err(|e| FrontendError::new(format!("read_dir {}: {e}", dir.display())))?;
    let mut paths: Vec<PathBuf> = entries
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| FrontendError::new(format!("read_dir entry {}: {e}", dir.display())))?
        .into_iter()
        .map(|e| e.path())
        .collect();
    paths.sort();
    for p in paths {
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if p.is_dir() {
            if matches!(name, "target" | ".git") || name.starts_with("bazel-") {
                continue;
            }
            collect_source_files_skip_generated(&p, out)?;
        } else if is_rust_or_rattle_file(&p) {
            out.push(p);
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileStamp {
    src_len: u64,
    src_mtime_ns: u128,
    dst_len: u64,
    dst_mtime_ns: u128,
}

fn mtime_ns(meta: &fs::Metadata) -> Option<u128> {
    meta.modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .ok()
        .map(|d| d.as_nanos())
}

fn load_tree_stamp(path: &Path) -> (Option<u128>, HashMap<String, FileStamp>) {
    let stamp_mtime_ns = fs::symlink_metadata(path).ok().and_then(|m| mtime_ns(&m));
    let mut map = HashMap::new();
    let Ok(text) = fs::read_to_string(path) else {
        return (None, map);
    };
    for line in text.lines() {
        let mut parts = line.split_ascii_whitespace();
        let (Some(key), Some(sl), Some(st), Some(dl), Some(dt), None) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            continue;
        };
        if let (Ok(src_len), Ok(src_mtime_ns), Ok(dst_len), Ok(dst_mtime_ns)) = (
            sl.parse::<u64>(),
            st.parse::<u128>(),
            dl.parse::<u64>(),
            dt.parse::<u128>(),
        ) {
            map.insert(
                key.to_owned(),
                FileStamp {
                    src_len,
                    src_mtime_ns,
                    dst_len,
                    dst_mtime_ns,
                },
            );
        }
    }
    (stamp_mtime_ns, map)
}

fn save_tree_stamp(path: &Path, entries: &HashMap<String, FileStamp>) -> Result<(), FrontendError> {
    let mut keys: Vec<&String> = entries.keys().collect();
    keys.sort();
    let mut buf = String::with_capacity(keys.len() * 112);
    for key in keys {
        let e = entries[key];
        buf.push_str(key);
        buf.push(' ');
        buf.push_str(&e.src_len.to_string());
        buf.push(' ');
        buf.push_str(&e.src_mtime_ns.to_string());
        buf.push(' ');
        buf.push_str(&e.dst_len.to_string());
        buf.push(' ');
        buf.push_str(&e.dst_mtime_ns.to_string());
        buf.push('\n');
    }
    write_atomic_if_changed(path, buf.as_bytes())?;
    Ok(())
}

fn write_atomic_if_changed(dst: &Path, bytes: &[u8]) -> Result<bool, FrontendError> {
    if let Ok(existing) = fs::read(dst)
        && existing == bytes
    {
        return Ok(false);
    }
    let parent = dst
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .map_err(|e| FrontendError::new(format!("mkdir {}: {e}", parent.display())))?;
    let seq = STAGE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".rattle_tmp_{}_{seq}", std::process::id()));
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts
        .open(&tmp)
        .map_err(|e| FrontendError::new(format!("create {}: {e}", tmp.display())))?;
    if let Err(e) = f.write_all(bytes) {
        drop(f);
        let _ = fs::remove_file(&tmp);
        return Err(FrontendError::new(format!("write {}: {e}", tmp.display())));
    }
    drop(f);
    if let Err(e) = fs::rename(&tmp, dst) {
        let _ = fs::remove_file(&tmp);
        return Err(FrontendError::new(format!(
            "rename {} -> {}: {e}",
            tmp.display(),
            dst.display()
        )));
    }
    Ok(true)
}

fn inject_nostd_on_first_line(src: &str) -> String {
    if src.lines().any(|l| l.trim() == "#![no_std]") {
        return src.to_owned();
    }
    let (first, rest) = match src.find('\n') {
        Some(idx) => (&src[..idx], &src[idx..]),
        None => (src, ""),
    };
    let no_cr = first.strip_suffix('\r').unwrap_or(first);
    let cr = &first[no_cr.len()..];
    if no_cr.trim() != RATTLE_COMMENTED_ATTR {
        return src.to_owned();
    }
    let replaced = no_cr.replacen(RATTLE_COMMENTED_ATTR, "#![no_std]", 1);
    let mut out = String::with_capacity(replaced.len() + cr.len() + rest.len());
    out.push_str(&replaced);
    out.push_str(cr);
    out.push_str(rest);
    out
}

struct TempDirCleanup(PathBuf);

impl Drop for TempDirCleanup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn sanitize_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 1);
    for (idx, ch) in raw.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if idx == 0 && ch.is_ascii_digit() {
                out.push('_');
            }
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "rattle_crate".to_owned()
    } else {
        out
    }
}

/// Native Apple Silicon M2 Max G14X AGX target aliases supported for `.rt` sources.
pub const RATTLE_AGX_TARGETS: &[&str] = &["agx", "metal-agx", "apple-m2-max-agx"];

/// Returns `true` when `target` selects the native Apple M2 Max G14X AGX GPU backend.
#[must_use]
pub fn is_agx_target(target: &str) -> bool {
    RATTLE_AGX_TARGETS.contains(&target)
}

/// Compiled native Apple M2 Max G14X AGX artifact produced from a `.rt` Rattle source file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RattleAgxArtifact {
    pub staged: StagedRattle,
    pub agx: crate::asm::agx::CompiledAgxArtifact,
    pub output_path: Option<PathBuf>,
    pub output_bytes: usize,
    pub output_sha256: String,
    pub parity_samples: usize,
}

/// Compile a `.rt` Rattle source file through RVSDG -> `ZMTL0001` (+ optional Z3 `ZICF0001`)
/// -> raw Apple M2 Max G14X AGX machine code, verify Single Axiom Law parity, and optionally
/// write raw `.agx` or `.binarch` bytes to `out_path`.
pub fn compile_rattle_to_agx(
    src_path: &Path,
    out_path: Option<&Path>,
    certify_z3: bool,
) -> Result<RattleAgxArtifact, FrontendError> {
    let staged = stage_rattle_source_in(src_path, &default_rattle_stage_dir())?;
    let staged_src = fs::read_to_string(&staged.staged_path)
        .map_err(|e| FrontendError::new(format!("read {}: {e}", staged.staged_path.display())))?;
    let raw_orig = fs::read(src_path)
        .map_err(|e| FrontendError::new(format!("read {}: {e}", src_path.display())))?;
    let module = crate::fe::parse_rust_module(&staged_src)
        .map_err(|e| FrontendError::new(format!("parse rattle module: {e}")))?;
    module
        .validate()
        .map_err(|e| FrontendError::new(format!("RVSDG validation failed: {e}")))?;
    let func = module
        .functions
        .first()
        .ok_or_else(|| FrontendError::new("rattle module contains no functions"))?;
    let agx = crate::asm::agx::compile_rvsdg_to_agx_g14x(func, &raw_orig, certify_z3)
        .map_err(FrontendError::new)?;

    let mut rng = 0x5254_4147_5830_0001u64;
    let arity = func.params.len();
    let sample_count = 32usize;
    let mut samples = Vec::with_capacity(sample_count);
    for idx in 0..sample_count {
        let mut row = Vec::with_capacity(arity);
        for _ in 0..arity {
            let v = match idx {
                0 => 0u32,
                1 => 1u32,
                2 => u32::MAX,
                _ => crate::asm::agx::splitmix64_next(&mut rng) as u32,
            };
            row.push(v);
        }
        samples.push(row);
    }
    crate::asm::agx::verify_agx_single_axiom_parity(func, &agx.agx_code, &agx.zmtl_bytes, &samples)
        .map_err(FrontendError::new)?;

    let (output_path, payload): (Option<PathBuf>, &[u8]) = match out_path {
        Some(p) => {
            if let Some(parent) = p.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)
                    .map_err(|e| FrontendError::new(format!("mkdir {}: {e}", parent.display())))?;
            }
            let bytes = if p.extension().and_then(|e| e.to_str()) == Some("binarch") {
                agx.binarch_bytes.as_slice()
            } else {
                agx.agx_code.as_slice()
            };
            write_atomic_if_changed(p, bytes)?;
            (Some(p.to_path_buf()), bytes)
        }
        None => (None, agx.agx_code.as_slice()),
    };
    let output_bytes = payload.len();
    let output_sha256 = sha256_hex(payload);
    Ok(RattleAgxArtifact {
        staged,
        agx,
        output_path,
        output_bytes,
        output_sha256,
        parity_samples: samples.len(),
    })
}

/// Compile a `.rt` Rattle source file to native Apple M2 Max G14X AGX machine code,
/// verify Single Axiom Law parity against RVSDG and `MetalGpuMachine`, and interpret
/// the decoded raw G14X instructions on `args`.
pub fn eval_rattle_on_agx(src_path: &Path, args: &[u32]) -> Result<u32, FrontendError> {
    let art = compile_rattle_to_agx(src_path, None, false)?;
    let staged_src = fs::read_to_string(&art.staged.staged_path)
        .map_err(|e| FrontendError::new(format!("read {}: {e}", art.staged.staged_path.display())))?;
    let module = crate::fe::parse_rust_module(&staged_src)
        .map_err(|e| FrontendError::new(format!("parse rattle module: {e}")))?;
    let func = module
        .functions
        .first()
        .ok_or_else(|| FrontendError::new("rattle module contains no functions"))?;
    let sample = vec![args.to_vec()];
    crate::asm::agx::verify_agx_single_axiom_parity(
        func,
        &art.agx.agx_code,
        &art.agx.zmtl_bytes,
        &sample,
    )
    .map_err(FrontendError::new)?;
    crate::asm::agx::eval_agx_g14x(&art.agx.agx_code, args).map_err(FrontendError::new)
}
