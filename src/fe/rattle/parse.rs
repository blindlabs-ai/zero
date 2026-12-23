// Copyright 2026 BlindLabs
//! Native `.rt` Rattle source rewriting, staging, and tree-stamp helpers.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

use crate::fe::FrontendError;
use crate::ir::util::sha256_hex;

use super::{
    RATTLE_COMMENTED_ATTR, RATTLE_DIALECT_ATTR, StagedRattle, default_rattle_stage_dir,
    is_rattle_file, is_rust_or_rattle_file,
};

pub(super) static STAGE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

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

pub(super) fn stage_rattle_source_mode_in(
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

pub(super) fn write_atomic_if_changed(dst: &Path, bytes: &[u8]) -> Result<bool, FrontendError> {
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

pub(super) fn sanitize_ident(raw: &str) -> String {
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
