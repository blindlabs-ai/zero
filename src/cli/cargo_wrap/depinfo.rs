//! Cargo Makefile `.d` dep-info rewriter mapping shadow paths back to original sources.

use std::fs;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static DEPINFO_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn escape_makefile_path(p: &Path) -> String {
    let s = p.to_string_lossy();
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch == ' ' {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

/// Rewrites `dep_path` so shadow source paths point to original files and appends `zero_exe`.
pub fn rewrite_dep_info(
    dep_path: &Path,
    replacements: &[(PathBuf, PathBuf)],
    shadow_root: &Path,
    orig_root: &Path,
    zero_exe: &Path,
) -> Result<(), String> {
    let raw = match fs::read_to_string(dep_path) {
        Ok(s) => s,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("read dep-info {}: {e}", dep_path.display())),
    };
    let mut pairs: Vec<(String, String)> = Vec::with_capacity(replacements.len() * 2 + 2);
    for (sh, og) in replacements {
        pairs.push((escape_makefile_path(sh), escape_makefile_path(og)));
        pairs.push((
            sh.to_string_lossy().into_owned(),
            og.to_string_lossy().into_owned(),
        ));
    }
    pairs.push((
        escape_makefile_path(shadow_root),
        escape_makefile_path(orig_root),
    ));
    pairs.push((
        shadow_root.to_string_lossy().into_owned(),
        orig_root.to_string_lossy().into_owned(),
    ));
    // Longest prefix first so specific file paths win over directory prefixes.
    pairs.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

    let zero_esc = escape_makefile_path(zero_exe);
    let mut out = String::with_capacity(raw.len() + zero_esc.len() * 2 + 16);
    for line in raw.lines() {
        let mut rewritten = line.to_owned();
        for (from, to) in &pairs {
            if from != to && rewritten.contains(from.as_str()) {
                rewritten = rewritten.replace(from.as_str(), to.as_str());
            }
        }
        if let Some((lhs, rhs)) = rewritten.split_once(':') {
            let rhs_trim = rhs.trim();
            if !rhs_trim.is_empty() && !rhs_trim.split_whitespace().any(|t| t == zero_esc) {
                rewritten.push(' ');
                rewritten.push_str(&zero_esc);
            } else if lhs.trim().is_empty() {
                // Keep empty lines intact.
            }
        }
        out.push_str(&rewritten);
        out.push('\n');
    }
    if !out.contains(&format!("{zero_esc}:")) {
        out.push_str(&zero_esc);
        out.push_str(":\n");
    }
    let parent = dep_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let seq = DEPINFO_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".depinfo_tmp_{}_{seq}", std::process::id()));
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts
        .open(&tmp)
        .map_err(|e| format!("create dep-info tmp {}: {e}", tmp.display()))?;
    if let Err(e) = f.write_all(out.as_bytes()) {
        drop(f);
        let _ = fs::remove_file(&tmp);
        return Err(format!("write dep-info tmp {}: {e}", tmp.display()));
    }
    drop(f);
    if let Err(e) = fs::rename(&tmp, dep_path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("rename dep-info {}: {e}", dep_path.display()));
    }
    Ok(())
}
