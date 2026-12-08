//! Cargo Makefile `.d` dep-info rewriter mapping shadow paths back to original sources.

use std::fs;
use std::path::{Path, PathBuf};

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
    if !dep_path.exists() {
        return Ok(());
    }
    let raw = fs::read_to_string(dep_path)
        .map_err(|e| format!("read dep-info {}: {e}", dep_path.display()))?;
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
    fs::write(dep_path, out).map_err(|e| format!("write dep-info {}: {e}", dep_path.display()))
}
