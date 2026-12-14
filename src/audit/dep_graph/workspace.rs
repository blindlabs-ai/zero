//! Deterministic Cargo workspace member glob/exclude expansion and
//! `~/.cargo/git/checkouts` source discovery for Cargo-free native builds.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use super::parse_cargo_toml;

/// Matches a single path segment against a Cargo glob pattern supporting `*`
/// and `?` in $O(|pat| + |text|)$ worst-case time (zero backtracking blowup).
#[must_use]
pub fn glob_match_segment(pat: &[u8], text: &[u8]) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;
    while ti < text.len() {
        if pi < pat.len() && (pat[pi] == b'?' || pat[pi] == text[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == b'*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == b'*' {
        pi += 1;
    }
    pi == pat.len()
}

/// Splits a workspace member/exclude pattern into normalized relative path segments.
fn split_norm_segments(raw: &str) -> Vec<&str> {
    raw.trim()
        .split(['/', '\\'])
        .filter(|s| !s.is_empty() && *s != ".")
        .collect()
}

/// Matches a relative path's segment slice against a multi-segment pattern
/// supporting `*`, `?`, and `**`.
#[must_use]
pub fn glob_match_segments(pat: &[&str], path: &[&str]) -> bool {
    fn rec(pat: &[&str], path: &[&str]) -> bool {
        match (pat.first(), path.first()) {
            (None, None) => true,
            (Some(&"**"), _) => {
                rec(&pat[1..], path) || (!path.is_empty() && rec(pat, &path[1..]))
            }
            (Some(&p), Some(&t)) => glob_match_segment(p.as_bytes(), t.as_bytes()) && rec(&pat[1..], &path[1..]),
            _ => false,
        }
    }
    rec(pat, path)
}

fn is_excluded_rel(rel_segs: &[String], exclude: &[String]) -> bool {
    let refs: Vec<&str> = rel_segs.iter().map(String::as_str).collect();
    for raw_ex in exclude {
        let ex_segs = split_norm_segments(raw_ex);
        if ex_segs.is_empty() {
            continue;
        }
        if glob_match_segments(&ex_segs, &refs) {
            return true;
        }
        // Cargo `exclude = ["dir"]` also excludes all crates nested inside `dir/...`.
        if refs.len() > ex_segs.len() && glob_match_segments(&ex_segs, &refs[..ex_segs.len()]) {
            return true;
        }
    }
    false
}

fn list_child_dirs_sorted(dir: &Path) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    let Ok(rd) = fs::read_dir(dir) else {
        return out;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if !p.is_dir() {
            continue;
        }
        if let Some(name) = ent.file_name().to_str() {
            out.push((name.to_owned(), p));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn walk_glob_dirs(
    cur_dir: &Path,
    rel: &mut Vec<String>,
    pat: &[&str],
    pat_idx: usize,
    exclude: &[String],
    out: &mut Vec<(Vec<String>, PathBuf)>,
) {
    if !rel.is_empty() && is_excluded_rel(rel, exclude) {
        return;
    }
    if pat_idx >= pat.len() {
        if cur_dir.join("Cargo.toml").is_file() {
            out.push((rel.clone(), cur_dir.to_path_buf()));
        }
        return;
    }
    let seg = pat[pat_idx];
    if seg == "**" {
        walk_glob_dirs(cur_dir, rel, pat, pat_idx + 1, exclude, out);
        for (name, sub) in list_child_dirs_sorted(cur_dir) {
            if name == ".git" || name == "target" || name.starts_with('.') {
                continue;
            }
            rel.push(name);
            walk_glob_dirs(&sub, rel, pat, pat_idx, exclude, out);
            rel.pop();
        }
        return;
    }
    if !seg.contains('*') && !seg.contains('?') {
        let next = cur_dir.join(seg);
        if next.is_dir() {
            rel.push(seg.to_owned());
            walk_glob_dirs(&next, rel, pat, pat_idx + 1, exclude, out);
            rel.pop();
        }
        return;
    }
    let allow_hidden = seg.starts_with('.');
    for (name, sub) in list_child_dirs_sorted(cur_dir) {
        if name == ".git" || name == "target" || (!allow_hidden && name.starts_with('.')) {
            continue;
        }
        if glob_match_segment(seg.as_bytes(), name.as_bytes()) {
            rel.push(name);
            walk_glob_dirs(&sub, rel, pat, pat_idx + 1, exclude, out);
            rel.pop();
        }
    }
}

/// Expands Cargo `[workspace] members` glob patterns (such as `"crates/*"`,
/// `"packages/**"`, or explicit paths), removes directories matching
/// `[workspace] exclude`, and returns canonical-deduplicated sorted paths.
#[must_use]
pub fn expand_workspace_members(
    root_dir: &Path,
    members: &[String],
    exclude: &[String],
) -> Vec<PathBuf> {
    let mut raw_hits: Vec<(Vec<String>, PathBuf)> = Vec::new();
    for raw_mem in members {
        let segs = split_norm_segments(raw_mem);
        if segs.is_empty() {
            if root_dir.join("Cargo.toml").is_file() {
                raw_hits.push((Vec::new(), root_dir.to_path_buf()));
            }
            continue;
        }
        let has_glob = segs.iter().any(|s| s.contains('*') || s.contains('?'));
        if !has_glob {
            let rel: Vec<String> = segs.iter().map(|s| (*s).to_owned()).collect();
            if is_excluded_rel(&rel, exclude) {
                continue;
            }
            let cand = segs.iter().fold(root_dir.to_path_buf(), |acc, s| acc.join(s));
            if cand.join("Cargo.toml").is_file() {
                raw_hits.push((rel, cand));
            }
        } else {
            let mut rel = Vec::new();
            walk_glob_dirs(root_dir, &mut rel, &segs, 0, exclude, &mut raw_hits);
        }
    }

    let mut seen_canon = BTreeSet::new();
    let mut result = Vec::new();
    for (rel, path) in raw_hits {
        if !rel.is_empty() && is_excluded_rel(&rel, exclude) {
            continue;
        }
        let canon = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        if seen_canon.insert(canon) {
            result.push(path);
        }
    }
    result.sort();
    result
}

fn dir_to_src_root(crate_root: PathBuf) -> PathBuf {
    let src = crate_root.join("src");
    if src.is_dir() { src } else { crate_root }
}

fn find_pkg_in_checkout_root(rev_dir: &Path, pkg_name: &str) -> Option<PathBuf> {
    let root_toml = rev_dir.join("Cargo.toml");
    if let Ok(raw) = fs::read_to_string(&root_toml) {
        let m = parse_cargo_toml(&raw);
        if m.package_name.as_deref() == Some(pkg_name) {
            return Some(dir_to_src_root(rev_dir.to_path_buf()));
        }
        if !m.workspace_members.is_empty() {
            for mem in expand_workspace_members(rev_dir, &m.workspace_members, &m.workspace_exclude)
            {
                if let Ok(mr) = fs::read_to_string(mem.join("Cargo.toml"))
                    && parse_cargo_toml(&mr).package_name.as_deref() == Some(pkg_name)
                {
                    return Some(dir_to_src_root(mem));
                }
            }
        }
    }
    // Fallback for multi-crate git checkouts without an explicit root `[workspace]`.
    for (name, sub) in list_child_dirs_sorted(rev_dir) {
        if name == ".git" || name == "target" {
            continue;
        }
        let ct = sub.join("Cargo.toml");
        if ct.is_file()
            && let Ok(mr) = fs::read_to_string(&ct)
            && parse_cargo_toml(&mr).package_name.as_deref() == Some(pkg_name)
        {
            return Some(dir_to_src_root(sub));
        }
    }
    None
}

/// Locates a cached git dependency under `<cargo_home>/git/checkouts/*/<rev>`
/// matching `pkg_name` and the commit hash embedded in a `Cargo.lock` `git+...#<sha>`
/// source string.
#[must_use]
pub fn locate_git_checkout_crate(
    cargo_home: &Path,
    pkg_name: &str,
    source: &str,
) -> Option<PathBuf> {
    let rest = source.strip_prefix("git+")?;
    let (url_part, sha) = rest.split_once('#')?;
    if sha.len() < 7 {
        return None;
    }
    let short_rev = &sha[..7];
    let url_no_query = url_part.split('?').next().unwrap_or(url_part);
    let repo_hint = url_no_query
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or("")
        .strip_suffix(".git")
        .unwrap_or_else(|| {
            url_no_query
                .trim_end_matches('/')
                .rsplit('/')
                .next()
                .unwrap_or("")
        });

    let checkouts_dir = cargo_home.join("git").join("checkouts");
    let repos = list_child_dirs_sorted(&checkouts_dir);
    let mut prioritized = Vec::new();
    let mut fallback = Vec::new();
    for (dir_name, repo_dir) in repos {
        if !repo_hint.is_empty() && dir_name.starts_with(repo_hint) {
            prioritized.push(repo_dir);
        } else {
            fallback.push(repo_dir);
        }
    }
    for repo_dir in prioritized.into_iter().chain(fallback) {
        for rev_name in [short_rev, sha] {
            let rev_dir = repo_dir.join(rev_name);
            if rev_dir.is_dir()
                && let Some(found) = find_pkg_in_checkout_root(&rev_dir, pkg_name)
            {
                return Some(found);
            }
        }
    }
    None
}
