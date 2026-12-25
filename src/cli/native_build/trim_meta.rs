// Copyright 2026 BlindLabs
//! Rust 1.101.0 capability probe, canonical `--remap-path-prefix` path trimming,
//! `-C embed-metadata=no` gating, fail-closed binary path-leak post-audit,
//! and native `git` CLI fetch argument construction (zero libgit2).

#![forbid(unsafe_code)]

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Probed capabilities for a concrete `rustc` binary (auto-activates on `rustc >= 1.101.0`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rustc1101Caps {
    pub version_major: u32,
    pub version_minor: u32,
    pub embed_metadata_no: bool,
    pub remap_path_prefix: bool,
}

impl Rustc1101Caps {
    /// Returns `true` when `(version_major, version_minor) >= (1, 101)`.
    #[must_use]
    pub const fn is_at_least_1101(&self) -> bool {
        self.version_major > 1 || (self.version_major == 1 && self.version_minor >= 101)
    }

    /// Deterministic short tag for cache key isolation.
    #[must_use]
    pub fn cache_tag(&self) -> String {
        let em = u8::from(self.embed_metadata_no);
        let rp = u8::from(self.remap_path_prefix);
        format!("em={em}:rp={rp}")
    }
}

/// Parses `(major, minor)` from `rustc --version` or `rustc -vV` output.
#[must_use]
pub fn parse_rustc_major_minor(version_text: &str) -> (u32, u32) {
    for line in version_text.lines() {
        let trimmed = line.trim();
        let ver_part = if let Some(rest) = trimmed.strip_prefix("rustc ") {
            rest.split_whitespace().next()
        } else if let Some(rest) = trimmed.strip_prefix("release:") {
            rest.trim().split_whitespace().next()
        } else {
            None
        };
        if let Some(vp) = ver_part {
            let core = vp.split(['-', '+']).next().unwrap_or(vp);
            let mut it = core.split('.');
            if let (Some(maj_s), Some(min_s)) = (it.next(), it.next())
                && let (Ok(maj), Ok(min)) = (maj_s.parse::<u32>(), min_s.parse::<u32>())
            {
                return (maj, min);
            }
        }
    }
    (0, 0)
}

/// Derives [`Rustc1101Caps`] from captured `rustc --version`, `-C help`, and `--help -v` text.
#[must_use]
pub fn caps_from_probe_outputs(
    version_text: &str,
    c_help_text: &str,
    help_v_text: &str,
) -> Rustc1101Caps {
    let (version_major, version_minor) = parse_rustc_major_minor(version_text);
    let ver_ok = version_major > 1 || (version_major == 1 && version_minor >= 101);
    let has_embed_meta = c_help_text
        .lines()
        .any(|line| line.contains("embed-metadata"));
    let remap_path_prefix = help_v_text.contains("--remap-path-prefix");
    Rustc1101Caps {
        version_major,
        version_minor,
        embed_metadata_no: ver_ok && has_embed_meta,
        remap_path_prefix,
    }
}

fn run_stdout(bin: &Path, args: &[&str]) -> String {
    Command::new(bin)
        .args(args)
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).into_owned())
        .unwrap_or_default()
}

/// Probes live `rustc --version`, `rustc -C help`, and `rustc --help -v` so
/// `-C embed-metadata=no` activates automatically on `rustc >= 1.101.0` without
/// ever breaking `rustc 1.91.0` or older toolchains.
#[must_use]
pub fn probe_rustc_1101_caps(rustc_bin: &Path) -> Rustc1101Caps {
    let version_text = run_stdout(rustc_bin, &["--version"]);
    let c_help_text = run_stdout(rustc_bin, &["-C", "help"]);
    let help_v_text = run_stdout(rustc_bin, &["--help", "-v"]);
    caps_from_probe_outputs(&version_text, &c_help_text, &help_v_text)
}

/// Reads `(CARGO_HOME, RUSTUP_HOME, HOME)` from the current process environment.
#[must_use]
pub fn env_home_dirs() -> (Option<PathBuf>, Option<PathBuf>, Option<PathBuf>) {
    let get = |k: &str| {
        env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    (get("CARGO_HOME"), get("RUSTUP_HOME"), get("HOME"))
}

fn normalize_prefix(p: &Path) -> Option<String> {
    let raw = p.to_str()?;
    let trimmed = raw.trim_end_matches('/');
    if trimmed.is_empty() || !trimmed.is_ascii() {
        return None;
    }
    Some(trimmed.to_owned())
}

/// Builds canonical `--remap-path-prefix` flags for `rustc`.
///
/// Mapping labels:
/// - `ws_root` -> `/zero-src` (priority 0, most specific on duplicate)
/// - `cargo_home` -> `/zero-cargo` (priority 1)
/// - `rustup_home` -> `/zero-rustup` (priority 2)
/// - `user_home` -> `/zero-home` (priority 3)
///
/// Ordering note: `rustc`'s `FileNameRemapper` evaluates `--remap-path-prefix`
/// entries in reverse order (last matching rule wins). Therefore entries are
/// emitted shortest-prefix-first so that the most specific (longest) prefix is
/// placed last and shadows every shorter enclosing prefix (e.g. `ws_root`
/// inside `user_home` always maps to `/zero-src`, never `/zero-home/...`).
#[must_use]
pub fn build_trim_path_args(
    ws_root: &Path,
    cargo_home: Option<&Path>,
    rustup_home: Option<&Path>,
    user_home: Option<&Path>,
) -> Vec<String> {
    let candidates: [(Option<&Path>, &str, u8); 4] = [
        (Some(ws_root), "/zero-src", 0),
        (cargo_home, "/zero-cargo", 1),
        (rustup_home, "/zero-rustup", 2),
        (user_home, "/zero-home", 3),
    ];
    let mut entries: Vec<(String, &'static str, u8)> = Vec::with_capacity(4);
    for (maybe_path, label, prio) in candidates {
        let Some(p) = maybe_path else {
            continue;
        };
        let Some(norm) = normalize_prefix(p) else {
            continue;
        };
        if let Some(existing) = entries.iter_mut().find(|(k, _, _)| *k == norm) {
            if prio < existing.2 {
                existing.1 = label;
                existing.2 = prio;
            }
        } else {
            entries.push((norm, label, prio));
        }
    }
    // Shortest-prefix-first so rustc's reverse (last-match-wins) lookup yields
    // exact longest-prefix shadowing.
    entries.sort_by(|a, b| {
        a.0.len()
            .cmp(&b.0.len())
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    let mut out = Vec::with_capacity(entries.len() * 2);
    for (from, to, _) in entries {
        out.push("--remap-path-prefix".to_owned());
        out.push(format!("{from}={to}"));
    }
    out
}

/// Emits `-C embed-metadata=no` whenever `caps.embed_metadata_no` is active and
/// either the target is not an `rlib` or a split `.rmeta` file is emitted alongside
/// the lean `.rlib` (pairing Rust 1.101.0 with `zero`'s Two-Key SVH interface quotient).
#[must_use]
pub fn embed_metadata_args(
    is_rlib: bool,
    caps: &Rustc1101Caps,
    emit_split_rmeta: bool,
) -> Vec<String> {
    if caps.embed_metadata_no && (!is_rlib || emit_split_rmeta) {
        vec!["-C".to_owned(), "embed-metadata=no".to_owned()]
    } else {
        Vec::new()
    }
}

/// Result of scanning an emitted binary or `.rlib` for absolute host path leaks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PathLeakAudit {
    pub leak_count: usize,
    pub matched_prefixes: Vec<String>,
    pub clean: bool,
}

fn count_non_overlapping(haystack: &[u8], needle: &[u8]) -> usize {
    if needle.is_empty() || haystack.len() < needle.len() {
        return 0;
    }
    let mut count = 0usize;
    let mut i = 0usize;
    let limit = haystack.len() - needle.len();
    while i <= limit {
        if &haystack[i..i + needle.len()] == needle {
            count += 1;
            i += needle.len();
        } else {
            i += 1;
        }
    }
    count
}

/// Fail-closed binary post-audit proving zero occurrences of absolute host/workspace
/// path prefixes inside compiled ELF binaries or `.rlib` archives.
#[must_use]
pub fn audit_binary_path_leaks(bin_bytes: &[u8], forbidden_prefixes: &[&str]) -> PathLeakAudit {
    let mut leak_count = 0usize;
    let mut matched_prefixes = Vec::new();
    for &raw_prefix in forbidden_prefixes {
        let prefix = raw_prefix.trim_end_matches('/');
        if prefix.is_empty() {
            continue;
        }
        let hits = count_non_overlapping(bin_bytes, prefix.as_bytes());
        if hits > 0 {
            leak_count += hits;
            let owned = prefix.to_owned();
            if !matched_prefixes.contains(&owned) {
                matched_prefixes.push(owned);
            }
        }
    }
    PathLeakAudit {
        leak_count,
        matched_prefixes,
        clean: leak_count == 0,
    }
}

fn is_printable_nonspace_ascii(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| (b'!'..=b'~').contains(&b))
}

fn is_valid_git_url(url: &str) -> bool {
    if !is_printable_nonspace_ascii(url) || url.starts_with('-') {
        return false;
    }
    if url.starts_with("ext::") || url.starts_with("fd::") {
        return false;
    }
    if let Some(rest) = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .or_else(|| url.strip_prefix("ssh://"))
        .or_else(|| url.strip_prefix("git://"))
        .or_else(|| url.strip_prefix("file://"))
    {
        if rest.is_empty() {
            return false;
        }
        let authority = rest.split(['/', '?', '#']).next().unwrap_or(rest);
        if authority.starts_with('-') {
            return false;
        }
        if authority.contains('@')
            && !authority
                .split('@')
                .all(|seg| !seg.is_empty() && !seg.starts_with('-'))
        {
            return false;
        }
        return true;
    }
    // Accept SCP-style SSH remotes such as `git@github.com:org/repo.git`.
    if let Some((lhs, rhs)) = url.split_once(':') {
        if lhs.is_empty()
            || rhs.is_empty()
            || rhs.starts_with(':')
            || rhs.starts_with('-')
            || lhs.contains('/')
        {
            return false;
        }
        let Some((user, host)) = lhs.split_once('@') else {
            return false;
        };
        return !user.is_empty()
            && !host.is_empty()
            && lhs
                .split('@')
                .all(|seg| !seg.is_empty() && !seg.starts_with('-'));
    }
    false
}

fn is_valid_git_rev(rev: &str) -> bool {
    if !is_printable_nonspace_ascii(rev)
        || rev.starts_with('-')
        || rev.starts_with('.')
        || rev.ends_with('.')
        || rev.ends_with(".lock")
        || rev.contains("..")
        || rev.contains("@{")
    {
        return false;
    }
    rev.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'_' | b'-' | b'.'))
}

/// Constructs fail-closed native `git` CLI fetch arguments (zero libgit2,
/// SSH-compatible, blocking flag injection and `ext::` remote helpers).
pub fn git_cli_fetch_command_args(
    repo_url: &str,
    rev: &str,
    dest_dir: &Path,
) -> Result<Vec<String>, String> {
    if !is_valid_git_url(repo_url) {
        return Err(format!("rejected invalid or unsafe git URL `{repo_url}`"));
    }
    if !is_valid_git_rev(rev) {
        return Err(format!("rejected invalid or unsafe git rev `{rev}`"));
    }
    let dest_str = dest_dir
        .to_str()
        .ok_or_else(|| "git destination directory must be valid UTF-8".to_owned())?;
    if dest_str.is_empty()
        || !dest_str.is_ascii()
        || dest_str.starts_with('-')
        || dest_str.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return Err(format!(
            "rejected invalid git destination directory `{dest_str}`"
        ));
    }
    Ok(vec![
        "-c".to_owned(),
        "protocol.ext.allow=never".to_owned(),
        "-c".to_owned(),
        "core.hooksPath=/dev/null".to_owned(),
        "-C".to_owned(),
        dest_str.to_owned(),
        "fetch".to_owned(),
        "--no-tags".to_owned(),
        "--depth".to_owned(),
        "1".to_owned(),
        "--".to_owned(),
        repo_url.to_owned(),
        rev.to_owned(),
    ])
}
