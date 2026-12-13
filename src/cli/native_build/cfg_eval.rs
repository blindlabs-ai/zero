//! Host `cfg(...)` evaluator implementing `agda/ZeroNativeBuildUnification.agda`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

/// Authoritative host target `cfg` atoms parsed from `rustc --print cfg`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostCfg {
    pub host_triple: String,
    pub flags: BTreeSet<String>,
    pub kvs: BTreeMap<String, BTreeSet<String>>,
}

impl HostCfg {
    /// Parses lines emitted by `rustc --print cfg`.
    #[must_use]
    pub fn from_rustc_cfg_text(raw: &str, host_triple: &str) -> Self {
        let mut out = Self {
            host_triple: host_triple.to_owned(),
            ..Self::default()
        };
        for line in raw.lines().map(str::trim).filter(|l| !l.is_empty()) {
            if let Some((k, v)) = line.split_once('=') {
                let key = k.trim().to_owned();
                let val = v.trim().trim_matches('"').to_owned();
                out.kvs.entry(key).or_default().insert(val);
            } else {
                out.flags.insert(line.to_owned());
            }
        }
        out
    }

    /// Deterministic fallback when only a target triple is available (e.g. unit tests).
    #[must_use]
    pub fn from_triple_fallback(triple: &str) -> Self {
        let mut out = Self {
            host_triple: triple.to_owned(),
            ..Self::default()
        };
        let parts: Vec<&str> = triple.split('-').collect();
        let arch = parts.first().copied().unwrap_or("x86_64");
        let os = parts.get(2).copied().unwrap_or("linux");
        let env = parts.get(3).copied().unwrap_or("");
        out.kvs
            .entry("target_arch".to_owned())
            .or_default()
            .insert(arch.to_owned());
        out.kvs
            .entry("target_os".to_owned())
            .or_default()
            .insert(os.to_owned());
        if !env.is_empty() {
            out.kvs
                .entry("target_env".to_owned())
                .or_default()
                .insert(env.to_owned());
        }
        let ptr_w = if matches!(arch, "x86" | "arm" | "wasm32") {
            "32"
        } else {
            "64"
        };
        out.kvs
            .entry("target_pointer_width".to_owned())
            .or_default()
            .insert(ptr_w.to_owned());
        out.kvs
            .entry("target_endian".to_owned())
            .or_default()
            .insert("little".to_owned());
        if os == "windows" {
            out.flags.insert("windows".to_owned());
            out.kvs
                .entry("target_family".to_owned())
                .or_default()
                .insert("windows".to_owned());
        } else {
            out.flags.insert("unix".to_owned());
            out.kvs
                .entry("target_family".to_owned())
                .or_default()
                .insert("unix".to_owned());
        }
        out
    }

    /// Evaluates a single `key = "val"` or bare predicate atom against this host.
    #[must_use]
    pub fn matches_atom(&self, key: &str, val: Option<&str>) -> bool {
        match val {
            Some(v) => self.kvs.get(key).is_some_and(|set| set.contains(v)),
            None => self.flags.contains(key) || self.kvs.contains_key(key),
        }
    }

    /// Generates standard `CARGO_CFG_*` environment variables for `build.rs`.
    #[must_use]
    pub fn to_cargo_cfg_envs(&self) -> Vec<(String, String)> {
        let mut envs = Vec::new();
        for flag in &self.flags {
            let k = format!("CARGO_CFG_{}", flag.to_ascii_uppercase().replace('-', "_"));
            envs.push((k, String::new()));
        }
        for (key, vals) in &self.kvs {
            let k = format!("CARGO_CFG_{}", key.to_ascii_uppercase().replace('-', "_"));
            let joined: Vec<&str> = vals.iter().map(String::as_str).collect();
            envs.push((k, joined.join(",")));
        }
        envs
    }
}

/// Evaluates a Cargo `[target.'...'.dependencies]` key against `host`.
#[must_use]
pub fn eval_target_cfg(raw: &str, host: &HostCfg) -> bool {
    let t = raw.trim().trim_matches('\'').trim_matches('"').trim();
    if t.is_empty() {
        return true;
    }
    if let Some(inner) = strip_call(t, "cfg") {
        eval_cfg_pred(inner, host)
    } else {
        t == host.host_triple
    }
}

fn strip_call<'a>(s: &'a str, name: &str) -> Option<&'a str> {
    let rest = s.trim().strip_prefix(name)?.trim_start();
    let body = rest.strip_prefix('(')?.strip_suffix(')')?;
    Some(body.trim())
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut in_q: Option<char> = None;
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if let Some(q) = in_q {
            if b as char == q && (i == 0 || bytes[i - 1] != b'\\') {
                in_q = None;
            }
            continue;
        }
        match b {
            b'"' | b'\'' => in_q = Some(b as char),
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                let part = s[start..i].trim();
                if !part.is_empty() {
                    out.push(part);
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

fn eval_cfg_pred(expr: &str, host: &HostCfg) -> bool {
    let e = expr.trim();
    if e.is_empty() {
        return true;
    }
    if let Some(inner) = strip_call(e, "all") {
        return split_top_level_commas(inner)
            .into_iter()
            .all(|sub| eval_cfg_pred(sub, host));
    }
    if let Some(inner) = strip_call(e, "any") {
        return split_top_level_commas(inner)
            .into_iter()
            .any(|sub| eval_cfg_pred(sub, host));
    }
    if let Some(inner) = strip_call(e, "not") {
        return !eval_cfg_pred(inner, host);
    }
    if let Some((k, v)) = e.split_once('=') {
        let key = k.trim();
        let val = v.trim().trim_matches('"').trim_matches('\'');
        return host.matches_atom(key, Some(val));
    }
    host.matches_atom(e, None)
}
