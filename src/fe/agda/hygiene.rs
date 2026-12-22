// Copyright 2026 BlindLabs
//! Fail-closed static soundness/hygiene verifier and Merkle Kahn-DAG builder for Cubical Agda.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use crate::ir::util::sha256_hex;

/// Parsed structural metadata for one `.agda` source file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaModuleMeta {
    pub path: PathBuf,
    pub module_name: String,
    pub source_sha256: String,
    pub bytes: usize,
    pub lines: usize,
    pub has_cubical_option: bool,
    pub has_safe_option: bool,
    pub has_guardedness_option: bool,
    pub imports: Vec<String>,
    pub theorem_count: usize,
}

/// Result of fail-closed static soundness auditing on one `.agda` module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaStaticAudit {
    pub meta: AgdaModuleMeta,
    pub violations: Vec<String>,
}

/// Topological Kahn wave node with its content-addressed Merkle cache key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaDagNode {
    pub meta: AgdaModuleMeta,
    pub local_deps: Vec<String>,
    pub merkle_key: String,
    pub wave: usize,
}

const FORBIDDEN_OPTION_FLAGS: &[&str] = &[
    "--type-in-type",
    "--allow-unsolved-metas",
    "--rewriting",
    "--no-positivity-check",
    "--no-termination-check",
    "--no-guardedness",
    "--no-universe-check",
    "--unsafe",
    "--injective-type-constructors",
    "--sized-types",
    "--guarded",
];

const FORBIDDEN_PRAGMA_WORDS: &[&str] = &[
    "TERMINATING",
    "NON_TERMINATING",
    "NO_POSITIVITY_CHECK",
    "NO_UNIVERSE_CHECK",
    "INCOHERENT",
    "OVERLAPPING",
    "REWRITE",
    "STATIC",
];

/// Strips ordinary `-- ...` and nested `{- ... -}` comments while preserving `{-# ... #-}` pragmas
/// into `pragmas_out` and leaving string literals masked so comment prose never false-positives.
fn split_code_and_pragmas(src: &str) -> (String, Vec<(usize, String)>, Vec<(usize, String)>) {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut code = String::with_capacity(n);
    let mut pragmas = Vec::new();
    let mut holes = Vec::new();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut block_depth = 0usize;

    while i < n {
        let b = bytes[i];
        if block_depth > 0 {
            if b == b'\n' {
                line += 1;
                code.push('\n');
                i += 1;
            } else if b == b'{' && i + 1 < n && bytes[i + 1] == b'-' {
                block_depth += 1;
                i += 2;
            } else if b == b'-' && i + 1 < n && bytes[i + 1] == b'}' {
                block_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if b == b'\n' {
            line += 1;
            code.push('\n');
            i += 1;
            continue;
        }
        // Interactive hole `{! ... !}`
        if b == b'{' && i + 1 < n && bytes[i + 1] == b'!' {
            holes.push((line, "interactive hole `{!`".to_owned()));
            i += 2;
            continue;
        }
        // Pragma `{-# ... #-}`
        if b == b'{' && i + 2 < n && bytes[i + 1] == b'-' && bytes[i + 2] == b'#' {
            let start_line = line;
            let start = i + 3;
            i += 3;
            while i + 2 < n && !(bytes[i] == b'#' && bytes[i + 1] == b'-' && bytes[i + 2] == b'}') {
                if bytes[i] == b'\n' {
                    line += 1;
                }
                i += 1;
            }
            let body = src[start..i.min(n)].trim().to_owned();
            pragmas.push((start_line, body));
            if i + 2 < n {
                i += 3;
            }
            code.push(' ');
            continue;
        }
        // Block comment `{- ... -}`
        if b == b'{' && i + 1 < n && bytes[i + 1] == b'-' {
            block_depth = 1;
            i += 2;
            continue;
        }
        // Line comment `-- ...` (Agda treats `--` followed by whitespace or EOL as line comment)
        if b == b'-' && i + 1 < n && bytes[i + 1] == b'-' {
            let prev_ok = i == 0 || bytes[i - 1].is_ascii_whitespace();
            let next_ok = i + 2 >= n || bytes[i + 2].is_ascii_whitespace() || bytes[i + 2] == b'-';
            if prev_ok && next_ok {
                while i < n && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
        }
        // String literal `"..."`: replace interior with spaces so tokens inside strings never trigger.
        if b == b'"' {
            code.push('"');
            i += 1;
            while i < n {
                let c = bytes[i];
                if c == b'\\' && i + 1 < n {
                    i += 2;
                    continue;
                }
                if c == b'\n' {
                    line += 1;
                    code.push('\n');
                    i += 1;
                    continue;
                }
                if c == b'"' {
                    code.push('"');
                    i += 1;
                    break;
                }
                code.push(' ');
                i += 1;
            }
            continue;
        }
        code.push(b as char);
        i += 1;
    }

    (code, pragmas, holes)
}

/// Parses structural metadata (`module`, `OPTIONS`, `import`s, theorem count) from `.agda` source.
#[must_use]
pub fn parse_agda_meta(path: PathBuf, raw: &[u8]) -> AgdaModuleMeta {
    let source_sha256 = sha256_hex(raw);
    let src = String::from_utf8_lossy(raw);
    let lines = src.lines().count();
    let (code, pragmas, _) = split_code_and_pragmas(&src);

    let mut has_cubical = false;
    let mut has_safe = false;
    let mut has_guardedness = false;
    for (_, p) in &pragmas {
        let mut parts = p.split_whitespace();
        if parts.next() == Some("OPTIONS") {
            for flag in parts {
                if flag == "--cubical" {
                    has_cubical = true;
                } else if flag == "--safe" {
                    has_safe = true;
                } else if flag == "--guardedness" {
                    has_guardedness = true;
                }
            }
        }
    }

    let mut module_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Unknown")
        .to_owned();
    let mut found_module = false;
    let mut imports = Vec::new();
    let mut seen_imports = BTreeSet::new();
    let mut theorem_count = 0usize;

    for raw_line in code.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let toks: Vec<&str> = trimmed.split_whitespace().collect();
        if !found_module && toks.len() >= 2 && toks[0] == "module" && !raw_line.starts_with(' ') {
            module_name = toks[1].to_owned();
            found_module = true;
            continue;
        }
        if toks.len() >= 3 && toks[0] == "open" && toks[1] == "import" {
            let imp = toks[2].to_owned();
            if seen_imports.insert(imp.clone()) {
                imports.push(imp);
            }
            continue;
        }
        if toks.len() >= 2 && toks[0] == "import" {
            let imp = toks[1].to_owned();
            if seen_imports.insert(imp.clone()) {
                imports.push(imp);
            }
            continue;
        }
        // Count top-level type signatures (`name : ...`) starting at column 0 that declare proofs/theorems.
        if !raw_line.starts_with(' ')
            && !raw_line.starts_with('\t')
            && toks.len() >= 3
            && toks[1] == ":"
            && (toks[0].starts_with("thm-")
                || toks[0].starts_with("law-")
                || toks[0].starts_with("proof-")
                || toks[0].starts_with("lemma-")
                || trimmed.contains("Path")
                || trimmed.contains("==="))
        {
            theorem_count += 1;
        }
    }

    AgdaModuleMeta {
        path,
        module_name,
        source_sha256,
        bytes: raw.len(),
        lines,
        has_cubical_option: has_cubical,
        has_safe_option: has_safe,
        has_guardedness_option: has_guardedness,
        imports,
        theorem_count,
    }
}

/// Fail-closed static audit of `.agda` source (ASCII, safe pragmas, zero postulates/holes/escapes).
#[must_use]
pub fn audit_agda_source(
    path: PathBuf,
    raw: &[u8],
    require_safe_options: bool,
    max_file_bytes: Option<usize>,
) -> AgdaStaticAudit {
    let mut violations = Vec::new();
    let non_ascii = raw.iter().filter(|&&b| b >= 128).count();
    if non_ascii > 0 {
        violations.push(format!(
            "{}: contains {non_ascii} non-ASCII byte(s) (100% 7-bit ASCII required)",
            path.display()
        ));
    }
    if let Some(limit) = max_file_bytes
        && raw.len() > limit
    {
        violations.push(format!(
            "{}: {} bytes exceeds tissue ceiling of {limit} bytes",
            path.display(),
            raw.len()
        ));
    }

    let meta = parse_agda_meta(path.clone(), raw);
    let src = String::from_utf8_lossy(raw);
    let (code, pragmas, holes) = split_code_and_pragmas(&src);

    if require_safe_options {
        if !meta.has_cubical_option || !meta.has_safe_option || !meta.has_guardedness_option {
            violations.push(format!(
                "{}: missing mandatory `{{-# OPTIONS --cubical --safe --guardedness #-}}` pragma",
                path.display()
            ));
        }
    }

    for (line, msg) in holes {
        violations.push(format!("{}:{line}: forbidden {msg}", path.display()));
    }

    for (line, body) in &pragmas {
        let mut parts = body.split_whitespace();
        match parts.next() {
            Some("OPTIONS") => {
                for flag in parts {
                    if FORBIDDEN_OPTION_FLAGS.contains(&flag) {
                        violations.push(format!(
                            "{}:{line}: forbidden Agda option `{flag}`",
                            path.display()
                        ));
                    }
                }
            }
            Some(word) if FORBIDDEN_PRAGMA_WORDS.contains(&word) => {
                violations.push(format!(
                    "{}:{line}: forbidden soundness-escape pragma `{word}`",
                    path.display()
                ));
            }
            _ => {}
        }
    }

    for (idx, line) in code.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let toks: Vec<&str> = trimmed.split_whitespace().collect();
        if toks.first() == Some(&"postulate") {
            violations.push(format!(
                "{}:{line_no}: forbidden `postulate` declaration",
                path.display()
            ));
        }
        for (ti, &tok) in toks.iter().enumerate() {
            if tok == "primTrustMe" || tok == "trustMe" {
                violations.push(format!(
                    "{}:{line_no}: forbidden `{tok}` soundness escape",
                    path.display()
                ));
            }
            if tok == "?" && (ti == 0 || toks[ti - 1] == "=" || toks[ti - 1] == "->") {
                violations.push(format!(
                    "{}:{line_no}: forbidden unsolved goal hole `?`",
                    path.display()
                ));
            }
        }
    }

    AgdaStaticAudit { meta, violations }
}

/// Builds a topological Kahn DAG over local `.agda` modules and computes transitive Merkle keys.
pub fn build_agda_merkle_dag(
    metas: Vec<AgdaModuleMeta>,
    agda_version: &str,
    flags_tag: &str,
) -> Result<Vec<AgdaDagNode>, String> {
    let mut by_name: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, m) in metas.iter().enumerate() {
        if by_name.insert(m.module_name.clone(), idx).is_some() {
            return Err(format!("duplicate Agda module name `{}`", m.module_name));
        }
    }

    let n = metas.len();
    let mut local_deps: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut rev_edges: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg: Vec<usize> = vec![0usize; n];

    for (idx, m) in metas.iter().enumerate() {
        for imp in &m.imports {
            if let Some(&dep_idx) = by_name.get(imp) {
                if dep_idx == idx {
                    return Err(format!("self-import cycle in Agda module `{}`", m.module_name));
                }
                local_deps[idx].push(dep_idx);
                rev_edges[dep_idx].push(idx);
                indeg[idx] += 1;
            }
        }
        local_deps[idx].sort_unstable();
        local_deps[idx].dedup();
    }

    let mut ready: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut order: Vec<(usize, usize)> = Vec::with_capacity(n);
    let mut wave = 0usize;

    while !ready.is_empty() {
        ready.sort_by(|&a, &b| metas[a].module_name.cmp(&metas[b].module_name));
        let mut next_ready = Vec::new();
        for &u in &ready {
            order.push((u, wave));
            for &v in &rev_edges[u] {
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    next_ready.push(v);
                }
            }
        }
        ready = next_ready;
        wave += 1;
    }

    if order.len() != n {
        return Err("cyclic local import graph detected among Agda modules".to_owned());
    }

    let mut keys: Vec<String> = vec![String::new(); n];
    let mut nodes: Vec<AgdaDagNode> = Vec::with_capacity(n);

    for (idx, w) in order {
        let mut key_buf = String::new();
        key_buf.push_str("zero-agda-v1\n");
        key_buf.push_str(agda_version);
        key_buf.push('\n');
        key_buf.push_str(flags_tag);
        key_buf.push('\n');
        key_buf.push_str(&metas[idx].module_name);
        key_buf.push(':');
        key_buf.push_str(&metas[idx].source_sha256);
        key_buf.push('\n');
        let mut dep_names = Vec::with_capacity(local_deps[idx].len());
        for &dep_idx in &local_deps[idx] {
            let dep_name = &metas[dep_idx].module_name;
            dep_names.push(dep_name.clone());
            key_buf.push_str("dep:");
            key_buf.push_str(dep_name);
            key_buf.push('=');
            key_buf.push_str(&keys[dep_idx]);
            key_buf.push('\n');
        }
        let merkle_key = sha256_hex(key_buf.as_bytes());
        keys[idx] = merkle_key.clone();
        nodes.push(AgdaDagNode {
            meta: metas[idx].clone(),
            local_deps: dep_names,
            merkle_key,
            wave: w,
        });
    }

    Ok(nodes)
}
