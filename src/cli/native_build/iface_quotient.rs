//! Deterministic Rust Public-API Interface Quotient for Early-Cutoff caching.
//!
//! `rustc` embeds source spans and Strict Version Hashes (SVH) inside `.rmeta`,
//! so raw `.rmeta` bytes change on private body edits and comments. This module
//! computes a canonical interface digest that strips comments, whitespace noise,
//! and private non-inline function bodies while retaining every item that can
//! affect downstream type checking, macro expansion, or cross-crate inlining.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::ir::util::sha256_hex;

use super::iface_lex::{Tok, tokenize_rust};

const MAX_DIR_DEPTH: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scope {
    Module,
    InherentImpl,
    Trait,
    TraitImpl,
    Other,
}

fn push_tok(out: &mut String, tok: &Tok<'_>) {
    if !out.is_empty() {
        out.push(' ');
    }
    match tok {
        Tok::Ident(s) | Tok::Lit(s) => out.push_str(s),
        Tok::Punct(c) => out.push(*c),
    }
}

fn emit_slice(out: &mut String, toks: &[Tok<'_>]) {
    for t in toks {
        push_tok(out, t);
    }
}

fn find_matching(toks: &[Tok<'_>], open_idx: usize, open: char, close: char) -> usize {
    let mut depth = 0usize;
    let mut j = open_idx;
    while j < toks.len() {
        if toks[j].is_punct(open) {
            depth += 1;
        } else if toks[j].is_punct(close) {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return j;
            }
        }
        j += 1;
    }
    toks.len().saturating_sub(1)
}

fn attr_flags(toks: &[Tok<'_>]) -> (bool, bool) {
    let mut inline = false;
    let mut export = false;
    for t in toks {
        if let Tok::Ident(w) = t {
            if *w == "inline" {
                inline = true;
            } else if matches!(
                *w,
                "no_mangle"
                    | "export_name"
                    | "used"
                    | "link_name"
                    | "macro_export"
                    | "proc_macro"
                    | "proc_macro_derive"
                    | "proc_macro_attribute"
                    | "global_allocator"
                    | "panic_handler"
            ) {
                export = true;
            }
        }
    }
    (inline, export)
}

fn body_has_export_or_macro(body: &[Tok<'_>]) -> bool {
    for t in body {
        if let Tok::Ident(w) = t
            && matches!(
                *w,
                "no_mangle"
                    | "export_name"
                    | "macro_export"
                    | "include"
                    | "include_str"
                    | "include_bytes"
                    | "asm"
                    | "global_asm"
            )
        {
            return true;
        }
    }
    false
}

fn is_impl_trait(header: &[Tok<'_>]) -> bool {
    let mut depth = 0usize;
    for t in header {
        if t.is_punct('<') || t.is_punct('(') || t.is_punct('[') {
            depth += 1;
        } else if t.is_punct('>') || t.is_punct(')') || t.is_punct(']') {
            depth = depth.saturating_sub(1);
        } else if depth == 0 && t.is_ident("for") {
            return true;
        }
    }
    false
}

fn fn_header_sensitive(sig: &[Tok<'_>]) -> bool {
    let mut seen_paren = false;
    let mut depth_paren = 0usize;
    let mut depth_angle = 0usize;
    let mut depth_brack = 0usize;
    for t in sig {
        if t.is_punct('(') {
            seen_paren = true;
            depth_paren += 1;
        } else if t.is_punct(')') {
            depth_paren = depth_paren.saturating_sub(1);
        } else if t.is_punct('[') {
            depth_brack += 1;
        } else if t.is_punct(']') {
            depth_brack = depth_brack.saturating_sub(1);
        } else if t.is_punct('<') {
            if !seen_paren {
                return true;
            }
            depth_angle += 1;
        } else if t.is_punct('>') {
            depth_angle = depth_angle.saturating_sub(1);
        } else if depth_paren == 0
            && depth_angle == 0
            && depth_brack == 0
            && (t.is_ident("where") || t.is_ident("impl"))
        {
            return true;
        } else if t.is_ident("impl") {
            return true;
        }
    }
    false
}

/// Canonicalizes Rust source bytes into the Public-API Interface Quotient.
/// Strips comments, whitespace noise, and private non-inline function bodies.
#[must_use]
pub fn canonicalize_rust_interface(src: &str) -> String {
    let toks = tokenize_rust(src);
    let mut out = String::with_capacity(src.len() / 2 + 16);
    let mut scopes: Vec<Scope> = vec![Scope::Module];
    let mut i = 0usize;
    let mut at_item = true;

    while i < toks.len() {
        let cur_scope = scopes.last().copied().unwrap_or(Scope::Other);
        if toks[i].is_punct('}') {
            push_tok(&mut out, &toks[i]);
            if scopes.len() > 1 {
                scopes.pop();
            }
            i += 1;
            at_item = true;
            continue;
        }
        if toks[i].is_punct(';') {
            push_tok(&mut out, &toks[i]);
            i += 1;
            at_item = true;
            continue;
        }
        if !at_item || !matches!(cur_scope, Scope::Module | Scope::InherentImpl) {
            if toks[i].is_punct('{') {
                scopes.push(Scope::Other);
            }
            push_tok(&mut out, &toks[i]);
            i += 1;
            continue;
        }

        // Parse attributes and visibility/qualifier prefix at item start.
        let p_start = i;
        let mut is_pub = false;
        let mut is_const = false;
        let mut is_extern = false;
        let mut has_inline = false;
        let mut has_export = false;
        let mut inner_attr = false;
        while i < toks.len() {
            if toks[i].is_punct('#') && toks.get(i + 1).is_some_and(|t| t.is_punct('!')) {
                inner_attr = true;
                break;
            }
            if toks[i].is_punct('#') && toks.get(i + 1).is_some_and(|t| t.is_punct('[')) {
                let end = find_matching(&toks, i + 1, '[', ']');
                let slice = toks.get(i + 2..end).unwrap_or(&[]);
                let (inl, exp) = attr_flags(slice);
                has_inline |= inl;
                has_export |= exp;
                i = end + 1;
                continue;
            }
            if toks[i].is_ident("pub") {
                is_pub = true;
                i += 1;
                if toks.get(i).is_some_and(|t| t.is_punct('(')) {
                    i = find_matching(&toks, i, '(', ')') + 1;
                }
                continue;
            }
            if toks[i].is_ident("const") {
                is_const = true;
                i += 1;
                continue;
            }
            if toks[i].is_ident("extern") {
                is_extern = true;
                i += 1;
                if matches!(toks.get(i), Some(Tok::Lit(_))) {
                    i += 1;
                }
                continue;
            }
            if toks[i].is_ident("async")
                || toks[i].is_ident("unsafe")
                || toks[i].is_ident("default")
            {
                i += 1;
                continue;
            }
            break;
        }
        if inner_attr {
            if toks.get(i + 2).is_some_and(|t| t.is_punct('[')) {
                let end = find_matching(&toks, i + 2, '[', ']');
                emit_slice(&mut out, toks.get(p_start..=end).unwrap_or(&[]));
                i = end + 1;
                at_item = true;
                continue;
            }
            push_tok(&mut out, &toks[i]);
            i += 1;
            continue;
        }

        let kw = toks.get(i).map(Tok::as_str).unwrap_or("");
        if kw == "fn" {
            let mut j = i + 1;
            while j < toks.len() && !toks[j].is_punct('{') && !toks[j].is_punct(';') {
                j += 1;
            }
            emit_slice(&mut out, toks.get(p_start..j).unwrap_or(&[]));
            if toks.get(j).is_some_and(|t| t.is_punct('{')) {
                let end = find_matching(&toks, j, '{', '}');
                let sig = toks.get(i + 1..j).unwrap_or(&[]);
                let body = toks.get(j + 1..end).unwrap_or(&[]);
                let strip = !is_pub
                    && !is_const
                    && !is_extern
                    && !has_inline
                    && !has_export
                    && !fn_header_sensitive(sig)
                    && !body_has_export_or_macro(body);
                if strip {
                    emit_slice(&mut out, &[Tok::Punct('{'), Tok::Punct(';'), Tok::Punct('}')]);
                } else {
                    emit_slice(&mut out, toks.get(j..=end).unwrap_or(&[]));
                }
                i = end + 1;
                at_item = true;
                continue;
            }
            if toks.get(j).is_some_and(|t| t.is_punct(';')) {
                push_tok(&mut out, &toks[j]);
                i = j + 1;
                at_item = true;
                continue;
            }
            i = j;
            continue;
        }

        if kw == "mod" || kw == "trait" || kw == "impl" {
            let mut j = i + 1;
            while j < toks.len() && !toks[j].is_punct('{') && !toks[j].is_punct(';') {
                j += 1;
            }
            emit_slice(&mut out, toks.get(p_start..j).unwrap_or(&[]));
            if toks.get(j).is_some_and(|t| t.is_punct('{')) {
                let next_scope = if kw == "mod" {
                    if cur_scope == Scope::Module { Scope::Module } else { Scope::Other }
                } else if kw == "trait" {
                    Scope::Trait
                } else if is_impl_trait(toks.get(i + 1..j).unwrap_or(&[])) {
                    Scope::TraitImpl
                } else {
                    Scope::InherentImpl
                };
                push_tok(&mut out, &toks[j]);
                scopes.push(next_scope);
                i = j + 1;
                at_item = true;
                continue;
            }
            if toks.get(j).is_some_and(|t| t.is_punct(';')) {
                push_tok(&mut out, &toks[j]);
                i = j + 1;
                at_item = true;
                continue;
            }
            i = j;
            continue;
        }

        emit_slice(&mut out, toks.get(p_start..i).unwrap_or(&[]));
        if i < toks.len() {
            if toks[i].is_punct('{') {
                scopes.push(Scope::Other);
            }
            push_tok(&mut out, &toks[i]);
            i += 1;
            at_item = false;
        }
    }
    out
}

fn collect_rs_files_bounded(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth == 0 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect_rs_files_bounded(&p, depth - 1, out);
        } else if crate::fe::is_rust_or_rattle_file(&p) {
            out.push(p);
        }
    }
}

/// Computes a deterministic SHA-256 over the crate's Public-API Interface Quotient:
/// raw digests of `Cargo.toml`/`build.rs` plus canonicalized `src/**/*.rs`.
pub fn compute_rust_pub_interface_sha256(
    crate_dir: &Path,
    extra_file: Option<&Path>,
) -> Result<String, String> {
    let mut rs_files = Vec::new();
    let src_dir = crate_dir.join("src");
    collect_rs_files_bounded(&src_dir, MAX_DIR_DEPTH, &mut rs_files);
    if rs_files.is_empty() {
        collect_rs_files_bounded(crate_dir, MAX_DIR_DEPTH, &mut rs_files);
    }
    if let Some(ex) = extra_file {
        rs_files.push(ex.to_path_buf());
    }
    rs_files.sort();
    rs_files.dedup();

    let mut seen = BTreeSet::new();
    let mut acc = String::with_capacity((2 + rs_files.len()) * 96);
    for name in ["Cargo.toml", "build.rs"] {
        let p = crate_dir.join(name);
        let bytes = match fs::read(&p) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("read '{}': {e}", p.display())),
        };
        seen.insert(PathBuf::from(name));
        let _ = writeln!(acc, "meta:{name}={}", sha256_hex(&bytes));
    }
    for p in &rs_files {
        let rel = p.strip_prefix(crate_dir).unwrap_or(p.as_path());
        if !seen.insert(rel.to_path_buf()) {
            continue;
        }
        let text = match fs::read_to_string(p) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("read '{}': {e}", p.display())),
        };
        let canon = canonicalize_rust_interface(&text);
        let _ = writeln!(
            acc,
            "iface:{}={}",
            rel.to_string_lossy(),
            sha256_hex(canon.as_bytes())
        );
    }
    Ok(sha256_hex(acc.as_bytes()))
}
