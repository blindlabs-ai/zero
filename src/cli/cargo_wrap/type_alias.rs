//! Crate-local primitive `type Alias = Prim;` resolution for `zero cargo`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::ElemTy;

use super::discover::CrateTree;
use super::lex::{Tok, TokKind, find_match, tokenize_rust, txt};

/// Map from crate-local type alias name to candidate primitive Rust type names.
pub type TypeAliasMap = BTreeMap<String, BTreeSet<String>>;

const PRIMS: [&str; 14] = [
    "u8", "u16", "u32", "u64", "i8", "i16", "i32", "i64", "f32", "f64", "bool", "usize", "isize",
    "char",
];

/// Removes all ASCII/Unicode whitespace from a Rust type string.
#[must_use]
pub(crate) fn strip_ws(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

/// Returns `true` when `rust_ty` directly names the Rust equivalent of `elem`.
#[must_use]
pub(crate) fn elem_matches_rust(elem: ElemTy, rust_ty: &str) -> bool {
    let clean = strip_ws(rust_ty);
    match elem {
        ElemTy::U64 => clean == "u64" || clean == "usize",
        ElemTy::I64 => clean == "i64" || clean == "isize",
        _ => clean == elem.rust_name(),
    }
}

fn is_prim(s: &str) -> bool {
    PRIMS.contains(&s)
}

fn scan_file_aliases(src: &str, toks: &[Tok], raw: &mut TypeAliasMap) {
    let mut mod_depth = 0usize;
    let mut i = 0usize;
    while i < toks.len() {
        let t = &toks[i];
        if t.kind == TokKind::Punct(b'#') {
            let inner = toks
                .get(i + 1)
                .is_some_and(|x| x.kind == TokKind::Punct(b'!'));
            let lb = i + 1 + usize::from(inner);
            if toks.get(lb).is_some_and(|x| x.kind == TokKind::Punct(b'[')) {
                i = find_match(toks, lb, b'[', b']') + 1;
            } else {
                i += 1;
            }
            continue;
        }
        if t.kind == TokKind::Punct(b'}') {
            mod_depth = mod_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if t.kind == TokKind::Punct(b'{') {
            i = find_match(toks, i, b'{', b'}') + 1;
            continue;
        }
        if t.kind == TokKind::Ident && txt(src, t) == "mod" {
            if toks.get(i + 1).is_some_and(|x| x.kind == TokKind::Ident)
                && toks
                    .get(i + 2)
                    .is_some_and(|x| x.kind == TokKind::Punct(b'{'))
            {
                mod_depth += 1;
                i += 3;
                continue;
            }
        }
        if t.kind == TokKind::Ident
            && txt(src, t) == "type"
            && let Some(name_tok) = toks.get(i + 1)
            && name_tok.kind == TokKind::Ident
        {
            let mut eq_idx = i + 2;
            let mut gen_ok = true;
            if toks
                .get(eq_idx)
                .is_some_and(|x| x.kind == TokKind::Punct(b'<'))
            {
                let gt = super::impl_scan::find_angle_end(toks, eq_idx);
                gen_ok = gt > eq_idx
                    && super::impl_scan::is_lifetime_only_list(src, &toks[eq_idx + 1..gt]);
                eq_idx = gt + 1;
            }
            if gen_ok
                && toks
                    .get(eq_idx)
                    .is_some_and(|x| x.kind == TokKind::Punct(b'='))
            {
                let alias = txt(src, name_tok).to_owned();
                let mut j = eq_idx + 1;
                let mut has_amp = false;
                if toks.get(j).is_some_and(|x| x.kind == TokKind::Punct(b'&')) {
                    has_amp = true;
                    j += 1;
                    if toks
                        .get(j)
                        .is_some_and(|x| super::impl_scan::is_lifetime_tok(src, x))
                    {
                        j += 1;
                    }
                }
                let mut valid = true;
                let mut last_ident = None::<String>;
                while j < toks.len()
                    && !matches!(toks[j].kind, TokKind::Punct(b';') | TokKind::Punct(b'{'))
                {
                    match toks[j].kind {
                        TokKind::Ident => {
                            let w = txt(src, &toks[j]);
                            if w == "mut" {
                                valid = false;
                            }
                            last_ident = Some(w.to_owned());
                        }
                        TokKind::Punct(b':') => {}
                        _ => valid = false,
                    }
                    j += 1;
                }
                if valid
                    && toks.get(j).is_some_and(|x| x.kind == TokKind::Punct(b';'))
                    && let Some(target) = last_ident
                {
                    let val = if has_amp {
                        format!("&{target}")
                    } else {
                        target
                    };
                    raw.entry(alias).or_default().insert(val);
                }
                i = (j + 1).min(toks.len());
                continue;
            }
        }
        i += 1;
    }
    let _ = mod_depth;
}

/// Collects all non-generic module-level primitive `type Alias = Prim;` bindings across `tree`.
#[must_use]
pub fn collect_crate_type_aliases(tree: &CrateTree) -> TypeAliasMap {
    let mut raw = TypeAliasMap::new();
    for f in &tree.files {
        let toks = tokenize_rust(&f.source);
        scan_file_aliases(&f.source, &toks, &mut raw);
    }
    for _ in 0..4 {
        let snap = raw.clone();
        for targets in raw.values_mut() {
            let mut expanded = BTreeSet::new();
            for t in targets.iter() {
                if is_prim(t) || t == "str" || t == "&str" {
                    expanded.insert(t.clone());
                } else if let Some(inner) = t.strip_prefix('&') {
                    if let Some(next) = snap.get(inner)
                        && next.contains("str")
                    {
                        expanded.insert("&str".to_owned());
                    }
                } else if let Some(next) = snap.get(t) {
                    expanded.extend(next.iter().cloned());
                }
            }
            *targets = expanded;
        }
    }
    let mut out = TypeAliasMap::new();
    for (k, vs) in raw {
        let prims: BTreeSet<String> = vs
            .into_iter()
            .filter(|v| is_prim(v) || v == "str" || v == "&str")
            .collect();
        if !prims.is_empty() {
            out.insert(k, prims);
        }
    }
    out
}

/// Resolves `rust_ty` (directly or via `aliases`) to a concrete Rust primitive compatible with `elem`.
#[must_use]
pub(crate) fn resolve_rust_ty(
    aliases: &TypeAliasMap,
    elem: ElemTy,
    rust_ty: &str,
) -> Option<String> {
    let trimmed = rust_ty.trim();
    if elem_matches_rust(elem, trimmed) {
        return Some(trimmed.to_owned());
    }
    if elem == ElemTy::U32 && strip_ws(trimmed) == "char" {
        return Some("char".to_owned());
    }
    let clean = strip_ws(trimmed);
    let tail = clean.rsplit("::").next().unwrap_or(&clean);
    let cands = aliases.get(tail)?;
    let matching: Vec<&String> = cands
        .iter()
        .filter(|p| elem_matches_rust(elem, p) || (elem == ElemTy::U32 && p.as_str() == "char"))
        .collect();
    if matching.len() == 1 {
        Some(matching[0].clone())
    } else {
        None
    }
}

/// Resolves `rust_ty` to a concrete primitive compatible with `elem`, rejecting `char`.
#[must_use]
pub(crate) fn resolve_non_char_ty(
    aliases: &TypeAliasMap,
    elem: ElemTy,
    rust_ty: &str,
) -> Option<String> {
    let prim = resolve_rust_ty(aliases, elem, rust_ty)?;
    (strip_ws(&prim) != "char").then_some(prim)
}

/// Resolves a primitive or unambiguous crate-local alias to its primitive Rust type name.
#[must_use]
pub(crate) fn resolve_prim_name(aliases: &TypeAliasMap, rust_ty: &str) -> Option<String> {
    let clean = strip_ws(rust_ty);
    if is_prim(&clean) {
        return Some(clean);
    }
    let tail = clean.rsplit("::").next().unwrap_or(&clean);
    let cands = aliases.get(tail)?;
    if cands.len() == 1 {
        let v = cands.iter().next()?;
        is_prim(v).then(|| v.clone())
    } else {
        None
    }
}

/// Returns `true` when `rust_ty` resolves to an immutable `&str` / `&'a str`, rejecting `&mut str`.
#[must_use]
pub(crate) fn is_imm_str_ref(aliases: &TypeAliasMap, rust_ty: &str) -> bool {
    if let Some((is_mut, target)) = super::bridge::strip_ref_ty(rust_ty) {
        if is_mut {
            return false;
        }
        let clean = strip_ws(target);
        if matches!(
            clean.as_str(),
            "str"
                | "core::primitive::str"
                | "::core::primitive::str"
                | "std::primitive::str"
                | "::std::primitive::str"
        ) {
            return true;
        }
        let tail = clean.rsplit("::").next().unwrap_or(&clean);
        return aliases
            .get(tail)
            .is_some_and(|c| c.len() == 1 && c.iter().next().map(String::as_str) == Some("str"));
    }
    let clean = strip_ws(rust_ty);
    let base = if let Some((b, rest)) = clean.split_once('<')
        && let Some(inner) = rest.strip_suffix('>')
        && inner.split(',').all(|p| {
            let t = p.trim();
            t.is_empty() || (t.starts_with('\'') && !t.ends_with('\'') && t.len() >= 2)
        }) {
        b
    } else {
        &clean
    };
    let tail = base.rsplit("::").next().unwrap_or(base);
    aliases
        .get(tail)
        .is_some_and(|c| c.len() == 1 && c.iter().next().map(String::as_str) == Some("&str"))
}

pub(crate) fn parse_slice_or_array_ref(rust_ty: &str, want_mut: bool) -> Option<(&str, bool)> {
    let (is_mut, body) = super::bridge::strip_ref_ty(rust_ty)?;
    if is_mut != want_mut {
        return None;
    }
    let inner = body.strip_prefix('[')?.strip_suffix(']')?.trim();
    if let Some((elem, _len)) = inner.split_once(';') {
        Some((elem.trim(), true))
    } else {
        Some((inner, false))
    }
}

pub(crate) fn parse_option_inner(rust_ret: &str) -> Option<&str> {
    let t = rust_ret.trim();
    const PREFIXES: [&str; 5] = [
        "::core::option::Option<",
        "core::option::Option<",
        "::std::option::Option<",
        "std::option::Option<",
        "Option<",
    ];
    PREFIXES
        .iter()
        .find_map(|p| t.strip_prefix(p))
        .and_then(|rest| rest.strip_suffix('>'))
        .map(str::trim)
}

pub(crate) fn parse_pair_ret(rust_ret: &str) -> Option<(&str, &str)> {
    let inner = rust_ret.trim().strip_prefix('(')?.strip_suffix(')')?.trim();
    let (mut dp, mut db, mut da, mut split) = (0isize, 0isize, 0isize, None);
    for (i, ch) in inner.char_indices() {
        match ch {
            '(' => dp += 1,
            ')' => dp -= 1,
            '[' => db += 1,
            ']' => db -= 1,
            '<' => da += 1,
            '>' => da = (da - 1).max(0),
            ',' if dp == 0 && db == 0 && da == 0 => {
                if split.is_some() {
                    return None;
                }
                split = Some(i);
            }
            _ => {}
        }
    }
    let idx = split?;
    Some((inner[..idx].trim(), inner[idx + 1..].trim()))
}
