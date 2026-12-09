//! Crate-local single-field primitive/array `&Self` and `&mut Self` receiver bridging.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::ir::{BufAccess, BufDecl, ElemTy};

use super::bridge::strip_ref_ty;
use super::discover::{CrateTree, DiscoveredFn};
use super::lex::{Tok, TokKind, find_match, tokenize_rust, txt};
use super::type_alias::{TypeAliasMap, resolve_non_char_ty, resolve_prim_name, resolve_rust_ty};

/// Metadata for a crate-local single-field struct wrapping a primitive or fixed array.
#[derive(Clone, Debug)]
pub struct SingleFieldStruct {
    pub file_idx: usize,
    pub mod_path: Vec<String>,
    pub field_access: String,
    pub elem_ty_raw: String,
    pub array_len: Option<usize>,
    pub is_pub_field: bool,
}

/// Map from struct name to matching single-field definitions in the crate.
pub type ReceiverMap = BTreeMap<String, Vec<SingleFieldStruct>>;

fn split_top_commas<'a>(toks: &'a [Tok]) -> Vec<&'a [Tok]> {
    let (mut out, mut st, mut dp, mut db, mut da) = (Vec::new(), 0usize, 0isize, 0isize, 0isize);
    for (k, t) in toks.iter().enumerate() {
        match t.kind {
            TokKind::Punct(b'(') => dp += 1,
            TokKind::Punct(b')') => dp -= 1,
            TokKind::Punct(b'[') => db += 1,
            TokKind::Punct(b']') => db -= 1,
            TokKind::Punct(b'<') => da += 1,
            TokKind::Punct(b'>') if k > 0 && toks[k - 1].kind != TokKind::Punct(b'-') => {
                da = (da - 1).max(0);
            }
            TokKind::Punct(b',') if dp == 0 && db == 0 && da == 0 => {
                if st < k {
                    out.push(&toks[st..k]);
                }
                st = k + 1;
            }
            _ => {}
        }
    }
    if st < toks.len() {
        out.push(&toks[st..]);
    }
    out
}

fn strip_field_leading<'a>(src: &str, mut toks: &'a [Tok]) -> (bool, &'a [Tok]) {
    while toks.first().is_some_and(|t| t.kind == TokKind::Punct(b'#'))
        && toks.get(1).is_some_and(|t| t.kind == TokKind::Punct(b'['))
    {
        let rb = find_match(toks, 1, b'[', b']');
        toks = &toks[(rb + 1).min(toks.len())..];
    }
    let mut is_pub = false;
    if toks
        .first()
        .is_some_and(|t| t.kind == TokKind::Ident && txt(src, t) == "pub")
    {
        if toks.get(1).is_some_and(|t| t.kind == TokKind::Punct(b'(')) {
            let rp = find_match(toks, 1, b'(', b')');
            toks = &toks[(rp + 1).min(toks.len())..];
        } else {
            is_pub = true;
            toks = &toks[1..];
        }
    }
    (is_pub, toks)
}

fn parse_field_type(
    src: &str,
    toks: &[Tok],
    aliases: &TypeAliasMap,
) -> Option<(String, Option<usize>)> {
    if toks.is_empty() {
        return None;
    }
    let raw = src[toks[0].start..toks[toks.len() - 1].end].trim();
    if let Some(inner) = raw.strip_prefix('[').and_then(|r| r.strip_suffix(']'))
        && let Some((elem, len_s)) = inner.split_once(';')
    {
        let len: usize = len_s.trim().replace('_', "").parse().ok()?;
        if len == 0 {
            return None;
        }
        let elem_t = elem.trim();
        let _ = resolve_prim_name(aliases, elem_t)?;
        return Some((elem_t.to_owned(), Some(len)));
    }
    let _ = resolve_prim_name(aliases, raw)?;
    Some((raw.to_owned(), None))
}

fn parse_struct_decl(
    file_idx: usize,
    mstack: &[String],
    src: &str,
    toks: &[Tok],
    i: usize,
    aliases: &TypeAliasMap,
    out: &mut ReceiverMap,
) -> usize {
    let Some(name_tok) = toks.get(i + 1).filter(|t| t.kind == TokKind::Ident) else {
        return i + 1;
    };
    let sname = txt(src, name_tok).to_owned();
    let mut k = i + 2;
    if toks.get(k).is_some_and(|t| t.kind == TokKind::Punct(b'<')) {
        return i + 2;
    }
    match toks.get(k).map(|t| t.kind) {
        Some(TokKind::Punct(b'{')) => {
            let rb = find_match(toks, k, b'{', b'}');
            let parts = split_top_commas(&toks[k + 1..rb]);
            if parts.len() == 1 {
                let (is_pub_field, ft) = strip_field_leading(src, parts[0]);
                if ft.len() >= 3
                    && ft[0].kind == TokKind::Ident
                    && ft[1].kind == TokKind::Punct(b':')
                    && let Some((elem_ty_raw, array_len)) = parse_field_type(src, &ft[2..], aliases)
                {
                    out.entry(sname).or_default().push(SingleFieldStruct {
                        file_idx,
                        mod_path: mstack.to_vec(),
                        field_access: txt(src, &ft[0]).to_owned(),
                        elem_ty_raw,
                        array_len,
                        is_pub_field,
                    });
                }
            }
            rb + 1
        }
        Some(TokKind::Punct(b'(')) => {
            let rp = find_match(toks, k, b'(', b')');
            k = rp + 1;
            if toks.get(k).is_some_and(|t| t.kind == TokKind::Punct(b';')) {
                let parts = split_top_commas(&toks[i + 3..rp]);
                if parts.len() == 1 {
                    let (is_pub_field, ft) = strip_field_leading(src, parts[0]);
                    if let Some((elem_ty_raw, array_len)) = parse_field_type(src, ft, aliases) {
                        out.entry(sname).or_default().push(SingleFieldStruct {
                            file_idx,
                            mod_path: mstack.to_vec(),
                            field_access: "0".to_owned(),
                            elem_ty_raw,
                            array_len,
                            is_pub_field,
                        });
                    }
                }
                k + 1
            } else {
                k
            }
        }
        _ => i + 2,
    }
}

/// Scans `tree` for non-generic single-field primitive/array structs usable as `&Self`/`&mut Self`.
#[must_use]
pub fn collect_crate_receivers(tree: &CrateTree, aliases: &TypeAliasMap) -> ReceiverMap {
    let mut out = ReceiverMap::new();
    for (file_idx, entry) in tree.files.iter().enumerate() {
        let src = &entry.source;
        let toks = tokenize_rust(src);
        let (mut mstack, mut is_mod_brace) = (Vec::<String>::new(), Vec::<bool>::new());
        let mut i = 0usize;
        while i < toks.len() {
            let t = &toks[i];
            if t.kind == TokKind::Punct(b'#') {
                let inner = toks
                    .get(i + 1)
                    .is_some_and(|x| x.kind == TokKind::Punct(b'!'));
                let lb = i + 1 + usize::from(inner);
                i = if toks.get(lb).is_some_and(|x| x.kind == TokKind::Punct(b'[')) {
                    find_match(&toks, lb, b'[', b']') + 1
                } else {
                    i + 1
                };
                continue;
            }
            if t.kind == TokKind::Punct(b'}') {
                if is_mod_brace.pop() == Some(true) {
                    mstack.pop();
                }
                i += 1;
                continue;
            }
            if t.kind == TokKind::Punct(b'{') {
                i = find_match(&toks, i, b'{', b'}') + 1;
                continue;
            }
            if t.kind == TokKind::Ident && txt(src, t) == "mod" {
                if toks.get(i + 1).is_some_and(|x| x.kind == TokKind::Ident)
                    && toks
                        .get(i + 2)
                        .is_some_and(|x| x.kind == TokKind::Punct(b'{'))
                {
                    mstack.push(txt(src, &toks[i + 1]).to_owned());
                    is_mod_brace.push(true);
                    i += 3;
                    continue;
                }
            } else if t.kind == TokKind::Ident && txt(src, t) == "struct" {
                i = parse_struct_decl(file_idx, &mstack, src, &toks, i, aliases, &mut out);
                continue;
            }
            i += 1;
        }
    }
    out
}

fn resolve_receiver<'a>(
    tree: &'a CrateTree,
    df_file: usize,
    df_mod: &[String],
    sp_ty: &str,
) -> Option<(bool, &'a SingleFieldStruct)> {
    let (is_mut, target) = strip_ref_ty(sp_ty)?;
    if target.contains(['<', '[', '(', '*', '&']) {
        return None;
    }
    let short = target.trim().rsplit("::").next().unwrap_or(target.trim());
    let cands = tree.receivers.get(short)?;
    let visible: Vec<&SingleFieldStruct> = cands
        .iter()
        .filter(|s| s.is_pub_field || s.file_idx == df_file || df_mod.starts_with(&s.mod_path))
        .collect();
    if visible.len() == 1 {
        Some((is_mut, visible[0]))
    } else {
        let same_file: Vec<&SingleFieldStruct> = visible
            .into_iter()
            .filter(|s| s.file_idx == df_file)
            .collect();
        (same_file.len() == 1).then(|| (is_mut, same_file[0]))
    }
}

/// Checks whether a `&Self`/`&mut Self` parameter matches lowered buffer `b`.
#[must_use]
pub(crate) fn matches_buf_receiver(
    tree: &CrateTree,
    df: &DiscoveredFn,
    sp_ty: &str,
    b: &BufDecl,
) -> bool {
    let Some((is_mut, s)) = resolve_receiver(tree, df.file_idx, &df.mod_path, sp_ty) else {
        return false;
    };
    let want_mut = matches!(b.access, BufAccess::MutNoAlias);
    if is_mut != want_mut {
        return false;
    }
    let len_ok = match s.array_len {
        None => want_mut && b.static_len == Some(1),
        Some(n) => b.static_len == Some(n),
    };
    len_ok && resolve_non_char_ty(&tree.type_aliases, b.elem_ty, &s.elem_ty_raw).is_some()
}

/// Builds `(bridge_param_ty, call_arg_expr)` when `self` bridges to buffer `b`.
#[must_use]
pub(crate) fn bridge_buf_receiver(
    tree: &CrateTree,
    df: &DiscoveredFn,
    sp_ty: &str,
    b: &BufDecl,
) -> Option<(String, String)> {
    let (is_mut, s) = resolve_receiver(tree, df.file_idx, &df.mod_path, sp_ty)?;
    let want_mut = matches!(b.access, BufAccess::MutNoAlias);
    if is_mut != want_mut {
        return None;
    }
    let len_ok = match s.array_len {
        None => want_mut && b.static_len == Some(1),
        Some(n) => b.static_len == Some(n),
    };
    if !len_ok {
        return None;
    }
    let prim = resolve_non_char_ty(&tree.type_aliases, b.elem_ty, &s.elem_ty_raw)?;
    let bp_ty = if is_mut {
        format!("&mut [{prim}]")
    } else {
        format!("&[{prim}]")
    };
    let carg = if s.array_len.is_some() {
        if is_mut {
            format!("&mut self.{}[..]", s.field_access)
        } else {
            format!("&self.{}[..]", s.field_access)
        }
    } else {
        format!("::core::slice::from_mut(&mut self.{})", s.field_access)
    };
    Some((bp_ty, carg))
}

/// Checks whether a `&Self` parameter matches lowered scalar `elem`.
#[must_use]
pub(crate) fn matches_scalar_receiver(
    tree: &CrateTree,
    df: &DiscoveredFn,
    sp_ty: &str,
    elem: ElemTy,
) -> bool {
    let Some((false, s)) = resolve_receiver(tree, df.file_idx, &df.mod_path, sp_ty) else {
        return false;
    };
    s.array_len.is_none() && resolve_rust_ty(&tree.type_aliases, elem, &s.elem_ty_raw).is_some()
}

/// Builds `(bridge_param_ty, call_arg_expr)` when `&self` bridges to scalar `elem`.
#[must_use]
pub(crate) fn bridge_scalar_receiver(
    tree: &CrateTree,
    df: &DiscoveredFn,
    sp_ty: &str,
    elem: ElemTy,
) -> Option<(String, String)> {
    let (false, s) = resolve_receiver(tree, df.file_idx, &df.mod_path, sp_ty)? else {
        return None;
    };
    if s.array_len.is_some() {
        return None;
    }
    let prim = resolve_rust_ty(&tree.type_aliases, elem, &s.elem_ty_raw)?;
    Some((prim, format!("self.{}", s.field_access)))
}
