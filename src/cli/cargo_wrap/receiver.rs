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

/// Parsed field metadata shared by single-field and multi-field struct scanners.
pub(super) struct ParsedStructField {
    pub(super) access: String,
    pub(super) elem_ty_raw: String,
    pub(super) array_len: Option<usize>,
    pub(super) is_pub_field: bool,
}

pub(super) fn split_top_commas<'a>(toks: &'a [Tok]) -> Vec<&'a [Tok]> {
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

pub(super) fn strip_field_leading<'a>(src: &str, mut toks: &'a [Tok]) -> (bool, &'a [Tok]) {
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

pub(super) fn parse_field_type(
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

fn parse_struct_fields_decl(
    src: &str,
    toks: &[Tok],
    i: usize,
    aliases: &TypeAliasMap,
    min_fields: usize,
    max_fields: usize,
    reject_char_arr: bool,
) -> (usize, Option<(String, Vec<ParsedStructField>)>) {
    let Some(name_tok) = toks.get(i + 1).filter(|t| t.kind == TokKind::Ident) else {
        return (i + 1, None);
    };
    let sname = txt(src, name_tok).to_owned();
    let mut k = i + 2;
    if toks.get(k).is_some_and(|t| t.kind == TokKind::Punct(b'<')) {
        return (i + 2, None);
    }
    let mut fields = Vec::new();
    let (parts, next_i) = match toks.get(k).map(|t| t.kind) {
        Some(TokKind::Punct(b'{')) => {
            let rb = find_match(toks, k, b'{', b'}');
            (Some((split_top_commas(&toks[k + 1..rb]), true)), rb + 1)
        }
        Some(TokKind::Punct(b'(')) => {
            let rp = find_match(toks, k, b'(', b')');
            k = rp + 1;
            if toks.get(k).is_some_and(|t| t.kind == TokKind::Punct(b';')) {
                (Some((split_top_commas(&toks[i + 3..rp]), false)), k + 1)
            } else {
                (None, k)
            }
        }
        _ => (None, i + 2),
    };
    if let Some((parts, braced)) = parts
        && (min_fields..=max_fields).contains(&parts.len())
    {
        for (idx, part) in parts.iter().enumerate() {
            let (is_pub_field, ft) = strip_field_leading(src, part);
            let (access, ty_toks) = if braced {
                if ft.len() < 3
                    || ft[0].kind != TokKind::Ident
                    || ft[1].kind != TokKind::Punct(b':')
                {
                    fields.clear();
                    break;
                }
                (txt(src, &ft[0]).to_owned(), &ft[2..])
            } else {
                (idx.to_string(), ft)
            };
            let Some((elem_ty_raw, array_len)) = parse_field_type(src, ty_toks, aliases) else {
                fields.clear();
                break;
            };
            if reject_char_arr
                && array_len.is_some()
                && resolve_prim_name(aliases, &elem_ty_raw).as_deref() == Some("char")
            {
                fields.clear();
                break;
            }
            fields.push(ParsedStructField {
                access,
                elem_ty_raw,
                array_len,
                is_pub_field,
            });
        }
    }
    let parsed = (!fields.is_empty()).then_some((sname, fields));
    (next_i, parsed)
}

/// Walks every non-generic `struct` item across `tree`, calling `on_struct` at each `struct` token.
pub(super) fn scan_crate_structs(
    tree: &CrateTree,
    on_struct: &mut dyn FnMut(usize, &[String], &str, &[Tok], usize) -> usize,
) {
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
                i = on_struct(file_idx, &mstack, src, &toks, i);
                continue;
            }
            i += 1;
        }
    }
}

/// Scans `tree` for struct declarations matching `(min_fields..=max_fields)` and collects them into `BTreeMap`.
pub(super) fn scan_struct_fields_map<T>(
    tree: &CrateTree,
    aliases: &TypeAliasMap,
    min_fields: usize,
    max_fields: usize,
    reject_char_arr: bool,
    mut build: impl FnMut(usize, Vec<String>, Vec<ParsedStructField>) -> T,
) -> BTreeMap<String, Vec<T>> {
    let mut out: BTreeMap<String, Vec<T>> = BTreeMap::new();
    scan_crate_structs(tree, &mut |file_idx, mstack, src, toks, i| {
        let (next_i, parsed) = parse_struct_fields_decl(
            src,
            toks,
            i,
            aliases,
            min_fields,
            max_fields,
            reject_char_arr,
        );
        if let Some((sname, fields)) = parsed {
            out.entry(sname)
                .or_default()
                .push(build(file_idx, mstack.to_vec(), fields));
        }
        next_i
    });
    out
}

/// Scans `tree` for non-generic single-field primitive/array structs usable as `&Self`/`&mut Self`.
#[must_use]
pub fn collect_crate_receivers(tree: &CrateTree, aliases: &TypeAliasMap) -> ReceiverMap {
    scan_struct_fields_map(tree, aliases, 1, 1, false, |file_idx, mod_path, mut f| {
        let f0 = f.remove(0);
        SingleFieldStruct {
            file_idx,
            mod_path,
            field_access: f0.access,
            elem_ty_raw: f0.elem_ty_raw,
            array_len: f0.array_len,
            is_pub_field: f0.is_pub_field,
        }
    })
}

/// Resolves a uniquely visible crate-local struct reference `&T` / `&mut T` from `map`.
pub(super) fn resolve_visible_struct<'a, T>(
    map: &'a BTreeMap<String, Vec<T>>,
    df_file: usize,
    df_mod: &[String],
    sp_ty: &str,
    meta: fn(&T) -> (usize, &[String], bool),
) -> Option<(bool, &'a T)> {
    let (is_mut, target) = strip_ref_ty(sp_ty)?;
    if target.contains(['<', '[', '(', '*', '&']) {
        return None;
    }
    let short = target.trim().rsplit("::").next().unwrap_or(target.trim());
    let cands = map.get(short)?;
    let visible: Vec<&T> = cands
        .iter()
        .filter(|s| {
            let (s_file, s_mod, all_pub) = meta(s);
            all_pub || s_file == df_file || df_mod.starts_with(s_mod)
        })
        .collect();
    if visible.len() == 1 {
        Some((is_mut, visible[0]))
    } else {
        let same_file: Vec<&T> = visible
            .into_iter()
            .filter(|s| meta(s).0 == df_file)
            .collect();
        (same_file.len() == 1).then(|| (is_mut, same_file[0]))
    }
}

fn resolve_receiver<'a>(
    tree: &'a CrateTree,
    df_file: usize,
    df_mod: &[String],
    sp_ty: &str,
) -> Option<(bool, &'a SingleFieldStruct)> {
    resolve_visible_struct(&tree.receivers, df_file, df_mod, sp_ty, |s| {
        (s.file_idx, &s.mod_path, s.is_pub_field)
    })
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

/// Builds `(bridge_param_ty, call_arg_expr)` when a struct ref `base_expr` bridges to buffer `b`.
#[must_use]
pub(crate) fn bridge_buf_receiver(
    tree: &CrateTree,
    df: &DiscoveredFn,
    base_expr: &str,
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
            format!("&mut {base_expr}.{}[..]", s.field_access)
        } else {
            format!("&{base_expr}.{}[..]", s.field_access)
        }
    } else {
        format!(
            "::core::slice::from_mut(&mut {base_expr}.{})",
            s.field_access
        )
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

/// Builds `(bridge_param_ty, call_arg_expr)` when `&Self` / `&Struct` bridges to scalar `elem`.
#[must_use]
pub(crate) fn bridge_scalar_receiver(
    tree: &CrateTree,
    df: &DiscoveredFn,
    base_expr: &str,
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
    Some((prim, format!("{base_expr}.{}", s.field_access)))
}
