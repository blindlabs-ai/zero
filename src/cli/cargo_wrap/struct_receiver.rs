//! Multi-field crate-local primitive/array `&Self` and `&mut Self` receiver bridging.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::ir::{BufAccess, ElemTy, Function, Op};

use super::discover::{CrateTree, DiscoveredFn, DiscoveredParam};
use super::lex::{Tok, TokKind, tokenize_rust, txt};
use super::receiver::{resolve_visible_struct, scan_struct_fields_map};
use super::type_alias::{
    TypeAliasMap, resolve_non_char_ty, resolve_prim_name, resolve_rust_ty, strip_ws,
};

const MAX_MULTI_FIELDS: usize = 32;

/// One primitive scalar or fixed primitive array field of a crate-local struct.
#[derive(Clone, Debug)]
pub struct StructFieldInfo {
    pub field_access: String,
    pub elem_ty_raw: String,
    pub array_len: Option<usize>,
    pub is_pub_field: bool,
}

/// Metadata for a crate-local multi-field struct with scalar and fixed-array fields.
#[derive(Clone, Debug)]
pub struct MultiFieldStruct {
    pub file_idx: usize,
    pub mod_path: Vec<String>,
    pub fields: Vec<StructFieldInfo>,
}

/// Map from struct name to multi-field primitive/array definitions in the crate.
pub type MultiReceiverMap = BTreeMap<String, Vec<MultiFieldStruct>>;

/// One matched field binding produced when projecting a multi-field struct parameter.
#[derive(Clone, Debug)]
pub(crate) struct MultiFieldBinding {
    pub(crate) bp_name: String,
    pub(crate) bp_ty: String,
    pub(crate) carg: String,
    pub(crate) buf_id: Option<u8>,
    pub(crate) scalar_ty: Option<(ElemTy, bool, String)>,
    pub(crate) read_only_mut_buf: bool,
}

/// Scans `tree` for non-generic multi-field primitive/array structs usable as `&Self`/`&mut Self`.
#[must_use]
pub fn collect_multi_receivers(tree: &CrateTree, aliases: &TypeAliasMap) -> MultiReceiverMap {
    scan_struct_fields_map(
        tree,
        aliases,
        2,
        MAX_MULTI_FIELDS,
        true,
        |file_idx, mod_path, raw_fields| MultiFieldStruct {
            file_idx,
            mod_path,
            fields: raw_fields
                .into_iter()
                .map(|f| StructFieldInfo {
                    field_access: f.access,
                    elem_ty_raw: f.elem_ty_raw,
                    array_len: f.array_len,
                    is_pub_field: f.is_pub_field,
                })
                .collect(),
        },
    )
}

fn resolve_multi_struct<'a>(
    tree: &'a CrateTree,
    df_file: usize,
    df_mod: &[String],
    sp_ty: &str,
) -> Option<(bool, &'a MultiFieldStruct)> {
    resolve_visible_struct(&tree.multi_receivers, df_file, df_mod, sp_ty, |s| {
        (
            s.file_idx,
            &s.mod_path,
            s.fields.iter().all(|f| f.is_pub_field),
        )
    })
}

/// Returns `true` if `func` contains any buffer-mutating or opaque host-effect op targeting `bid`.
#[must_use]
pub fn func_stores_to_buf(func: &Function, bid: u8) -> bool {
    func.nodes.iter().any(|n| {
        matches!(
            n.op,
            Op::Store { buf, .. }
                | Op::Init { buf, .. }
                | Op::Free { buf, .. }
                | Op::Alloc { buf, .. }
                if buf == bid
        ) || matches!(n.op, Op::HostEffect { .. })
    })
}

fn match_field_access_tokens(src: &str, toks: &[Tok], pos: usize, access: &str) -> Option<usize> {
    if access.bytes().all(|b| b.is_ascii_digit()) {
        let mut end = pos;
        let mut digits = String::new();
        while end < toks.len()
            && let TokKind::Punct(b) = toks[end].kind
            && b.is_ascii_digit()
        {
            digits.push(b as char);
            end += 1;
        }
        (digits == access).then_some(end)
    } else {
        toks.get(pos)
            .filter(|t| t.kind == TokKind::Ident && txt(src, t) == access)
            .map(|_| pos + 1)
    }
}

fn is_mut_borrow_before(src: &str, toks: &[Tok], pos: usize) -> bool {
    pos >= 2
        && toks[pos - 2].kind == TokKind::Punct(b'&')
        && toks[pos - 1].kind == TokKind::Ident
        && txt(src, &toks[pos - 1]) == "mut"
}

fn is_assign_op_at(toks: &[Tok], pos: usize) -> bool {
    let Some(t0) = toks.get(pos) else {
        return false;
    };
    match t0.kind {
        TokKind::Punct(b'=') => !matches!(
            toks.get(pos + 1).map(|t| t.kind),
            Some(TokKind::Punct(b'=') | TokKind::Punct(b'>'))
        ),
        TokKind::Punct(b'+' | b'-' | b'*' | b'/' | b'%' | b'&' | b'|' | b'^') => {
            matches!(
                toks.get(pos + 1).map(|t| t.kind),
                Some(TokKind::Punct(b'='))
            )
        }
        TokKind::Punct(b'<') => {
            matches!(
                toks.get(pos + 1).map(|t| t.kind),
                Some(TokKind::Punct(b'<'))
            ) && matches!(
                toks.get(pos + 2).map(|t| t.kind),
                Some(TokKind::Punct(b'='))
            )
        }
        TokKind::Punct(b'>') => {
            matches!(
                toks.get(pos + 1).map(|t| t.kind),
                Some(TokKind::Punct(b'>'))
            ) && matches!(
                toks.get(pos + 2).map(|t| t.kind),
                Some(TokKind::Punct(b'='))
            )
        }
        _ => false,
    }
}

/// Checks whether a `&mut` struct method might mutate any scalar field (whose C-ABI param is by-value).
fn body_may_mutate_scalar_field(
    tree: &CrateTree,
    df: &DiscoveredFn,
    base: &str,
    s: &MultiFieldStruct,
) -> bool {
    if !s.fields.iter().any(|f| f.array_len.is_none()) {
        return false;
    }
    let body = &tree.files[df.file_idx].source[df.body_start..df.body_end];
    let toks = tokenize_rust(body);
    let mut i = 0usize;
    while i < toks.len() {
        if toks[i].kind == TokKind::Ident && txt(body, &toks[i]) == base {
            if !toks
                .get(i + 1)
                .is_some_and(|t| t.kind == TokKind::Punct(b'.'))
            {
                return true;
            }
            let Some(matched) = s.fields.iter().find_map(|f| {
                match_field_access_tokens(body, &toks, i + 2, &f.field_access).map(|end| (f, end))
            }) else {
                return true;
            };
            let (field, end_pos) = matched;
            if toks
                .get(end_pos)
                .is_some_and(|t| t.kind == TokKind::Punct(b'('))
            {
                return true;
            }
            if field.array_len.is_none()
                && (is_mut_borrow_before(body, &toks, i) || is_assign_op_at(&toks, end_pos))
            {
                return true;
            }
            i = end_pos;
            continue;
        }
        i += 1;
    }
    false
}

fn parse_field_param_idx(name: &str, sp_name: &str, sp_idx: usize) -> Option<usize> {
    let arg_fallback = format!("arg_{}", sp_idx + 1);
    let rest = name
        .strip_prefix(sp_name)
        .or_else(|| name.strip_prefix(&arg_fallback))?
        .strip_prefix('.')?;
    rest.parse::<usize>().ok()
}

/// Resolves and bridges a multi-field struct reference parameter to its lowered IR field params.
pub(crate) fn bridge_multi_struct_params(
    tree: &CrateTree,
    df: &DiscoveredFn,
    sp_idx: usize,
    sp: &DiscoveredParam,
    ir_fn: &Function,
    ir_idx: usize,
) -> Option<(usize, Vec<MultiFieldBinding>)> {
    let (is_mut, s) = resolve_multi_struct(tree, df.file_idx, &df.mod_path, &sp.ty)?;
    if is_mut {
        for f in &s.fields {
            if resolve_prim_name(&tree.type_aliases, &f.elem_ty_raw).as_deref() == Some("char") {
                return None;
            }
        }
        if body_may_mutate_scalar_field(tree, df, &sp.name, s) {
            return None;
        }
    }
    let mut bindings = Vec::new();
    let mut prev_fidx: Option<usize> = None;
    let mut cur = ir_idx;
    while let Some(ip) = ir_fn.params.get(cur) {
        let Some(fidx) = parse_field_param_idx(&ip.name, &sp.name, sp_idx) else {
            break;
        };
        if prev_fidx.is_some_and(|p| fidx <= p) || fidx >= s.fields.len() {
            return None;
        }
        prev_fidx = Some(fidx);
        let f = &s.fields[fidx];
        let bp_name = format!("__zw_p{sp_idx}_f{fidx}");
        if let Some(n) = f.array_len {
            let bid = ip.buf?;
            let b = ir_fn.bufs.get(usize::from(bid))?;
            if b.static_len != Some(n) {
                return None;
            }
            if !is_mut && func_stores_to_buf(ir_fn, bid) {
                return None;
            }
            let prim = resolve_non_char_ty(&tree.type_aliases, b.elem_ty, &f.elem_ty_raw)?;
            let (bp_ty, carg) = if is_mut {
                (
                    format!("&mut [{prim}]"),
                    format!("&mut {}.{}[..]", sp.name, f.field_access),
                )
            } else {
                (
                    format!("&[{prim}]"),
                    format!("&{}.{}[..]", sp.name, f.field_access),
                )
            };
            bindings.push(MultiFieldBinding {
                bp_name,
                bp_ty,
                carg,
                buf_id: Some(bid),
                scalar_ty: None,
                read_only_mut_buf: !is_mut && matches!(b.access, BufAccess::MutNoAlias),
            });
        } else {
            if ip.buf.is_some() {
                return None;
            }
            let prim = if is_mut {
                resolve_non_char_ty(&tree.type_aliases, ip.ty, &f.elem_ty_raw)?
            } else {
                resolve_rust_ty(&tree.type_aliases, ip.ty, &f.elem_ty_raw)?
            };
            let clean = strip_ws(&prim);
            let is_char = ip.ty == ElemTy::U32 && clean == "char";
            let carg = format!("{}.{}", sp.name, f.field_access);
            bindings.push(MultiFieldBinding {
                bp_name,
                bp_ty: prim,
                carg,
                buf_id: None,
                scalar_ty: Some((ip.ty, is_char, clean)),
                read_only_mut_buf: false,
            });
        }
        cur += 1;
    }
    (!bindings.is_empty()).then_some((cur - ir_idx, bindings))
}

/// Checks ABI compatibility for a multi-field struct reference parameter.
#[must_use]
pub(crate) fn match_multi_struct_params(
    tree: &CrateTree,
    df: &DiscoveredFn,
    sp_idx: usize,
    sp: &DiscoveredParam,
    ir_fn: &Function,
    ir_idx: usize,
) -> Option<usize> {
    bridge_multi_struct_params(tree, df, sp_idx, sp, ir_fn, ir_idx).map(|(n, _)| n)
}
