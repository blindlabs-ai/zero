//! MIR symbol and ABI parameter matching against discovered functions for `zero cargo`.

use crate::ir::{BufAccess, ElemTy, Function};

use super::bridge::strip_ref_ty;
use super::discover::{CrateTree, DiscoveredFn};
use super::receiver::{matches_buf_receiver, matches_scalar_receiver};
use super::struct_receiver::match_multi_struct_params;
use super::type_alias::{
    TypeAliasMap, elem_matches_rust, is_imm_str_ref, resolve_non_char_ty, resolve_rust_ty,
};

fn parse_mir_impl_name(mir_name: &str) -> Option<(Vec<&str>, &str, usize, &str)> {
    let (prefix, after_at) = mir_name.split_once("<impl at ")?;
    let (loc_span, fn_name) = after_at.split_once(">::")?;
    if fn_name.is_empty() || fn_name.contains("::") || fn_name.contains('{') {
        return None;
    }
    let (rel_path, rest) = loc_span.split_once(':')?;
    let line_str = rest.split(':').next()?.trim();
    let line: usize = line_str.parse().ok()?;
    let mod_path: Vec<&str> = if prefix.is_empty() {
        Vec::new()
    } else {
        prefix.strip_suffix("::")?.split("::").collect()
    };
    Some((mod_path, rel_path, line, fn_name))
}

fn elem_compat(aliases: &TypeAliasMap, elem: ElemTy, rust_ty: &str) -> bool {
    resolve_rust_ty(aliases, elem, rust_ty).is_some()
        || (elem == ElemTy::U32
            && rust_ty
                .bytes()
                .filter(|b| !b.is_ascii_whitespace())
                .eq("char".bytes()))
}

pub(crate) fn params_abi_compatible(tree: &CrateTree, df: &DiscoveredFn, ir_fn: &Function) -> bool {
    let mut ir_idx = 0usize;
    for (sp_idx, sp) in df.params.iter().enumerate() {
        if let Some(consumed) = match_multi_struct_params(tree, df, sp_idx, sp, ir_fn, ir_idx) {
            ir_idx += consumed;
            continue;
        }
        let Some(ip) = ir_fn.params.get(ir_idx) else {
            return false;
        };
        if let Some(bid) = ip.buf {
            let Some(b) = ir_fn.bufs.get(usize::from(bid)) else {
                return false;
            };
            if matches_buf_receiver(tree, df, &sp.ty, b) {
                ir_idx += 1;
                continue;
            }
            let want_mut = matches!(b.access, BufAccess::MutNoAlias);
            if !want_mut && b.elem_ty == ElemTy::U8 && is_imm_str_ref(&tree.type_aliases, &sp.ty) {
                ir_idx += 1;
                continue;
            }
            let Some((is_mut, body)) = strip_ref_ty(&sp.ty) else {
                return false;
            };
            if is_mut != want_mut {
                return false;
            }
            let Some(inner) = body.strip_prefix('[').and_then(|r| r.strip_suffix(']')) else {
                return false;
            };
            let elem_s = inner.split(';').next().unwrap_or(inner).trim();
            if resolve_non_char_ty(&tree.type_aliases, b.elem_ty, elem_s).is_none()
                && !elem_matches_rust(b.elem_ty, elem_s)
            {
                return false;
            }
        } else if matches_scalar_receiver(tree, df, &sp.ty, ip.ty) {
            ir_idx += 1;
            continue;
        } else if !elem_compat(&tree.type_aliases, ip.ty, &sp.ty) {
            let Some((false, inner)) = strip_ref_ty(&sp.ty) else {
                return false;
            };
            if !elem_compat(&tree.type_aliases, ip.ty, inner) {
                return false;
            }
        }
        ir_idx += 1;
    }
    ir_idx == ir_fn.params.len()
}

/// Matches a MIR `<impl at path:line:col: ...>::method` symbol uniquely against `tree`.
pub(crate) fn match_impl_mir_fn(
    tree: &CrateTree,
    mir_name: &str,
    ir_fn: &Function,
) -> Option<usize> {
    let (mod_path, rel_path, line, fn_name) = parse_mir_impl_name(mir_name)?;
    let matches: Vec<usize> = tree
        .fns
        .iter()
        .enumerate()
        .filter(|(_, d)| {
            let Some((lo, hi)) = d.impl_line_range else {
                return false;
            };
            d.fn_name == fn_name
                && line >= lo
                && line <= hi
                && d.mod_path.len() == mod_path.len()
                && d.mod_path
                    .iter()
                    .map(String::as_str)
                    .eq(mod_path.iter().copied())
                && tree.files[d.file_idx]
                    .orig_path
                    .ends_with(std::path::Path::new(rel_path))
                && params_abi_compatible(tree, d, ir_fn)
        })
        .map(|(i, _)| i)
        .collect();
    if matches.len() == 1 {
        Some(matches[0])
    } else {
        None
    }
}
