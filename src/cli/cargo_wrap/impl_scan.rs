//! Non-macro, non-generic `impl` block discovery and MIR symbol matching for `zero cargo`.

use crate::ir::{BufAccess, ElemTy, Function};

use super::bridge::strip_ref_ty;
use super::discover::{CrateTree, DiscoveredFn, DiscoveredParam};
use super::lex::{ItemAttrs, Tok, TokKind, find_match, parse_params, txt};
use super::receiver::{matches_buf_receiver, matches_scalar_receiver};
use super::struct_receiver::match_multi_struct_params;
use super::type_alias::{
    TypeAliasMap, elem_matches_rust, is_imm_str_ref, resolve_non_char_ty, resolve_rust_ty,
};

pub(crate) fn is_lifetime_tok(src: &str, t: &Tok) -> bool {
    t.kind == TokKind::Ident && {
        let w = txt(src, t);
        w.starts_with('\'') && w.len() >= 2 && !w.ends_with('\'')
    }
}

pub(crate) fn find_angle_end(toks: &[Tok], open_idx: usize) -> usize {
    let mut da = 0isize;
    for (k, t) in toks.iter().enumerate().skip(open_idx) {
        match t.kind {
            TokKind::Punct(b'<') => da += 1,
            TokKind::Punct(b'>') if k == 0 || toks[k - 1].kind != TokKind::Punct(b'-') => {
                da -= 1;
                if da <= 0 {
                    return k;
                }
            }
            _ => {}
        }
    }
    open_idx
}

fn is_lifetime_bound_item(src: &str, item: &[Tok]) -> bool {
    let Some(first) = item.first() else {
        return false;
    };
    if !is_lifetime_tok(src, first) {
        return false;
    }
    if item.len() == 1 {
        return true;
    }
    if item[1].kind != TokKind::Punct(b':') {
        return false;
    }
    let mut expect_lt = true;
    for t in &item[2..] {
        if expect_lt {
            if !is_lifetime_tok(src, t) {
                return false;
            }
        } else if t.kind != TokKind::Punct(b'+') {
            return false;
        }
        expect_lt = !expect_lt;
    }
    true
}

pub(crate) fn is_lifetime_only_list(src: &str, slice: &[Tok]) -> bool {
    if slice.is_empty() {
        return true;
    }
    let mut start = 0usize;
    for (idx, t) in slice.iter().enumerate() {
        if t.kind == TokKind::Punct(b',') {
            if !is_lifetime_bound_item(src, &slice[start..idx]) {
                return false;
            }
            start = idx + 1;
        }
    }
    start == slice.len() || is_lifetime_bound_item(src, &slice[start..])
}

/// Concrete `impl` block context active while scanning source tokens.
#[derive(Clone, Debug)]
pub(crate) struct ImplContext {
    pub(crate) self_ty: String,
    pub(crate) start_line: usize,
    pub(crate) end_line: usize,
}

/// Computes sorted 0-based byte offsets where each 1-based source line begins.
pub(crate) fn compute_line_starts(src: &str) -> Vec<usize> {
    let mut starts = vec![0];
    for (i, b) in src.bytes().enumerate() {
        if b == b'\n' {
            starts.push(i + 1);
        }
    }
    starts
}

/// Converts a byte offset into a 1-based line number using `line_starts`.
pub(crate) fn line_of_offset(line_starts: &[usize], offset: usize) -> usize {
    match line_starts.binary_search(&offset) {
        Ok(idx) => idx + 1,
        Err(idx) => idx,
    }
}

/// Replaces standalone `Self` type identifier tokens with `self_ty`.
pub(crate) fn substitute_self_ty(ty: &str, self_ty: &str) -> String {
    if !ty.contains("Self") {
        return ty.to_owned();
    }
    let bytes = ty.as_bytes();
    let mut out = String::with_capacity(ty.len() + self_ty.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"Self") {
            let prev_ok = i == 0 || (!bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_');
            let next_ok = i + 4 >= bytes.len()
                || (!bytes[i + 4].is_ascii_alphanumeric()
                    && bytes[i + 4] != b'_'
                    && !bytes[i + 4..].starts_with(b"::"));
            if prev_ok && next_ok {
                out.push_str(self_ty);
                i += 4;
                continue;
            }
        }
        let ch = ty[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Parses an explicit `self` / `&self` / `&mut self` receiver when inside an `impl` block.
pub(crate) fn try_parse_self_receiver(
    src: &str,
    part: &[Tok],
    self_ty: &str,
) -> Option<DiscoveredParam> {
    let is_lt = |t: &Tok| t.kind == TokKind::Ident && txt(src, t).starts_with('\'');
    let is_amp = |t: &Tok| t.kind == TokKind::Punct(b'&');
    let is_kw = |t: &Tok, kw: &str| t.kind == TokKind::Ident && txt(src, t) == kw;
    let mk = |mut_kw_span, ty| DiscoveredParam {
        name: "self".to_owned(),
        ty,
        mut_kw_span,
    };
    match part {
        [s] if is_kw(s, "self") => Some(mk(None, self_ty.to_owned())),
        [m, s] if is_kw(m, "mut") && is_kw(s, "self") => {
            Some(mk(Some((m.start, m.end)), self_ty.to_owned()))
        }
        [a, s] if is_amp(a) && is_kw(s, "self") => Some(mk(None, format!("&{self_ty}"))),
        [a, lt, s] if is_amp(a) && is_lt(lt) && is_kw(s, "self") => {
            Some(mk(None, format!("&{self_ty}")))
        }
        [a, m, s] if is_amp(a) && is_kw(m, "mut") && is_kw(s, "self") => {
            Some(mk(None, format!("&mut {self_ty}")))
        }
        [a, lt, m, s] if is_amp(a) && is_lt(lt) && is_kw(m, "mut") && is_kw(s, "self") => {
            Some(mk(None, format!("&mut {self_ty}")))
        }
        _ => None,
    }
}

/// Attempts to parse a non-generic, concrete `impl` header starting at `toks[impl_idx] == "impl"`.
/// Returns `Some((ImplContext, brace_tok_idx))` when eligible; `None` means skip the block.
pub(crate) fn try_parse_impl_block(
    src: &str,
    toks: &[Tok],
    impl_idx: usize,
    line_starts: &[usize],
) -> Option<(ImplContext, usize)> {
    let mut cur = impl_idx + 1;
    if toks
        .get(cur)
        .is_some_and(|t| t.kind == TokKind::Punct(b'<'))
    {
        return None;
    }
    let (mut dp, mut db, mut da) = (0isize, 0isize, 0isize);
    let mut brace_idx = None;
    while cur < toks.len() {
        let t = &toks[cur];
        match t.kind {
            TokKind::Punct(b'(') => dp += 1,
            TokKind::Punct(b')') => dp -= 1,
            TokKind::Punct(b'[') => db += 1,
            TokKind::Punct(b']') => db -= 1,
            TokKind::Punct(b'<') => da += 1,
            TokKind::Punct(b'>') if cur > 0 && toks[cur - 1].kind != TokKind::Punct(b'-') => {
                da = (da - 1).max(0);
            }
            TokKind::Punct(b'{') if dp == 0 && db == 0 && da == 0 => {
                brace_idx = Some(cur);
                break;
            }
            TokKind::Punct(b';') if dp == 0 && db == 0 && da == 0 => return None,
            _ => {}
        }
        cur += 1;
    }
    let lbrace = brace_idx?;
    let rbrace = find_match(toks, lbrace, b'{', b'}');
    let hdr = &toks[impl_idx + 1..lbrace];
    if hdr.is_empty() {
        return None;
    }

    let (mut hp, mut hb, mut ha, mut for_pos) = (0isize, 0isize, 0isize, None);
    for (k, t) in hdr.iter().enumerate() {
        match t.kind {
            TokKind::Punct(b'(') => hp += 1,
            TokKind::Punct(b')') => hp -= 1,
            TokKind::Punct(b'[') => hb += 1,
            TokKind::Punct(b']') => hb -= 1,
            TokKind::Punct(b'<') => ha += 1,
            TokKind::Punct(b'>') if k > 0 && hdr[k - 1].kind != TokKind::Punct(b'-') => {
                ha = (ha - 1).max(0);
            }
            TokKind::Ident if hp == 0 && hb == 0 && ha == 0 => {
                let w = txt(src, t);
                if w == "where" || w == "dyn" || w == "impl" || w == "const" {
                    return None;
                }
                if w == "for" {
                    if for_pos.is_some() {
                        return None;
                    }
                    for_pos = Some(k);
                }
            }
            TokKind::Punct(b'!') if hp == 0 && hb == 0 && ha == 0 => return None,
            _ => {}
        }
    }

    let self_toks = match for_pos {
        Some(fp) => &hdr[fp + 1..],
        None => hdr,
    };
    if self_toks.is_empty()
        || self_toks
            .iter()
            .any(|t| matches!(t.kind, TokKind::Punct(b'<') | TokKind::Punct(b'>')))
    {
        return None;
    }
    let self_ty = src[self_toks[0].start..self_toks[self_toks.len() - 1].end]
        .trim()
        .to_owned();
    if self_ty.is_empty() {
        return None;
    }
    let start_line = line_of_offset(line_starts, toks[impl_idx].start);
    let end_line = line_of_offset(line_starts, toks[rbrace].end.saturating_sub(1));
    Some((
        ImplContext {
            self_ty,
            start_line,
            end_line,
        },
        lbrace,
    ))
}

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

/// Parses a `fn` item starting at `toks[i] == "fn"`, returning `(next_tok_idx, Option<DiscoveredFn>)`.
pub(crate) fn parse_fn_item(
    file_idx: usize,
    src: &str,
    toks: &[Tok],
    i: usize,
    item_insert_pos: usize,
    mstack: &[String],
    cur_impl: Option<&ImplContext>,
    attrs: &ItemAttrs,
    quals: &[bool; 4],
    vis_pub: [bool; 2],
) -> (usize, Option<DiscoveredFn>) {
    let fname = txt(src, &toks[i + 1]).to_owned();
    let (mut cur, mut has_gen) = (i + 2, false);
    if toks
        .get(cur)
        .is_some_and(|x| x.kind == TokKind::Punct(b'<'))
    {
        let gt = find_angle_end(toks, cur);
        if gt <= cur {
            return (cur, None);
        }
        if !is_lifetime_only_list(src, &toks[cur + 1..gt]) {
            has_gen = true;
        }
        cur = gt + 1;
    }
    if !toks
        .get(cur)
        .is_some_and(|x| x.kind == TokKind::Punct(b'('))
    {
        return (cur, None);
    }
    let rp = find_match(toks, cur, b'(', b')');
    let (mut k, mut r_st, mut r_ed, mut where_idx) = (rp + 1, None, None, None);
    if toks.get(k).is_some_and(|x| x.kind == TokKind::Punct(b'-'))
        && toks
            .get(k + 1)
            .is_some_and(|x| x.kind == TokKind::Punct(b'>'))
    {
        k += 2;
        if k < toks.len() {
            r_st = Some(toks[k].start);
        }
    }
    while k < toks.len() && !matches!(toks[k].kind, TokKind::Punct(b'{') | TokKind::Punct(b';')) {
        if toks[k].kind == TokKind::Ident && txt(src, &toks[k]) == "where" {
            if where_idx.is_none() {
                where_idx = Some(k);
            }
            if r_st.is_some() && r_ed.is_none() && k > 0 {
                r_ed = Some(toks[k - 1].end);
            }
        }
        k += 1;
    }
    if let Some(wk) = where_idx
        && !is_lifetime_only_list(src, &toks[wk + 1..k])
    {
        has_gen = true;
    }
    if !toks.get(k).is_some_and(|x| x.kind == TokKind::Punct(b'{')) {
        return (k + 1, None);
    }
    let bend = find_match(toks, k, b'{', b'}');
    if r_st.is_some() && r_ed.is_none() && k > 0 {
        r_ed = Some(toks[k - 1].end);
    }
    let raw_ret = match (r_st, r_ed) {
        (Some(s), Some(e)) if s <= e => src[s..e].trim(),
        _ => "()",
    };
    let self_ty = cur_impl.map(|c| c.self_ty.as_str());
    let ret_ty = match self_ty {
        Some(st_ty) => substitute_self_ty(raw_ret, st_ty),
        None => raw_ret.to_owned(),
    };
    let Some(params) = parse_params(src, toks, cur, rp, self_ty) else {
        return (bend + 1, None);
    };
    let eligible = !quals.iter().any(|&q| q)
        && !has_gen
        && !attrs.cfg_test
        && !attrs.is_test
        && !attrs.no_mangle;
    let qname = match (cur_impl, mstack.is_empty()) {
        (Some(ic), true) => format!("<impl@{}:{}>::{fname}", ic.self_ty, ic.start_line),
        (Some(ic), false) => format!(
            "{}::<impl@{}:{}>::{fname}",
            mstack.join("::"),
            ic.self_ty,
            ic.start_line
        ),
        (None, true) => fname.clone(),
        (None, false) => format!("{}::{fname}", mstack.join("::")),
    };
    (
        bend + 1,
        Some(DiscoveredFn {
            file_idx,
            mod_path: mstack.to_vec(),
            fn_name: fname,
            qualified_mir_name: qname,
            body_start: toks[k].start,
            body_end: toks[bend].end,
            params,
            ret_ty,
            eligible,
            is_pub: vis_pub[0],
            has_any_pub: vis_pub[1],
            has_inline_attr: attrs.has_inline,
            has_inline_never_attr: attrs.has_inline_never,
            is_extern_abi: quals[3],
            has_no_mangle_or_export: attrs.no_mangle,
            item_insert_pos,
            impl_self_ty: cur_impl.map(|c| c.self_ty.clone()),
            impl_line_range: cur_impl.map(|c| (c.start_line, c.end_line)),
        }),
    )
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
