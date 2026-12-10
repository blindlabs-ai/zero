//! Lightweight Rust lexical scanner for `zero cargo` source discovery.

use super::discover::DiscoveredParam;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TokKind {
    Ident,
    Str,
    Punct(u8),
}

#[derive(Clone, Debug)]
pub(crate) struct Tok {
    pub(crate) kind: TokKind,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

pub(crate) fn is_ident_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_'
}

pub(crate) fn try_scan_raw_str(bytes: &[u8], start: usize) -> Option<usize> {
    let after_prefix = match bytes.get(start..) {
        Some([b'b' | b'c', b'r', rest @ ..]) => rest,
        Some([b'r', rest @ ..]) => rest,
        _ => return None,
    };
    let hashes = after_prefix.iter().take_while(|&&c| c == b'#').count();
    let body = after_prefix.get(hashes..)?.strip_prefix(b"\"")?;
    let body_offset = bytes.len() - body.len();
    let close_pos = if hashes == 0 {
        body.iter().position(|&c| c == b'"')
    } else {
        body.windows(1 + hashes)
            .position(|w| w[0] == b'"' && w[1..].iter().all(|&c| c == b'#'))
    };
    Some(match close_pos {
        Some(pos) => body_offset + pos + 1 + hashes,
        None => bytes.len(),
    })
}

pub(crate) fn scan_char_or_lt(b: &[u8], q: usize) -> usize {
    let n = b.len();
    if q + 1 >= n {
        return n;
    }
    if b[q + 1] == b'\\' {
        let mut i = (q + 3).min(n);
        while i < n && b[i] != b'\'' && !b[i].is_ascii_whitespace() {
            i += 1;
        }
        return if i < n && b[i] == b'\'' { i + 1 } else { i };
    }
    if q + 2 < n && b[q + 2] == b'\'' {
        return q + 3;
    }
    let mut i = q + 1;
    while i < n && (is_ident_start(b[i]) || b[i].is_ascii_digit()) {
        i += 1;
    }
    i
}

pub(crate) fn tokenize_rust(src: &str) -> Vec<Tok> {
    let b = src.as_bytes();
    let (n, mut i, mut out) = (b.len(), 0usize, Vec::with_capacity(src.len() / 4));
    while i < n {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < n && b[i] != b'\n' {
                i += 1;
            }
        } else if c == b'/' && b.get(i + 1) == Some(&b'*') {
            let mut d = 1usize;
            i += 2;
            while i + 1 < n && d > 0 {
                if b[i] == b'/' && b[i + 1] == b'*' {
                    d += 1;
                    i += 2;
                } else if b[i] == b'*' && b[i + 1] == b'/' {
                    d -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if d > 0 {
                i = n;
            }
        } else if let Some(end) = try_scan_raw_str(b, i) {
            out.push(Tok {
                kind: TokKind::Str,
                start: i,
                end,
            });
            i = end;
        } else if c == b'"' || ((c == b'b' || c == b'c') && b.get(i + 1) == Some(&b'"')) {
            let st = i;
            i += if c == b'"' { 1 } else { 2 };
            while i < n {
                if b[i] == b'\\' {
                    i = (i + 2).min(n);
                } else if b[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            out.push(Tok {
                kind: TokKind::Str,
                start: st,
                end: i,
            });
        } else if c == b'\'' || (c == b'b' && b.get(i + 1) == Some(&b'\'')) {
            let st = i;
            i = scan_char_or_lt(b, if c == b'\'' { i } else { i + 1 });
            out.push(Tok {
                kind: TokKind::Ident,
                start: st,
                end: i,
            });
        } else if is_ident_start(c) {
            let st = i;
            i += 1;
            while i < n && (is_ident_start(b[i]) || b[i].is_ascii_digit()) {
                i += 1;
            }
            out.push(Tok {
                kind: TokKind::Ident,
                start: st,
                end: i,
            });
        } else {
            out.push(Tok {
                kind: TokKind::Punct(c),
                start: i,
                end: i + 1,
            });
            i += 1;
        }
    }
    out
}

pub(crate) fn txt<'a>(src: &'a str, t: &Tok) -> &'a str {
    &src[t.start..t.end]
}

pub(crate) fn unquote_str(raw: &str) -> Option<String> {
    let s = raw.trim();
    if let Some(inner) = s.strip_prefix('"').and_then(|x| x.strip_suffix('"')) {
        return Some(inner.replace("\\\\", "\\").replace("\\\"", "\""));
    }
    let rest = s.strip_prefix('r')?;
    let h = rest.bytes().take_while(|&b| b == b'#').count();
    let body = rest[h..].strip_prefix('"')?;
    let end_pat = format!("\"{}", "#".repeat(h));
    body.strip_suffix(&end_pat).map(str::to_owned)
}

pub(crate) fn find_match(toks: &[Tok], open_idx: usize, open: u8, close: u8) -> usize {
    let mut depth = 0isize;
    for (k, t) in toks.iter().enumerate().skip(open_idx) {
        if t.kind == TokKind::Punct(open) {
            depth += 1;
        } else if t.kind == TokKind::Punct(close) {
            depth -= 1;
            if depth <= 0 {
                return k;
            }
        }
    }
    toks.len().saturating_sub(1)
}

#[derive(Default)]
pub(crate) struct ItemAttrs {
    pub(crate) cfg_test: bool,
    pub(crate) is_test: bool,
    pub(crate) no_mangle: bool,
    pub(crate) has_inline: bool,
    pub(crate) has_inline_never: bool,
    pub(crate) path_lit: Option<(usize, usize, String)>,
}

pub(crate) fn scan_attr(
    src: &str,
    toks: &[Tok],
    idx: usize,
    a: &mut ItemAttrs,
    forbid: &mut bool,
) -> usize {
    let inner = toks
        .get(idx + 1)
        .is_some_and(|t| t.kind == TokKind::Punct(b'!'));
    let lb = idx + 1 + usize::from(inner);
    if !toks.get(lb).is_some_and(|t| t.kind == TokKind::Punct(b'[')) {
        return idx + 1;
    }
    let rb = find_match(toks, lb, b'[', b']');
    let body = &toks[lb + 1..rb];
    let raw = if body.is_empty() {
        ""
    } else {
        &src[body[0].start..body[body.len() - 1].end]
    };
    let cmp: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
    if inner && (cmp.contains("forbid(unsafe_code)") || cmp.contains("deny(unsafe_code)")) {
        *forbid = true;
    }
    if !inner {
        a.is_test |= cmp == "test" || cmp.ends_with("::test");
        a.cfg_test |= cmp.contains("cfg(test)");
        a.no_mangle |= cmp == "no_mangle"
            || cmp == "unsafe(no_mangle)"
            || cmp.starts_with("export_name=")
            || cmp.starts_with("unsafe(export_name=")
            || cmp.starts_with("link_section=")
            || cmp.starts_with("unsafe(link_section=");
        a.has_inline |= cmp == "inline" || cmp == "inline(always)";
        a.has_inline_never |= cmp == "inline(never)";
        if body.len() >= 3
            && txt(src, &body[0]) == "path"
            && body[1].kind == TokKind::Punct(b'=')
            && body[2].kind == TokKind::Str
            && let Some(v) = unquote_str(txt(src, &body[2]))
        {
            a.path_lit = Some((body[2].start, body[2].end, v));
        }
    }
    (rb + 1).min(toks.len())
}

pub(crate) fn parse_params(
    src: &str,
    toks: &[Tok],
    lp: usize,
    rp: usize,
    impl_self_ty: Option<&str>,
) -> Option<Vec<DiscoveredParam>> {
    if lp + 1 >= rp {
        return Some(Vec::new());
    }
    let slice = &toks[lp + 1..rp];
    let (mut parts, mut st, mut dp, mut db, mut da) = (Vec::new(), 0usize, 0isize, 0isize, 0isize);
    for (k, t) in slice.iter().enumerate() {
        match t.kind {
            TokKind::Punct(b'(') => dp += 1,
            TokKind::Punct(b')') => dp -= 1,
            TokKind::Punct(b'[') => db += 1,
            TokKind::Punct(b']') => db -= 1,
            TokKind::Punct(b'<') => da += 1,
            TokKind::Punct(b'>') if k > 0 && slice[k - 1].kind != TokKind::Punct(b'-') => {
                da = (da - 1).max(0)
            }
            TokKind::Punct(b',') if dp == 0 && db == 0 && da == 0 => {
                parts.push(&slice[st..k]);
                st = k + 1;
            }
            _ => {}
        }
    }
    if st < slice.len() {
        parts.push(&slice[st..]);
    }
    let mut out = Vec::with_capacity(parts.len());
    for (idx, part) in parts.into_iter().filter(|p| !p.is_empty()).enumerate() {
        if idx == 0
            && let Some(st_ty) = impl_self_ty
            && let Some(sp) = super::impl_scan::try_parse_self_receiver(src, part, st_ty)
        {
            out.push(sp);
            continue;
        }
        let col = part.iter().position(|t| t.kind == TokKind::Punct(b':'))?;
        let (pat, tyt) = (&part[..col], &part[col + 1..]);
        if tyt.is_empty() {
            return None;
        }
        let (mut_span, name) = match pat {
            [t] if t.kind == TokKind::Ident => (None, txt(src, t).to_owned()),
            [m, t] if txt(src, m) == "mut" && t.kind == TokKind::Ident => {
                (Some((m.start, m.end)), txt(src, t).to_owned())
            }
            _ => return None,
        };
        if name == "_" || (name == "self" && impl_self_ty.is_none()) {
            return None;
        }
        let raw_ty = &src[tyt[0].start..tyt[tyt.len() - 1].end];
        let ty = match impl_self_ty {
            Some(st_ty) => super::impl_scan::substitute_self_ty(raw_ty, st_ty),
            None => raw_ty.to_owned(),
        };
        if ty.starts_with("impl ") || ty.starts_with("dyn ") || ty.contains("fn(") {
            return None;
        }
        out.push(DiscoveredParam {
            name,
            ty,
            mut_kw_span: mut_span,
        });
    }
    Some(out)
}
