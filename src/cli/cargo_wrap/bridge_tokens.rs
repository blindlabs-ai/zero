//! Lexical/token-level Rust body and signature scanners for `zero cargo` bridge emission.

#![forbid(unsafe_code)]

use super::lex::{TokKind, tokenize_rust, txt};

/// Returns `true` when the `fn` item ending at `body_start` carries `#[inline]` or `#[inline(always)]`.
#[must_use]
pub fn fn_has_inline_attr(src: &str, body_start: usize, fn_name: &str) -> bool {
    let p = src.get(..body_start).unwrap_or("");
    let toks = tokenize_rust(p);
    let t = |k: usize| txt(p, &toks[k]);
    let step = |s: &str, d: &mut [isize; 3]| {
        d[0] += isize::from(s == ")") - isize::from(s == "(");
        d[1] += isize::from(s == "]") - isize::from(s == "[");
        d[2] += isize::from(s == "}") - isize::from(s == "{");
    };
    let (mut d, mut i, mut fi) = ([0isize; 3], toks.len(), None);
    while i > 0 {
        i -= 1;
        if d == [0; 3] && t(i) == "fn" && i + 1 < toks.len() && t(i + 1) == fn_name {
            fi = Some(i);
            break;
        }
        step(t(i), &mut d);
        if d.iter().any(|&v| v < 0) {
            return false;
        }
    }
    let Some(mut j) = fi else { return false };
    while j > 0 {
        j -= 1;
        let s = t(j);
        if d == [0; 3] && matches!(s, ";" | "{" | "}") {
            break;
        }
        if d == [0; 3] && s == "]" {
            let (close, mut bd) = (j, 1isize);
            while j > 0 && bd > 0 {
                j -= 1;
                bd += isize::from(t(j) == "]") - isize::from(t(j) == "[");
            }
            if bd != 0 {
                break;
            }
            if j > 0 && t(j - 1) == "#" {
                let inner: String = toks[j + 1..close].iter().map(|tk| txt(p, tk)).collect();
                if matches!(inner.as_str(), "inline" | "inline(always)") {
                    return true;
                }
                j -= 1;
            }
        } else {
            step(s, &mut d);
            if d[0] < 0 || d[2] < 0 {
                break;
            }
        }
    }
    false
}

pub(crate) fn starts_with_inner_attr(mut s: &str) -> bool {
    loop {
        s = s.trim_start();
        s = if let Some(r) = s.strip_prefix("//") {
            r.split_once('\n').map_or("", |t| t.1)
        } else if let Some(r) = s.strip_prefix("/*") {
            r.split_once("*/").map_or("", |t| t.1)
        } else {
            return s.starts_with("#![");
        };
    }
}

pub(crate) fn orig_body_refs_file_static(file_src: &str, orig_body: &str) -> bool {
    let ft = tokenize_rust(file_src);
    let statics: Vec<&str> = (0..ft.len())
        .filter(|&i| ft[i].kind == TokKind::Ident && txt(file_src, &ft[i]) == "static")
        .filter_map(|i| {
            let ni = i + 1 + usize::from(ft.get(i + 1).is_some_and(|t| txt(file_src, t) == "mut"));
            (ft.get(ni).is_some_and(|t| t.kind == TokKind::Ident)
                && ft.get(ni + 1).is_some_and(|t| txt(file_src, t) == ":"))
            .then(|| txt(file_src, &ft[ni]))
        })
        .collect();
    !statics.is_empty()
        && tokenize_rust(orig_body)
            .iter()
            .any(|t| t.kind == TokKind::Ident && statics.contains(&txt(orig_body, t)))
}

fn is_int_ty(t: &str) -> bool {
    matches!(
        t.strip_prefix(['i', 'u']),
        Some("8" | "16" | "32" | "64" | "size")
    )
}

fn is_scalar_ty(t: &str) -> bool {
    t.trim() == "f32" || is_int_ty(t.trim())
}

fn strip_scalar_cast(e: &str) -> &str {
    let e = e.trim().strip_prefix('-').map_or(e.trim(), str::trim_start);
    let e = e
        .strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .map_or(e, str::trim);
    e.split_once(" as ")
        .filter(|(_, r)| is_scalar_ty(r))
        .map_or(e, |(v, _)| v.trim_end())
}

/// Returns `true` when `src` is a zero-initialized `for`-loop or `.iter()...sum()` identity body.
pub(crate) fn is_zero_d0_identity_body(src: &str) -> bool {
    let s = src.trim();
    let toks = tokenize_rust(s);
    if let Some(fi) = toks
        .iter()
        .position(|t| t.kind == TokKind::Ident && txt(s, t) == "for")
        && let Some(oi) = (fi + 1..toks.len()).find(|&k| toks[k].kind == TokKind::Punct(b'{'))
    {
        let (pre, hdr) = (&s[..toks[fi].start], &s[toks[fi].end..toks[oi].start]);
        if hdr.contains("..=") || hdr.contains('+') {
            return false;
        }
        let mut var = None;
        for st in pre.split(';').map(str::trim).filter(|x| !x.is_empty()) {
            let Some(tl) = st.strip_prefix("let ") else {
                return false;
            };
            if let Some((l, r)) = tl.strip_prefix("mut ").and_then(|x| x.split_once('='))
                && r.trim()
                    .strip_prefix('0')
                    .is_some_and(|x| x.is_empty() || is_int_ty(x))
            {
                var = Some(l.trim());
            } else if var.is_some_and(|v| tl.contains(v)) {
                var = None;
            }
        }
        let mut d = 1isize;
        let Some(ci) = (oi + 1..toks.len()).find(|&k| {
            d += isize::from(toks[k].kind == TokKind::Punct(b'{'))
                - isize::from(toks[k].kind == TokKind::Punct(b'}'));
            d == 0
        }) else {
            return false;
        };
        return var.is_some_and(|v| strip_scalar_cast(&s[toks[ci].end..]) == v);
    }
    let Some((hd, tl)) = strip_scalar_cast(s).split_once(".sum") else {
        return false;
    };
    let iter_ok = !hd.contains(';')
        && hd
            .split_once(".iter(")
            .is_some_and(|(r, _)| r.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'));
    let sum_ok = tl == "()"
        || tl
            .strip_prefix("::<")
            .and_then(|x| x.strip_suffix(">()"))
            .is_some_and(is_scalar_ty);
    iter_ok && sum_ok
}
