//! Linear-time Rust lexical masker, tokenizer, multi-item module walker,
//! and deterministic parallel file loader.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

const MULTI_SYMS: &[&str] = &[
    "..=", "<<=", ">>=", "..", "->", "=>", "==", "!=", "<=", ">=", "&&", "||", "<<", ">>", "+=",
    "-=", "*=", "/=", "%=", "&=", "|=", "^=", "::", "#!",
];
const SINGLE_SYMS: &str = "{}()[];,:.=&|^+-*/%<>!#?@";
const INT_SUFFIXES: &[&str] = &[
    "u128", "i128", "u64", "i64", "usize", "isize", "u32", "i32", "u16", "i16", "u8", "i8", "f32",
    "f64",
];

#[inline]
pub(crate) fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
pub(crate) fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

#[inline]
fn utf8_char_width(b: &[u8], i: usize) -> usize {
    let Some(&b0) = b.get(i) else { return 0 };
    let w = match b0 {
        0..=0x7F => 1,
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF7 => 4,
        _ => return 0,
    };
    if b.get(i + 1..i + w)
        .is_some_and(|t| t.iter().all(|&c| (c & 0xC0) == 0x80))
    {
        w
    } else {
        0
    }
}

fn prev_is_ident(bytes: &[u8], i: usize) -> bool {
    i > 0 && is_ident_byte(bytes[i - 1])
}

fn find_raw_str_end(bytes: &[u8], start: usize) -> Option<(usize, usize)> {
    if prev_is_ident(bytes, start) {
        return None;
    }
    let mut i = start + usize::from(matches!(bytes.get(start), Some(b'b' | b'c')));
    if bytes.get(i) != Some(&b'r') {
        return None;
    }
    i += 1;
    let h0 = i;
    while bytes.get(i) == Some(&b'#') {
        i += 1;
    }
    let hashes = i - h0;
    if bytes.get(i) != Some(&b'"') {
        return None;
    }
    let open_end = i + 1;
    for j in open_end..bytes.len() {
        if bytes[j] == b'"'
            && j + hashes < bytes.len()
            && bytes[j + 1..=j + hashes].iter().all(|&c| c == b'#')
        {
            return Some((open_end, j + 1 + hashes));
        }
    }
    Some((open_end, bytes.len()))
}

fn find_char_lit_end(bytes: &[u8], start: usize) -> Option<usize> {
    let q = if bytes.get(start) == Some(&b'b') && bytes.get(start + 1) == Some(&b'\'') {
        if prev_is_ident(bytes, start) {
            return None;
        }
        start + 1
    } else if bytes.get(start) == Some(&b'\'') {
        start
    } else {
        return None;
    };
    let next = bytes.get(q + 1).copied()?;
    if next == b'\\' {
        let mut i = (q + 3).min(bytes.len());
        while let Some(&b) = bytes.get(i) {
            if b == b'\'' || b == b'\n' {
                break;
            }
            i += 1;
        }
        return Some(i + usize::from(bytes.get(i) == Some(&b'\'')));
    }
    if next != b'\'' && next != b'\n' {
        let w = utf8_char_width(bytes, q + 1);
        if w > 0 && bytes.get(q + 1 + w) == Some(&b'\'') {
            return Some(q + 2 + w);
        }
    }
    None
}

fn find_quoted_str_end(bytes: &[u8], start: usize) -> Option<usize> {
    let q = if matches!(bytes.get(start), Some(b'b' | b'c')) && bytes.get(start + 1) == Some(&b'"')
    {
        if prev_is_ident(bytes, start) {
            return None;
        }
        start + 1
    } else if bytes.get(start) == Some(&b'"') {
        start
    } else {
        return None;
    };
    let mut i = q + 1;
    while let Some(&b) = bytes.get(i) {
        if b == b'\\' {
            i = (i + 2).min(bytes.len());
        } else if b == b'"' {
            return Some(i + 1);
        } else {
            i += 1;
        }
    }
    Some(bytes.len())
}

fn find_block_comment_end(bytes: &[u8], start: usize) -> usize {
    let mut i = start + 2;
    let mut depth = 1usize;
    while i < bytes.len() && depth > 0 {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            depth += 1;
            i += 2;
        } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
            depth -= 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    i
}

/// Replaces comments, strings, raw strings, and character literals with ASCII spaces
/// while preserving `\n` bytes so 1-based line numbers remain exact.
#[must_use]
pub fn mask_rust_source(bytes: &[u8]) -> Vec<u8> {
    let n = bytes.len();
    let mut out = bytes.to_vec();
    let mut i = 0usize;
    let blank_span = |buf: &mut [u8], lo: usize, hi: usize| {
        for slot in &mut buf[lo..hi] {
            if *slot != b'\n' {
                *slot = b' ';
            }
        }
    };
    while i < n {
        if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            let s = i;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            blank_span(&mut out, s, i);
        } else if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            let end = find_block_comment_end(bytes, i);
            blank_span(&mut out, i, end);
            i = end;
        } else if let Some((_, end)) = find_raw_str_end(bytes, i) {
            blank_span(&mut out, i, end);
            i = end;
        } else if let Some(end) = find_quoted_str_end(bytes, i) {
            blank_span(&mut out, i, end);
            i = end;
        } else if let Some(end) = find_char_lit_end(bytes, i) {
            blank_span(&mut out, i, end);
            i = end;
        } else {
            i += 1;
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokKind {
    Ident(String),
    Int(u64, Option<&'static str>),
    Sym(&'static str),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LexTok {
    pub kind: TokKind,
    pub line: usize,
}

impl LexTok {
    #[must_use]
    pub fn is_ident(&self, s: &str) -> bool {
        matches!(&self.kind, TokKind::Ident(v) if v == s)
    }

    #[must_use]
    pub fn is_sym(&self, s: &str) -> bool {
        matches!(self.kind, TokKind::Sym(v) if v == s)
    }

    #[must_use]
    pub fn as_ident(&self) -> Option<&str> {
        match &self.kind {
            TokKind::Ident(v) => Some(v.as_str()),
            _ => None,
        }
    }
}

fn parse_int_literal(src: &str, start: usize) -> (u64, Option<&'static str>, usize) {
    let b = src.as_bytes();
    let (rad, mut i) = match (b[start], b.get(start + 1)) {
        (b'0', Some(b'x' | b'X')) => (16, start + 2),
        (b'0', Some(b'b' | b'B')) => (2, start + 2),
        (b'0', Some(b'o' | b'O')) => (8, start + 2),
        _ => (10, start),
    };
    let mut val = 0u64;
    while i < b.len() {
        if b[i] == b'_' {
            i += 1;
            continue;
        }
        let Some(d) = (b[i] as char).to_digit(rad) else {
            break;
        };
        val = val.wrapping_mul(u64::from(rad)).wrapping_add(u64::from(d));
        i += 1;
    }
    let s0 = i;
    while i < b.len() && is_ident_byte(b[i]) {
        i += 1;
    }
    let suf = if i > s0 {
        INT_SUFFIXES
            .iter()
            .copied()
            .find(|s| s.as_bytes() == &b[s0..i])
    } else {
        None
    };
    (val, suf, i)
}

fn count_newlines(bytes: &[u8]) -> usize {
    bytes.iter().filter(|&&c| c == b'\n').count()
}

/// Tokenizes Rust source in a single linear pass, skipping comments, strings, and char literals.
#[must_use]
pub fn lex_rust(src: &str) -> Vec<LexTok> {
    let b = src.as_bytes();
    let n = b.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut out = Vec::with_capacity(n / 4);
    while i < n {
        let tok_line = line;
        if b[i].is_ascii_whitespace() {
            if b[i] == b'\n' {
                line += 1;
            }
            i += 1;
        } else if i + 1 < n && b[i] == b'/' && b[i + 1] == b'/' {
            while i < n && b[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < n && b[i] == b'/' && b[i + 1] == b'*' {
            let end = find_block_comment_end(b, i);
            line += count_newlines(&b[i..end]);
            i = end;
        } else if let Some((_, end)) = find_raw_str_end(b, i) {
            line += count_newlines(&b[i..end]);
            i = end;
        } else if let Some(end) = find_quoted_str_end(b, i) {
            line += count_newlines(&b[i..end]);
            out.push(LexTok {
                kind: TokKind::Sym("@"),
                line: tok_line,
            });
            i = end;
        } else if let Some(end) = find_char_lit_end(b, i) {
            line += count_newlines(&b[i..end]);
            out.push(LexTok {
                kind: TokKind::Int(0, Some("u8")),
                line: tok_line,
            });
            i = end;
        } else if is_ident_start(b[i]) {
            let s = i;
            while i < n && is_ident_byte(b[i]) {
                i += 1;
            }
            out.push(LexTok {
                kind: TokKind::Ident(src[s..i].to_owned()),
                line: tok_line,
            });
        } else if b[i].is_ascii_digit() {
            let (v, suf, ni) = parse_int_literal(src, i);
            out.push(LexTok {
                kind: TokKind::Int(v, suf),
                line: tok_line,
            });
            i = ni;
        } else if let Some(&sym) = MULTI_SYMS
            .iter()
            .find(|&&s| b[i..].starts_with(s.as_bytes()))
        {
            out.push(LexTok {
                kind: TokKind::Sym(sym),
                line: tok_line,
            });
            i += sym.len();
        } else if let Some(pos) = SINGLE_SYMS.as_bytes().iter().position(|&c| c == b[i]) {
            out.push(LexTok {
                kind: TokKind::Sym(&SINGLE_SYMS[pos..pos + 1]),
                line: tok_line,
            });
            i += 1;
        } else {
            i += 1;
        }
    }
    out
}

#[inline]
pub(crate) fn id_at(toks: &[LexTok], i: usize) -> Option<&str> {
    toks.get(i).and_then(LexTok::as_ident)
}

#[inline]
pub(crate) fn is_id(toks: &[LexTok], i: usize, w: &str) -> bool {
    toks.get(i).is_some_and(|t| t.is_ident(w))
}

#[inline]
pub(crate) fn is_sym(toks: &[LexTok], i: usize, s: &str) -> bool {
    toks.get(i).is_some_and(|t| t.is_sym(s))
}

#[inline]
pub(crate) fn line_at(toks: &[LexTok], i: usize, fallback: usize) -> usize {
    toks.get(i).map_or(fallback, |t| t.line)
}

/// Returns the index strictly AFTER the matching `close` delimiter, or `toks.len()`.
#[must_use]
pub fn skip_pair(toks: &[LexTok], open_idx: usize, open: &str, close: &str) -> usize {
    if !is_sym(toks, open_idx, open) {
        return (open_idx + 1).min(toks.len());
    }
    let mut depth = 1usize;
    let mut i = open_idx + 1;
    while i < toks.len() {
        if toks[i].is_sym(open) {
            depth += 1;
        } else if toks[i].is_sym(close) {
            depth -= 1;
            if depth == 0 {
                return i + 1;
            }
        }
        i += 1;
    }
    toks.len()
}

pub(crate) fn step_delim(toks: &[LexTok], i: usize) -> usize {
    match toks.get(i).map(|t| &t.kind) {
        Some(TokKind::Sym("(")) => skip_pair(toks, i, "(", ")"),
        Some(TokKind::Sym("[")) => skip_pair(toks, i, "[", "]"),
        Some(TokKind::Sym("{")) => skip_pair(toks, i, "{", "}"),
        _ => (i + 1).min(toks.len()),
    }
}

#[derive(Clone, Copy)]
enum ScanStop {
    Lbrace,
    StmtEnd,
    DeclOrBlockEnd,
}

fn scan_to_stop(toks: &[LexTok], mut i: usize, limit: usize, stop: ScanStop) -> usize {
    let lim = limit.min(toks.len());
    while i < lim {
        match toks.get(i).map(|t| &t.kind) {
            Some(TokKind::Sym("{")) => {
                return match stop {
                    ScanStop::Lbrace => i,
                    ScanStop::StmtEnd | ScanStop::DeclOrBlockEnd => {
                        skip_pair(toks, i, "{", "}").min(lim)
                    }
                };
            }
            Some(TokKind::Sym(";")) if !matches!(stop, ScanStop::Lbrace) => {
                return match stop {
                    ScanStop::StmtEnd => i,
                    ScanStop::DeclOrBlockEnd => (i + 1).min(limit),
                    ScanStop::Lbrace => i,
                };
            }
            Some(TokKind::Sym("(")) => i = skip_pair(toks, i, "(", ")").min(lim),
            Some(TokKind::Sym("[")) => i = skip_pair(toks, i, "[", "]").min(lim),
            _ => i += 1,
        }
    }
    match stop {
        ScanStop::DeclOrBlockEnd => limit,
        ScanStop::Lbrace | ScanStop::StmtEnd => lim,
    }
}

pub(crate) fn skip_to_lbrace(toks: &[LexTok], i: usize, limit: usize) -> usize {
    scan_to_stop(toks, i, limit, ScanStop::Lbrace)
}

pub(crate) fn skip_stmt(toks: &[LexTok], i: usize, limit: usize) -> usize {
    scan_to_stop(toks, i, limit, ScanStop::StmtEnd)
}

pub(crate) fn find_top_sym(toks: &[LexTok], s: usize, e: usize, sym: &str) -> Option<usize> {
    let mut i = s;
    let lim = e.min(toks.len());
    let mut ang = 0usize;
    while i < lim {
        if is_sym(toks, i, sym) && (ang == 0 || !matches!(sym, ",")) {
            return Some(i);
        }
        match toks[i].kind {
            TokKind::Sym("(") => i = skip_pair(toks, i, "(", ")").min(lim),
            TokKind::Sym("[") => i = skip_pair(toks, i, "[", "]").min(lim),
            TokKind::Sym("{") => i = skip_pair(toks, i, "{", "}").min(lim),
            TokKind::Sym("<") if sym == "," => {
                ang += 1;
                i += 1;
            }
            TokKind::Sym(">") if sym == "," && ang > 0 => {
                ang -= 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

pub(crate) fn strip_parens(toks: &[LexTok], mut s: usize, mut e: usize) -> (usize, usize) {
    while s + 1 < e && is_sym(toks, s, "(") && skip_pair(toks, s, "(", ")") == e {
        s += 1;
        e -= 1;
    }
    (s, e)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScannedFn {
    pub short_name: String,
    pub full_name: String,
    pub line: usize,
    pub end_line: usize,
    pub doc_start_line: usize,
    pub is_async: bool,
    pub is_unsafe: bool,
    pub is_const: bool,
    pub is_pub: bool,
    pub has_self: bool,
    pub sig_range: (usize, usize),
    pub params_range: (usize, usize),
    pub ret_range: (usize, usize),
    pub body_range: (usize, usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructDecl {
    pub name: String,
    pub fields: Vec<(String, String)>,
    pub line: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnumDecl {
    pub name: String,
    pub line: usize,
}

#[derive(Clone, Debug, Default)]
pub struct ModuleScan {
    pub toks: Vec<LexTok>,
    pub lines: usize,
    pub consts: BTreeMap<String, i64>,
    pub fns: Vec<ScannedFn>,
    pub structs: Vec<StructDecl>,
    pub enums: Vec<EnumDecl>,
    pub uses: Vec<String>,
}

fn attr_is_test_or_kani(toks: &[LexTok], inner_s: usize, inner_e: usize) -> bool {
    if inner_e == inner_s + 1 && is_id(toks, inner_s, "test") {
        return true;
    }
    (inner_s..inner_e).any(|k| {
        is_id(toks, k, "cfg")
            && is_sym(toks, k + 1, "(")
            && ((is_id(toks, k + 2, "test") || is_id(toks, k + 2, "kani"))
                || (is_id(toks, k + 2, "all")
                    && is_sym(toks, k + 3, "(")
                    && (is_id(toks, k + 4, "test") || is_id(toks, k + 4, "kani"))))
    })
}

fn skip_generic_angles(toks: &[LexTok], mut i: usize, limit: usize) -> usize {
    if !is_sym(toks, i, "<") {
        return i;
    }
    let mut depth = 1usize;
    i += 1;
    while i < limit && depth > 0 {
        match toks.get(i).map(|t| &t.kind) {
            Some(TokKind::Sym("<")) => depth += 1,
            Some(TokKind::Sym(">")) => depth -= 1,
            Some(TokKind::Sym(">>")) => depth = depth.saturating_sub(2),
            Some(TokKind::Sym(";" | "{")) | None => return i,
            _ => {}
        }
        i += 1;
    }
    i
}

pub(crate) fn eval_const_expr(
    toks: &[LexTok],
    s: usize,
    e: usize,
    consts: &BTreeMap<String, i64>,
) -> Option<i64> {
    let (s, e) = strip_parens(toks, s, e);
    if s >= e {
        return None;
    }
    if e == s + 1 {
        return match toks.get(s).map(|t| &t.kind) {
            Some(TokKind::Int(v, _)) => i64::try_from(*v).ok(),
            Some(TokKind::Ident(id)) => consts.get(id).copied(),
            _ => None,
        };
    }
    if e == s + 2 && is_sym(toks, s, "-") {
        return eval_const_expr(toks, s + 1, e, consts).and_then(i64::checked_neg);
    }
    for op in ["+", "-"] {
        if let Some(p) = find_top_sym(toks, s, e, op) {
            if p > s {
                let l = eval_const_expr(toks, s, p, consts)?;
                let r = eval_const_expr(toks, p + 1, e, consts)?;
                return if op == "+" {
                    l.checked_add(r)
                } else {
                    l.checked_sub(r)
                };
            }
        }
    }
    for op in ["*", "/", "<<", ">>"] {
        if let Some(p) = find_top_sym(toks, s, e, op) {
            if p > s {
                let l = eval_const_expr(toks, s, p, consts)?;
                let r = eval_const_expr(toks, p + 1, e, consts)?;
                return match op {
                    "*" => l.checked_mul(r),
                    "/" => (r != 0).then(|| l.checked_div(r)).flatten(),
                    "<<" => u32::try_from(r).ok().and_then(|sh| l.checked_shl(sh)),
                    ">>" => u32::try_from(r).ok().and_then(|sh| l.checked_shr(sh)),
                    _ => None,
                };
            }
        }
    }
    None
}

fn skip_field_prefix(toks: &[LexTok], mut p: usize, nxt: usize) -> usize {
    while p < nxt {
        if is_sym(toks, p, "#") && is_sym(toks, p + 1, "[") {
            p = skip_pair(toks, p + 1, "[", "]").min(nxt);
        } else if is_id(toks, p, "pub") {
            p += 1;
            if p < nxt && is_sym(toks, p, "(") {
                p = skip_pair(toks, p, "(", ")").min(nxt);
            }
        } else {
            break;
        }
    }
    p
}

fn join_type_tokens(toks: &[LexTok]) -> String {
    let mut out = String::new();
    for t in toks {
        let piece: std::borrow::Cow<'_, str> = match &t.kind {
            TokKind::Ident(w) => w.as_str().into(),
            TokKind::Sym(s) => (*s).into(),
            TokKind::Int(v, _) => v.to_string().into(),
        };
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&piece);
    }
    out
}

fn scan_item_range(
    src_lines: &[&str],
    toks: &[LexTok],
    s: usize,
    e: usize,
    prefix: &str,
    exclude_cfg_test: bool,
    out: &mut ModuleScan,
) {
    let mut i = s;
    let mut skip_next = false;
    while i < e {
        if (is_sym(toks, i, "#") || is_sym(toks, i, "#!")) && is_sym(toks, i + 1, "[") {
            let ae = skip_pair(toks, i + 1, "[", "]").min(e);
            if exclude_cfg_test
                && is_sym(toks, i, "#")
                && attr_is_test_or_kani(toks, i + 2, ae.saturating_sub(1))
            {
                skip_next = true;
            }
            i = ae;
            continue;
        }
        if skip_next {
            skip_next = false;
            i = skip_decl_or_block(toks, i, e);
            continue;
        }
        if is_id(toks, i, "macro_rules") && is_sym(toks, i + 1, "!") {
            i += 2;
            if id_at(toks, i).is_some() {
                i += 1;
            }
            if i < e {
                i = step_delim(toks, i).min(e);
                if i < e && is_sym(toks, i, ";") {
                    i += 1;
                }
            }
            continue;
        }
        let mut is_pub = false;
        let mut is_const = false;
        let mut is_async = false;
        let mut is_unsafe = false;
        while i < e {
            if is_id(toks, i, "pub") {
                is_pub = true;
                i += 1;
                if is_sym(toks, i, "(") {
                    i = skip_pair(toks, i, "(", ")").min(e);
                }
            } else if is_id(toks, i, "const") {
                is_const = true;
                i += 1;
            } else if is_id(toks, i, "async") {
                is_async = true;
                i += 1;
            } else if is_id(toks, i, "unsafe") {
                is_unsafe = true;
                i += 1;
            } else if is_id(toks, i, "default") {
                i += 1;
            } else if is_id(toks, i, "extern") {
                i += 1;
                if is_sym(toks, i, "@") {
                    i += 1;
                }
                if is_sym(toks, i, "{") {
                    i = skip_pair(toks, i, "{", "}").min(e);
                    break;
                }
            } else {
                break;
            }
        }
        if i >= e {
            break;
        }
        let Some(kw) = id_at(toks, i) else {
            i = skip_decl_or_block(toks, i, e);
            continue;
        };
        match kw {
            "use" => {
                let se = skip_stmt(toks, i, e);
                let mut u = String::new();
                for t in &toks[i + 1..se] {
                    match &t.kind {
                        TokKind::Ident(w) => u.push_str(w),
                        TokKind::Sym(sy) => u.push_str(sy),
                        TokKind::Int(v, _) => u.push_str(&v.to_string()),
                    }
                }
                if !u.is_empty() {
                    out.uses.push(u);
                }
                i = (se + 1).min(e);
            }
            "mod" => {
                let name = id_at(toks, i + 1).unwrap_or("");
                let mut k = i + 2;
                while k < e && !is_sym(toks, k, "{") && !is_sym(toks, k, ";") {
                    k += 1;
                }
                if is_sym(toks, k, "{") {
                    let be = skip_pair(toks, k, "{", "}").min(e);
                    let next_prefix = if prefix.is_empty() {
                        name.to_owned()
                    } else {
                        format!("{prefix}::{name}")
                    };
                    scan_item_range(
                        src_lines,
                        toks,
                        k + 1,
                        be.saturating_sub(1),
                        &next_prefix,
                        exclude_cfg_test,
                        out,
                    );
                    i = be;
                } else {
                    i = (k + 1).min(e);
                }
            }
            "struct" => {
                let line = toks[i].line;
                let name = id_at(toks, i + 1).unwrap_or("").to_owned();
                let mut k = skip_generic_angles(toks, i + 2, e);
                while k < e
                    && !is_sym(toks, k, "{")
                    && !is_sym(toks, k, ";")
                    && !is_sym(toks, k, "(")
                {
                    k += 1;
                }
                let mut fields = Vec::new();
                if is_sym(toks, k, "{") {
                    let be = skip_pair(toks, k, "{", "}").min(e);
                    let mut fp = k + 1;
                    let flim = be.saturating_sub(1);
                    while fp < flim {
                        let nxt = find_top_sym(toks, fp, flim, ",").unwrap_or(flim);
                        if let Some(col) = find_top_sym(toks, fp, nxt, ":")
                            && let Some(fnm) = id_at(toks, col.saturating_sub(1))
                        {
                            let ty = join_type_tokens(&toks[col + 1..nxt]);
                            fields.push((fnm.to_owned(), ty));
                        }
                        fp = (nxt + 1).min(flim);
                    }
                    i = be;
                } else if is_sym(toks, k, "(") {
                    let be = skip_pair(toks, k, "(", ")").min(e);
                    let mut fp = k + 1;
                    let flim = be.saturating_sub(1);
                    let mut idx = 0usize;
                    while fp < flim {
                        let nxt = find_top_sym(toks, fp, flim, ",").unwrap_or(flim);
                        let ty_s = skip_field_prefix(toks, fp, nxt);
                        let ty = join_type_tokens(&toks[ty_s..nxt]);
                        if !ty.is_empty() {
                            fields.push((idx.to_string(), ty));
                        }
                        idx += 1;
                        fp = (nxt + 1).min(flim);
                    }
                    i = if is_sym(toks, be, ";") {
                        (be + 1).min(e)
                    } else if is_id(toks, be, "where") {
                        (skip_stmt(toks, be, e) + 1).min(e)
                    } else {
                        be
                    };
                } else {
                    let se = skip_stmt(toks, k, e);
                    i = (se + 1).min(e);
                }
                if !name.is_empty() {
                    out.structs.push(StructDecl { name, fields, line });
                }
            }
            "enum" => {
                let line = toks[i].line;
                let name = id_at(toks, i + 1).unwrap_or("").to_owned();
                let hb = skip_to_lbrace(toks, i + 2, e);
                i = if hb < e {
                    skip_pair(toks, hb, "{", "}").min(e)
                } else {
                    (skip_stmt(toks, i + 2, e) + 1).min(e)
                };
                if !name.is_empty() {
                    out.enums.push(EnumDecl { name, line });
                }
            }
            "trait" => {
                let name = id_at(toks, i + 1).unwrap_or("");
                let hb = skip_to_lbrace(toks, i + 2, e);
                if hb < e {
                    let be = skip_pair(toks, hb, "{", "}").min(e);
                    let next_prefix = if prefix.is_empty() {
                        name.to_owned()
                    } else {
                        format!("{prefix}::{name}")
                    };
                    scan_item_range(
                        src_lines,
                        toks,
                        hb + 1,
                        be.saturating_sub(1),
                        &next_prefix,
                        exclude_cfg_test,
                        out,
                    );
                    i = be;
                } else {
                    i = (skip_stmt(toks, i + 2, e) + 1).min(e);
                }
            }
            "impl" => {
                let mut k = skip_generic_angles(toks, i + 1, e);
                let hb = skip_to_lbrace(toks, k, e);
                if hb < e {
                    let mut type_name = String::new();
                    let mut p = k;
                    while p < hb && !is_id(toks, p, "where") {
                        if is_id(toks, p, "for") {
                            type_name.clear();
                            p += 1;
                            continue;
                        }
                        if is_sym(toks, p, "<") {
                            p = skip_generic_angles(toks, p, hb);
                            continue;
                        }
                        if let Some(id) = id_at(toks, p) {
                            type_name = id.to_owned();
                        }
                        p += 1;
                    }
                    let be = skip_pair(toks, hb, "{", "}").min(e);
                    let next_prefix = match (prefix.is_empty(), type_name.is_empty()) {
                        (true, true) => String::new(),
                        (true, false) => type_name,
                        (false, true) => prefix.to_owned(),
                        (false, false) => format!("{prefix}::{type_name}"),
                    };
                    scan_item_range(
                        src_lines,
                        toks,
                        hb + 1,
                        be.saturating_sub(1),
                        &next_prefix,
                        exclude_cfg_test,
                        out,
                    );
                    i = be;
                } else {
                    k = skip_stmt(toks, i + 1, e);
                    i = (k + 1).min(e);
                }
            }
            "fn" => {
                let fn_line = toks[i].line;
                let Some(short_name) = id_at(toks, i + 1).map(str::to_owned) else {
                    i += 1;
                    continue;
                };
                let after_gen = skip_generic_angles(toks, i + 2, e);
                if !is_sym(toks, after_gen, "(") {
                    i = (after_gen + 1).min(e);
                    continue;
                }
                let rp = skip_pair(toks, after_gen, "(", ")").min(e);
                let mut k = rp;
                let mut body_lb = None;
                while k < e {
                    if is_sym(toks, k, "{") {
                        body_lb = Some(k);
                        break;
                    }
                    if is_sym(toks, k, ";") {
                        break;
                    }
                    k = match toks[k].kind {
                        TokKind::Sym("(") => skip_pair(toks, k, "(", ")").min(e),
                        TokKind::Sym("[") => skip_pair(toks, k, "[", "]").min(e),
                        _ => k + 1,
                    };
                }
                let Some(lb) = body_lb else {
                    i = (k + 1).min(e);
                    continue;
                };
                let rb = skip_pair(toks, lb, "{", "}").min(e);
                let end_line = line_at(toks, rb.saturating_sub(1), fn_line);
                let params_range = (after_gen + 1, rp.saturating_sub(1));
                let has_self = (params_range.0..params_range.1).any(|p| is_id(toks, p, "self"));
                let full_name = if prefix.is_empty() {
                    short_name.clone()
                } else {
                    format!("{prefix}::{short_name}")
                };
                let mut doc_start = fn_line;
                let mut dl = fn_line.saturating_sub(1);
                while dl > 0 {
                    let tr = src_lines.get(dl - 1).map_or("", |l| l.trim());
                    if tr.starts_with("///") || tr.starts_with("#[") {
                        doc_start = dl;
                        dl -= 1;
                    } else {
                        break;
                    }
                }
                out.fns.push(ScannedFn {
                    short_name,
                    full_name,
                    line: fn_line,
                    end_line,
                    doc_start_line: doc_start,
                    is_async,
                    is_unsafe,
                    is_const,
                    is_pub,
                    has_self,
                    sig_range: (after_gen, lb),
                    params_range,
                    ret_range: (rp, lb),
                    body_range: (lb + 1, rb.saturating_sub(1)),
                });
                i = rb;
            }
            "static" | "type" => {
                let se = skip_stmt(toks, i + 1, e);
                i = (se + 1).min(e);
            }
            _ => {
                if is_const {
                    if let Some(cname) = id_at(toks, i) {
                        let se = skip_stmt(toks, i, e);
                        if let Some(eq) = find_top_sym(toks, i + 1, se, "=") {
                            if let Some(val) = eval_const_expr(toks, eq + 1, se, &out.consts) {
                                out.consts.insert(cname.to_owned(), val);
                            }
                        }
                        i = (se + 1).min(e);
                        continue;
                    }
                }
                i = skip_decl_or_block(toks, i, e);
            }
        }
    }
}

fn skip_decl_or_block(toks: &[LexTok], i: usize, e: usize) -> usize {
    scan_to_stop(toks, i, e, ScanStop::DeclOrBlockEnd)
}

/// Scans a Rust source file into items, constants, structs, enums, and functions.
#[must_use]
pub fn scan_module_items(src: &str, exclude_cfg_test: bool) -> ModuleScan {
    let toks = lex_rust(src);
    let src_lines: Vec<&str> = src.lines().collect();
    let mut out = ModuleScan {
        lines: src_lines.len(),
        ..ModuleScan::default()
    };
    let len = toks.len();
    scan_item_range(&src_lines, &toks, 0, len, "", exclude_cfg_test, &mut out);
    out.toks = toks;
    out
}

/// Collects all `.rs` files under `dir` in deterministic sorted order.
pub fn collect_rust_files(
    dir: &Path,
    skip: &[String],
    exclude_tests_dir: bool,
) -> Result<Vec<PathBuf>, String> {
    let is_skipped = |p: &Path| {
        skip.iter()
            .any(|s| p.file_name().and_then(|n| n.to_str()) == Some(s.as_str()) || p.ends_with(s))
    };
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        if cur.is_file() {
            if !is_skipped(&cur) {
                out.push(cur);
            }
            continue;
        }
        let entries = fs::read_dir(&cur).map_err(|e| format!("{}: {e}", cur.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path();
            let ft = entry.file_type().map_err(|e| e.to_string())?;
            if ft.is_symlink() {
                continue;
            }
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if ft.is_dir() {
                if !(matches!(name, "target" | ".git" | "node_modules" | "_archive")
                    || name.starts_with("bazel-")
                    || (exclude_tests_dir && matches!(name, "tests" | "benches" | "examples")))
                {
                    stack.push(path);
                }
            } else if ft.is_file()
                && matches!(
                    path.extension().and_then(|s| s.to_str()),
                    Some("rs" | "rt")
                )
                && !is_skipped(&path)
            {
                out.push(path);
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Loads all `.rs` files under `dir` as `(path, contents)` pairs in deterministic sorted order.
pub fn load_crate_sources(
    dir: &Path,
    skip: &[String],
    exclude_tests_dir: bool,
) -> Result<Vec<(String, String)>, String> {
    let paths = collect_rust_files(dir, skip, exclude_tests_dir)?;
    let mut files = Vec::with_capacity(paths.len());
    for p in paths {
        let txt = fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        files.push((p.display().to_string(), txt));
    }
    Ok(files)
}

const WORKER_STACK_BYTES: usize = 16 << 20;

/// Deterministic parallel map over a slice using scoped OS threads.
pub fn parallel_map_indexed<T, R, F>(items: &[T], f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(usize, &T) -> R + Sync,
{
    if items.is_empty() {
        return Vec::new();
    }
    let workers = std::thread::available_parallelism()
        .map_or(4, usize::from)
        .min(items.len());
    let chunk_size = items.len().div_ceil(workers);
    let mut slots: Vec<Option<R>> = (0..items.len()).map(|_| None).collect();
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let mut start = 0usize;
        let mut remaining = slots.as_mut_slice();
        while start < items.len() {
            let take = chunk_size.min(items.len() - start);
            let (head, tail) = remaining.split_at_mut(take);
            remaining = tail;
            let base = start;
            let f_ref = &f;
            // Deep RVSDG lowering/verification recursion needs more than the 2 MiB default.
            let spawned = std::thread::Builder::new()
                .stack_size(WORKER_STACK_BYTES)
                .spawn_scoped(scope, move || {
                    for (off, slot) in head.iter_mut().enumerate() {
                        let idx = base + off;
                        *slot = Some(f_ref(idx, &items[idx]));
                    }
                });
            if let Ok(h) = spawned {
                handles.push(h);
            }
            start += take;
        }
        for h in handles {
            let _ = h.join();
        }
    });
    slots.into_iter().flatten().collect()
}
