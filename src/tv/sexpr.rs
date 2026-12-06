//! Shared SMT-LIB2 S-expression parser, formatter, and bitvector literal utilities.

use std::borrow::Cow;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SExpr<'a> {
    Atom(Cow<'a, str>),
    List(Vec<SExpr<'a>>),
}

impl<'a> SExpr<'a> {
    pub(crate) fn lit(s: &'a str) -> Self {
        Self::Atom(Cow::Borrowed(s))
    }

    pub(crate) fn owned(s: String) -> Self {
        Self::Atom(Cow::Owned(s))
    }

    pub(crate) fn as_atom(&self) -> Option<&str> {
        match self {
            Self::Atom(s) => Some(s.as_ref()),
            Self::List(_) => None,
        }
    }

    pub(crate) fn borrowed_atom(&self) -> Option<&'a str> {
        match self {
            Self::Atom(Cow::Borrowed(s)) => Some(*s),
            _ => None,
        }
    }

    pub(crate) fn is_atom(&self, expected: &str) -> bool {
        self.as_atom() == Some(expected)
    }
}

pub(crate) fn tokenize_smt2(input: &str) -> Option<Vec<&str>> {
    let mut tokens = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
        } else if b == b';' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if b == b'(' || b == b')' {
            tokens.push(&input[i..i + 1]);
            i += 1;
        } else if b == b'"' {
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'"' {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                        i += 2;
                    } else {
                        i += 1;
                        break;
                    }
                } else {
                    i += 1;
                }
            }
            tokens.push(&input[start..i]);
        } else if b == b'|' {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i] != b'|' {
                i += 1;
            }
            if i >= bytes.len() {
                return None;
            }
            i += 1;
            tokens.push(&input[start..i]);
        } else {
            let start = i;
            while i < bytes.len()
                && !bytes[i].is_ascii_whitespace()
                && bytes[i] != b'('
                && bytes[i] != b')'
                && bytes[i] != b';'
            {
                i += 1;
            }
            tokens.push(&input[start..i]);
        }
    }
    Some(tokens)
}

pub(crate) fn parse_tokens<'a>(tokens: &[&'a str], pos: usize) -> Option<(SExpr<'a>, usize)> {
    let tok = *tokens.get(pos)?;
    if tok == "(" {
        let mut items = Vec::new();
        let mut cur = pos + 1;
        while cur < tokens.len() && tokens[cur] != ")" {
            let (child, next) = parse_tokens(tokens, cur)?;
            items.push(child);
            cur = next;
        }
        if tokens.get(cur) != Some(&")") {
            return None;
        }
        Some((SExpr::List(items), cur + 1))
    } else if tok == ")" {
        None
    } else {
        Some((SExpr::lit(tok), pos + 1))
    }
}

fn parse_sexprs_impl(input: &str, stop_on_err: bool) -> Option<Vec<SExpr<'_>>> {
    let tokens = match tokenize_smt2(input) {
        Some(t) => t,
        None if stop_on_err => return Some(Vec::new()),
        None => return None,
    };
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < tokens.len() {
        match parse_tokens(&tokens, pos) {
            Some((expr, next)) => {
                out.push(expr);
                pos = next;
            }
            None if stop_on_err => break,
            None => return None,
        }
    }
    Some(out)
}

pub(crate) fn parse_all_sexprs(input: &str) -> Option<Vec<SExpr<'_>>> {
    parse_sexprs_impl(input, false)
}

pub(crate) fn parse_all_sexprs_prefix(input: &str) -> Vec<SExpr<'_>> {
    parse_sexprs_impl(input, true).unwrap_or_default()
}

pub(crate) fn parse_single_sexpr(input: &str) -> Option<SExpr<'_>> {
    let tokens = tokenize_smt2(input)?;
    let (expr, next) = parse_tokens(&tokens, 0)?;
    if next == tokens.len() {
        Some(expr)
    } else {
        None
    }
}

pub(crate) fn format_sexpr_into(node: &SExpr<'_>, out: &mut String) {
    match node {
        SExpr::Atom(s) => out.push_str(s.as_ref()),
        SExpr::List(items) => {
            out.push('(');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(' ');
                }
                format_sexpr_into(item, out);
            }
            out.push(')');
        }
    }
}

pub(crate) fn format_sexpr(node: &SExpr<'_>) -> String {
    let mut out = String::new();
    format_sexpr_into(node, &mut out);
    out
}

pub(crate) fn bv_mask(bits: u16) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else if bits == 0 {
        0
    } else {
        (1u128 << u32::from(bits)) - 1
    }
}

pub(crate) fn is_zero_bv_lit(s: &str) -> bool {
    if let Some(hex) = s.strip_prefix("#x") {
        return !hex.is_empty() && hex.bytes().all(|b| b == b'0');
    }
    if let Some(bin) = s.strip_prefix("#b") {
        return !bin.is_empty() && bin.bytes().all(|b| b == b'0');
    }
    s.strip_prefix("(_ bv0 ")
        .and_then(|rest| rest.strip_suffix(')'))
        .is_some_and(|w| !w.is_empty() && w.bytes().all(|b| b.is_ascii_digit()))
}

pub(crate) fn parse_bv_atom_lit(s: &str) -> Option<(u128, u16)> {
    if let Some(hex) = s.strip_prefix("#x") {
        let bits = u16::try_from(hex.len().checked_mul(4)?).ok()?;
        if !(1..=128).contains(&bits) {
            return None;
        }
        return Some((u128::from_str_radix(hex, 16).ok()?, bits));
    }
    if let Some(bin) = s.strip_prefix("#b") {
        let bits = u16::try_from(bin.len()).ok()?;
        if !(1..=128).contains(&bits) {
            return None;
        }
        return Some((u128::from_str_radix(bin, 2).ok()?, bits));
    }
    None
}

pub(crate) fn parse_indexed_bv_lit(parts: &[SExpr<'_>]) -> Option<(u128, u16)> {
    if parts.len() != 3 || !parts[0].is_atom("_") {
        return None;
    }
    let num_s = parts[1].as_atom()?.strip_prefix("bv")?;
    let w = parts[2].as_atom()?.parse::<u16>().ok()?;
    let val = num_s.parse::<u128>().ok()?;
    (1..=128).contains(&w).then_some((val & bv_mask(w), w))
}

pub(crate) fn parse_sexpr_bv_lit(node: &SExpr<'_>) -> Option<(u128, u16)> {
    match node {
        SExpr::Atom(s) => parse_bv_atom_lit(s.as_ref()),
        SExpr::List(parts) => parse_indexed_bv_lit(parts),
    }
}

pub(crate) fn parse_bv_lit(s: &str) -> Option<(u128, u16)> {
    if let Some(v) = parse_bv_atom_lit(s) {
        return Some(v);
    }
    let rest = s.strip_prefix("(_ bv")?.strip_suffix(')')?;
    let mut parts = rest.split_whitespace();
    let val = parts.next()?.parse::<u128>().ok()?;
    let w = parts.next()?.parse::<u16>().ok()?;
    if parts.next().is_some() || !(1..=128).contains(&w) {
        return None;
    }
    Some((val & bv_mask(w), w))
}
