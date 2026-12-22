//! Minimal lossless Rust tokenizer for Public-API Interface Quotient hashing.

#![forbid(unsafe_code)]

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Tok<'a> {
    Ident(&'a str),
    Lit(&'a str),
    Punct(char),
}

impl<'a> Tok<'a> {
    pub(super) fn as_str(&self) -> &'a str {
        match self {
            Self::Ident(s) | Self::Lit(s) => s,
            Self::Punct(_) => "",
        }
    }

    pub(super) fn is_ident(&self, w: &str) -> bool {
        matches!(self, Self::Ident(s) if *s == w)
    }

    pub(super) fn is_punct(&self, ch: char) -> bool {
        matches!(self, Self::Punct(c) if *c == ch)
    }
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn skip_quoted(bytes: &[u8], start: usize, quote: u8) -> usize {
    let mut i = start + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            i = (i + 2).min(bytes.len());
            continue;
        }
        i += 1;
        if b == quote {
            break;
        }
    }
    i
}

fn try_raw_string(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    if bytes.get(i) == Some(&b'b') || bytes.get(i) == Some(&b'c') {
        i += 1;
    }
    if bytes.get(i) != Some(&b'r') {
        return None;
    }
    i += 1;
    let mut hashes = 0usize;
    while bytes.get(i) == Some(&b'#') {
        hashes += 1;
        i += 1;
    }
    if bytes.get(i) != Some(&b'"') {
        return None;
    }
    i += 1;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            let mut h = 0usize;
            while h < hashes && bytes.get(i + 1 + h) == Some(&b'#') {
                h += 1;
            }
            if h == hashes {
                return Some(i + 1 + hashes);
            }
        }
        i += 1;
    }
    Some(bytes.len())
}

fn slice_str<'a>(src: &'a str, a: usize, b: usize) -> &'a str {
    src.get(a..b).unwrap_or("")
}

pub(super) fn tokenize_rust(src: &str) -> Vec<Tok<'_>> {
    let bytes = src.as_bytes();
    let mut toks = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        if let Some(end) = try_raw_string(bytes, i) {
            toks.push(Tok::Lit(slice_str(src, i, end)));
            i = end;
            continue;
        }
        if (b == b'b' || b == b'c') && bytes.get(i + 1) == Some(&b'"') {
            let end = skip_quoted(bytes, i + 1, b'"');
            toks.push(Tok::Lit(slice_str(src, i, end)));
            i = end;
            continue;
        }
        if b == b'b' && bytes.get(i + 1) == Some(&b'\'') {
            let end = skip_quoted(bytes, i + 1, b'\'');
            toks.push(Tok::Lit(slice_str(src, i, end)));
            i = end;
            continue;
        }
        if b == b'"' {
            let end = skip_quoted(bytes, i, b'"');
            toks.push(Tok::Lit(slice_str(src, i, end)));
            i = end;
            continue;
        }
        if b == b'\'' {
            if bytes.get(i + 1) == Some(&b'\\') {
                let end = skip_quoted(bytes, i, b'\'');
                toks.push(Tok::Lit(slice_str(src, i, end)));
                i = end;
            } else if bytes.get(i + 2) == Some(&b'\'') {
                toks.push(Tok::Lit(slice_str(src, i, i + 3)));
                i += 3;
            } else {
                toks.push(Tok::Punct('\''));
                i += 1;
            }
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            toks.push(Tok::Lit(slice_str(src, start, i)));
            continue;
        }
        if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_cont(bytes[i]) {
                i += 1;
            }
            toks.push(Tok::Ident(slice_str(src, start, i)));
            continue;
        }
        let ch = src.get(i..).and_then(|s| s.chars().next()).unwrap_or(' ');
        let step = ch.len_utf8();
        if ch.is_ascii() {
            toks.push(Tok::Punct(ch));
        } else {
            toks.push(Tok::Lit(slice_str(src, i, i + step)));
        }
        i += step;
    }
    toks
}
