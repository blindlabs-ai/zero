//! Source masking and top-level item/impl/use extraction for standalone MIR synthesis.

use std::collections::BTreeSet;
use std::fmt::Write as _;

#[derive(Clone, Debug)]
pub(super) struct SynthItem {
    pub(super) mod_segs: Vec<String>,
    pub(super) code: String,
    pub(super) orig_rel_path: String,
    pub(super) orig_impl_line: Option<usize>,
    pub(super) pruned: bool,
}

pub(super) fn is_impl_start(trimmed: &str) -> bool {
    trimmed == "impl"
        || trimmed.starts_with("impl ")
        || trimmed.starts_with("impl<")
        || trimmed.starts_with("unsafe impl")
}

pub(super) fn extract_file_items(
    src: &str,
    rel_path: &str,
    mod_segs: &[String],
    out: &mut Vec<SynthItem>,
) {
    extract_file_items_with_base(src, rel_path, mod_segs, 1, out);
}

fn extract_file_items_with_base(
    src: &str,
    rel_path: &str,
    mod_segs: &[String],
    base_line: usize,
    out: &mut Vec<SynthItem>,
) {
    let masked = mask_code_preserving_len(src);
    let mut line_of_byte = vec![base_line; src.len() + 1];
    let mut cur_line = base_line;
    for (idx, &b) in src.as_bytes().iter().enumerate() {
        line_of_byte[idx] = cur_line;
        if b == b'\n' {
            cur_line += 1;
        }
    }
    line_of_byte[src.len()] = cur_line;

    let spans = scan_top_level_spans(&masked);
    let mut pending_attrs: Vec<String> = Vec::new();
    for (start, end) in spans {
        let raw = &src[start..end];
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with("#![") {
            continue;
        }
        if trimmed.starts_with("#[") {
            pending_attrs.push(trimmed.to_owned());
            continue;
        }
        let attrs = std::mem::take(&mut pending_attrs);
        if attrs_skip_item(&attrs) {
            continue;
        }
        let attr_prefix = filter_attrs(&attrs);
        let item_masked = &masked[start..end];
        let header = item_header_text(raw, item_masked);
        let vis_stripped = strip_visibility(header.trim());
        if vis_stripped.starts_with("mod ") {
            if !trimmed.ends_with(';')
                && let Some(open_rel) = find_top_brace_in_masked(item_masked)
            {
                let mod_name = vis_stripped[4..]
                    .trim_start()
                    .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .next()
                    .unwrap_or("");
                if !mod_name.is_empty() && mod_name != "test" && mod_name != "tests" {
                    let close_rel = item_masked
                        .iter()
                        .rposition(|&b| b == b'}')
                        .unwrap_or(raw.len().saturating_sub(1));
                    if close_rel > open_rel {
                        let mut child_segs = mod_segs.to_vec();
                        child_segs.push(mod_name.to_owned());
                        let child_base = line_of_byte[start + open_rel + 1];
                        extract_file_items_with_base(
                            &raw[open_rel + 1..close_rel],
                            rel_path,
                            &child_segs,
                            child_base,
                            out,
                        );
                    }
                }
            }
            continue;
        }
        if vis_stripped.starts_with("extern crate") {
            continue;
        }
        if vis_stripped.starts_with("use ") && trimmed.ends_with(';') {
            push_split_use(mod_segs, rel_path, raw, out);
            continue;
        }
        if is_inherent_impl_header(vis_stripped)
            && let Some(open_rel) = find_top_brace_in_masked(item_masked)
        {
            let close_rel = item_masked
                .iter()
                .rposition(|&b| b == b'}')
                .unwrap_or(raw.len() - 1);
            let impl_hdr = raw[..open_rel].trim_end();
            let impl_offset = raw.find("impl").unwrap_or(0);
            let orig_impl_line = line_of_byte[start + impl_offset];
            let body_raw = &raw[open_rel + 1..close_rel];
            let body_masked = &item_masked[open_rel + 1..close_rel];
            let member_spans = scan_top_level_spans(body_masked);
            let mut m_attrs: Vec<String> = Vec::new();
            for (ms, me) in member_spans {
                let mraw = body_raw[ms..me].trim();
                if mraw.is_empty() {
                    continue;
                }
                if mraw.starts_with("#[") {
                    m_attrs.push(mraw.to_owned());
                    continue;
                }
                let mattrs = std::mem::take(&mut m_attrs);
                if attrs_skip_item(&mattrs) {
                    continue;
                }
                let m_prefix = filter_attrs(&mattrs);
                out.push(SynthItem {
                    mod_segs: mod_segs.to_vec(),
                    code: format!("{attr_prefix}{impl_hdr} {{\n{m_prefix}{mraw}\n}}"),
                    orig_rel_path: rel_path.to_owned(),
                    orig_impl_line: Some(orig_impl_line),
                    pruned: false,
                });
            }
            continue;
        }
        let orig_impl_line = is_impl_start(vis_stripped)
            .then(|| line_of_byte[start + raw.find("impl").unwrap_or(0)]);
        out.push(SynthItem {
            mod_segs: mod_segs.to_vec(),
            code: format!("{attr_prefix}{trimmed}"),
            orig_rel_path: rel_path.to_owned(),
            orig_impl_line,
            pruned: false,
        });
    }
}

fn mask_code_preserving_len(src: &str) -> Vec<u8> {
    let bytes = src.as_bytes();
    let mut out = bytes.to_vec();
    let (mut i, mut line_comment, mut block_depth) = (0usize, false, 0usize);
    while i < bytes.len() {
        if line_comment {
            if bytes[i] == b'\n' {
                line_comment = false;
            } else {
                out[i] = b' ';
            }
            i += 1;
            continue;
        }
        if block_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                out[i] = b' ';
                out[i + 1] = b' ';
                block_depth += 1;
                i += 2;
            } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                out[i] = b' ';
                out[i + 1] = b' ';
                block_depth -= 1;
                i += 2;
            } else {
                if bytes[i] != b'\n' {
                    out[i] = b' ';
                }
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            out[i] = b' ';
            out[i + 1] = b' ';
            line_comment = true;
            i += 2;
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            out[i] = b' ';
            out[i + 1] = b' ';
            block_depth = 1;
            i += 2;
            continue;
        }
        if bytes[i] == b'r' && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric()) {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j] == b'#' {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'"' {
                let hashes = j - (i + 1);
                out[j] = b' ';
                j += 1;
                while j < bytes.len() {
                    if bytes[j] == b'"'
                        && j + hashes < bytes.len()
                        && bytes[j + 1..j + 1 + hashes].iter().all(|&b| b == b'#')
                    {
                        for slot in &mut out[j..=j + hashes] {
                            *slot = b' ';
                        }
                        j += hashes + 1;
                        break;
                    }
                    if bytes[j] != b'\n' {
                        out[j] = b' ';
                    }
                    j += 1;
                }
                i = j;
                continue;
            }
        }
        if bytes[i] == b'"' {
            out[i] = b' ';
            i += 1;
            while i < bytes.len() {
                let b = bytes[i];
                if b != b'\n' {
                    out[i] = b' ';
                }
                if b == b'\\' && i + 1 < bytes.len() {
                    if bytes[i + 1] != b'\n' {
                        out[i + 1] = b' ';
                    }
                    i += 2;
                    continue;
                }
                i += 1;
                if b == b'"' {
                    break;
                }
            }
            continue;
        }
        if bytes[i] == b'\''
            && let Some(end) = match_char_lit(bytes, i)
        {
            for slot in &mut out[i..=end] {
                if *slot != b'\n' {
                    *slot = b' ';
                }
            }
            i = end + 1;
            continue;
        }
        i += 1;
    }
    out
}

fn match_char_lit(bytes: &[u8], start: usize) -> Option<usize> {
    let mut j = start + 1;
    if j >= bytes.len() {
        return None;
    }
    if bytes[j] == b'\\' {
        j += 1;
        while j < bytes.len() && bytes[j] != b'\'' && bytes[j] != b'\n' && j - start < 10 {
            j += 1;
        }
        return (j < bytes.len() && bytes[j] == b'\'').then_some(j);
    }
    if j + 1 < bytes.len() && bytes[j + 1] == b'\'' && bytes[j] != b'\n' {
        return Some(j + 1);
    }
    None
}

fn scan_top_level_spans(masked: &[u8]) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let (mut i, mut start) = (0usize, 0usize);
    let (mut brace, mut paren, mut brk) = (0usize, 0usize, 0usize);
    let mut in_attr = false;
    while i < masked.len() {
        let b = masked[i];
        if brace == 0 && paren == 0 && brk == 0 {
            if b.is_ascii_whitespace() {
                if start == i {
                    start = i + 1;
                }
                i += 1;
                continue;
            }
            if b == b'#' && i + 1 < masked.len() && (masked[i + 1] == b'[' || masked[i + 1] == b'!')
            {
                in_attr = true;
            }
        }
        match b {
            b'{' => brace += 1,
            b'}' => {
                brace = brace.saturating_sub(1);
                if brace == 0 && paren == 0 && brk == 0 && !in_attr {
                    spans.push((start, i + 1));
                    start = i + 1;
                }
            }
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b'[' => brk += 1,
            b']' => {
                brk = brk.saturating_sub(1);
                if in_attr && brk == 0 && brace == 0 && paren == 0 {
                    in_attr = false;
                    spans.push((start, i + 1));
                    start = i + 1;
                }
            }
            b';' if brace == 0 && paren == 0 && brk == 0 && !in_attr => {
                spans.push((start, i + 1));
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    if start < masked.len() && masked[start..].iter().any(|b| !b.is_ascii_whitespace()) {
        spans.push((start, masked.len()));
    }
    spans
}

fn attrs_skip_item(attrs: &[String]) -> bool {
    attrs
        .iter()
        .any(|a| a.contains("cfg(test)") || a.contains("cfg(all(test"))
}

fn filter_attrs(attrs: &[String]) -> String {
    const STD_DERIVES: [&str; 9] = [
        "Clone",
        "Copy",
        "Debug",
        "Default",
        "PartialEq",
        "Eq",
        "PartialOrd",
        "Ord",
        "Hash",
    ];
    let mut out = String::new();
    for attr in attrs {
        let t = attr.trim();
        if t.starts_with("#[repr(") {
            let _ = writeln!(out, "{t}");
            continue;
        }
        if let Some(inner) = t
            .strip_prefix("#[derive(")
            .and_then(|s| s.strip_suffix(")]"))
        {
            let kept: Vec<&str> = inner
                .split(',')
                .map(str::trim)
                .filter(|d| STD_DERIVES.contains(d))
                .collect();
            if !kept.is_empty() {
                let _ = writeln!(out, "#[derive({})]", kept.join(", "));
            }
        }
    }
    out
}

fn item_header_text<'a>(raw: &'a str, masked: &[u8]) -> &'a str {
    let end = find_top_brace_in_masked(masked).unwrap_or(raw.len());
    &raw[..end]
}

fn find_top_brace_in_masked(masked: &[u8]) -> Option<usize> {
    let (mut paren, mut brk) = (0usize, 0usize);
    for (i, &b) in masked.iter().enumerate() {
        match b {
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b'[' => brk += 1,
            b']' => brk = brk.saturating_sub(1),
            b'{' if paren == 0 && brk == 0 => return Some(i),
            _ => {}
        }
    }
    None
}

fn strip_visibility(mut s: &str) -> &str {
    if let Some(rest) = s.strip_prefix("pub") {
        let t = rest.trim_start();
        if let Some(in_parens) = t.strip_prefix('(')
            && let Some(close) = in_parens.find(')')
        {
            s = in_parens[close + 1..].trim_start();
        } else if rest.starts_with(char::is_whitespace) {
            s = t;
        }
    }
    s
}

fn is_inherent_impl_header(vis_stripped: &str) -> bool {
    if !is_impl_start(vis_stripped) {
        return false;
    }
    let mut ang = 0usize;
    let bytes = vis_stripped.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'<' => ang += 1,
            b'>' => ang = ang.saturating_sub(1),
            b'f' if ang == 0
                && i > 0
                && bytes[i - 1].is_ascii_whitespace()
                && vis_stripped[i..].starts_with("for")
                && vis_stripped[i + 3..].starts_with(char::is_whitespace) =>
            {
                return false;
            }
            _ => {}
        }
        i += 1;
    }
    true
}

fn push_split_use(mod_segs: &[String], rel_path: &str, raw: &str, out: &mut Vec<SynthItem>) {
    let t = raw.trim();
    if let Some(semi) = t.strip_suffix(';')
        && let Some(use_pos) = semi.find("use ")
        && semi[use_pos..].contains('{')
    {
        let vis_prefix = &semi[..use_pos + 4];
        let path_body = semi[use_pos + 4..].trim();
        let mut expanded = Vec::new();
        expand_use_tree(vis_prefix, "", path_body, &mut expanded);
        if !expanded.is_empty() {
            let mut seen = BTreeSet::new();
            for stmt in expanded {
                if seen.insert(stmt.clone()) {
                    out.push(SynthItem {
                        mod_segs: mod_segs.to_vec(),
                        code: stmt,
                        orig_rel_path: rel_path.to_owned(),
                        orig_impl_line: None,
                        pruned: false,
                    });
                }
            }
            return;
        }
    }
    out.push(SynthItem {
        mod_segs: mod_segs.to_vec(),
        code: t.to_owned(),
        orig_rel_path: rel_path.to_owned(),
        orig_impl_line: None,
        pruned: false,
    });
}

fn expand_use_tree(vis_prefix: &str, prefix: &str, body: &str, out: &mut Vec<String>) {
    for part in split_use_commas(body) {
        if let Some(open) = part.find('{')
            && let Some(close) = part.rfind('}')
        {
            let sub_prefix = format!("{prefix}{}", part[..open].trim());
            expand_use_tree(vis_prefix, &sub_prefix, &part[open + 1..close], out);
        } else if part == "self" {
            let trimmed = prefix.trim_end_matches("::");
            if !trimmed.is_empty() {
                out.push(format!("{vis_prefix}{trimmed};"));
            }
        } else if !part.is_empty() {
            out.push(format!("{vis_prefix}{prefix}{part};"));
        }
    }
}

fn split_use_commas(s: &str) -> Vec<&str> {
    let (mut out, mut depth, mut start) = (Vec::new(), 0usize, 0usize);
    for (i, b) in s.bytes().enumerate() {
        match b {
            b'{' => depth += 1,
            b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                let piece = s[start..i].trim();
                if !piece.is_empty() {
                    out.push(piece);
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}
