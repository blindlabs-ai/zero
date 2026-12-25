//! Unified static safety/UB and Zen/Xeon microarchitectural performance linter.
//!
//! Reuses `scanner::mask_rust_source` and `scanner::scan_module_items` directly
//! with zero lexical duplication, and audits EVERY file including `HostShell`.

pub mod alloc_audit;
pub mod debt_baseline;
pub mod soc2_gate;
pub use alloc_audit::*;
mod perf;
mod width;
mod width_eval;
mod width_types;

use std::path::Path;
use std::time::Instant;

pub use perf::{PerfFinding, PerfRule, PerfSeverity};
pub(crate) use width::infer_fn_shift_lhs_width;
pub(crate) use width_types::parse_int_ty_width;

use perf::{rattle_finding_to_perf, scan_perf_in_fn};

use crate::audit::scanner::{
    collect_rust_files, is_ident_byte, mask_rust_source, parallel_map_indexed, scan_module_items,
};
use crate::fe::rattle::lint_nd::{is_nostd_kernel_source, lint_rattle_nd_module_header};

/// Severity of a static safety/UB finding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Severity {
    Error,
    Warning,
}

impl Severity {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
        }
    }
}

/// Static safety/UB lint category.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LintKind {
    UnsafeBlock,
    RawPtrProvenance,
    Transmute,
    UncheckedIndex,
    UninitAccess,
    ClampCall,
    AllowAttr,
    ExpectAttr,
    UnfinishedMacro,
    ShiftOverflow,
    DivByZero,
    NonAscii,
    UnguardedIndex,
    PanicCall,
    NegLitUsizeCast,
}

const LINT_KIND_NAMES: [&str; 15] = [
    "unsafe_block",
    "raw_ptr_provenance",
    "transmute",
    "unchecked_index",
    "uninit_access",
    "clamp_call",
    "allow_attr",
    "expect_attr",
    "unfinished_macro",
    "shift_overflow",
    "div_by_zero",
    "non_ascii",
    "unguarded_index",
    "panic_call",
    "neg_lit_usize_cast",
];

impl LintKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        LINT_KIND_NAMES[self as usize]
    }
}

/// Single safety/UB lint finding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LintFinding {
    pub file: String,
    pub line: usize,
    pub col: usize,
    pub severity: Severity,
    pub kind: LintKind,
    pub snippet: String,
}

/// Configuration flags controlling `scan_rust_source_with_opts` and `scan_crate_dir_with_opts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LintOptions {
    pub exclude_cfg_test: bool,
    pub audit_external: bool,
    pub include_perf: bool,
    pub no_ledger: bool,
}

impl Default for LintOptions {
    fn default() -> Self {
        Self::self_audit()
    }
}

impl LintOptions {
    /// Strict first-party self-audit preset.
    #[must_use]
    pub const fn self_audit() -> Self {
        Self {
            exclude_cfg_test: true,
            audit_external: false,
            include_perf: true,
            no_ledger: false,
        }
    }

    /// External third-party crate audit preset.
    #[must_use]
    pub const fn external_audit() -> Self {
        Self {
            exclude_cfg_test: true,
            audit_external: true,
            include_perf: true,
            no_ledger: false,
        }
    }
}

/// Aggregated lint + microarchitectural perf audit report.
#[derive(Clone, Debug, Default)]
pub struct LintReport {
    pub files_scanned: usize,
    pub lines_scanned: usize,
    pub bytes_scanned: usize,
    pub elapsed_us: u64,
    pub findings: Vec<LintFinding>,
    pub perf_findings: Vec<PerfFinding>,
}

impl LintReport {
    #[must_use]
    pub fn error_count(&self) -> usize {
        self.findings
            .iter()
            .filter(|f| f.severity == Severity::Error)
            .count()
    }

    #[must_use]
    pub fn warning_count(&self) -> usize {
        self.findings
            .iter()
            .filter(|f| f.severity == Severity::Warning)
            .count()
    }

    #[must_use]
    pub fn perf_high_count(&self) -> usize {
        self.perf_findings
            .iter()
            .filter(|f| f.severity == PerfSeverity::High)
            .count()
    }

    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.error_count() == 0
    }
}

fn prev_non_ws(b: &[u8], mut i: usize) -> Option<(usize, u8)> {
    i = i.min(b.len());
    while i > 0 {
        i -= 1;
        if let Some(&c) = b.get(i).filter(|c| !c.is_ascii_whitespace()) {
            return Some((i, c));
        }
    }
    None
}

fn next_non_ws(b: &[u8], mut i: usize) -> Option<(usize, u8)> {
    while let Some(&c) = b.get(i) {
        if !c.is_ascii_whitespace() {
            return Some((i, c));
        }
        i += 1;
    }
    None
}

fn is_int_type_suffix(s: &str) -> bool {
    matches!(
        s,
        "u8" | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
    )
}

fn parse_standalone_shift_rhs(mlines: &[&str], line_idx: usize, d0: usize) -> Option<u64> {
    let ml = mlines.get(line_idx)?;
    let b = ml.as_bytes();
    let n = b.len();
    let mut d1 = d0;
    let mut sh = 0u64;
    while d1 < n && (b[d1].is_ascii_digit() || b[d1] == b'_') {
        if b[d1].is_ascii_digit() {
            sh = sh.checked_mul(10)?.checked_add(u64::from(b[d1] - b'0'))?;
        }
        d1 += 1;
    }
    if d1 < n && matches!(b[d1], b'x' | b'X' | b'b' | b'B' | b'o' | b'O' | b'.') {
        return None;
    }
    let mut lit_end = d1;
    if lit_end < n && is_ident_byte(b[lit_end]) {
        let suf_start = lit_end;
        while lit_end < n && is_ident_byte(b[lit_end]) {
            lit_end += 1;
        }
        if !is_int_type_suffix(&ml[suf_start..lit_end]) {
            return None;
        }
    }
    let mut rem_line = line_idx;
    let mut rem_col = lit_end;
    let next_tok = loop {
        let Some(&line_str) = mlines.get(rem_line) else {
            break None;
        };
        if let Some((pos, ch)) = next_non_ws(line_str.as_bytes(), rem_col) {
            break Some((line_str.as_bytes(), pos, ch));
        }
        rem_line += 1;
        rem_col = 0;
    };
    let Some((nb, pos, ch)) = next_tok else {
        return Some(sh);
    };
    let next2 = nb.get(pos + 1).copied();
    let standalone = matches!(ch, b';' | b',' | b')' | b']' | b'}' | b'|' | b'^' | b'&')
        || (matches!(ch, b'=' | b'!') && next2 == Some(b'='))
        || (ch == b'<' && next2 != Some(b'<'))
        || (ch == b'>' && next2 != Some(b'>'));
    standalone.then_some(sh)
}

fn is_neg_shift_rhs(mlines: &[&str], line_idx: usize, start: usize) -> bool {
    let Some(&ml) = mlines.get(line_idx) else {
        return false;
    };
    let b = ml.as_bytes();
    let n = b.len();
    let mut p = start;
    let mut has_paren = false;
    if b.get(p) == Some(&b'(') {
        has_paren = true;
        let Some((np, nc)) = next_non_ws(b, p + 1) else {
            return false;
        };
        if nc != b'-' {
            return false;
        }
        p = np;
    } else if b.get(p) != Some(&b'-') {
        return false;
    }
    let Some((d0, dc)) = next_non_ws(b, p + 1) else {
        return false;
    };
    if !dc.is_ascii_digit() {
        return false;
    }
    let mut end = d0;
    while end < n && (b[end].is_ascii_digit() || b[end] == b'_') {
        end += 1;
    }
    if end < n && is_ident_byte(b[end]) {
        let suf_s = end;
        while end < n && is_ident_byte(b[end]) {
            end += 1;
        }
        if !is_int_type_suffix(&ml[suf_s..end]) {
            return false;
        }
    }
    if has_paren {
        let Some((cp, b')')) = next_non_ws(b, end) else {
            return false;
        };
        end = cp + 1;
    }
    match next_non_ws(b, end) {
        None => true,
        Some((pos, ch)) => {
            let next2 = b.get(pos + 1).copied();
            matches!(ch, b';' | b',' | b')' | b']' | b'}' | b'|' | b'^' | b'&')
                || (matches!(ch, b'=' | b'!') && next2 == Some(b'='))
                || (ch == b'<' && next2 != Some(b'<'))
                || (ch == b'>' && next2 != Some(b'>'))
        }
    }
}

fn is_attr_prefix(b: &[u8], ident_start: usize) -> bool {
    let Some((lb, b'[')) = prev_non_ws(b, ident_start) else {
        return false;
    };
    match prev_non_ws(b, lb) {
        Some((_, b'#')) => true,
        Some((bang, b'!')) => matches!(prev_non_ws(b, bang), Some((_, b'#'))),
        _ => false,
    }
}

fn has_ident_tok(line: &str, tok: &str) -> bool {
    let mut r = line;
    while let Some(p) = r.find(tok) {
        let a = &r[p + tok.len()..];
        if (p == 0 || !is_ident_byte(r.as_bytes()[p - 1]))
            && !a.as_bytes().first().is_some_and(|&c| is_ident_byte(c))
        {
            return true;
        }
        r = a;
    }
    false
}

fn is_reserved_initialized_set_len(mlines: &[&str], line_idx: usize, start: usize) -> bool {
    let Some(&ml) = mlines.get(line_idx) else {
        return false;
    };
    let b = ml.as_bytes();
    let Some((dot_pos, b'.')) = prev_non_ws(b, start) else {
        return false;
    };
    let Some((recv_end, rc)) = prev_non_ws(b, dot_pos) else {
        return false;
    };
    if !is_ident_byte(rc) {
        return false;
    }
    let mut recv_start = recv_end + 1;
    while recv_start > 0 && b.get(recv_start - 1).is_some_and(|&c| is_ident_byte(c)) {
        recv_start -= 1;
    }
    let recv = ml.get(recv_start..=recv_end).unwrap_or("");
    if recv.is_empty() {
        return false;
    }
    let mut fn_s = line_idx;
    while fn_s > 0 && line_idx - fn_s < 80 && !mlines.get(fn_s).is_some_and(|l| l.contains("fn ")) {
        fn_s -= 1;
    }
    let mut res_idx = None;
    for (idx, &l) in mlines.get(fn_s..line_idx).unwrap_or(&[]).iter().enumerate() {
        if has_ident_tok(l, recv)
            && (l.contains(".reserve(")
                || l.contains(".reserve_exact(")
                || l.contains("with_capacity("))
        {
            res_idx = Some(fn_s + idx);
        }
    }
    let Some(r_idx) = res_idx else {
        return false;
    };
    let is_write = |s: &str| {
        s.contains(".write(")
            || s.contains("::write(")
            || s.contains("copy_nonoverlapping(")
            || s.contains("write_bytes(")
            || s.contains(".fill(")
    };
    mlines
        .get(r_idx..line_idx)
        .unwrap_or(&[])
        .iter()
        .any(|&l| is_write(l))
        || ml.get(..start).is_some_and(is_write)
}

fn is_neg_lit_unsigned_cast(ml: &str, as_start: usize, as_end: usize) -> bool {
    let b = ml.as_bytes();
    let Some((ts, tc)) = next_non_ws(b, as_end) else {
        return false;
    };
    if !tc.is_ascii_alphabetic() {
        return false;
    }
    let mut te = ts;
    while te < b.len() && is_ident_byte(b[te]) {
        te += 1;
    }
    let dst_ty = &ml[ts..te];
    if !matches!(dst_ty, "usize" | "u64" | "u32" | "u16" | "u8" | "u128") {
        return false;
    }
    let Some((mut p, mut ch)) = prev_non_ws(b, as_start) else {
        return false;
    };
    let mut parens = 0usize;
    while ch == b')' {
        parens += 1;
        let Some((np, nc)) = prev_non_ws(b, p) else {
            return false;
        };
        p = np;
        ch = nc;
    }
    if !is_ident_byte(ch) {
        return false;
    }
    let mut ls = p;
    while ls > 0 && is_ident_byte(b[ls - 1]) {
        ls -= 1;
    }
    if !b[ls].is_ascii_digit() || matches!(prev_non_ws(b, ls), Some((_, b'.'))) {
        return false;
    }
    let mut body = &ml[ls..=p];
    let mut src_suf = None;
    for suf in ["isize", "i128", "i64", "i32", "i16", "i8"] {
        if let Some(s) = body.strip_suffix(suf) {
            src_suf = Some(suf);
            body = s;
            break;
        }
    }
    let same_width_bitcast = matches!(
        (src_suf, dst_ty),
        (Some("isize"), "usize")
            | (Some("i128"), "u128")
            | (Some("i64"), "u64")
            | (Some("i32"), "u32")
            | (Some("i16"), "u16")
            | (Some("i8"), "u8")
    );
    if same_width_bitcast {
        return false;
    }
    let (is_hex, digits) =
        if let Some(d) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
            (true, d)
        } else {
            (
                false,
                body.strip_prefix("0b")
                    .or_else(|| body.strip_prefix("0B"))
                    .or_else(|| body.strip_prefix("0o"))
                    .or_else(|| body.strip_prefix("0O"))
                    .unwrap_or(body),
            )
        };
    let ok_d = |c: u8| {
        if is_hex {
            c.is_ascii_hexdigit()
        } else {
            c.is_ascii_digit()
        }
    };
    if digits.is_empty()
        || !digits.bytes().all(|c| ok_d(c) || c == b'_')
        || !digits.bytes().any(|c| ok_d(c) && c != b'0')
    {
        return false;
    }
    let Some((mut anchor, b'-')) = prev_non_ws(b, ls) else {
        return false;
    };
    for _ in 0..parens {
        let Some((lp, b'(')) = prev_non_ws(b, anchor) else {
            return false;
        };
        anchor = lp;
    }
    let Some((q, qc)) = prev_non_ws(b, anchor) else {
        return true;
    };
    if matches!(qc, b')' | b']') {
        return false;
    }
    if is_ident_byte(qc) {
        let mut ws_i = q;
        while ws_i > 0 && is_ident_byte(b[ws_i - 1]) {
            ws_i -= 1;
        }
        return matches!(
            &ml[ws_i..=q],
            "return" | "else" | "in" | "match" | "if" | "while" | "break"
        );
    }
    true
}

/// Scans a single Rust source string for static safety/UB and Zen/Xeon perf defects.
#[must_use]
pub fn scan_rust_source_with_opts(file: &str, src: &str, opts: LintOptions) -> LintReport {
    let t0 = Instant::now();
    let masked_bytes = mask_rust_source(src.as_bytes());
    let masked = String::from_utf8_lossy(&masked_bytes);
    let raw_lines: Vec<&str> = src.lines().collect();
    let mlines: Vec<&str> = masked.lines().collect();

    let mut test_lines = vec![false; mlines.len()];
    {
        let (mut pending, mut depth, mut delim) = (false, 0usize, 0usize);
        for (slot, &ml) in test_lines.iter_mut().zip(&mlines) {
            if depth == 0
                && (ml.contains("#[test]")
                    || (ml.contains('#')
                        && (ml.contains("cfg(test)")
                            || ml.contains("cfg(kani)")
                            || ml.contains("cfg(all(test"))))
            {
                pending = true;
            }
            if pending || depth > 0 {
                *slot = true;
            }
            for &c in ml.as_bytes() {
                if depth > 0 {
                    if c == b'{' {
                        depth += 1;
                    } else if c == b'}' {
                        depth -= 1;
                    }
                } else if pending {
                    match c {
                        b'(' | b'[' => delim += 1,
                        b')' | b']' => delim = delim.saturating_sub(1),
                        b'{' if delim == 0 => {
                            depth = 1;
                            pending = false;
                        }
                        b';' if delim == 0 => pending = false,
                        _ => {}
                    }
                }
            }
        }
    }

    let skip_tests = opts.exclude_cfg_test || opts.audit_external;
    let has_shifts = src.contains("<<") || src.contains(">>");
    let scan = (opts.include_perf || has_shifts).then(|| scan_module_items(src, skip_tests));
    let shift_widths = scan
        .as_ref()
        .filter(|_| has_shifts)
        .map(width::collect_file_shift_widths)
        .unwrap_or_default();
    let mut findings = Vec::new();
    let mut push = |line: usize, col: usize, severity: Severity, kind: LintKind, raw: &str| {
        if opts.audit_external
            && !matches!(
                kind,
                LintKind::ShiftOverflow | LintKind::DivByZero | LintKind::NegLitUsizeCast
            )
        {
            return;
        }
        findings.push(LintFinding {
            file: file.to_owned(),
            line,
            col: col + 1,
            severity,
            kind,
            snippet: raw.trim().chars().take(96).collect(),
        });
    };

    for (line_idx, &raw) in raw_lines.iter().enumerate().take(mlines.len()) {
        let in_test = test_lines.get(line_idx).copied().unwrap_or(false);
        if skip_tests && in_test {
            continue;
        }
        let line_no = line_idx + 1;
        if let Some(col) = raw.as_bytes().iter().position(|&c| c >= 0x80) {
            push(line_no, col, Severity::Error, LintKind::NonAscii, raw);
        }
        let ml = mlines[line_idx];
        let b = ml.as_bytes();
        let n = b.len();
        let mut shift_ord = 0usize;
        let mut i = 0usize;
        while i < n {
            if b[i].is_ascii_alphabetic() || b[i] == b'_' {
                let start = i;
                while i < n && is_ident_byte(b[i]) {
                    i += 1;
                }
                let tok = &ml[start..i];
                let end = i;
                match tok {
                    "unsafe"
                        if matches!(
                            next_non_ws(b, end),
                            Some((_, b'{' | b'f' | b'i' | b't' | b'e'))
                        ) =>
                    {
                        push(line_no, start, Severity::Error, LintKind::UnsafeBlock, raw);
                    }
                    "transmute" | "transmute_copy" => {
                        push(line_no, start, Severity::Error, LintKind::Transmute, raw);
                    }
                    "from_raw_parts" | "from_raw_parts_mut"
                        if ml[..start].trim_end().ends_with("slice::") =>
                    {
                        push(
                            line_no,
                            start,
                            Severity::Error,
                            LintKind::RawPtrProvenance,
                            raw,
                        );
                    }
                    "addr_of_mut" | "drop_in_place" | "from_raw" => {
                        push(
                            line_no,
                            start,
                            Severity::Error,
                            LintKind::RawPtrProvenance,
                            raw,
                        );
                    }
                    "read" | "write" | "copy" | "copy_nonoverlapping"
                        if ml[..start].trim_end().ends_with("ptr::") =>
                    {
                        push(
                            line_no,
                            start,
                            Severity::Error,
                            LintKind::RawPtrProvenance,
                            raw,
                        );
                    }
                    "get_unchecked" | "get_unchecked_mut" => {
                        push(
                            line_no,
                            start,
                            Severity::Error,
                            LintKind::UncheckedIndex,
                            raw,
                        );
                    }
                    "assume_init" | "assume_init_read" | "assume_init_ref" | "assume_init_mut"
                    | "uninitialized" => {
                        push(line_no, start, Severity::Error, LintKind::UninitAccess, raw);
                    }
                    "set_len" if !is_reserved_initialized_set_len(&mlines, line_idx, start) => {
                        push(line_no, start, Severity::Error, LintKind::UninitAccess, raw);
                    }
                    "clamp"
                        if (matches!(prev_non_ws(b, start), Some((_, b'.')))
                            || matches!(prev_non_ws(b, start), Some((c, b':')) if matches!(prev_non_ws(b, c), Some((_, b':')))))
                            && matches!(next_non_ws(b, end), Some((_, b'('))) =>
                    {
                        push(line_no, start, Severity::Error, LintKind::ClampCall, raw);
                    }
                    "allow"
                        if is_attr_prefix(b, start)
                            && matches!(next_non_ws(b, end), Some((_, b'('))) =>
                    {
                        push(line_no, start, Severity::Error, LintKind::AllowAttr, raw);
                    }
                    "expect"
                        if is_attr_prefix(b, start)
                            && matches!(next_non_ws(b, end), Some((_, b'('))) =>
                    {
                        push(line_no, start, Severity::Error, LintKind::ExpectAttr, raw);
                    }
                    "unwrap" | "expect"
                        if !in_test
                            && matches!(prev_non_ws(b, start), Some((_, b'.')))
                            && matches!(next_non_ws(b, end), Some((_, b'('))) =>
                    {
                        push(line_no, start, Severity::Error, LintKind::PanicCall, raw);
                    }
                    "panic" | "unreachable"
                        if !in_test
                            && matches!(next_non_ws(b, end), Some((bang, b'!')) if matches!(next_non_ws(b, bang + 1), Some((_, b'(')))) =>
                    {
                        push(line_no, start, Severity::Error, LintKind::PanicCall, raw);
                    }
                    "todo" | "unimplemented" if matches!(next_non_ws(b, end), Some((bang, b'!')) if matches!(next_non_ws(b, bang + 1), Some((_, b'(')))) =>
                    {
                        push(
                            line_no,
                            start,
                            Severity::Error,
                            LintKind::UnfinishedMacro,
                            raw,
                        );
                    }
                    "as" => {
                        if let Some((star, b'*')) = next_non_ws(b, end) {
                            let rest = ml[star + 1..].trim_start();
                            if rest.starts_with("const") || rest.starts_with("mut") {
                                push(
                                    line_no,
                                    start,
                                    Severity::Error,
                                    LintKind::RawPtrProvenance,
                                    raw,
                                );
                            }
                        } else if is_neg_lit_unsigned_cast(ml, start, end) {
                            push(
                                line_no,
                                start,
                                Severity::Error,
                                LintKind::NegLitUsizeCast,
                                raw,
                            );
                        }
                    }
                    _ => {
                        let kw = matches!(
                            tok,
                            "let"
                                | "const"
                                | "static"
                                | "type"
                                | "struct"
                                | "enum"
                                | "fn"
                                | "pub"
                                | "mut"
                                | "return"
                                | "if"
                                | "else"
                                | "match"
                                | "in"
                                | "where"
                                | "as"
                                | "vec"
                                | "Some"
                                | "Ok"
                                | "Err"
                        );
                        if !in_test && end < b.len() && b[end] == b'[' && !kw {
                            if let Some(rel) = ml[end + 1..].find(']') {
                                let inner = ml[end + 1..end + 1 + rel].trim();
                                let wrap_idx = inner.contains("wrapping_sub(")
                                    && !inner.contains('&')
                                    && !inner.contains('%');
                                let simple = inner.is_empty()
                                    || inner.contains(';')
                                    || inner.contains("..")
                                    || inner.contains('&')
                                    || inner.contains('%')
                                    || inner.bytes().all(|c| c.is_ascii_digit() || c == b'_')
                                    || inner.bytes().all(|c| {
                                        c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_'
                                    });
                                let guarded = mlines[line_idx.saturating_sub(15)..=line_idx]
                                    .iter()
                                    .any(|l| {
                                        l.contains(".len()")
                                            || l.contains("assert")
                                            || l.contains("0..")
                                            || l.contains(".get(")
                                            || l.contains(".min(")
                                            || l.contains("if ")
                                            || l.contains("while ")
                                    });
                                if wrap_idx || (!simple && !guarded) {
                                    push(
                                        line_no,
                                        start,
                                        Severity::Warning,
                                        LintKind::UnguardedIndex,
                                        raw,
                                    );
                                }
                            }
                        }
                    }
                }
            } else if i + 1 < n
                && ((b[i] == b'<' && b[i + 1] == b'<') || (b[i] == b'>' && b[i + 1] == b'>'))
            {
                let op_col = i;
                i += 2 + usize::from(i + 2 < n && b[i + 2] == b'=');
                if let Some((d0, c)) = next_non_ws(b, i) {
                    if c.is_ascii_digit() {
                        let cur_ord = shift_ord;
                        shift_ord += 1;
                        let lhs_w = u64::from(
                            shift_widths
                                .get(&(line_no, cur_ord))
                                .copied()
                                .unwrap_or(128),
                        );
                        if parse_standalone_shift_rhs(&mlines, line_idx, d0)
                            .is_some_and(|sh| sh >= lhs_w)
                        {
                            push(
                                line_no,
                                op_col,
                                Severity::Error,
                                LintKind::ShiftOverflow,
                                raw,
                            );
                        }
                    } else if (c == b'-' || c == b'(') && is_neg_shift_rhs(&mlines, line_idx, d0) {
                        push(
                            line_no,
                            op_col,
                            Severity::Error,
                            LintKind::ShiftOverflow,
                            raw,
                        );
                    }
                }
            } else if b[i] == b'/' || b[i] == b'%' {
                let op_col = i;
                i += 1 + usize::from(i + 1 < n && b[i + 1] == b'=');
                if let Some((z, b'0')) = next_non_ws(b, i) {
                    if match b.get(z + 1).copied() {
                        None | Some(b'i' | b'u') => true,
                        Some(c) => !c.is_ascii_alphanumeric() && c != b'_' && c != b'.',
                    } {
                        push(line_no, op_col, Severity::Error, LintKind::DivByZero, raw);
                    }
                }
            } else {
                i += 1;
            }
        }
    }

    let mut perf_findings = Vec::new();
    if opts.include_perf
        && let Some(scan) = scan.as_ref()
    {
        let is_nostd_mod = is_nostd_kernel_source(file, &masked);
        let mut mod_rattle = Vec::new();
        lint_rattle_nd_module_header(file, &masked, &test_lines, &mut mod_rattle);
        for rf in mod_rattle {
            perf_findings.push(rattle_finding_to_perf(rf));
        }
        for func in &scan.fns {
            scan_perf_in_fn(file, scan, func, is_nostd_mod, &mut perf_findings);
        }
    }

    LintReport {
        files_scanned: 1,
        lines_scanned: raw_lines.len(),
        bytes_scanned: src.len(),
        elapsed_us: t0.elapsed().as_micros() as u64,
        findings,
        perf_findings,
    }
}

/// Recursively scans all `.rs` files under `dir` (or a single `.rs` file) using scoped parallelism.
pub fn scan_crate_dir_with_opts(
    dir: &Path,
    skip: &[String],
    opts: LintOptions,
) -> Result<LintReport, String> {
    let t0 = Instant::now();
    let exclude_tests = opts.exclude_cfg_test || opts.audit_external;
    let files = collect_rust_files(dir, skip, exclude_tests)?;
    let per_file = parallel_map_indexed(&files, |_, path| {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok::<_, String>(scan_rust_source_with_opts(
            &path.display().to_string(),
            &text,
            opts,
        ))
    });
    let mut report = LintReport::default();
    for item in per_file {
        let sub = item?;
        report.files_scanned += sub.files_scanned;
        report.lines_scanned += sub.lines_scanned;
        report.bytes_scanned += sub.bytes_scanned;
        report.findings.extend(sub.findings);
        report.perf_findings.extend(sub.perf_findings);
    }
    if !opts.audit_external && !opts.no_ledger {
        let _ = debt_baseline::apply_auto_debt_baseline(&mut report, dir)?;
    }
    report.elapsed_us = t0.elapsed().as_micros() as u64;
    Ok(report)
}
