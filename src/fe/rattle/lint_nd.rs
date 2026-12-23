// Copyright 2026 BlindLabs
//! Native Rattle `#![no_std]` Nd and GPR spill-hazard linter for both `.rt` and `.rs`.
//!
//! Reuses `crate::audit::scanner` directly (zero lexical duplication) to flag:
//! - `RATTLE_ND_BRANCHY_MOD`: branchy `%` / `if x >= q { x -= q; }` / `while x >= q` in loops.
//! - `RATTLE_ND_SPILL_HAZARD`: >= 8 live loop-carried scalar accumulators in one inner loop.
//! - `RATTLE_NOSTD_EFFECT_LEAK`: hidden `std::` / `alloc::` / heap / `HostEffect` leaks in `#![no_std]`.
//! - `RATTLE_ND_NONCANONICAL_INDEX`: non-constant chunk indexing or parent-slice bypass in `chunks_exact`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::audit::scanner::{
    LexTok, ModuleScan, ScannedFn, TokKind, id_at, is_id, is_ident_byte, is_sym, line_at,
    mask_rust_source, scan_module_items, skip_pair, skip_to_lbrace,
};

/// Zen 2 safe live loop-carried scalar accumulator threshold before GPR spilling.
///
/// Zen 2 provides 14 allocatable GPRs (16 - rsp - rbp); 8-state loops such as
/// `Sha256::compress_block` (`a..h`) fit cleanly with `rsp_mem == 0`, while >= 10
/// loop-carried accumulators plus loop pointers/IV/temporaries exceed the safe budget.
pub const MAX_SAFE_LOOP_ACCUMS: usize = 10;

/// Native Rattle Nd contract rule code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RattleNdRule {
    BranchyMod,
    SpillHazard,
    NostdEffectLeak,
    NoncanonicalIndex,
}

impl RattleNdRule {
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::BranchyMod => "RATTLE_ND_BRANCHY_MOD",
            Self::SpillHazard => "RATTLE_ND_SPILL_HAZARD",
            Self::NostdEffectLeak => "RATTLE_NOSTD_EFFECT_LEAK",
            Self::NoncanonicalIndex => "RATTLE_ND_NONCANONICAL_INDEX",
        }
    }
}

/// Severity tier for Rattle Nd contract findings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RattleNdSeverity {
    Medium,
    High,
}

/// Finding emitted by the native Rattle Nd and `#![no_std]` contract linter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RattleNdFinding {
    pub file: String,
    pub line: usize,
    pub end_line: usize,
    pub fn_name: String,
    pub rule: RattleNdRule,
    pub severity: RattleNdSeverity,
    pub penalty_cycles: u64,
    pub summary: String,
    pub suggestion: String,
}

/// Returns `true` when `file` is a `.rt` module or `masked_src` declares `#![no_std]` or
/// `#![dialect(Rust)]` outside comments and string literals.
#[must_use]
pub fn is_nostd_kernel_source(file: &str, masked_src: &str) -> bool {
    if Path::new(file).extension().and_then(|e| e.to_str()) == Some("rt") {
        return true;
    }
    for line in masked_src.lines().take(64) {
        let t = line.trim();
        if t == "#![no_std]" || t == "#![dialect(Rust)]" {
            return true;
        }
    }
    false
}

fn is_pow2_or_const_denom(toks: &[LexTok], idx: usize, consts: &BTreeMap<String, i64>) -> bool {
    let mut p = idx;
    while p < toks.len() && is_sym(toks, p, "(") {
        p += 1;
    }
    match toks.get(p).map(|t| &t.kind) {
        Some(TokKind::Int(v, _)) => *v > 0 && v.is_power_of_two(),
        Some(TokKind::Ident(id)) => {
            if let Some(&c) = consts.get(id) {
                c > 0 && (c as u64).is_power_of_two()
            } else {
                id.bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
            }
        }
        _ => false,
    }
}

fn is_heap_type_name(id: &str) -> bool {
    matches!(
        id,
        "Vec"
            | "Box"
            | "String"
            | "BTreeMap"
            | "BTreeSet"
            | "HashMap"
            | "HashSet"
            | "VecDeque"
            | "Rc"
            | "Arc"
    )
}

fn is_host_macro_name(id: &str) -> bool {
    matches!(
        id,
        "vec"
            | "format"
            | "println"
            | "eprintln"
            | "print"
            | "eprint"
            | "dbg"
            | "panic"
            | "todo"
            | "unimplemented"
    )
}

fn is_compound_assign(tok: &LexTok) -> bool {
    matches!(
        tok.kind,
        TokKind::Sym("+=" | "-=" | "*=" | "^=" | "|=" | "&=" | "<<=" | ">>=" | "/=" | "%=")
    )
}

fn is_prev_member_prefix(toks: &[LexTok], i: usize) -> bool {
    i > 0 && (is_sym(toks, i - 1, ".") || is_sym(toks, i - 1, "::"))
}

fn is_branchy_mod_sub_block(toks: &[LexTok], hdr_s: usize, hb: usize, b_close: usize) -> Option<(String, String)> {
    // Match `if lhs >= rhs { lhs -= rhs; }` or `if lhs >= rhs { lhs = lhs - rhs; }` (no else),
    // and `while lhs >= rhs { lhs -= rhs; }` (and `>` variant).
    let cmp_pos = (hdr_s..hb).find(|&k| is_sym(toks, k, ">=") || is_sym(toks, k, ">"))?;
    if cmp_pos == hdr_s || cmp_pos + 1 >= hb {
        return None;
    }
    let lhs = id_at(toks, cmp_pos - 1)?;
    let rhs = id_at(toks, cmp_pos + 1)?;
    if lhs == rhs || is_prev_member_prefix(toks, cmp_pos - 1) {
        return None;
    }
    let mut k = hb + 1;
    let body_end = b_close.saturating_sub(1);
    while k < body_end && is_sym(toks, k, ";") {
        k += 1;
    }
    if k >= body_end {
        return None;
    }
    let is_sub_assign = is_id(toks, k, lhs)
        && is_sym(toks, k + 1, "-=")
        && is_id(toks, k + 2, rhs)
        && k + 3 <= body_end;
    let is_eq_sub = is_id(toks, k, lhs)
        && is_sym(toks, k + 1, "=")
        && is_id(toks, k + 2, lhs)
        && ((is_sym(toks, k + 3, "-") && is_id(toks, k + 4, rhs))
            || (is_sym(toks, k + 3, ".")
                && is_id(toks, k + 4, "wrapping_sub")
                && is_sym(toks, k + 5, "(")
                && is_id(toks, k + 6, rhs)
                && is_sym(toks, k + 7, ")")));
    if !is_sub_assign && !is_eq_sub {
        return None;
    }
    let mut rest = if is_sub_assign {
        k + 3
    } else if is_sym(toks, k + 3, "-") {
        k + 5
    } else {
        k + 8
    };
    while rest < body_end && is_sym(toks, rest, ";") {
        rest += 1;
    }
    if rest != body_end {
        return None;
    }
    Some((lhs.to_owned(), rhs.to_owned()))
}

fn has_nested_loop(toks: &[LexTok], body_s: usize, body_e: usize) -> bool {
    (body_s..body_e.min(toks.len()))
        .any(|k| matches!(id_at(toks, k), Some("for" | "while" | "loop")))
}

fn is_scalar_accum_rhs(toks: &[LexTok], rhs_s: usize, lim: usize, var: &str) -> bool {
    let mut k = rhs_s;
    let mut saw_arith_or_self = false;
    let mut saw_non_scalar_ctor = false;
    let mut depth = 0usize;
    while k < lim {
        if depth == 0 && (is_sym(toks, k, ";") || is_sym(toks, k, "}")) {
            break;
        }
        match &toks[k].kind {
            TokKind::Sym("(" | "[" | "{") => depth += 1,
            TokKind::Sym(")" | "]" | "}") => depth = depth.saturating_sub(1),
            TokKind::Sym("+" | "-" | "*" | "^" | "|" | "&" | "<<" | ">>") => {
                saw_arith_or_self = true;
            }
            TokKind::Ident(id)
                if matches!(
                    id.as_str(),
                    "wrapping_add"
                        | "wrapping_sub"
                        | "wrapping_mul"
                        | "saturating_add"
                        | "saturating_sub"
                        | "rotate_left"
                        | "rotate_right"
                        | "shoup_mul_mod_step"
                ) =>
            {
                saw_arith_or_self = true;
            }
            TokKind::Ident(id) if id == var && depth == 0 => {
                saw_arith_or_self = true;
            }
            TokKind::Ident(id) if k == rhs_s && matches!(id.as_str(), "Some" | "None" | "true" | "false") => {
                saw_non_scalar_ctor = true;
            }
            _ => {}
        }
        k += 1;
    }
    saw_arith_or_self && !saw_non_scalar_ctor
}

fn count_loop_carried_accumulators(toks: &[LexTok], body_s: usize, body_e: usize) -> BTreeSet<String> {
    let lim = body_e.min(toks.len());
    let mut local_lets: BTreeSet<String> = BTreeSet::new();
    let mut mutated: BTreeSet<String> = BTreeSet::new();
    let mut paren_depth = 0usize;
    let mut k = body_s;
    while k < lim {
        match toks[k].kind {
            TokKind::Sym("(" | "[") => {
                paren_depth += 1;
                k += 1;
                continue;
            }
            TokKind::Sym(")" | "]") => {
                paren_depth = paren_depth.saturating_sub(1);
                k += 1;
                continue;
            }
            _ => {}
        }
        if paren_depth > 0 {
            k += 1;
            continue;
        }
        if is_id(toks, k, "let") {
            let mut p = k + 1;
            if is_id(toks, p, "mut") {
                p += 1;
            }
            if let Some(name) = id_at(toks, p) {
                local_lets.insert(name.to_owned());
            } else if is_sym(toks, p, "(") {
                let close = skip_pair(toks, p, "(", ")").min(lim);
                for q in p + 1..close {
                    if let Some(name) = id_at(toks, q)
                        && name != "mut"
                        && name != "_"
                    {
                        local_lets.insert(name.to_owned());
                    }
                }
            }
        }
        if let Some(id) = id_at(toks, k)
            && !is_prev_member_prefix(toks, k)
            && !local_lets.contains(id)
            && k + 1 < lim
            && !matches!(id, "let" | "const" | "static" | "if" | "while" | "for" | "_")
        {
            if is_compound_assign(&toks[k + 1]) {
                mutated.insert(id.to_owned());
            } else if is_sym(toks, k + 1, "=") && is_scalar_accum_rhs(toks, k + 2, lim, id) {
                mutated.insert(id.to_owned());
            }
        }
        k += 1;
    }
    mutated
}

fn collect_bounded_affine_vars(toks: &[LexTok], body_s: usize, body_e: usize) -> BTreeSet<String> {
    let lim = body_e.min(toks.len());
    let mut bounded = BTreeSet::new();
    let mut k = body_s;
    while k < lim {
        // `for iv in 0..C` or `for (iv, _) in arr[..C].iter_mut().enumerate()`
        if is_id(toks, k, "for") {
            let hb = skip_to_lbrace(toks, k + 1, lim);
            let hdr_slice = &toks[k + 1..hb.min(lim)];
            let has_const_bound = hdr_slice.windows(2).any(|w| {
                matches!(
                    (&w[0].kind, &w[1].kind),
                    (TokKind::Sym(".." | "..="), TokKind::Int(..))
                )
            });
            if has_const_bound {
                if let Some(iv) = id_at(toks, k + 1).filter(|&s| s != "_") {
                    bounded.insert(iv.to_owned());
                } else if is_sym(toks, k + 1, "(")
                    && let Some(iv) = id_at(toks, k + 2).filter(|&s| s != "_")
                {
                    bounded.insert(iv.to_owned());
                }
            }
        } else if is_id(toks, k, "while") {
            // `while lane < 4`
            let hb = skip_to_lbrace(toks, k + 1, lim);
            let hdr = &toks[k + 1..hb.min(lim)];
            if hdr.len() == 3
                && let Some(iv) = hdr[0].as_ident()
                && matches!(hdr[1].kind, TokKind::Sym("<" | "<="))
                && matches!(hdr[2].kind, TokKind::Int(..))
            {
                bounded.insert(iv.to_owned());
            }
        } else if is_id(toks, k, "let")
            && let Some(lhs) = id_at(toks, k + 1)
            && is_sym(toks, k + 2, "=")
            && let Some(base) = id_at(toks, k + 3)
            && bounded.contains(base)
            && is_sym(toks, k + 4, "*")
            && matches!(toks.get(k + 5).map(|t| &t.kind), Some(TokKind::Int(..)))
            && is_sym(toks, k + 6, ";")
        {
            bounded.insert(lhs.to_owned());
        }
        k += 1;
    }
    bounded
}

fn is_const_chunk_index(
    toks: &[LexTok],
    idx_s: usize,
    idx_e: usize,
    bounded_affine: &BTreeSet<String>,
) -> bool {
    if idx_s >= idx_e {
        return false;
    }
    for t in &toks[idx_s..idx_e] {
        match &t.kind {
            TokKind::Int(..) | TokKind::Sym(".." | "..=" | "+" | "*") => {}
            TokKind::Ident(id)
                if bounded_affine.contains(id)
                    || (!id.is_empty()
                        && id
                            .bytes()
                            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')) => {}
            _ => return false,
        }
    }
    // Reject bare operator without a constant/affine operand.
    toks[idx_s..idx_e].iter().any(|t| {
        matches!(t.kind, TokKind::Int(..) | TokKind::Ident(_))
    })
}

fn extract_chunks_loop_vars(toks: &[LexTok], for_pos: usize, hb: usize) -> Option<(String, Option<String>)> {
    if !is_id(toks, for_pos, "for") {
        return None;
    }
    let chunk_var = id_at(toks, for_pos + 1)?;
    if chunk_var == "_" || !is_id(toks, for_pos + 2, "in") {
        return None;
    }
    let mut method_pos = None;
    for k in for_pos + 3..hb {
        if let Some(m) = id_at(toks, k)
            && matches!(m, "chunks_exact" | "chunks_exact_mut" | "array_chunks")
            && k > for_pos + 3
            && is_sym(toks, k - 1, ".")
        {
            method_pos = Some(k);
            break;
        }
    }
    let mp = method_pos?;
    let src_var = if mp >= 2 {
        id_at(toks, mp - 2)
            .filter(|_| !is_prev_member_prefix(toks, mp - 2))
            .map(str::to_owned)
    } else {
        None
    };
    Some((chunk_var.to_owned(), src_var))
}

fn scan_chunks_exact_body(
    file: &str,
    fn_name: &str,
    toks: &[LexTok],
    body_s: usize,
    body_e: usize,
    end_line: usize,
    chunk_var: &str,
    src_var: Option<&str>,
    seen: &mut BTreeSet<(RattleNdRule, usize)>,
    out: &mut Vec<RattleNdFinding>,
) {
    let lim = body_e.min(toks.len());
    let bounded_affine = collect_bounded_affine_vars(toks, body_s, lim);
    let mut k = body_s;
    while k < lim {
        if is_id(toks, k, chunk_var) && !is_prev_member_prefix(toks, k) {
            if is_sym(toks, k + 1, "[") {
                let close = skip_pair(toks, k + 1, "[", "]").min(lim);
                let inner_e = close.saturating_sub(1);
                if !is_const_chunk_index(toks, k + 2, inner_e, &bounded_affine) {
                    let lno = toks[k].line;
                    if seen.insert((RattleNdRule::NoncanonicalIndex, lno)) {
                        out.push(RattleNdFinding {
                            file: file.to_owned(),
                            line: lno,
                            end_line,
                            fn_name: fn_name.to_owned(),
                            rule: RattleNdRule::NoncanonicalIndex,
                            severity: RattleNdSeverity::High,
                            penalty_cycles: 140,
                            summary: format!(
                                "{fn_name} (dynamic index on chunks_exact lane `{chunk_var}`)"
                            ),
                            suggestion:
                                "Use constant lane indices chunk[0..N] for branchless Nd tile form"
                                    .to_owned(),
                        });
                    }
                }
            } else if is_sym(toks, k + 1, ".")
                && matches!(id_at(toks, k + 2), Some("get_unchecked" | "get_unchecked_mut"))
            {
                let lno = toks[k].line;
                if seen.insert((RattleNdRule::NoncanonicalIndex, lno)) {
                    out.push(RattleNdFinding {
                        file: file.to_owned(),
                        line: lno,
                        end_line,
                        fn_name: fn_name.to_owned(),
                        rule: RattleNdRule::NoncanonicalIndex,
                        severity: RattleNdSeverity::High,
                        penalty_cycles: 160,
                        summary: format!(
                            "{fn_name} (unchecked indexing on chunks_exact lane `{chunk_var}`)"
                        ),
                        suggestion:
                            "Replace get_unchecked with constant chunk[k] indexing".to_owned(),
                    });
                }
            }
        } else if let Some(sv) = src_var
            && is_id(toks, k, sv)
            && !is_prev_member_prefix(toks, k)
            && is_sym(toks, k + 1, "[")
        {
            let lno = toks[k].line;
            if seen.insert((RattleNdRule::NoncanonicalIndex, lno)) {
                out.push(RattleNdFinding {
                    file: file.to_owned(),
                    line: lno,
                    end_line,
                    fn_name: fn_name.to_owned(),
                    rule: RattleNdRule::NoncanonicalIndex,
                    severity: RattleNdSeverity::Medium,
                    penalty_cycles: 110,
                    summary: format!(
                        "{fn_name} (parent slice `{sv}[..]` indexed inside chunks_exact loop)"
                    ),
                    suggestion: format!(
                        "Index tile binding `{chunk_var}[k]` instead of parent slice `{sv}`"
                    ),
                });
            }
        }
        k += 1;
    }
}

fn scan_nostd_leaks_in_fn(
    file: &str,
    func: &ScannedFn,
    toks: &[LexTok],
    bs: usize,
    lim: usize,
    seen: &mut BTreeSet<(RattleNdRule, usize)>,
    out: &mut Vec<RattleNdFinding>,
) {
    let mut i = bs;
    while i < lim {
        if let Some(id) = id_at(toks, i) {
            let lno = toks[i].line;
            let leak_kind = if (id == "std" || id == "alloc")
                && !is_prev_member_prefix(toks, i)
                && is_sym(toks, i + 1, "::")
            {
                Some(format!("{id}:: path"))
            } else if id == "HostEffect" {
                Some("HostEffect".to_owned())
            } else if is_heap_type_name(id)
                && !is_prev_member_prefix(toks, i)
                && (is_sym(toks, i + 1, "::") || is_sym(toks, i + 1, "<"))
            {
                Some(format!("heap container `{id}`"))
            } else if is_host_macro_name(id)
                && !is_prev_member_prefix(toks, i)
                && is_sym(toks, i + 1, "!")
            {
                Some(format!("host/alloc macro `{id}!`"))
            } else if id == "extern"
                && is_id(toks, i + 1, "crate")
                && matches!(id_at(toks, i + 2), Some("std" | "alloc"))
            {
                Some("extern crate std/alloc".to_owned())
            } else {
                None
            };
            if let Some(label) = leak_kind
                && seen.insert((RattleNdRule::NostdEffectLeak, lno))
            {
                out.push(RattleNdFinding {
                    file: file.to_owned(),
                    line: lno,
                    end_line: lno,
                    fn_name: func.full_name.clone(),
                    rule: RattleNdRule::NostdEffectLeak,
                    severity: RattleNdSeverity::High,
                    penalty_cycles: 500,
                    summary: format!("{} (#![no_std] effect leak: {label})", func.full_name),
                    suggestion:
                        "Remove std/alloc/HostEffect dependency from #![no_std] Rattle kernel"
                            .to_owned(),
                });
            }
        }
        i += 1;
    }
}

/// Scans module-scope lines (outside functions) for `#![no_std]` effect leaks (`use std::`,
/// `use alloc::`, `extern crate std/alloc`, `HostEffect`).
pub fn lint_rattle_nd_module_header(
    file: &str,
    masked_src: &str,
    test_lines: &[bool],
    out: &mut Vec<RattleNdFinding>,
) {
    if !is_nostd_kernel_source(file, masked_src) {
        return;
    }
    let lines: Vec<&str> = masked_src.lines().collect();
    let is_rattle_file = Path::new(file).extension().and_then(|e| e.to_str()) == Some("rt")
        || lines
            .iter()
            .take(64)
            .any(|l| l.trim() == "#![dialect(Rust)]");
    let mut brace_depth = 0usize;
    let mut seen_lines = BTreeSet::new();
    for (idx, line) in lines.iter().enumerate() {
        let in_test = test_lines.get(idx).copied().unwrap_or(false);
        let at_top = brace_depth == 0;
        if at_top && !in_test {
            let trimmed = line.trim();
            let prev_cfg_alloc = !is_rattle_file
                && idx > 0
                && lines[..idx]
                    .iter()
                    .rev()
                    .find(|l| !l.trim().is_empty())
                    .is_some_and(|p| p.trim().starts_with("#[cfg("));
            let reason = if has_path_prefix(trimmed, "std::") {
                Some("std:: import")
            } else if has_path_prefix(trimmed, "alloc::") && (is_rattle_file || !prev_cfg_alloc) {
                Some("alloc:: import")
            } else if trimmed.starts_with("extern crate std")
                || (trimmed.starts_with("extern crate alloc") && !prev_cfg_alloc)
            {
                Some("extern crate std/alloc")
            } else if contains_ident(trimmed, "HostEffect") {
                Some("HostEffect reference")
            } else {
                None
            };
            if let Some(label) = reason
                && seen_lines.insert(idx + 1)
            {
                out.push(RattleNdFinding {
                    file: file.to_owned(),
                    line: idx + 1,
                    end_line: idx + 1,
                    fn_name: "<module>".to_owned(),
                    rule: RattleNdRule::NostdEffectLeak,
                    severity: RattleNdSeverity::High,
                    penalty_cycles: 500,
                    summary: format!("<module> (#![no_std] effect leak: {label})"),
                    suggestion:
                        "Remove std/alloc/HostEffect import from #![no_std] Rattle module"
                            .to_owned(),
                });
            }
        }
        for b in line.bytes() {
            if b == b'{' {
                brace_depth += 1;
            } else if b == b'}' {
                brace_depth = brace_depth.saturating_sub(1);
            }
        }
    }
}

fn contains_ident(line: &str, ident: &str) -> bool {
    let bytes = line.as_bytes();
    let mut rest = line;
    let mut off = 0usize;
    while let Some(pos) = rest.find(ident) {
        let abs = off + pos;
        let end = abs + ident.len();
        let left_ok = abs == 0 || !is_ident_byte(bytes[abs - 1]);
        let right_ok = end == bytes.len() || !is_ident_byte(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
        off = abs + ident.len();
        rest = &line[off..];
    }
    false
}

fn has_path_prefix(line: &str, prefix: &str) -> bool {
    let bytes = line.as_bytes();
    let mut rest = line;
    let mut off = 0usize;
    while let Some(pos) = rest.find(prefix) {
        let abs = off + pos;
        let left_ok = abs == 0 || (!is_ident_byte(bytes[abs - 1]) && bytes[abs - 1] != b':');
        if left_ok {
            return true;
        }
        off = abs + prefix.len();
        rest = &line[off..];
    }
    false
}

/// Scans one parsed function (`ModuleScan` + `ScannedFn`) for all four Rattle Nd rules.
pub fn lint_rattle_nd_in_fn(
    file: &str,
    scan: &ModuleScan,
    func: &ScannedFn,
    is_nostd_mod: bool,
    out: &mut Vec<RattleNdFinding>,
) {
    let toks = &scan.toks;
    let (bs, be) = func.body_range;
    let lim = be.min(toks.len());
    let mut seen: BTreeSet<(RattleNdRule, usize)> = BTreeSet::new();

    if is_nostd_mod {
        scan_nostd_leaks_in_fn(file, func, toks, bs, lim, &mut seen, out);
    }

    if func.is_const {
        return;
    }

    // Host-shell methods/allocators (using `self.`, `Vec::`, `.push(`, `.resize(`) are excluded
    // from the heuristic one-armed `if x >= q { x -= q; }` check to prevent autoimmune findings on
    // non-kernel compiler code; runtime `%`/`%=` and `while x >= q` are always checked.
    let is_host_shell_fn = !is_nostd_mod
        && (bs..lim).any(|k| {
            is_id(toks, k, "self")
                || (is_id(toks, k, "Vec") && is_sym(toks, k + 1, "::"))
                || (is_sym(toks, k, ".")
                    && matches!(id_at(toks, k + 1), Some("push" | "resize" | "extend_from_slice")))
        });

    let mut loop_depth = 0usize;
    let mut brace_stack: Vec<bool> = Vec::new();
    let mut pending_loop = false;

    let mut i = bs;
    while i < lim {
        if let Some(w) = id_at(toks, i) {
            if matches!(w, "for" | "while" | "loop") {
                let hb = skip_to_lbrace(toks, i + 1, lim);
                let b_close = if hb < lim {
                    skip_pair(toks, hb, "{", "}").min(lim)
                } else {
                    lim
                };
                let l_start = toks[i].line;
                let l_end = line_at(toks, b_close.saturating_sub(1), l_start).max(l_start);

                if hb < lim {
                    let body_s = hb + 1;
                    let body_e = b_close.saturating_sub(1);
                    if !has_nested_loop(toks, body_s, body_e) {
                        let accums = count_loop_carried_accumulators(toks, body_s, body_e);
                        if accums.len() >= MAX_SAFE_LOOP_ACCUMS
                            && seen.insert((RattleNdRule::SpillHazard, l_start))
                        {
                            out.push(RattleNdFinding {
                                file: file.to_owned(),
                                line: l_start,
                                end_line: l_end,
                                fn_name: func.full_name.clone(),
                                rule: RattleNdRule::SpillHazard,
                                severity: RattleNdSeverity::High,
                                penalty_cycles: 240u64
                                    .saturating_mul((accums.len() as u64).saturating_sub(6)),
                                summary: format!(
                                    "{} ({} live loop-carried scalar accumulators exceed Zen 2 GPR budget)",
                                    func.full_name,
                                    accums.len()
                                ),
                                suggestion:
                                    "Reduce unroll width via select_spill_free_width or Nd lane tiles"
                                        .to_owned(),
                            });
                        }
                    }
                    if w == "while"
                        && let Some((lhs, rhs)) = is_branchy_mod_sub_block(toks, i + 1, hb, b_close)
                        && seen.insert((RattleNdRule::BranchyMod, l_start))
                    {
                        out.push(RattleNdFinding {
                            file: file.to_owned(),
                            line: l_start,
                            end_line: l_end,
                            fn_name: func.full_name.clone(),
                            rule: RattleNdRule::BranchyMod,
                            severity: RattleNdSeverity::High,
                            penalty_cycles: 180,
                            summary: format!(
                                "{} (branchy modular while-subtract `{lhs} -= {rhs}`)",
                                func.full_name
                            ),
                            suggestion:
                                "Use Shoup/Barrett reduction or branchless conditional subtract"
                                    .to_owned(),
                        });
                    }
                    if w == "for"
                        && let Some((chunk_var, src_var)) = extract_chunks_loop_vars(toks, i, hb)
                    {
                        scan_chunks_exact_body(
                            file,
                            &func.full_name,
                            toks,
                            body_s,
                            body_e,
                            l_end,
                            &chunk_var,
                            src_var.as_deref(),
                            &mut seen,
                            out,
                        );
                    }
                }
                pending_loop = true;
                i += 1;
                continue;
            } else if w == "if" && loop_depth >= 1 && !is_host_shell_fn {
                let hb = skip_to_lbrace(toks, i + 1, lim);
                if hb < lim {
                    let b_close = skip_pair(toks, hb, "{", "}").min(lim);
                    let has_else = is_id(toks, b_close, "else");
                    if !has_else
                        && let Some((lhs, rhs)) = is_branchy_mod_sub_block(toks, i + 1, hb, b_close)
                    {
                        let l_start = toks[i].line;
                        let l_end = line_at(toks, b_close.saturating_sub(1), l_start).max(l_start);
                        if seen.insert((RattleNdRule::BranchyMod, l_start)) {
                            out.push(RattleNdFinding {
                                file: file.to_owned(),
                                line: l_start,
                                end_line: l_end,
                                fn_name: func.full_name.clone(),
                                rule: RattleNdRule::BranchyMod,
                                severity: RattleNdSeverity::Medium,
                                penalty_cycles: 120,
                                summary: format!(
                                    "{} (branchy modular subtract `if {lhs} >= {rhs} {{ {lhs} -= {rhs} }}`)",
                                    func.full_name
                                ),
                                suggestion:
                                    "Replace one-armed subtract with branchless mask or cmov select"
                                        .to_owned(),
                            });
                        }
                    }
                }
            }
        }
        match toks[i].kind {
            TokKind::Sym("{") => {
                brace_stack.push(pending_loop);
                if pending_loop {
                    loop_depth += 1;
                    pending_loop = false;
                }
            }
            TokKind::Sym("}") => {
                if brace_stack.pop().unwrap_or(false) {
                    loop_depth = loop_depth.saturating_sub(1);
                }
            }
            TokKind::Sym("%" | "%=") if loop_depth >= 1 => {
                let prev_val = i > bs
                    && matches!(
                        toks[i - 1].kind,
                        TokKind::Ident(_) | TokKind::Int(..) | TokKind::Sym(")" | "]")
                    );
                let is_shift_pow2 = is_sym(toks, i + 1, "(")
                    && matches!(toks.get(i + 2).map(|t| &t.kind), Some(TokKind::Int(1, _)))
                    && is_sym(toks, i + 3, "<<");
                let lno = toks[i].line;
                if prev_val
                    && !is_shift_pow2
                    && !is_pow2_or_const_denom(toks, i + 1, &scan.consts)
                    && seen.insert((RattleNdRule::BranchyMod, lno))
                {
                    out.push(RattleNdFinding {
                        file: file.to_owned(),
                        line: lno,
                        end_line: lno,
                        fn_name: func.full_name.clone(),
                        rule: RattleNdRule::BranchyMod,
                        severity: if loop_depth == 1 {
                            RattleNdSeverity::Medium
                        } else {
                            RattleNdSeverity::High
                        },
                        penalty_cycles: 120u64.saturating_mul(loop_depth as u64),
                        summary: format!(
                            "{} (runtime modular `%` inside loop depth {loop_depth})",
                            func.full_name
                        ),
                        suggestion:
                            "Replace runtime `%` with Shoup/Barrett multiply-shift or branchless subtract"
                                .to_owned(),
                    });
                }
            }
            _ => {}
        }
        i += 1;
    }
}

/// Standalone native Rattle Nd linter entry point for either `.rt` or `.rs` source text.
#[must_use]
pub fn lint_rattle_nd_source(file: &str, src: &str) -> Vec<RattleNdFinding> {
    let masked_bytes = mask_rust_source(src.as_bytes());
    let masked = String::from_utf8_lossy(&masked_bytes);
    let is_nostd = is_nostd_kernel_source(file, &masked);
    let scan = scan_module_items(src, true);
    let mut out = Vec::new();
    let test_lines = vec![false; masked.lines().count()];
    lint_rattle_nd_module_header(file, &masked, &test_lines, &mut out);
    for func in &scan.fns {
        lint_rattle_nd_in_fn(file, &scan, func, is_nostd, &mut out);
    }
    out
}
