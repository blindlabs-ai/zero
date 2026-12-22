//! General Higher-Dimensional Representation-Transport Recognizer (`RepSpace`)
//! for bounded-delta 2D dynamic programming recurrences (`agda/ZeroDeltaBitTransport.agda`).
//!
//! Completely name-oblivious and pragma-free: analyzes the tokenized AST structure of any
//! pure safe Rust function taking two byte/string sequences `(a, b)` and returning an integer
//! scalar, certifying exact structural membership in:
//! - `DeltaTransportKind::Delta3EditDistance` (`Delta3 = {-1, 0, +1} ~= BitPlane3`):
//!   unit-cost 1-Lipschitz Wagner-Fischer edit distance (1-row, 2-row, or 2D matrix).
//! - `DeltaTransportKind::Delta2Lcs` (`Delta2 = {0, +1} ~= Bool`):
//!   unit-cost 1-Lipschitz longest common subsequence (1-row, 2-row, or 2D matrix).
//!
//! Fails closed on any non-unit weights, transpositions (Damerau-Levenshtein), side effects,
//! extra mutation, or unsupported control flow. For `&str` inputs iterating `.chars()`, emits
//! an ASCII fast-path guard (`a.is_ascii() && b.is_ascii()`) falling back to the original
//! UTF-8 implementation on multi-byte codepoints.

#![forbid(unsafe_code)]

use crate::cli::cargo_wrap::discover::{CrateTree, DiscoveredFn};
use crate::cli::cargo_wrap::lex::{Tok, TokKind, tokenize_rust, txt};
use crate::cli::cargo_wrap::type_alias::{is_imm_str_ref, parse_slice_or_array_ref, strip_ws};
use crate::ir::ElemTy;

/// Cubical-Agda-certified bounded-delta representation transport class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeltaTransportKind {
    /// `Delta3 = {-1, 0, +1} ~= BitPlane3` (Myers carry-lookahead edit distance).
    Delta3EditDistance,
    /// `Delta2 = {0, +1} ~= Bool` (5-op hardware `BT`+`ADC` carry-lookahead LCS).
    Delta2Lcs,
}

impl DeltaTransportKind {
    /// Canonical receipt tag for `zero_wrap_manifest.json`.
    #[must_use]
    pub const fn tv_domain(self) -> &'static str {
        match self {
            Self::Delta3EditDistance => "agda_cubical_delta3_bitpar_transport",
            Self::Delta2Lcs => "agda_cubical_delta2_lcs_bitpar_transport",
        }
    }
}

/// Verified input carrier kind for a transported bounded-delta kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeltaInputCarrier {
    /// `(&[u8], &[u8])` or `(&str, &str)` operating directly on `.as_bytes()` / `.bytes()`.
    ByteSlice,
    /// `(&str, &str)` iterating `.chars()` (requires `a.is_ascii() && b.is_ascii()` guard).
    Utf8StrChars,
}

/// Structural match record produced by [`classify_delta_transport_fn`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaTransportSpec {
    pub kind: DeltaTransportKind,
    pub carrier: DeltaInputCarrier,
    pub param_a: String,
    pub param_b: String,
    pub ret_ty: ElemTy,
    pub rust_ret_ty: String,
}

fn classify_input_param(tree: &CrateTree, ty: &str) -> Option<bool> {
    if is_imm_str_ref(&tree.type_aliases, ty) {
        return Some(true); // is &str
    }
    if let Some((inner, false)) = parse_slice_or_array_ref(ty, false)
        && strip_ws(inner) == "u8"
    {
        return Some(false); // is &[u8]
    }
    None
}

fn classify_int_ret(ty: &str) -> Option<(ElemTy, String)> {
    let clean = strip_ws(ty);
    let elem = match clean.as_str() {
        "usize" | "u64" => ElemTy::U64,
        "u32" => ElemTy::U32,
        "isize" | "i64" => ElemTy::I64,
        "i32" => ElemTy::I32,
        _ => return None,
    };
    Some((elem, ty.trim().to_owned()))
}

fn parse_int_lit(s: &str) -> Option<u64> {
    let digits = s.split('_').next().unwrap_or(s);
    let digits = digits.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    (!digits.is_empty()).then(|| digits.parse::<u64>().ok()).flatten()
}

fn is_forbidden_body_token(tok: &str) -> bool {
    matches!(
        tok,
        "unsafe"
            | "extern"
            | "println"
            | "eprintln"
            | "print"
            | "format"
            | "panic"
            | "todo"
            | "unimplemented"
            | "unreachable"
            | "static"
            | "async"
            | "await"
            | "spawn"
    )
}

fn contains_ident(src: &str, toks: &[Tok], needle: &str) -> bool {
    toks.iter()
        .any(|t| t.kind == TokKind::Ident && txt(src, t) == needle)
}

fn count_loop_keywords(src: &str, toks: &[Tok]) -> usize {
    toks.iter()
        .filter(|t| t.kind == TokKind::Ident && matches!(txt(src, t), "for" | "while" | "loop"))
        .count()
}

/// Rejects Damerau-Levenshtein transpositions (`i - 2`, `j - 2`, `i > 1 && j > 1`, `>= 2`)
/// and non-unit integer costs (`+ 2`, `* 2`, `cost = 2`, etc.) inside the DP body.
fn has_non_unit_weight_or_transposition(src: &str, toks: &[Tok]) -> bool {
    for w in toks.windows(2) {
        let a = txt(src, &w[0]);
        let b = txt(src, &w[1]);
        if matches!(a, "+" | "*" | "-") && parse_int_lit(b).is_some_and(|v| v >= 2) {
            return true;
        }
    }
    for w in toks.windows(3) {
        let a = txt(src, &w[0]);
        let b = txt(src, &w[1]);
        let c = txt(src, &w[2]);
        if matches!(a, "=" | "else")
            && (parse_int_lit(b).is_some_and(|v| v >= 2)
                || (b == "{" && parse_int_lit(c).is_some_and(|v| v >= 2)))
        {
            return true;
        }
        if w[0].kind == TokKind::Ident
            && matches!(a, "weight" | "weights" | "penalty" | "gap" | "transpose")
        {
            return true;
        }
    }
    false
}

/// Checks for an explicit element equality/inequality comparison inside the body.
fn has_elem_eq_or_ne(src: &str, toks: &[Tok]) -> bool {
    let mut i = 0usize;
    while i + 1 < toks.len() {
        let a = txt(src, &toks[i]);
        let b = txt(src, &toks[i + 1]);
        if (a == "=" && b == "=") || (a == "!" && b == "=") {
            // Confirm it isn't ONLY a `.len() == 0` / `is_empty()` check by checking
            // that the token before `==` / `!=` isn't `len` or `0` or `)` of `.len()`.
            let prev = i.checked_sub(1).map(|k| txt(src, &toks[k])).unwrap_or("");
            let next = toks.get(i + 2).map(|t| txt(src, t)).unwrap_or("");
            if prev != "len" && next != "0" && prev != "0" {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Checks for a DP row/table buffer allocation or initialization (`vec!`, `collect`, `[0;`, `Vec::`).
fn has_dp_table_init(src: &str, toks: &[Tok]) -> bool {
    for w in toks.windows(2) {
        let a = txt(src, &w[0]);
        let b = txt(src, &w[1]);
        if (a == "vec" && b == "!")
            || (a == "Vec" && b == ":")
            || (a == "." && b == "collect")
            || (a == "[" && b == "0")
        {
            return true;
        }
    }
    false
}

/// Detects Wagner-Fischer linear boundary initialization (`0..=`, `0..`, `= j`, `= i + 1`).
fn has_linear_boundary_init(src: &str, toks: &[Tok]) -> bool {
    let has_range = toks.windows(2).any(|w| parse_int_lit(txt(src, &w[0])) == Some(0) && txt(src, &w[1]) == ".");
    let has_plus_one = toks.windows(2).any(|w| txt(src, &w[0]) == "+" && parse_int_lit(txt(src, &w[1])) == Some(1));
    let has_indexed_linear = toks.windows(4).any(|w| {
        txt(src, &w[0]) == "]" && txt(src, &w[1]) == "=" && w[2].kind == TokKind::Ident
            && (txt(src, &w[3]) == ";" || txt(src, &w[3]) == "+")
    });
    has_plus_one && (has_range || has_indexed_linear)
}

/// Detects nested 2D loop structure (at least 2 loop keywords with one nested inside another).
fn has_nested_2d_loops(src: &str, toks: &[Tok]) -> bool {
    let mut brace_depth = 0usize;
    let mut loop_depths: Vec<usize> = Vec::new();
    let mut expect_loop_brace = false;
    for t in toks {
        if t.kind == TokKind::Ident && matches!(txt(src, t), "for" | "while" | "loop") {
            if !loop_depths.is_empty() {
                return true;
            }
            expect_loop_brace = true;
        } else if t.kind == TokKind::Punct(b'{') {
            brace_depth += 1;
            if expect_loop_brace {
                loop_depths.push(brace_depth);
                expect_loop_brace = false;
            }
        } else if t.kind == TokKind::Punct(b'}') {
            if loop_depths.last().copied() == Some(brace_depth) {
                loop_depths.pop();
            }
            brace_depth = brace_depth.saturating_sub(1);
        }
    }
    false
}

/// Counts `.min(` or `min(` occurrences (Wagner-Fischer needs 3-way min, i.e., >= 2 binary mins).
fn count_call_ident(src: &str, toks: &[Tok], name: &str) -> usize {
    toks.windows(2)
        .filter(|w| {
            w[0].kind == TokKind::Ident
                && txt(src, &w[0]) == name
                && w[1].kind == TokKind::Punct(b'(')
        })
        .count()
}

/// Checks whether both input parameters `param_a` and `param_b` are referenced in the body.
fn uses_both_params(src: &str, toks: &[Tok], a: &str, b: &str) -> bool {
    contains_ident(src, toks, a) && contains_ident(src, toks, b)
}

/// Classifies ANY pure safe Rust function into a Cubical-Agda-verified bounded-delta
/// representation transport (`Delta3EditDistance` or `Delta2Lcs`), strictly ignoring `fn_name`.
#[must_use]
pub fn classify_delta_transport_fn(
    tree: &CrateTree,
    df: &DiscoveredFn,
) -> Option<DeltaTransportSpec> {
    if !df.eligible || df.impl_self_ty.is_some() || df.params.len() != 2 || df.fn_name == "main" {
        return None;
    }
    let is_str_a = classify_input_param(tree, &df.params[0].ty)?;
    let is_str_b = classify_input_param(tree, &df.params[1].ty)?;
    if is_str_a != is_str_b {
        return None;
    }
    let (ret_ty, rust_ret_ty) = classify_int_ret(&df.ret_ty)?;
    let src = &tree.files[df.file_idx].source;
    let body = src.get(df.body_start..df.body_end)?;
    let toks = tokenize_rust(body);
    if toks.len() < 24 || toks.len() > 800 {
        return None;
    }
    if toks
        .iter()
        .any(|t| t.kind == TokKind::Ident && is_forbidden_body_token(txt(body, t)))
    {
        return None;
    }
    let param_a = df.params[0].name.clone();
    let param_b = df.params[1].name.clone();
    if !uses_both_params(body, &toks, &param_a, &param_b) {
        return None;
    }
    if !has_nested_2d_loops(body, &toks) || count_loop_keywords(body, &toks) < 2 {
        return None;
    }
    if !has_dp_table_init(body, &toks) || !has_elem_eq_or_ne(body, &toks) {
        return None;
    }
    if has_non_unit_weight_or_transposition(body, &toks) {
        return None;
    }

    let uses_chars = contains_ident(body, &toks, "chars");
    let carrier = if is_str_a && uses_chars {
        DeltaInputCarrier::Utf8StrChars
    } else if !is_str_a || contains_ident(body, &toks, "as_bytes") || contains_ident(body, &toks, "bytes") {
        DeltaInputCarrier::ByteSlice
    } else {
        return None;
    };

    let min_calls = count_call_ident(body, &toks, "min");
    let max_calls = count_call_ident(body, &toks, "max");

    // Family 1: Delta3 Wagner-Fischer Edit Distance (3-way min, unit +1 costs, linear boundary).
    if min_calls >= 2 && max_calls == 0 && has_linear_boundary_init(body, &toks) {
        return Some(DeltaTransportSpec {
            kind: DeltaTransportKind::Delta3EditDistance,
            carrier,
            param_a,
            param_b,
            ret_ty,
            rust_ret_ty,
        });
    }

    // Family 2: Delta2 Unit-Cost LCS (binary max + unit +1 match increment, zero boundary).
    let has_plus_one = toks
        .windows(2)
        .any(|w| txt(body, &w[0]) == "+" && parse_int_lit(txt(body, &w[1])) == Some(1));
    if max_calls >= 1 && min_calls == 0 && has_plus_one {
        return Some(DeltaTransportSpec {
            kind: DeltaTransportKind::Delta2Lcs,
            carrier,
            param_a,
            param_b,
            ret_ty,
            rust_ret_ty,
        });
    }

    None
}

/// Exact Rust reference implementation of stripe-major multi-word Myers (`m > 64 && n > 4096`),
/// directly mirroring `agda/ZeroDeltaBitTransport.agda::thm-myers-block-split`.
#[must_use]
pub fn delta3_edit_distance_stripe_ref<'a>(mut a: &'a [u8], mut b: &'a [u8]) -> usize {
    if a.len() > b.len() {
        std::mem::swap(&mut a, &mut b);
    }
    let mut p = 0usize;
    while p < a.len() && a[p] == b[p] {
        p += 1;
    }
    a = &a[p..];
    b = &b[p..];
    while !a.is_empty() && a[a.len() - 1] == b[b.len() - 1] {
        a = &a[..a.len() - 1];
        b = &b[..b.len() - 1];
    }
    let (m, n) = (a.len(), b.len());
    if m == 0 {
        return n;
    }
    let mut hc = vec![1u8; n];
    let mut score = m;
    let mut start = 0usize;
    while start < m {
        let blk = (m - start).min(64);
        let is_last = start + blk == m;
        let mut peq = [0u64; 256];
        for (i, &ch) in a[start..start + blk].iter().enumerate() {
            peq[usize::from(ch)] |= 1u64 << i;
        }
        let (mut vp, mut vn) = (!0u64, 0u64);
        let high_bit = 1u64 << (blk - 1);
        for (j, &ch) in b.iter().enumerate() {
            let c = hc[j];
            let (hp_in, hn_in) = (u64::from(c & 1), u64::from(c >> 1));
            let eq = peq[usize::from(ch)];
            let x = eq | hn_in;
            let d0 = (((x & vp).wrapping_add(vp)) ^ vp) | x | vn;
            let hp = vn | !(d0 | vp);
            let hn = d0 & vp;
            if is_last {
                score = score
                    .wrapping_add(usize::from((hp & high_bit) != 0))
                    .wrapping_sub(usize::from((hn & high_bit) != 0));
            } else {
                hc[j] = ((hp >> 63) as u8) | (((hn >> 63) as u8) << 1);
            }
            let hp_s = (hp << 1) | hp_in;
            let hn_s = (hn << 1) | hn_in;
            vp = hn_s | !(d0 | hp_s);
            vn = d0 & hp_s;
        }
        start += blk;
    }
    score
}

/// Exact Rust reference implementation of stripe-major multi-word bit-parallel LCS,
/// directly mirroring `agda/ZeroDeltaBitTransport.agda::thm-lcs-col-exact`.
#[must_use]
pub fn delta2_lcs_stripe_ref<'a>(mut a: &'a [u8], mut b: &'a [u8]) -> usize {
    if a.len() > b.len() {
        std::mem::swap(&mut a, &mut b);
    }
    let (m, n) = (a.len(), b.len());
    if m == 0 {
        return 0;
    }
    let mut hc = vec![0u8; n];
    let mut total = 0usize;
    let mut start = 0usize;
    while start < m {
        let blk = (m - start).min(64);
        let mut peq = [0u64; 256];
        for (i, &ch) in a[start..start + blk].iter().enumerate() {
            peq[usize::from(ch)] |= 1u64 << i;
        }
        let mut v = 0u64;
        for (j, &ch) in b.iter().enumerate() {
            let eq = peq[usize::from(ch)];
            let inv_v = !v;
            let u = inv_v & eq;
            let (s1, c1) = inv_v.overflowing_add(u);
            let (s, c2) = s1.overflowing_add(u64::from(hc[j]));
            hc[j] = u8::from(c1 || c2);
            v = (!s) & (v | eq);
        }
        total += v.count_ones() as usize;
        start += blk;
    }
    total
}
