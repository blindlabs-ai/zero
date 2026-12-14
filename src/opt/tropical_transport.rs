//! General, name-oblivious structural recognizers for Cubical-Agda-verified
//! algebraic loop & stream transports:
//! 1. Tropical `(max, +)` 1D Column DP Prefix-Scan (`agda/ZeroTropicalDpTransport.agda`)
//! 2. Unaligned Byte-Buffer Affine Stream Fusion (`agda/ZeroUnalignedAffineTransport.agda`)
//!
//! Scans arbitrary `CrateTree` source files (free functions, `impl` methods, and
//! `trait` default methods) with zero pragma or function-name hardcoding.

#![forbid(unsafe_code)]

use crate::cli::cargo_wrap::discover::CrateTree;
use crate::cli::cargo_wrap::lex::{Tok, TokKind, find_match, tokenize_rust, txt};

/// Structural match for a Tropical `(max, +)` 1D column DP loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TropicalDpMatch {
    pub file_idx: usize,
    /// Byte span `[replace_start, replace_end)` inside `tree.files[file_idx].source`.
    pub replace_start: usize,
    pub replace_end: usize,
    /// Original loop (and optional preceding `fill(0)`) source text for fallback.
    pub orig_text: String,
    pub old_expr: String,
    pub prev_scores_expr: String,
    pub cur_scores_expr: String,
    pub prev_runs_expr: String,
    pub cur_runs_expr: String,
    pub key_expr: String,
    pub c_ins_expr: String,
    pub c_del_expr: String,
    pub eq_base_expr: String,
    pub max_exp_expr: String,
    pub run_shift: u32,
    /// Optional redundant `<cur_runs>.fill(0);` span immediately preceding the loop in the same block.
    pub elide_fill_span: Option<(usize, usize)>,
}

/// Kind of unaligned byte-buffer affine stream transform.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UnalignedAffineKind {
    /// `<a_vec> = UnalignedVector::from_vec(a.iter().zip(b.iter()).map(|(x,y)| (x*c + y/norm)/(c+1.0)).collect())`
    InPlaceWeightedMean { c_expr: String, norm_expr: String },
    /// `let <out> = UnalignedVector::from_vec(a.iter().zip(b.iter()).map(|(x,y)| x - y).collect())`
    AllocDifference { out_binding: String },
}

/// Structural match for an unaligned `f32` byte-buffer affine stream loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnalignedAffineMatch {
    pub file_idx: usize,
    pub replace_start: usize,
    pub replace_end: usize,
    pub orig_text: String,
    pub a_expr: String,
    pub b_expr: String,
    pub kind: UnalignedAffineKind,
}

fn slice_src<'a>(src: &'a str, toks: &[Tok], lo: usize, hi: usize) -> &'a str {
    if lo >= hi || hi > toks.len() {
        return "";
    }
    src[toks[lo].start..toks[hi - 1].end].trim()
}

fn is_ident(src: &str, toks: &[Tok], idx: usize, want: &str) -> bool {
    toks.get(idx)
        .is_some_and(|t| t.kind == TokKind::Ident && txt(src, t) == want)
}

fn is_punct(toks: &[Tok], idx: usize, ch: u8) -> bool {
    toks.get(idx).is_some_and(|t| t.kind == TokKind::Punct(ch))
}

fn find_stmt_semi(toks: &[Tok], start: usize, end: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut i = start;
    while i < end {
        match toks[i].kind {
            TokKind::Punct(b'(' | b'[' | b'{') => depth += 1,
            TokKind::Punct(b')' | b']' | b'}') => depth = depth.saturating_sub(1),
            TokKind::Punct(b';') if depth == 0 => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

fn find_top_punct(toks: &[Tok], start: usize, end: usize, ch: u8) -> Option<usize> {
    let mut depth = 0usize;
    let mut i = start;
    while i < end {
        if depth == 0 && toks[i].kind == TokKind::Punct(ch) {
            return Some(i);
        }
        match toks[i].kind {
            TokKind::Punct(b'(' | b'[' | b'{') => depth += 1,
            TokKind::Punct(b')' | b']' | b'}') => depth = depth.saturating_sub(1),
            _ => {}
        }
        i += 1;
    }
    None
}

fn parse_pow2_shift(s: &str) -> Option<u32> {
    let clean: String = s
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '_')
        .filter(|c| *c != '_')
        .collect();
    let v: u32 = clean.parse().ok()?;
    if v.is_power_of_two() && v <= 64 {
        Some(v.trailing_zeros())
    } else {
        None
    }
}

fn has_forbidden_side_effects(src: &str, toks: &[Tok]) -> bool {
    toks.iter().any(|t| {
        t.kind == TokKind::Ident
            && matches!(
                txt(src, t),
                "unsafe" | "extern" | "println" | "eprintln" | "panic" | "todo" | "unimplemented"
                    | "for" | "while" | "loop"
            )
    })
}

/// Checks if `[lo, hi)` is `<arr>[<idx>] + <rhs>` or `<arr>[<idx> - 1] + <rhs>`.
fn parse_indexed_add(
    src: &str,
    toks: &[Tok],
    lo: usize,
    hi: usize,
    idx_var: &str,
    want_minus_one: bool,
) -> Option<(String, String)> {
    let plus = find_top_punct(toks, lo, hi, b'+')?;
    let lb = find_top_punct(toks, lo, plus, b'[')?;
    let rb = find_match(toks, lb, b'[', b']');
    if rb + 1 != plus {
        return None;
    }
    let idx_ok = if want_minus_one {
        rb == lb + 4
            && is_ident(src, toks, lb + 1, idx_var)
            && is_punct(toks, lb + 2, b'-')
            && txt(src, &toks[lb + 3]) == "1"
    } else {
        rb == lb + 2 && is_ident(src, toks, lb + 1, idx_var)
    };
    if !idx_ok {
        return None;
    }
    let arr = slice_src(src, toks, lo, lb).to_owned();
    let rhs = slice_src(src, toks, plus + 1, hi).to_owned();
    if arr.is_empty() || rhs.is_empty() {
        return None;
    }
    Some((arr, rhs))
}

fn try_match_tropical_loop(
    file_idx: usize,
    src: &str,
    toks: &[Tok],
    for_i: usize,
) -> Option<TropicalDpMatch> {
    // Pattern: `for <idx> in 1..=<old>.len() { ... }`
    if !is_ident(src, toks, for_i, "for")
        || toks.get(for_i + 1).is_none_or(|t| t.kind != TokKind::Ident)
        || !is_ident(src, toks, for_i + 2, "in")
    {
        return None;
    }
    let idx_var = txt(src, &toks[for_i + 1]);
    let mut k = for_i + 3;
    // Expect `1 .. = <old> . len ( ) {`
    if !(toks.get(k).is_some_and(|t| txt(src, t) == "1")
        && is_punct(toks, k + 1, b'.')
        && is_punct(toks, k + 2, b'.')
        && is_punct(toks, k + 3, b'='))
    {
        return None;
    }
    k += 4;
    let lbrace = (k..toks.len()).find(|&p| is_punct(toks, p, b'{'))?;
    // Expect `<old> . len ( )` ending at lbrace
    if lbrace < k + 5
        || !is_punct(toks, lbrace - 4, b'.')
        || !is_ident(src, toks, lbrace - 3, "len")
        || !is_punct(toks, lbrace - 2, b'(')
        || !is_punct(toks, lbrace - 1, b')')
    {
        return None;
    }
    let old_expr = slice_src(src, toks, k, lbrace - 4).to_owned();
    let rbrace = find_match(toks, lbrace, b'{', b'}');
    if rbrace >= toks.len() {
        return None;
    }
    let body_lo = lbrace + 1;
    let body_hi = rbrace;
    if has_forbidden_side_effects(src, &toks[body_lo..body_hi]) {
        return None;
    }

    // Split top-level statements inside loop body (expect 4 statements: ins, del, eq, store)
    let mut stmts = Vec::new();
    let mut pos = body_lo;
    while pos < body_hi {
        let semi = find_stmt_semi(toks, pos, body_hi)?;
        stmts.push((pos, semi));
        pos = semi + 1;
    }
    if stmts.len() != 4 {
        return None;
    }

    // Stmt 0: `let <ins_v> = <prev_scores>[i] + <c_ins>;`
    let (s0_lo, s0_hi) = stmts[0];
    if !is_ident(src, toks, s0_lo, "let") || !is_punct(toks, s0_lo + 2, b'=') {
        return None;
    }
    let ins_v = txt(src, &toks[s0_lo + 1]);
    let (prev_scores_expr, c_ins_expr) =
        parse_indexed_add(src, toks, s0_lo + 3, s0_hi, idx_var, false)?;

    // Stmt 1: `let <del_v> = <cur_scores>[i - 1] + <c_del>;`
    let (s1_lo, s1_hi) = stmts[1];
    if !is_ident(src, toks, s1_lo, "let") || !is_punct(toks, s1_lo + 2, b'=') {
        return None;
    }
    let del_v = txt(src, &toks[s1_lo + 1]);
    let (cur_scores_expr, c_del_expr) =
        parse_indexed_add(src, toks, s1_lo + 3, s1_hi, idx_var, true)?;

    // Stmt 2: `let <eq_v> = if <old>[i - 1] == <key> { ... } else { f64::NEG_INFINITY };`
    let (s2_lo, s2_hi) = stmts[2];
    if !is_ident(src, toks, s2_lo, "let")
        || !is_punct(toks, s2_lo + 2, b'=')
        || !is_ident(src, toks, s2_lo + 3, "if")
    {
        return None;
    }
    let eq_v = txt(src, &toks[s2_lo + 1]);
    let if_lbrace = (s2_lo + 4..s2_hi).find(|&p| is_punct(toks, p, b'{'))?;
    let if_rbrace = find_match(toks, if_lbrace, b'{', b'}');
    // Condition must be `<old>[i - 1] == <key>`
    let eq_eq = (s2_lo + 4..if_lbrace.saturating_sub(1))
        .find(|&p| is_punct(toks, p, b'=') && is_punct(toks, p + 1, b'='))?;
    let cond_lhs = slice_src(src, toks, s2_lo + 4, eq_eq).replace(' ', "");
    let want_cond_lhs = format!("{}[{idx_var}-1]", old_expr.replace(' ', ""));
    if cond_lhs != want_cond_lhs {
        return None;
    }
    let key_expr = slice_src(src, toks, eq_eq + 2, if_lbrace).to_owned();
    // Else branch must evaluate to `f64::NEG_INFINITY`
    if !is_ident(src, toks, if_rbrace + 1, "else") || !is_punct(toks, if_rbrace + 2, b'{') {
        return None;
    }
    let else_rbrace = find_match(toks, if_rbrace + 2, b'{', b'}');
    let else_body = slice_src(src, toks, if_rbrace + 3, else_rbrace).replace(' ', "");
    if else_body != "f64::NEG_INFINITY" {
        return None;
    }

    // Parse inside `if { ... }`:
    //   let <run_v> = <prev_runs>[i - 1] + 1;
    //   <cur_runs>[i] = <run_v>;
    //   let <exp_v> = ...min(<run_v> as i32 / <div_pow2>, <max_exp>);
    //   <prev_scores>[i - 1] + <base>.powi(<exp_v>)
    let mut if_stmts = Vec::new();
    let mut ip = if_lbrace + 1;
    while ip < if_rbrace {
        if let Some(semi) = find_stmt_semi(toks, ip, if_rbrace) {
            if_stmts.push((ip, semi));
            ip = semi + 1;
        } else {
            break;
        }
    }
    if if_stmts.len() != 3 || ip >= if_rbrace {
        return None;
    }
    // if_stmts[0]: `let <run_v> = <prev_runs>[i - 1] + 1`
    let (r0_lo, r0_hi) = if_stmts[0];
    if !is_ident(src, toks, r0_lo, "let") || !is_punct(toks, r0_lo + 2, b'=') {
        return None;
    }
    let run_v = txt(src, &toks[r0_lo + 1]);
    let (prev_runs_expr, one_rhs) = parse_indexed_add(src, toks, r0_lo + 3, r0_hi, idx_var, true)?;
    if one_rhs != "1" {
        return None;
    }
    // if_stmts[1]: `<cur_runs>[i] = <run_v>`
    let (r1_lo, r1_hi) = if_stmts[1];
    let eq_p = find_top_punct(toks, r1_lo, r1_hi, b'=')?;
    if slice_src(src, toks, eq_p + 1, r1_hi) != run_v {
        return None;
    }
    let lb1 = find_top_punct(toks, r1_lo, eq_p, b'[')?;
    let rb1 = find_match(toks, lb1, b'[', b']');
    if rb1 + 1 != eq_p || rb1 != lb1 + 2 || !is_ident(src, toks, lb1 + 1, idx_var) {
        return None;
    }
    let cur_runs_expr = slice_src(src, toks, r1_lo, lb1).to_owned();

    // if_stmts[2]: `let <exp_v> = ...min(<run_v> as i32 / <div_pow2>, <max_exp>)`
    let (r2_lo, r2_hi) = if_stmts[2];
    if !is_ident(src, toks, r2_lo, "let") || !is_punct(toks, r2_lo + 2, b'=') {
        return None;
    }
    let exp_v = txt(src, &toks[r2_lo + 1]);
    let min_tok = (r2_lo + 3..r2_hi).find(|&p| is_ident(src, toks, p, "min"))?;
    if !is_punct(toks, min_tok + 1, b'(') {
        return None;
    }
    let min_rp = find_match(toks, min_tok + 1, b'(', b')');
    let comma = find_top_punct(toks, min_tok + 2, min_rp, b',')?;
    let arg0_lo = min_tok + 2;
    let slash = find_top_punct(toks, arg0_lo, comma, b'/')?;
    if !is_ident(src, toks, arg0_lo, run_v) {
        return None;
    }
    let run_shift = parse_pow2_shift(slice_src(src, toks, slash + 1, comma))?;
    let max_exp_expr = slice_src(src, toks, comma + 1, min_rp).to_owned();

    // Tail expression of `if`: `<prev_scores>[i - 1] + <base>.powi(<exp_v>)`
    let (ps_tail, pow_rhs) = parse_indexed_add(src, toks, ip, if_rbrace, idx_var, true)?;
    if ps_tail.replace(' ', "") != prev_scores_expr.replace(' ', "") {
        return None;
    }
    let pow_suffix = format!(".powi({exp_v})");
    let eq_base_expr = pow_rhs.replace(' ', "").strip_suffix(&pow_suffix)?.to_owned();
    if eq_base_expr.is_empty() {
        return None;
    }

    // Stmt 3: `<cur_scores>[i] = <a_v>.max(<b_v>).max(<c_v>);`
    let (s3_lo, s3_hi) = stmts[3];
    let eq3 = find_top_punct(toks, s3_lo, s3_hi, b'=')?;
    let lhs3 = slice_src(src, toks, s3_lo, eq3).replace(' ', "");
    let want_lhs3 = format!("{}[{idx_var}]", cur_scores_expr.replace(' ', ""));
    if lhs3 != want_lhs3 {
        return None;
    }
    let rhs3 = slice_src(src, toks, eq3 + 1, s3_hi).replace(' ', "");
    let valid_max = [
        format!("{ins_v}.max({del_v}).max({eq_v})"),
        format!("{ins_v}.max({eq_v}).max({del_v})"),
        format!("{del_v}.max({ins_v}).max({eq_v})"),
        format!("{del_v}.max({eq_v}).max({ins_v})"),
        format!("{eq_v}.max({ins_v}).max({del_v})"),
        format!("{eq_v}.max({del_v}).max({ins_v})"),
    ];
    if !valid_max.iter().any(|pat| pat == &rhs3) {
        return None;
    }

    let replace_start = toks[for_i].start;
    let replace_end = toks[rbrace].end;
    // Detect redundant `<cur_runs>.fill(0);` in the same enclosing block prior to `for_i`.
    let mut elide_fill_span = None;
    let mut enc_lbrace = None;
    let mut bdepth = 0isize;
    for p in (0..for_i).rev() {
        match toks[p].kind {
            TokKind::Punct(b'}') => bdepth += 1,
            TokKind::Punct(b'{') => {
                if bdepth == 0 {
                    enc_lbrace = Some(p);
                    break;
                }
                bdepth -= 1;
            }
            _ => {}
        }
    }
    if let Some(el) = enc_lbrace {
        let cur_leaf = cur_runs_expr.rsplit('.').next().unwrap_or(&cur_runs_expr).trim();
        let want_a = format!("{cur_leaf}.fill(0);");
        let want_b = format!("self.{cur_leaf}.fill(0);");
        let mut p = el + 1;
        while p < for_i {
            let Some(semi) = find_stmt_semi(toks, p, for_i) else {
                break;
            };
            let st_compact: String = src[toks[p].start..toks[semi].end]
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect();
            if st_compact == want_a || st_compact == want_b {
                elide_fill_span = Some((toks[p].start, toks[semi].end));
                break;
            }
            p = semi + 1;
        }
    }
    Some(TropicalDpMatch {
        file_idx,
        replace_start,
        replace_end,
        orig_text: src[replace_start..replace_end].to_owned(),
        old_expr,
        prev_scores_expr,
        cur_scores_expr,
        prev_runs_expr,
        cur_runs_expr,
        key_expr,
        c_ins_expr,
        c_del_expr,
        eq_base_expr,
        max_exp_expr,
        run_shift,
        elide_fill_span,
    })
}

/// Scans all files in `tree` for Tropical `(max, +)` 1D column DP loops.
#[must_use]
pub fn find_tropical_dp_loops(tree: &CrateTree) -> Vec<TropicalDpMatch> {
    let mut out = Vec::new();
    for (file_idx, f) in tree.files.iter().enumerate() {
        if !f.source.contains(".powi(") || !f.source.contains("NEG_INFINITY") {
            continue;
        }
        let toks = tokenize_rust(&f.source);
        for i in 0..toks.len() {
            if is_ident(&f.source, &toks, i, "for")
                && let Some(m) = try_match_tropical_loop(file_idx, &f.source, &toks, i)
            {
                out.push(m);
            }
        }
    }
    out
}

/// Scans all files in `tree` for unaligned byte-buffer affine `zip-map-collect` -> `UnalignedVector::from_vec`.
#[must_use]
pub fn find_unaligned_affine_streams(tree: &CrateTree) -> Vec<UnalignedAffineMatch> {
    let mut out = Vec::new();
    for (file_idx, f) in tree.files.iter().enumerate() {
        if !f.source.contains("UnalignedVector::from_vec") || !f.source.contains(".zip(") {
            continue;
        }
        let toks = tokenize_rust(&f.source);
        let mut i = 0usize;
        while i + 6 < toks.len() {
            if !is_ident(&f.source, &toks, i, "let") {
                i += 1;
                continue;
            }
            let Some(semi1) = find_stmt_semi(&toks, i, toks.len()) else {
                break;
            };
            let Some(semi2) = find_stmt_semi(&toks, semi1 + 1, toks.len()) else {
                i = semi1 + 1;
                continue;
            };
            let s1 = f.source[toks[i].start..toks[semi1].end].trim();
            let s2 = f.source[toks[semi1 + 1].start..toks[semi2].end].trim();
            if let Some(m) = try_parse_affine_pair(
                file_idx,
                &f.source,
                toks[i].start,
                toks[semi2].end,
                s1,
                s2,
            ) {
                out.push(m);
                i = semi2 + 1;
                continue;
            }
            i += 1;
        }
    }
    out
}

fn try_parse_affine_pair(
    file_idx: usize,
    src: &str,
    replace_start: usize,
    replace_end: usize,
    s1: &str,
    s2: &str,
) -> Option<UnalignedAffineMatch> {
    let eq1 = s1.find('=')?;
    let lhs1 = s1[..eq1].trim();
    let vec_var = lhs1.strip_prefix("let ")?.split(':').next()?.trim();
    let rhs1 = s1[eq1 + 1..].trim().strip_suffix(';')?.trim();
    if !rhs1.ends_with(".collect()") {
        return None;
    }
    let from_vec_pat = format!("UnalignedVector::from_vec({vec_var});");
    if !s2.ends_with(&from_vec_pat) {
        return None;
    }
    // Extract `<a_expr>.iter().zip(<b_expr>.iter()).map(|(<x>, <y>)| <expr>).collect()`
    let compact: String = rhs1.chars().filter(|c| !c.is_whitespace()).collect();
    let iter_pos = compact.find(".iter().zip(")?;
    let a_expr = compact[..iter_pos].to_owned();
    let after_zip = &compact[iter_pos + ".iter().zip(".len()..];
    let iter2_pos = after_zip.find(".iter()).map(|(")?;
    let b_expr = after_zip[..iter2_pos].to_owned();
    let after_map = &after_zip[iter2_pos + ".iter()).map(|(".len()..];
    let pipe_pos = after_map.find(")|")?;
    let params: Vec<&str> = after_map[..pipe_pos].split(',').collect();
    if params.len() != 2 {
        return None;
    }
    let (px, py) = (params[0], params[1]);
    let body = after_map[pipe_pos + 2..].strip_suffix(").collect()")?;

    // Form A: `(<x>*<c>+<y>/<norm>)/(<c>+1.0)` with `<a_expr> = UnalignedVector::from_vec(<vec_var>);`
    let s2_compact: String = s2.chars().filter(|c| !c.is_whitespace()).collect();
    if let Some(lhs2) = s2_compact.strip_suffix(&format!("={from_vec_pat}")) {
        if lhs2 == a_expr {
            if let Some((num, den)) = body.split_once(")/(") {
                let num = num.strip_prefix('(')?;
                let den = den.strip_suffix(')')?;
                let c_expr = den.strip_suffix("+1.0")?;
                let expected_num_prefix = format!("{px}*{c_expr}+{py}/");
                if let Some(norm_expr) = num.strip_prefix(&expected_num_prefix) {
                    if !norm_expr.is_empty() && !c_expr.is_empty() {
                        return Some(UnalignedAffineMatch {
                            file_idx,
                            replace_start,
                            replace_end,
                            orig_text: src[replace_start..replace_end].to_owned(),
                            a_expr,
                            b_expr,
                            kind: UnalignedAffineKind::InPlaceWeightedMean {
                                c_expr: c_expr.to_owned(),
                                norm_expr: norm_expr.to_owned(),
                            },
                        });
                    }
                }
            }
        }
        // Form B: `let <out> = UnalignedVector::from_vec(<vec_var>);` with body `<px>-<py>`
        if let Some(out_bind) = lhs2.strip_prefix("let") {
            let out_bind = out_bind.strip_prefix("mut").unwrap_or(out_bind);
            if body == format!("{px}-{py}") && !out_bind.is_empty() {
                let orig_let = s2.split('=').next()?.trim().to_owned();
                return Some(UnalignedAffineMatch {
                    file_idx,
                    replace_start,
                    replace_end,
                    orig_text: src[replace_start..replace_end].to_owned(),
                    a_expr,
                    b_expr,
                    kind: UnalignedAffineKind::AllocDifference {
                        out_binding: orig_let,
                    },
                });
            }
        }
    }
    None
}

/// Fast `< 0.2 ms` lexical pre-check for non-primary dependency crates (`args.rs`).
#[must_use]
pub fn file_has_fast_transport_hint(src: &str) -> bool {
    (src.contains("UnalignedVector::from_vec") && src.contains(".zip("))
        || (src.contains(".powi(") && src.contains("NEG_INFINITY"))
}
