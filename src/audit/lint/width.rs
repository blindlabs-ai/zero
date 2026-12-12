//! Fixed-point local bit-width propagation across bindings, loops, and closures.

use std::collections::BTreeMap;

use crate::audit::scanner::{
    LexTok, ModuleScan, ScannedFn, TokKind, find_top_sym, id_at, is_id, is_sym, skip_pair,
    skip_stmt,
};

use super::width_eval::{eval_expr_shape, find_top_match, is_unary_prefix};
use super::width_types::{
    DelimDepth, ExprShape, WidthGlobals, find_matching_angle, parse_type_shape, split_top_level,
};

const MAX_FIXPOINT_ITERS: usize = 8;

pub(crate) fn is_shift_sym(tok: &LexTok) -> bool {
    matches!(tok.kind, TokKind::Sym("<<" | ">>" | "<<=" | ">>="))
}

fn is_shift_with_int_rhs(toks: &[LexTok], idx: usize) -> bool {
    is_shift_sym(&toks[idx])
        && toks
            .get(idx + 1)
            .is_some_and(|nxt| nxt.line == toks[idx].line && matches!(nxt.kind, TokKind::Int(..)))
}

fn is_compound_assign_sym(tok: &LexTok) -> bool {
    matches!(
        tok.kind,
        TokKind::Sym("+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^=")
    )
}

fn bind_pattern(
    toks: &[LexTok],
    mut s: usize,
    e: usize,
    shape: &ExprShape,
    env: &mut BTreeMap<String, ExprShape>,
) {
    while s < e && (is_sym(toks, s, "&") || is_id(toks, s, "mut") || is_id(toks, s, "ref")) {
        s += 1;
    }
    if s >= e {
        return;
    }
    if is_sym(toks, s, "(") && skip_pair(toks, s, "(", ")") == e {
        let parts = split_top_level(toks, s + 1, e - 1, ",", false);
        let elems = match shape {
            ExprShape::Tuple(v) => v.as_slice(),
            _ => &[],
        };
        for (idx, (ps, pe)) in parts.into_iter().enumerate() {
            let sub = elems.get(idx).cloned().unwrap_or(ExprShape::Unknown);
            bind_pattern(toks, ps, pe, &sub, env);
        }
        return;
    }
    if let Some(id) = id_at(toks, s)
        && id != "_"
        && s + 1 == e
    {
        env.insert(id.to_owned(), shape.clone());
    } else if s + 4 <= e
        && id_at(toks, s).is_some_and(|w| matches!(w, "Some" | "Ok" | "Err"))
        && is_sym(toks, s + 1, "(")
        && skip_pair(toks, s + 1, "(", ")") == e
    {
        bind_pattern(toks, s + 2, e - 1, shape, env);
    }
}

fn single_pat_ident(toks: &[LexTok], mut s: usize, e: usize) -> Option<&str> {
    while s < e && (is_sym(toks, s, "&") || is_id(toks, s, "mut") || is_id(toks, s, "ref")) {
        s += 1;
    }
    if s + 1 == e {
        id_at(toks, s).filter(|&id| id != "_")
    } else {
        None
    }
}

fn skip_back_pair(toks: &[LexTok], lo: usize, close_idx: usize, open: &str, close: &str) -> usize {
    let mut depth = 1usize;
    let mut p = close_idx;
    while p > lo && depth > 0 {
        p -= 1;
        if is_sym(toks, p, close) {
            depth += 1;
        } else if is_sym(toks, p, open) {
            depth -= 1;
        }
    }
    if depth == 0 { p } else { close_idx }
}

fn find_shift_lhs_start(toks: &[LexTok], scope_start: usize, op_idx: usize) -> usize {
    let mut p = op_idx;
    while p > scope_start {
        let prev = p - 1;
        match &toks[prev].kind {
            TokKind::Sym(")") => {
                p = skip_back_pair(toks, scope_start, prev, "(", ")");
                if p == prev {
                    return op_idx;
                }
            }
            TokKind::Sym("]") => {
                p = skip_back_pair(toks, scope_start, prev, "[", "]");
                if p == prev {
                    return op_idx;
                }
            }
            TokKind::Sym("}") => {
                p = skip_back_pair(toks, scope_start, prev, "{", "}");
                if p == prev {
                    return op_idx;
                }
            }
            TokKind::Sym(sym) => {
                if matches!(
                    *sym,
                    "(" | "["
                        | "{"
                        | ";"
                        | ","
                        | "="
                        | "+="
                        | "-="
                        | "*="
                        | "/="
                        | "%="
                        | "&="
                        | "|="
                        | "^="
                        | "<<="
                        | ">>="
                        | "=>"
                        | ":"
                        | "->"
                        | ".."
                        | "..="
                        | "^"
                        | "|"
                        | "&&"
                        | "||"
                        | "=="
                        | "!="
                        | "<"
                        | "<="
                        | ">"
                        | ">="
                        | "$"
                        | "@"
                ) {
                    return p;
                }
                if *sym == "&" && !is_unary_prefix(toks, prev, scope_start) {
                    return p;
                }
                p -= 1;
            }
            TokKind::Ident(id)
                if matches!(
                    id.as_str(),
                    "let"
                        | "const"
                        | "static"
                        | "return"
                        | "if"
                        | "else"
                        | "while"
                        | "for"
                        | "loop"
                        | "match"
                        | "in"
                        | "break"
                        | "continue"
                ) =>
            {
                return p;
            }
            TokKind::Ident(_) | TokKind::Int(..) => p -= 1,
        }
    }
    scope_start
}

fn seed_fn_params(
    toks: &[LexTok],
    func: &ScannedFn,
    globals: &WidthGlobals,
    env: &mut BTreeMap<String, ExprShape>,
) {
    if func.has_self {
        let mut parts = func.full_name.rsplit("::");
        let _fn_name = parts.next();
        if let Some(struct_name) = parts.next()
            && globals.struct_fields.contains_key(struct_name)
        {
            env.insert("self".to_owned(), ExprShape::Struct(struct_name.to_owned()));
        }
    }
    let (ps, pe) = func.params_range;
    for (s, e) in split_top_level(toks, ps, pe.min(toks.len()), ",", false) {
        if let Some(colon) = find_top_sym(toks, s, e, ":") {
            let ty_shape = parse_type_shape(toks, colon + 1, e, globals);
            if ty_shape.is_concrete() {
                bind_pattern(toks, s, colon, &ty_shape, env);
            }
        }
    }
}

fn find_stmt_or_block_end(toks: &[LexTok], s: usize, be: usize) -> usize {
    let mut depth = DelimDepth::default();
    for i in s..be {
        if depth.is_top() && is_sym(toks, i, "{") && !(s..i).any(|q| is_sym(toks, q, "=")) {
            return i;
        }
        depth.step(&toks[i], false);
        if depth.is_top() && is_sym(toks, i, ";") {
            return i;
        }
    }
    be
}

fn find_cond_let_end(toks: &[LexTok], s: usize, be: usize) -> usize {
    let mut depth = DelimDepth::default();
    for i in s..be {
        if depth.is_top() && matches!(toks[i].kind, TokKind::Sym("{" | ";" | "&&" | "||")) {
            return i;
        }
        depth.step(&toks[i], false);
    }
    be
}

pub(crate) fn bind_closure_params(
    toks: &[LexTok],
    pipe_idx: usize,
    close_i: usize,
    recv_elem: &ExprShape,
    env: &mut BTreeMap<String, ExprShape>,
    globals: &WidthGlobals,
) {
    for (ps, pe) in split_top_level(toks, pipe_idx + 1, close_i, ",", false) {
        if let Some(colon) = find_top_sym(toks, ps, pe, ":") {
            let ty_s = parse_type_shape(toks, colon + 1, pe, globals);
            if ty_s.is_concrete() {
                bind_pattern(toks, ps, colon, &ty_s, env);
            }
        } else if recv_elem.is_concrete() {
            bind_pattern(toks, ps, pe, recv_elem, env);
        }
    }
}

fn try_bind_closure(
    toks: &[LexTok],
    bs: usize,
    pipe_idx: usize,
    be: usize,
    env: &mut BTreeMap<String, ExprShape>,
    globals: &WidthGlobals,
) -> Option<usize> {
    if pipe_idx > bs
        && !matches!(
            toks[pipe_idx - 1].kind,
            TokKind::Sym("(" | "," | "=" | "=>" | "{" | ";")
        )
        && !id_at(toks, pipe_idx - 1).is_some_and(|w| matches!(w, "return" | "in"))
    {
        return None;
    }
    let lim = (pipe_idx + 24).min(be);
    let mut close = None;
    for q in pipe_idx + 1..lim {
        if matches!(toks[q].kind, TokKind::Sym(";" | "{" | "}")) {
            break;
        }
        if is_sym(toks, q, "|") {
            close = Some(q);
            break;
        }
    }
    let close_i = close?;
    let recv_shape = if pipe_idx >= bs + 3 && is_sym(toks, pipe_idx - 1, "(") {
        let call_start = find_shift_lhs_start(toks, bs, pipe_idx - 1);
        let mut dot_pos = None;
        for q in (call_start..pipe_idx - 1).rev() {
            if is_sym(toks, q, ".") {
                dot_pos = Some(q);
                break;
            }
        }
        dot_pos
            .map(|dp| eval_expr_shape(toks, call_start, dp, env, globals).elem_shape())
            .unwrap_or(ExprShape::Unknown)
    } else {
        ExprShape::Unknown
    };
    bind_closure_params(toks, pipe_idx, close_i, &recv_shape, env, globals);
    Some(close_i + 1)
}

fn is_followed_by_cast(toks: &[LexTok], mut p: usize, end: usize) -> bool {
    while p < end {
        if is_id(toks, p, "as") {
            return true;
        }
        if is_sym(toks, p, "?") {
            p += 1;
            continue;
        }
        if is_sym(toks, p, "[") {
            p = skip_pair(toks, p, "[", "]").min(end);
            continue;
        }
        if is_sym(toks, p, ".") {
            if matches!(
                toks.get(p + 1).map(|t| &t.kind),
                Some(TokKind::Int(_, None))
            ) {
                p += 2;
                continue;
            }
            if id_at(toks, p + 1).is_some() {
                p += 2;
                if is_sym(toks, p, "::") && is_sym(toks, p + 1, "<") {
                    p = find_matching_angle(toks, p + 1, end);
                }
                if is_sym(toks, p, "(") {
                    p = skip_pair(toks, p, "(", ")").min(end);
                }
                continue;
            }
        }
        break;
    }
    false
}

/// Returns `true` when a type-changing barrier (cast operand, call argument,
/// index expression, or non-tail block statement) separates shift `k` from
/// the enclosing `let` binding's expected scalar width.
fn shift_has_expected_barrier(toks: &[LexTok], rhs_start: usize, rhs_end: usize, k: usize) -> bool {
    let mut open_stack: Vec<(usize, bool)> = Vec::new();
    let mut last_turbo_close: Option<usize> = None;
    let mut i = rhs_start;
    while i < k {
        if is_sym(toks, i, "::") && is_sym(toks, i + 1, "<") {
            let after = find_matching_angle(toks, i + 1, rhs_end);
            if after > i + 1 && after <= k {
                last_turbo_close = Some(after);
                i = after;
                continue;
            }
        }
        match &toks[i].kind {
            TokKind::Sym("(") => {
                let is_call = last_turbo_close == Some(i)
                    || (i > rhs_start && id_at(toks, i - 1).is_some_and(|w| w != "return"))
                    || (i > rhs_start && matches!(toks[i - 1].kind, TokKind::Sym(")" | "]")))
                    || (i >= rhs_start + 2
                        && is_sym(toks, i - 1, "!")
                        && id_at(toks, i - 2).is_some());
                open_stack.push((i, is_call));
            }
            TokKind::Sym("[" | "{") => open_stack.push((i, false)),
            TokKind::Sym(")") => {
                if open_stack
                    .last()
                    .is_some_and(|&(idx, _)| is_sym(toks, idx, "("))
                {
                    open_stack.pop();
                }
            }
            TokKind::Sym("]") => {
                if open_stack
                    .last()
                    .is_some_and(|&(idx, _)| is_sym(toks, idx, "["))
                {
                    open_stack.pop();
                }
            }
            TokKind::Sym("}") => {
                if open_stack
                    .last()
                    .is_some_and(|&(idx, _)| is_sym(toks, idx, "{"))
                {
                    open_stack.pop();
                }
            }
            _ => {}
        }
        i += 1;
    }
    for (open_idx, is_call) in open_stack {
        if is_sym(toks, open_idx, "[") || is_call {
            return true;
        }
        if is_sym(toks, open_idx, "(") {
            let after_close = skip_pair(toks, open_idx, "(", ")").min(rhs_end);
            if is_followed_by_cast(toks, after_close, rhs_end)
                || split_top_level(
                    toks,
                    open_idx + 1,
                    after_close.saturating_sub(1),
                    ",",
                    false,
                )
                .len()
                    > 1
            {
                return true;
            }
        } else if is_sym(toks, open_idx, "{") {
            let after_close = skip_pair(toks, open_idx, "{", "}").min(rhs_end);
            if is_followed_by_cast(toks, after_close, rhs_end)
                || (k + 1..after_close.saturating_sub(1)).any(|q| is_sym(toks, q, ";"))
            {
                return true;
            }
        }
    }
    false
}

fn run_stmt_pass(
    toks: &[LexTok],
    bs: usize,
    be: usize,
    env: &mut BTreeMap<String, ExprShape>,
    globals: &WidthGlobals,
    mut_hints: &mut BTreeMap<String, ExprShape>,
    mut out_shifts: Option<&mut BTreeMap<usize, u32>>,
) {
    let mut k = bs;
    let mut expected_stack: Vec<(usize, usize, u32)> = Vec::new();
    while k < be {
        while expected_stack.last().is_some_and(|&(_, end, _)| k >= end) {
            expected_stack.pop();
        }
        if is_shift_sym(&toks[k]) {
            if let Some(shifts) = out_shifts.as_deref_mut() {
                let lhs_s = find_shift_lhs_start(toks, bs, k);
                let width = if lhs_s > bs && is_sym(toks, lhs_s - 1, "$") {
                    Some(128)
                } else {
                    eval_expr_shape(toks, lhs_s, k, env, globals)
                        .scalar_width()
                        .or_else(|| {
                            expected_stack.last().and_then(|&(rhs_s, rhs_e, w)| {
                                (!shift_has_expected_barrier(toks, rhs_s, rhs_e, k)).then_some(w)
                            })
                        })
                };
                if let Some(w) = width
                    && w > 1
                {
                    shifts.insert(k, w);
                }
            }
            k += 1;
            continue;
        }
        if is_id(toks, k, "let") || is_id(toks, k, "const") || is_id(toks, k, "static") {
            let is_cond_let = is_id(toks, k, "let")
                && k > bs
                && (is_id(toks, k - 1, "if") || is_id(toks, k - 1, "while"));
            let mut ps = k + 1;
            if is_id(toks, ps, "mut") {
                ps += 1;
            }
            let stmt_end = if is_cond_let {
                find_cond_let_end(toks, ps, be)
            } else {
                find_stmt_or_block_end(toks, ps, be)
            };
            let eq = find_top_sym(toks, ps, stmt_end, "=");
            let pat_end = eq.unwrap_or(stmt_end);
            let colon = find_top_sym(toks, ps, pat_end, ":");
            let actual_pat_end = colon.unwrap_or(pat_end);
            let ty_shape = colon
                .map(|c| parse_type_shape(toks, c + 1, pat_end, globals))
                .unwrap_or(ExprShape::Unknown);
            let rhs_shape = eq
                .map(|eq_i| eval_expr_shape(toks, eq_i + 1, stmt_end, env, globals))
                .unwrap_or(ExprShape::Unknown);
            let mut combined = ty_shape.merge_prefer_lhs(&rhs_shape);
            if !combined.is_concrete()
                && let Some(id) = single_pat_ident(toks, ps, actual_pat_end)
                && let Some(hint) = mut_hints.get(id)
            {
                combined = hint.clone();
            }
            bind_pattern(toks, ps, actual_pat_end, &combined, env);
            if let Some(w) = ty_shape.scalar_width()
                && w > 1
                && let Some(eq_i) = eq
            {
                expected_stack.push((eq_i + 1, stmt_end, w));
                k = eq_i + 1;
                continue;
            }
            k = eq.map_or(ps, |eq_i| eq_i + 1);
            continue;
        }
        if is_id(toks, k, "for")
            && let Some(lb_i) = find_top_sym(toks, k + 1, be, "{")
            && let Some(in_i) = find_top_match(toks, k + 1, lb_i, true, |i| is_id(toks, i, "in"))
        {
            let item_shape = eval_expr_shape(toks, in_i + 1, lb_i, env, globals).elem_shape();
            if item_shape.is_concrete() {
                bind_pattern(toks, k + 1, in_i, &item_shape, env);
            }
            k = in_i + 1;
            continue;
        }
        if is_sym(toks, k, "|")
            && let Some(next_k) = try_bind_closure(toks, bs, k, be, env, globals)
        {
            k = next_k;
            continue;
        }
        let at_stmt_start = k == bs || matches!(toks[k - 1].kind, TokKind::Sym(";" | "{" | "}"));
        if at_stmt_start
            && let Some(id) = id_at(toks, k)
            && (is_sym(toks, k + 1, "=") || is_compound_assign_sym(&toks[k + 1]))
        {
            let se = skip_stmt(toks, k + 2, be);
            let rhs_shape = eval_expr_shape(toks, k + 2, se, env, globals);
            if rhs_shape.is_concrete() && rhs_shape.scalar_width() != Some(1) {
                mut_hints
                    .entry(id.to_owned())
                    .and_modify(|prev| *prev = prev.merge_prefer_lhs(&rhs_shape))
                    .or_insert_with(|| rhs_shape.clone());
                if is_sym(toks, k + 1, "=") || !env.get(id).is_some_and(ExprShape::is_concrete) {
                    env.insert(id.to_owned(), rhs_shape);
                }
            }
        }
        k += 1;
    }
}

fn scan_fn_widths(
    toks: &[LexTok],
    func: &ScannedFn,
    globals: &WidthGlobals,
    record_shifts: bool,
) -> BTreeMap<usize, u32> {
    let mut base_env = BTreeMap::new();
    seed_fn_params(toks, func, globals, &mut base_env);
    let (bs, be) = func.body_range;
    let be = be.min(toks.len());
    let mut mut_hints: BTreeMap<String, ExprShape> = BTreeMap::new();
    let mut shift_widths = BTreeMap::new();

    for iter in 0..MAX_FIXPOINT_ITERS {
        let is_final = record_shifts && iter + 1 == MAX_FIXPOINT_ITERS;
        let mut env = base_env.clone();
        let prev_hints = mut_hints.clone();
        run_stmt_pass(
            toks,
            bs,
            be,
            &mut env,
            globals,
            &mut mut_hints,
            is_final.then_some(&mut shift_widths),
        );
        if mut_hints == prev_hints {
            if record_shifts && !is_final {
                shift_widths.clear();
                let mut final_env = base_env;
                run_stmt_pass(
                    toks,
                    bs,
                    be,
                    &mut final_env,
                    globals,
                    &mut mut_hints,
                    Some(&mut shift_widths),
                );
            }
            break;
        }
    }
    shift_widths
}

/// Computes inferred LHS bit widths keyed by `(line_no, shift_ordinal_on_line)`.
pub(crate) fn collect_file_shift_widths(scan: &ModuleScan) -> BTreeMap<(usize, usize), u32> {
    let toks = &scan.toks;
    let mut tok_keys: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    let (mut cur_line, mut ord) = (0usize, 0usize);
    for (idx, tok) in toks.iter().enumerate() {
        if is_shift_with_int_rhs(toks, idx) {
            if tok.line != cur_line {
                cur_line = tok.line;
                ord = 0;
            }
            tok_keys.insert(idx, (tok.line, ord));
            ord += 1;
        }
    }
    if tok_keys.is_empty() {
        return BTreeMap::new();
    }
    let globals = WidthGlobals::from_scan(scan);
    let mut out = BTreeMap::new();
    let mut fn_spans: Vec<(usize, usize)> = Vec::with_capacity(scan.fns.len());
    for func in &scan.fns {
        let (bs, be) = func.body_range;
        let be = be.min(toks.len());
        fn_spans.push((bs, be));
        if !(bs..be).any(|k| tok_keys.contains_key(&k)) {
            continue;
        }
        for (tok_i, w) in scan_fn_widths(toks, func, &globals, true) {
            if let Some(&key) = tok_keys.get(&tok_i) {
                out.insert(key, w);
            }
        }
    }
    fn_spans.sort_unstable();
    let mut pos = 0usize;
    let mut gap_spans = Vec::new();
    for (s, e) in fn_spans {
        if pos < s {
            gap_spans.push((pos, s));
        }
        pos = pos.max(e);
    }
    if pos < toks.len() {
        gap_spans.push((pos, toks.len()));
    }
    for (gs, ge) in gap_spans {
        if !(gs..ge).any(|k| tok_keys.contains_key(&k)) {
            continue;
        }
        let mut env = BTreeMap::new();
        let mut hints = BTreeMap::new();
        let mut shifts = BTreeMap::new();
        run_stmt_pass(
            toks,
            gs,
            ge,
            &mut env,
            &globals,
            &mut hints,
            Some(&mut shifts),
        );
        for (tok_i, w) in shifts {
            if let Some(&key) = tok_keys.get(&tok_i) {
                out.insert(key, w);
            }
        }
    }
    out
}

/// Computes inferred LHS bit width at a single shift token inside `func`.
pub(crate) fn infer_fn_shift_lhs_width(
    toks: &[LexTok],
    func: &ScannedFn,
    op_idx: usize,
) -> Option<u32> {
    let globals = WidthGlobals::default();
    scan_fn_widths(toks, func, &globals, true)
        .get(&op_idx)
        .copied()
}
