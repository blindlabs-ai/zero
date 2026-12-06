//! Expression bit-width evaluator over `LexTok` streams.

use std::collections::BTreeMap;

use crate::audit::scanner::{LexTok, TokKind, id_at, is_id, is_sym, skip_pair};

use super::width_types::{
    DelimDepth, ExprShape, WidthGlobals, find_matching_angle, parse_int_ty_width, parse_type_shape,
    split_top_level,
};

pub(crate) fn is_unary_prefix(toks: &[LexTok], idx: usize, s: usize) -> bool {
    if idx <= s {
        return true;
    }
    match &toks[idx - 1].kind {
        TokKind::Sym(sym) => !matches!(*sym, ")" | "]" | "}" | "?"),
        TokKind::Ident(id) => matches!(
            id.as_str(),
            "return" | "if" | "else" | "while" | "match" | "in" | "as" | "let"
        ),
        TokKind::Int(..) => false,
    }
}

pub(crate) fn find_top_match<F>(
    toks: &[LexTok],
    s: usize,
    e: usize,
    first: bool,
    mut pred: F,
) -> Option<usize>
where
    F: FnMut(usize) -> bool,
{
    let mut depth = DelimDepth::default();
    let mut found = None;
    for i in s..e {
        let was_top = depth.is_top();
        depth.step(&toks[i], false);
        if was_top && depth.is_top() && pred(i) {
            if first {
                return Some(i);
            }
            found = Some(i);
        }
    }
    found
}

fn eval_method_call(
    toks: &[LexTok],
    arg_s: usize,
    arg_e: usize,
    recv: ExprShape,
    method: &str,
    env: &BTreeMap<String, ExprShape>,
    globals: &WidthGlobals,
) -> ExprShape {
    if method.starts_with("overflowing_") || matches!(method, "carrying_add" | "borrowing_sub") {
        return ExprShape::Tuple(vec![recv, ExprShape::Scalar(Some(1))]);
    }
    if matches!(method, "widening_mul" | "carrying_mul") {
        return ExprShape::Tuple(vec![recv.clone(), recv]);
    }
    if matches!(method, "to_le_bytes" | "to_be_bytes" | "to_ne_bytes") {
        return ExprShape::Array(Box::new(ExprShape::Scalar(Some(8))));
    }
    if matches!(
        method,
        "count_ones"
            | "count_zeros"
            | "leading_zeros"
            | "trailing_zeros"
            | "leading_ones"
            | "trailing_ones"
            | "ilog2"
            | "ilog10"
            | "ilog"
    ) {
        return ExprShape::Scalar(Some(32));
    }
    if matches!(method, "len" | "capacity") {
        return ExprShape::Scalar(Some(64));
    }
    if matches!(
        method,
        "get" | "get_mut" | "first" | "last" | "next" | "pop"
    ) {
        return recv.elem_shape();
    }
    if method == "enumerate" {
        return ExprShape::Array(Box::new(ExprShape::Tuple(vec![
            ExprShape::Scalar(Some(64)),
            recv.elem_shape(),
        ])));
    }
    if method == "zip" {
        let right = split_top_level(toks, arg_s, arg_e, ",", false)
            .into_iter()
            .next()
            .map(|(ps, pe)| eval_expr_shape(toks, ps, pe, env, globals).elem_shape())
            .unwrap_or(ExprShape::Unknown);
        let left = recv.elem_shape();
        if left.is_concrete() || right.is_concrete() {
            return ExprShape::Array(Box::new(ExprShape::Tuple(vec![left, right])));
        }
        return ExprShape::Unknown;
    }
    if matches!(
        method,
        "chunks"
            | "chunks_mut"
            | "chunks_exact"
            | "chunks_exact_mut"
            | "rchunks"
            | "rchunks_mut"
            | "rchunks_exact"
            | "rchunks_exact_mut"
            | "windows"
    ) {
        return if recv.is_concrete() {
            ExprShape::Array(Box::new(recv))
        } else {
            ExprShape::Unknown
        };
    }
    if matches!(method, "map" | "and_then" | "flat_map")
        && arg_s < arg_e
        && is_sym(toks, arg_s, "|")
        && let Some(close_pipe) = (arg_s + 1..arg_e).find(|&q| is_sym(toks, q, "|"))
    {
        let mut c_env = env.clone();
        super::width::bind_closure_params(
            toks,
            arg_s,
            close_pipe,
            &recv.elem_shape(),
            &mut c_env,
            globals,
        );
        let body = eval_expr_shape(toks, close_pipe + 1, arg_e, &c_env, globals);
        if body.is_concrete() {
            return match body {
                ExprShape::Array(_) if method != "map" => body,
                other => ExprShape::Array(Box::new(other)),
            };
        }
        return ExprShape::Unknown;
    }
    if method == "into" {
        return ExprShape::Unknown;
    }
    if method.starts_with("wrapping_")
        || method.starts_with("saturating_")
        || method.starts_with("checked_")
        || matches!(
            method,
            "abs"
                | "unsigned_abs"
                | "signum"
                | "min"
                | "max"
                | "clamp"
                | "pow"
                | "rotate_left"
                | "rotate_right"
                | "swap_bytes"
                | "reverse_bits"
                | "to_le"
                | "to_be"
                | "from_le"
                | "from_be"
                | "div_euclid"
                | "rem_euclid"
                | "div_ceil"
                | "next_power_of_two"
                | "isqrt"
                | "unwrap"
                | "expect"
                | "unwrap_or"
                | "unwrap_or_default"
                | "clone"
                | "cloned"
                | "copied"
                | "iter"
                | "into_iter"
                | "iter_mut"
                | "rev"
                | "skip"
                | "take"
                | "step_by"
                | "as_slice"
                | "as_mut_slice"
                | "as_ref"
                | "as_mut"
                | "filter"
                | "inspect"
        )
    {
        return recv;
    }
    globals
        .fn_rets
        .get(method)
        .and_then(Clone::clone)
        .unwrap_or(ExprShape::Unknown)
}

fn eval_assoc_call(ty_w: u32, member: &str) -> ExprShape {
    if member == "BITS" {
        return ExprShape::Scalar(Some(32));
    }
    if member.starts_with("overflowing_") || matches!(member, "carrying_add" | "borrowing_sub") {
        return ExprShape::Tuple(vec![
            ExprShape::Scalar(Some(ty_w)),
            ExprShape::Scalar(Some(1)),
        ]);
    }
    if matches!(member, "widening_mul" | "carrying_mul") {
        return ExprShape::Tuple(vec![
            ExprShape::Scalar(Some(ty_w)),
            ExprShape::Scalar(Some(ty_w)),
        ]);
    }
    ExprShape::Scalar(Some(ty_w))
}

fn eval_postfix_expr(
    toks: &[LexTok],
    s: usize,
    e: usize,
    env: &BTreeMap<String, ExprShape>,
    globals: &WidthGlobals,
) -> ExprShape {
    if s >= e {
        return ExprShape::Unknown;
    }
    let (mut cur, mut pos) = if is_sym(toks, s, "(") {
        let close = skip_pair(toks, s, "(", ")").min(e);
        let (is, ie) = (s + 1, close.saturating_sub(1));
        let parts = split_top_level(toks, is, ie, ",", false);
        let has_comma = parts.len() > 1 || (is..ie).any(|i| is_sym(toks, i, ","));
        let sh = if has_comma {
            ExprShape::Tuple(
                parts
                    .into_iter()
                    .map(|(ps, pe)| eval_expr_shape(toks, ps, pe, env, globals))
                    .collect(),
            )
        } else {
            eval_expr_shape(toks, is, ie, env, globals)
        };
        (sh, close)
    } else if is_sym(toks, s, "[") {
        let close = skip_pair(toks, s, "[", "]").min(e);
        let (is, ie) = (s + 1, close.saturating_sub(1));
        let fe = split_top_level(toks, is, ie, ";", false)
            .into_iter()
            .next()
            .and_then(|(ps, pe)| {
                split_top_level(toks, ps, pe, ",", false)
                    .into_iter()
                    .next()
                    .map(|(_, ce)| ce)
            })
            .unwrap_or(ie);
        (
            ExprShape::Array(Box::new(eval_expr_shape(toks, is, fe, env, globals))),
            close,
        )
    } else if is_sym(toks, s, "{") {
        let close = skip_pair(toks, s, "{", "}").min(e);
        (eval_block_tail(toks, s, close, env, globals), close)
    } else if let Some((cf_shape, cf_end)) = eval_control_flow_expr(toks, s, e, env, globals) {
        (cf_shape, cf_end)
    } else {
        match &toks[s].kind {
            TokKind::Int(_, suf) => (ExprShape::Scalar(suf.and_then(parse_int_ty_width)), s + 1),
            TokKind::Ident(id) => eval_ident_atom(toks, s, e, id, env, globals),
            _ => (ExprShape::Unknown, s + 1),
        }
    };

    while pos < e {
        if is_sym(toks, pos, "?") {
            pos += 1;
        } else if is_sym(toks, pos, "[") {
            pos = skip_pair(toks, pos, "[", "]").min(e);
            cur = cur.elem_shape();
        } else if is_sym(toks, pos, ".") {
            if let Some(TokKind::Int(idx, None)) = toks.get(pos + 1).map(|t| &t.kind) {
                cur = match &cur {
                    ExprShape::Tuple(v) => {
                        v.get(*idx as usize).cloned().unwrap_or(ExprShape::Unknown)
                    }
                    ExprShape::Struct(st) => globals
                        .struct_fields
                        .get(st)
                        .and_then(|m| m.get(&idx.to_string()))
                        .cloned()
                        .unwrap_or(ExprShape::Unknown),
                    _ => ExprShape::Unknown,
                };
                pos += 2;
            } else if let Some(member) = id_at(toks, pos + 1) {
                let mut nxt = pos + 2;
                if is_sym(toks, nxt, "::") && is_sym(toks, nxt + 1, "<") {
                    nxt = find_matching_angle(toks, nxt + 1, e);
                }
                if is_sym(toks, nxt, "(") {
                    let close = skip_pair(toks, nxt, "(", ")").min(e);
                    cur = eval_method_call(
                        toks,
                        nxt + 1,
                        close.saturating_sub(1),
                        cur,
                        member,
                        env,
                        globals,
                    );
                    pos = close;
                } else {
                    pos = nxt;
                    cur = match &cur {
                        ExprShape::Struct(st) => globals
                            .struct_fields
                            .get(st)
                            .and_then(|m| m.get(member))
                            .cloned()
                            .unwrap_or(ExprShape::Unknown),
                        _ => globals
                            .fields
                            .get(member)
                            .and_then(Clone::clone)
                            .unwrap_or(ExprShape::Unknown),
                    };
                }
            } else {
                break;
            }
        } else {
            break;
        }
    }
    cur
}

fn eval_ident_atom(
    toks: &[LexTok],
    s: usize,
    e: usize,
    id: &str,
    env: &BTreeMap<String, ExprShape>,
    globals: &WidthGlobals,
) -> (ExprShape, usize) {
    if let Some(ty_w) = parse_int_ty_width(id)
        && is_sym(toks, s + 1, "::")
        && let Some(member) = id_at(toks, s + 2)
    {
        let mut end = s + 3;
        if is_sym(toks, end, "(") {
            end = skip_pair(toks, end, "(", ")").min(e);
        }
        return (eval_assoc_call(ty_w, member), end);
    }
    if is_sym(toks, s + 1, "::") {
        let mut full = id.to_owned();
        let mut cur_i = s;
        while cur_i + 2 < e && is_sym(toks, cur_i + 1, "::") {
            if let Some(seg) = id_at(toks, cur_i + 2) {
                full.push_str("::");
                full.push_str(seg);
                cur_i += 2;
            } else {
                break;
            }
        }
        let leaf = full.rsplit("::").next().unwrap_or("");
        let mut end = cur_i + 1;
        if is_sym(toks, end, "::") && is_sym(toks, end + 1, "<") {
            end = find_matching_angle(toks, end + 1, e);
        }
        if is_sym(toks, end, "(") {
            end = skip_pair(toks, end, "(", ")").min(e);
            let sh = globals
                .fn_rets
                .get(&full)
                .and_then(Clone::clone)
                .or_else(|| globals.fn_rets.get(leaf).and_then(Clone::clone))
                .unwrap_or(ExprShape::Unknown);
            return (sh, end);
        }
        return (
            globals
                .consts
                .get(leaf)
                .cloned()
                .unwrap_or(ExprShape::Unknown),
            end,
        );
    }
    if is_sym(toks, s + 1, "(") {
        let close = skip_pair(toks, s + 1, "(", ")").min(e);
        if matches!(id, "Some" | "Ok") {
            let inner = eval_expr_shape(toks, s + 2, close.saturating_sub(1), env, globals);
            if inner.is_concrete() {
                return (ExprShape::Array(Box::new(inner)), close);
            }
        }
        let sh = globals
            .fn_rets
            .get(id)
            .and_then(Clone::clone)
            .unwrap_or(ExprShape::Unknown);
        return (sh, close);
    }
    let sh = env
        .get(id)
        .cloned()
        .or_else(|| globals.consts.get(id).cloned())
        .unwrap_or(ExprShape::Unknown);
    (sh, s + 1)
}

fn eval_block_tail(
    toks: &[LexTok],
    lb: usize,
    rb: usize,
    env: &BTreeMap<String, ExprShape>,
    globals: &WidthGlobals,
) -> ExprShape {
    let inner_s = lb + 1;
    let inner_e = rb.saturating_sub(1);
    if inner_s >= inner_e || is_sym(toks, inner_e - 1, ";") {
        return ExprShape::Unknown;
    }
    split_top_level(toks, inner_s, inner_e, ";", false)
        .into_iter()
        .last()
        .map_or(ExprShape::Unknown, |(ts, te)| {
            eval_expr_shape(toks, ts, te, env, globals)
        })
}

fn join_branch_shape(acc: &mut Option<ExprShape>, next: ExprShape) -> bool {
    if !next.is_concrete() {
        return true;
    }
    match acc {
        None => {
            *acc = Some(next);
            true
        }
        Some(prev) => *prev == next,
    }
}

fn find_if_body_brace(toks: &[LexTok], mut p: usize, e: usize) -> Option<usize> {
    let mut saw_eq = !is_id(toks, p, "let");
    let mut depth = DelimDepth::default();
    while p < e {
        if depth.is_top() {
            if !saw_eq && is_sym(toks, p, "=") {
                saw_eq = true;
            } else if saw_eq && is_sym(toks, p, "{") {
                return Some(p);
            }
        }
        depth.step(&toks[p], false);
        p += 1;
    }
    None
}

fn eval_if_expr(
    toks: &[LexTok],
    s: usize,
    e: usize,
    env: &BTreeMap<String, ExprShape>,
    globals: &WidthGlobals,
) -> (ExprShape, usize) {
    let mut pos = s;
    let mut acc: Option<ExprShape> = None;
    let mut conflict = false;
    let mut has_else = false;
    while pos < e && is_id(toks, pos, "if") {
        let Some(lb) = find_if_body_brace(toks, pos + 1, e) else {
            return (ExprShape::Unknown, e);
        };
        let rb = skip_pair(toks, lb, "{", "}").min(e);
        if !conflict && !join_branch_shape(&mut acc, eval_block_tail(toks, lb, rb, env, globals)) {
            conflict = true;
        }
        pos = rb;
        if pos < e && is_id(toks, pos, "else") {
            if pos + 1 < e && is_id(toks, pos + 1, "if") {
                pos += 1;
                continue;
            }
            if pos + 1 < e && is_sym(toks, pos + 1, "{") {
                let erb = skip_pair(toks, pos + 1, "{", "}").min(e);
                if !conflict
                    && !join_branch_shape(
                        &mut acc,
                        eval_block_tail(toks, pos + 1, erb, env, globals),
                    )
                {
                    conflict = true;
                }
                pos = erb;
                has_else = true;
            }
        }
        break;
    }
    if !has_else || conflict {
        (ExprShape::Unknown, pos)
    } else {
        (acc.unwrap_or(ExprShape::Unknown), pos)
    }
}

fn is_arm_continuation(toks: &[LexTok], idx: usize, end: usize) -> bool {
    idx < end
        && (matches!(
            toks[idx].kind,
            TokKind::Sym(
                "+" | "-"
                    | "*"
                    | "/"
                    | "%"
                    | "&"
                    | "|"
                    | "^"
                    | "<<"
                    | ">>"
                    | "."
                    | "?"
                    | "=="
                    | "!="
                    | "<"
                    | ">"
                    | "<="
                    | ">="
                    | "&&"
                    | "||"
            )
        ) || is_id(toks, idx, "as"))
}

fn eval_match_expr(
    toks: &[LexTok],
    s: usize,
    e: usize,
    env: &BTreeMap<String, ExprShape>,
    globals: &WidthGlobals,
) -> (ExprShape, usize) {
    let mut depth = DelimDepth::default();
    let mut lb = None;
    for i in s + 1..e {
        if depth.is_top() && is_sym(toks, i, "{") {
            lb = Some(i);
            break;
        }
        depth.step(&toks[i], false);
    }
    let Some(lb) = lb else {
        return (ExprShape::Unknown, e);
    };
    let rb = skip_pair(toks, lb, "{", "}").min(e);
    let arms_end = rb.saturating_sub(1);
    let mut acc: Option<ExprShape> = None;
    let mut p = lb + 1;
    let mut arm_depth = DelimDepth::default();
    while p < arms_end {
        if arm_depth.is_top() && is_sym(toks, p, "=>") {
            let expr_s = p + 1;
            let expr_e = if expr_s < arms_end && is_sym(toks, expr_s, "{") {
                let block_end = skip_pair(toks, expr_s, "{", "}").min(arms_end);
                if !is_arm_continuation(toks, block_end, arms_end) {
                    block_end
                } else {
                    find_top_match(toks, expr_s, arms_end, true, |i| is_sym(toks, i, ","))
                        .unwrap_or(arms_end)
                }
            } else {
                find_top_match(toks, expr_s, arms_end, true, |i| is_sym(toks, i, ","))
                    .unwrap_or(arms_end)
            };
            let arm_shape = eval_expr_shape(toks, expr_s, expr_e, env, globals);
            if !join_branch_shape(&mut acc, arm_shape) {
                return (ExprShape::Unknown, rb);
            }
            p = if expr_e < arms_end && is_sym(toks, expr_e, ",") {
                expr_e + 1
            } else {
                expr_e
            };
            arm_depth = DelimDepth::default();
            continue;
        }
        arm_depth.step(&toks[p], false);
        p += 1;
    }
    (acc.unwrap_or(ExprShape::Unknown), rb)
}

fn eval_control_flow_expr(
    toks: &[LexTok],
    s: usize,
    e: usize,
    env: &BTreeMap<String, ExprShape>,
    globals: &WidthGlobals,
) -> Option<(ExprShape, usize)> {
    if is_id(toks, s, "if") {
        Some(eval_if_expr(toks, s, e, env, globals))
    } else if is_id(toks, s, "match") {
        Some(eval_match_expr(toks, s, e, env, globals))
    } else {
        None
    }
}

/// Evaluates the inferred `ExprShape` of the token slice `toks[s..e]`.
pub(crate) fn eval_expr_shape(
    toks: &[LexTok],
    s: usize,
    e: usize,
    env: &BTreeMap<String, ExprShape>,
    globals: &WidthGlobals,
) -> ExprShape {
    if s >= e || is_id(toks, s, "return") || is_id(toks, s, "break") || is_id(toks, s, "continue") {
        return ExprShape::Unknown;
    }
    let op_start =
        if let Some((cf_shape, cf_end)) = eval_control_flow_expr(toks, s, e, env, globals) {
            if cf_end >= e {
                return cf_shape;
            }
            cf_end
        } else {
            s
        };
    if find_top_match(toks, op_start, e, false, |i| {
        matches!(
            toks[i].kind,
            TokKind::Sym("&&" | "||" | "==" | "!=" | "<=" | ">=")
        )
    })
    .is_some()
    {
        return ExprShape::Scalar(Some(1));
    }
    for (ops, check_unary) in [
        (&["|", "^", "&"][..], true),
        (&["<<", ">>"][..], false),
        (&["+", "-"][..], true),
        (&["*", "/", "%"][..], true),
    ] {
        if let Some(op) = find_top_match(toks, op_start, e, false, |i| {
            matches!(toks[i].kind, TokKind::Sym(sym) if ops.contains(&sym))
                && (!check_unary || !is_unary_prefix(toks, i, s))
        }) {
            let lhs = eval_expr_shape(toks, s, op, env, globals);
            if matches!(toks[op].kind, TokKind::Sym("<<" | ">>")) {
                return lhs;
            }
            let rhs = eval_expr_shape(toks, op + 1, e, env, globals);
            return lhs.combine_arith(&rhs);
        }
    }
    if let Some(as_i) = find_top_match(toks, op_start, e, false, |i| is_id(toks, i, "as")) {
        return parse_type_shape(toks, as_i + 1, e, globals);
    }
    if matches!(toks[s].kind, TokKind::Sym("-" | "!" | "*" | "&")) {
        let mut nxt = s + 1;
        if is_sym(toks, s, "&") && is_id(toks, nxt, "mut") {
            nxt += 1;
        }
        return eval_expr_shape(toks, nxt, e, env, globals);
    }
    eval_postfix_expr(toks, s, e, env, globals)
}
