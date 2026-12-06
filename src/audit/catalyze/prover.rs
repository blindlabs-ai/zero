//! Fail-closed static safety verifier for fallback non-RVSDG functions.

use std::collections::{BTreeMap, BTreeSet};

use crate::audit::scanner::{
    LexTok, ScannedFn, TokKind, id_at, is_id, is_sym, skip_pair, skip_to_lbrace,
};

use super::BlockerKind;
use super::shift_prover::has_guarded_shift;

fn has_slice_or_vec(toks: &[LexTok], start: usize, end: usize) -> bool {
    (start..end).any(|q| is_sym(toks, q, "[") || is_id(toks, q, "Vec"))
}

fn collect_matching_param_names<F>(
    toks: &[LexTok],
    func: &ScannedFn,
    mut pred: F,
) -> BTreeSet<String>
where
    F: FnMut(&[LexTok], usize, usize) -> bool,
{
    let mut out = BTreeSet::new();
    let (ps, pe) = func.params_range;
    let lim = pe.min(toks.len());
    for k in ps..lim {
        if is_sym(toks, k, ":")
            && let Some(pname) = id_at(toks, k.saturating_sub(1))
        {
            let mut end = k + 1;
            while end < lim && !is_sym(toks, end, ",") {
                end += 1;
            }
            if pred(toks, k + 1, end) {
                out.insert(pname.to_owned());
            }
        }
    }
    out
}

fn collect_slice_param_names(toks: &[LexTok], func: &ScannedFn) -> BTreeSet<String> {
    collect_matching_param_names(toks, func, has_slice_or_vec)
}

fn collect_numeric_param_names(toks: &[LexTok], func: &ScannedFn) -> BTreeSet<String> {
    collect_matching_param_names(toks, func, |t, s, e| {
        !has_slice_or_vec(t, s, e) && (s..e).any(|q| id_at(t, q).is_some_and(is_int_type_name))
    })
}

pub(super) fn is_int_type_name(id: &str) -> bool {
    matches!(
        id,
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

fn is_nonzero_type_name(id: &str) -> bool {
    matches!(
        id,
        "NonZeroU8"
            | "NonZeroU16"
            | "NonZeroU32"
            | "NonZeroU64"
            | "NonZeroU128"
            | "NonZeroUsize"
            | "NonZeroI8"
            | "NonZeroI16"
            | "NonZeroI32"
            | "NonZeroI64"
            | "NonZeroI128"
            | "NonZeroIsize"
    )
}

/// Unwraps leading `(`, `*`, `&`, and `Ty::from(...)` conversions on an RHS operand.
pub(super) fn unwrap_rhs_expr(toks: &[LexTok], mut rhs: usize, lim: usize) -> usize {
    for _ in 0..4 {
        while rhs < lim
            && (is_sym(toks, rhs, "(") || is_sym(toks, rhs, "*") || is_sym(toks, rhs, "&"))
        {
            rhs += 1;
        }
        if rhs + 3 < lim
            && id_at(toks, rhs).is_some_and(is_int_type_name)
            && is_sym(toks, rhs + 1, "::")
            && is_id(toks, rhs + 2, "from")
            && is_sym(toks, rhs + 3, "(")
        {
            rhs += 4;
            continue;
        }
        break;
    }
    rhs
}

/// Resolves `obj.field` and zero-argument `.method()` chains to the leaf identifier.
pub(super) fn resolve_ident_or_field<'a>(
    toks: &'a [LexTok],
    idx: usize,
    lim: usize,
) -> (usize, &'a str) {
    let mut cur = idx;
    let mut leaf = id_at(toks, cur).unwrap_or("");
    while cur + 2 < lim && is_sym(toks, cur + 1, ".") {
        if let Some(fld) = id_at(toks, cur + 2) {
            if cur + 3 < lim && is_sym(toks, cur + 3, "(") {
                if cur + 4 < lim && is_sym(toks, cur + 4, ")") {
                    cur += 4;
                    leaf = fld;
                    continue;
                }
                break;
            }
            cur += 2;
            leaf = fld;
        } else {
            break;
        }
    }
    (cur, leaf)
}

pub(super) fn is_zero_arg_method_guard(toks: &[LexTok], k: usize, lim: usize, id: &str) -> bool {
    is_id(toks, k, id)
        && k + 3 < lim
        && is_sym(toks, k + 1, "(")
        && is_sym(toks, k + 2, ")")
        && matches!(
            toks.get(k + 3).map(|t| &t.kind),
            Some(TokKind::Sym("<" | "<=" | ">=" | ">" | "!="))
        )
}

fn is_float_div_expr(toks: &[LexTok], bs: usize, op_idx: usize, lim: usize) -> bool {
    let rhs = op_idx + 1;
    if (rhs..lim.min(rhs + 6)).any(|q| {
        id_at(toks, q).is_some_and(|t| matches!(t, "f32" | "f64")) && is_sym(toks, q + 1, "::")
    }) {
        return true;
    }
    if op_idx > bs && is_sym(toks, op_idx - 1, ")") {
        let mut p = op_idx - 1;
        let mut depth = 1usize;
        while p > bs && depth > 0 {
            p -= 1;
            if is_sym(toks, p, ")") {
                depth += 1;
            } else if is_sym(toks, p, "(") {
                depth -= 1;
            }
        }
        if (p..op_idx).any(|q| {
            is_id(toks, q, "as") && id_at(toks, q + 1).is_some_and(|t| matches!(t, "f32" | "f64"))
        }) || (p.saturating_sub(4)..p).any(|q| {
            id_at(toks, q).is_some_and(|t| matches!(t, "f32" | "f64")) && is_sym(toks, q + 1, "::")
        }) {
            return true;
        }
    }
    false
}

fn rhs_has_nonzero_tail(toks: &[LexTok], s: usize, e: usize) -> bool {
    (s..e).any(|q| {
        (is_sym(toks, q, ".")
            && id_at(toks, q + 1).is_some_and(|m| matches!(m, "max" | "clamp"))
            && is_sym(toks, q + 2, "(")
            && matches!(
                toks.get(q + 3).map(|t| &t.kind),
                Some(TokKind::Int(v, _)) if *v >= 1
            ))
            || (is_sym(toks, q, "|")
                && matches!(
                    toks.get(q + 1).map(|t| &t.kind),
                    Some(TokKind::Int(v, _)) if *v >= 1
                ))
    })
}

fn ident_has_nonzero_guard(toks: &[LexTok], bs: usize, op_idx: usize, id: &str) -> bool {
    for k in bs..op_idx {
        if is_id(toks, k, id) {
            if is_sym(toks, k + 1, "!=")
                && matches!(toks.get(k + 2).map(|t| &t.kind), Some(TokKind::Int(0, _)))
            {
                return true;
            }
            if is_sym(toks, k + 1, ">")
                && matches!(toks.get(k + 2).map(|t| &t.kind), Some(TokKind::Int(0, _)))
            {
                return true;
            }
            if is_sym(toks, k + 1, ">=")
                && matches!(toks.get(k + 2).map(|t| &t.kind), Some(TokKind::Int(v, _)) if *v >= 1)
            {
                return true;
            }
            if is_sym(toks, k + 1, "==")
                && matches!(toks.get(k + 2).map(|t| &t.kind), Some(TokKind::Int(0, _)))
            {
                let lb = skip_to_lbrace(toks, k + 3, op_idx);
                if lb < op_idx {
                    let rb = skip_pair(toks, lb, "{", "}").min(op_idx);
                    if (lb + 1..rb).any(|q| {
                        is_id(toks, q, "return")
                            || is_id(toks, q, "continue")
                            || is_id(toks, q, "break")
                    }) {
                        return true;
                    }
                }
            }
            if is_sym(toks, k + 1, ".")
                && id_at(toks, k + 2).is_some_and(|m| m == "max" || m == "clamp")
                && is_sym(toks, k + 3, "(")
                && matches!(toks.get(k + 4).map(|t| &t.kind), Some(TokKind::Int(v, _)) if *v >= 1)
            {
                return true;
            }
        }
        if is_id(toks, k, "let") && is_id(toks, k + 1, id) && is_sym(toks, k + 2, "=") {
            let mut end_stmt = k + 3;
            while end_stmt < op_idx && !is_sym(toks, end_stmt, ";") {
                end_stmt += 1;
            }
            if rhs_has_nonzero_tail(toks, k + 3, end_stmt) {
                return true;
            }
            if (k + 3..end_stmt).any(|q| id_at(toks, q).is_some_and(is_nonzero_type_name)) {
                return true;
            }
            if is_id(toks, k + 3, "if") {
                let lb = skip_to_lbrace(toks, k + 4, end_stmt);
                if lb >= k + 6
                    && lb < end_stmt
                    && is_sym(toks, lb - 2, "==")
                    && matches!(toks.get(lb - 1).map(|t| &t.kind), Some(TokKind::Int(0, _)))
                    && !(k + 4..lb - 2).any(|q| is_sym(toks, q, "&&") || is_sym(toks, q, "||"))
                {
                    let rb = skip_pair(toks, lb, "{", "}").min(end_stmt);
                    if rb == lb + 3
                        && matches!(toks.get(lb + 1).map(|t| &t.kind), Some(TokKind::Int(v, _)) if *v != 0)
                        && is_id(toks, rb, "else")
                        && is_sym(toks, rb + 1, "{")
                    {
                        let rb2 = skip_pair(toks, rb + 1, "{", "}").min(end_stmt);
                        let cond_len = (lb - 2) - (k + 4);
                        let else_len = rb2.saturating_sub(rb + 3);
                        if cond_len > 0
                            && cond_len == else_len
                            && (0..cond_len)
                                .all(|off| toks[k + 4 + off].kind == toks[rb + 2 + off].kind)
                        {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

fn has_guarded_divisor(
    toks: &[LexTok],
    func: &ScannedFn,
    bs: usize,
    op_idx: usize,
    be: usize,
    consts: &BTreeMap<String, i64>,
) -> bool {
    let lim = be.min(toks.len());
    if is_float_div_expr(toks, bs, op_idx, lim) {
        return true;
    }
    let rhs = unwrap_rhs_expr(toks, op_idx + 1, lim);
    if rhs >= lim {
        return false;
    }
    match &toks[rhs].kind {
        TokKind::Int(v, _) => *v != 0,
        TokKind::Ident(base_id) => {
            if let Some(&c) = consts.get(base_id) {
                return c != 0;
            }
            let (ps, pe) = func.params_range;
            let has_nonzero_param = (ps..pe.min(toks.len())).any(|k| {
                is_id(toks, k, base_id)
                    && is_sym(toks, k + 1, ":")
                    && (k + 2..(k + 8).min(pe))
                        .any(|q| id_at(toks, q).is_some_and(is_nonzero_type_name))
            });
            if has_nonzero_param {
                return true;
            }
            let (leaf_idx, leaf_id) = resolve_ident_or_field(toks, rhs, lim);
            if leaf_idx + 3 < lim
                && is_sym(toks, leaf_idx + 1, ".")
                && id_at(toks, leaf_idx + 2).is_some_and(|m| matches!(m, "max" | "clamp"))
                && is_sym(toks, leaf_idx + 3, "(")
                && matches!(
                    toks.get(leaf_idx + 4).map(|t| &t.kind),
                    Some(TokKind::Int(v, _)) if *v >= 1
                )
            {
                return true;
            }
            if is_sym(toks, op_idx + 1, "(") {
                let end_p = skip_pair(toks, op_idx + 1, "(", ")").min(lim);
                if rhs_has_nonzero_tail(toks, op_idx + 1, end_p) {
                    return true;
                }
            }
            ident_has_nonzero_guard(toks, bs, op_idx, base_id)
                || ident_has_nonzero_guard(toks, bs, op_idx, leaf_id)
        }
        _ => false,
    }
}

fn loop_body_has_non_range_indexing(toks: &[LexTok], body_s: usize, body_e: usize) -> bool {
    let mut q = body_s;
    while q < body_e {
        if is_sym(toks, q, "[") && q > body_s && id_at(toks, q - 1).is_some() {
            let rb = skip_pair(toks, q, "[", "]").min(body_e);
            let inner_s = q + 1;
            let inner_e = rb.saturating_sub(1);
            let is_range =
                (inner_s..inner_e).any(|r| is_sym(toks, r, "..") || is_sym(toks, r, "..="));
            if !is_range {
                return true;
            }
            q = rb;
            continue;
        }
        q += 1;
    }
    false
}

/// Proves slice indexing, integer division/modulo, and shift bounds on a fallback function.
pub(crate) fn prove_non_kernel_fn(
    toks: &[LexTok],
    func: &ScannedFn,
    consts: &BTreeMap<String, i64>,
) -> Result<(), (BlockerKind, String)> {
    let (bs, be) = func.body_range;
    let lim = be.min(toks.len());
    let slice_params = collect_slice_param_names(toks, func);
    let num_params = collect_numeric_param_names(toks, func);

    for k in bs..lim.saturating_sub(4) {
        let is_inclusive_while = is_id(toks, k, "while")
            && (k + 1..(k + 10).min(lim)).any(|q| {
                is_sym(toks, q, "<=")
                    && !(k + 1..q).any(|p| is_sym(toks, p, "+"))
                    && (q + 1..(q + 6).min(lim)).any(|r| is_id(toks, r, "len"))
            });
        let is_inclusive_for = is_id(toks, k, "for")
            && (k + 1..(k + 10).min(lim)).any(|q| {
                is_sym(toks, q, "..=") && (q + 1..(q + 6).min(lim)).any(|r| is_id(toks, r, "len"))
            });
        if is_inclusive_while || is_inclusive_for {
            let lb = skip_to_lbrace(toks, k + 1, lim);
            if lb < lim {
                let rb = skip_pair(toks, lb, "{", "}").min(lim);
                if loop_body_has_non_range_indexing(toks, lb + 1, rb.saturating_sub(1)) {
                    return Err((
                        BlockerKind::UnguardedIndex,
                        "off-by-one inclusive `<= len()` loop bound over slice indexing".to_owned(),
                    ));
                }
            }
        }
    }

    let mut k = bs;
    while k < lim {
        match &toks[k].kind {
            TokKind::Sym("/" | "%" | "/=" | "%=") => {
                let prev_is_val = k > bs
                    && matches!(
                        toks[k - 1].kind,
                        TokKind::Ident(_) | TokKind::Int(..) | TokKind::Sym(")" | "]")
                    );
                if prev_is_val && !has_guarded_divisor(toks, func, bs, k, lim, consts) {
                    return Err((
                        BlockerKind::UnguardedDiv,
                        format!("unguarded runtime div/mod at line {}", toks[k].line),
                    ));
                }
            }
            TokKind::Sym("<<" | ">>" | "<<=" | ">>=") => {
                if !has_guarded_shift(toks, func, bs, k, lim, consts) {
                    return Err((
                        BlockerKind::UnguardedShift,
                        format!("unguarded shift amount at line {}", toks[k].line),
                    ));
                }
            }
            TokKind::Sym("[") if k > bs => {
                if let Some(arr) = id_at(toks, k - 1) {
                    if slice_params.contains(arr) {
                        let rb = skip_pair(toks, k, "[", "]").min(lim);
                        let inner_s = k + 1;
                        let inner_e = rb.saturating_sub(1);
                        let is_range = (inner_s..inner_e)
                            .any(|q| is_sym(toks, q, "..") || is_sym(toks, q, "..="));
                        if !is_range {
                            let idx_ids: Vec<&str> =
                                (inner_s..inner_e).filter_map(|q| id_at(toks, q)).collect();
                            let unguarded_param_idx = idx_ids.iter().any(|&idx_id| {
                                num_params.contains(idx_id)
                                    && !(bs..k).any(|q| {
                                        is_id(toks, q, idx_id)
                                            && matches!(
                                                toks.get(q + 1).map(|t| &t.kind),
                                                Some(TokKind::Sym("<"))
                                            )
                                            && (q + 2..(q + 8).min(k))
                                                .any(|r| is_id(toks, r, "len"))
                                    })
                                    && !(inner_s..inner_e).any(|q| {
                                        is_sym(toks, q, "%")
                                            && (q + 1..inner_e).any(|r| is_id(toks, r, "len"))
                                    })
                            });
                            if unguarded_param_idx {
                                return Err((
                                    BlockerKind::UnguardedIndex,
                                    format!(
                                        "unguarded parameter slice index `{arr}[...]` at line {}",
                                        toks[k].line
                                    ),
                                ));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        k += 1;
    }

    Ok(())
}
