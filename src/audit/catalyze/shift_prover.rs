//! Fail-closed shift-amount bounds verification for fallback non-RVSDG functions.

use std::collections::BTreeMap;

use crate::audit::lint::{infer_fn_shift_lhs_width, parse_int_ty_width};
use crate::audit::scanner::{
    LexTok, ScannedFn, TokKind, id_at, is_id, is_sym, skip_pair, skip_to_lbrace,
};

use super::prover::{is_zero_arg_method_guard, resolve_ident_or_field, unwrap_rhs_expr};

fn eval_mask_bound(
    toks: &[LexTok],
    s: usize,
    e: usize,
    consts: &BTreeMap<String, i64>,
) -> Option<u64> {
    if s >= e {
        return None;
    }
    if is_sym(toks, s, "(") {
        let close = skip_pair(toks, s, "(", ")").min(e);
        if close == e {
            return eval_mask_bound(toks, s + 1, e - 1, consts);
        }
    }
    if s + 1 == e {
        return match &toks[s].kind {
            TokKind::Int(v, _) => Some(*v),
            TokKind::Ident(id) => consts.get(id).and_then(|&c| u64::try_from(c).ok()),
            _ => None,
        };
    }
    if s + 3 == e
        && let Some(ty) = id_at(toks, s)
        && is_sym(toks, s + 1, "::")
        && is_id(toks, s + 2, "BITS")
    {
        return parse_int_ty_width(ty).map(u64::from);
    }
    if e >= s + 3 && is_sym(toks, e - 2, "-") && matches!(toks[e - 1].kind, TokKind::Int(1, _)) {
        return eval_mask_bound(toks, s, e - 2, consts).and_then(|v| v.checked_sub(1));
    }
    None
}

fn is_bounded_mask_or_mod_expr(
    toks: &[LexTok],
    s: usize,
    e: usize,
    max_width: u64,
    consts: &BTreeMap<String, i64>,
) -> bool {
    for k in s..e {
        if is_sym(toks, k, "&") {
            let bound_end = if is_sym(toks, k + 1, "(") {
                skip_pair(toks, k + 1, "(", ")").min(e)
            } else {
                let mut end = k + 1;
                while end < e && !matches!(toks[end].kind, TokKind::Sym(")" | "," | ";")) {
                    end += 1;
                }
                end
            };
            if eval_mask_bound(toks, k + 1, bound_end, consts).is_some_and(|mask| mask < max_width)
            {
                return true;
            }
        }
        if is_sym(toks, k, "%") {
            let bound_end = if is_sym(toks, k + 1, "(") {
                skip_pair(toks, k + 1, "(", ")").min(e)
            } else {
                let mut end = k + 1;
                while end < e && !matches!(toks[end].kind, TokKind::Sym(")" | "," | ";")) {
                    end += 1;
                }
                end
            };
            if eval_mask_bound(toks, k + 1, bound_end, consts)
                .is_some_and(|m| m >= 1 && m <= max_width)
            {
                return true;
            }
        }
        if is_sym(toks, k, ".")
            && id_at(toks, k + 1).is_some_and(|m| m == "min" || m == "clamp")
            && is_sym(toks, k + 2, "(")
        {
            let close = skip_pair(toks, k + 2, "(", ")").min(e);
            if let Some(TokKind::Int(hi, _)) = toks.get(close.saturating_sub(2)).map(|t| &t.kind) {
                if *hi < max_width {
                    return true;
                }
            }
        }
    }
    false
}

fn is_ident_guarded_shift_var(
    toks: &[LexTok],
    bs: usize,
    op_idx: usize,
    id: &str,
    max_width: u64,
    consts: &BTreeMap<String, i64>,
) -> bool {
    for k in bs..op_idx {
        if is_id(toks, k, id) {
            if matches!(toks.get(k + 1).map(|t| &t.kind), Some(TokKind::Sym("<"))) {
                if let Some(TokKind::Int(v, _)) = toks.get(k + 2).map(|t| &t.kind) {
                    if *v <= max_width {
                        return true;
                    }
                }
            }
            if matches!(toks.get(k + 1).map(|t| &t.kind), Some(TokKind::Sym("<="))) {
                if let Some(TokKind::Int(v, _)) = toks.get(k + 2).map(|t| &t.kind) {
                    if *v < max_width {
                        return true;
                    }
                }
            }
            if matches!(
                toks.get(k + 1).map(|t| &t.kind),
                Some(TokKind::Sym(">=" | ">"))
            ) {
                if let Some(TokKind::Int(v, _)) = toks.get(k + 2).map(|t| &t.kind) {
                    let returns_early = (*v <= max_width) && {
                        let lb = skip_to_lbrace(toks, k + 3, op_idx);
                        if lb < op_idx {
                            let rb = skip_pair(toks, lb, "{", "}").min(op_idx);
                            (lb + 1..rb).any(|q| {
                                is_id(toks, q, "return")
                                    || is_id(toks, q, "continue")
                                    || is_id(toks, q, "break")
                            })
                        } else {
                            false
                        }
                    };
                    if returns_early {
                        return true;
                    }
                }
            }
            if is_sym(toks, k + 1, ".")
                && id_at(toks, k + 2).is_some_and(|m| m == "min" || m == "clamp")
                && is_sym(toks, k + 3, "(")
            {
                let close = skip_pair(toks, k + 3, "(", ")").min(op_idx);
                if let Some(TokKind::Int(v, _)) = toks.get(close.saturating_sub(2)).map(|t| &t.kind)
                {
                    if *v < max_width {
                        return true;
                    }
                }
            }
            if is_zero_arg_method_guard(toks, k, op_idx, id) {
                return true;
            }
        }
        if is_id(toks, k, "let") && is_id(toks, k + 1, id) && is_sym(toks, k + 2, "=") {
            let mut end_stmt = k + 3;
            while end_stmt < op_idx && !is_sym(toks, end_stmt, ";") {
                end_stmt += 1;
            }
            if is_bounded_mask_or_mod_expr(toks, k + 3, end_stmt, max_width, consts) {
                return true;
            }
        }
    }
    false
}

/// Proves a left/right shift operator at `op_idx` stays strictly below bit-width bounds.
pub(super) fn has_guarded_shift(
    toks: &[LexTok],
    func: &ScannedFn,
    bs: usize,
    op_idx: usize,
    be: usize,
    consts: &BTreeMap<String, i64>,
) -> bool {
    let lim = be.min(toks.len());
    let max_width = u64::from(infer_fn_shift_lhs_width(toks, func, op_idx).unwrap_or(32));

    if op_idx + 1 < lim && is_sym(toks, op_idx + 1, "(") {
        let close_p = skip_pair(toks, op_idx + 1, "(", ")").min(lim);
        if is_bounded_mask_or_mod_expr(toks, op_idx + 1, close_p, max_width, consts) {
            return true;
        }
        if close_p + 4 < lim && is_sym(toks, close_p, ".") && is_sym(toks, close_p + 2, "(") {
            let method_close = skip_pair(toks, close_p + 2, "(", ")").min(lim);
            if id_at(toks, close_p + 1).is_some_and(|m| m == "min" || m == "clamp") {
                if let Some(TokKind::Int(v, _)) =
                    toks.get(method_close.saturating_sub(2)).map(|t| &t.kind)
                {
                    if *v < max_width {
                        return true;
                    }
                }
            }
        }
    }

    let rhs = unwrap_rhs_expr(toks, op_idx + 1, lim);
    if rhs >= lim {
        return false;
    }

    match &toks[rhs].kind {
        TokKind::Int(v, _) => *v < max_width,
        TokKind::Ident(base_id) => {
            if let Some(&c) = consts.get(base_id) {
                return c >= 0 && (c as u64) < max_width;
            }
            let (leaf_idx, leaf_id) = resolve_ident_or_field(toks, rhs, lim);
            let expr_end = (leaf_idx + 8).min(lim);
            if is_bounded_mask_or_mod_expr(toks, rhs, expr_end, max_width, consts) {
                return true;
            }
            is_ident_guarded_shift_var(toks, bs, op_idx, base_id, max_width, consts)
                || is_ident_guarded_shift_var(toks, bs, op_idx, leaf_id, max_width, consts)
        }
        _ => false,
    }
}
