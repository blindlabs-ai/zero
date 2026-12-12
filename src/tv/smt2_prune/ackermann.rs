use std::collections::{BTreeMap, HashMap, HashSet};

use crate::tv::sexpr::{SExpr, format_sexpr_into, parse_sexpr_bv_lit};
use crate::tv::smt2::bv_u128;

use super::{
    AckermannPlan, KeptSet, ParsedScript, parse_bv_array_sort, parse_bv_sort_bits, sort_has_atom,
    visit_atoms,
};

fn scan_array_uses<'a>(
    expr: &SExpr<'a>,
    script: &ParsedScript<'a>,
    eligible: &mut [bool],
    reads: &mut [BTreeMap<(u16, u128), ()>],
) {
    match expr {
        SExpr::Atom(sym) => {
            if let Some(&d_idx) = script.decl_map.get(sym.as_ref())
                && script.decls[d_idx].is_array
            {
                // Any bare array occurrence outside `(select A <concrete_lit>)` disqualifies `A`.
                eligible[d_idx] = false;
            }
        }
        SExpr::List(items) => {
            if items.len() == 3
                && items[0].is_atom("select")
                && let Some(arr_sym) = items[1].as_atom()
                && let Some(&d_idx) = script.decl_map.get(arr_sym)
                && script.decls[d_idx].is_array
            {
                if let Some(idx_bits) = script.decls[d_idx].array_idx_bits
                    && let Some((val, w)) = parse_sexpr_bv_lit(&items[2])
                    && w == idx_bits
                {
                    reads[d_idx].insert((w, val), ());
                    return;
                }
                eligible[d_idx] = false;
                scan_array_uses(&items[2], script, eligible, reads);
                return;
            }
            for item in items {
                scan_array_uses(item, script, eligible, reads);
            }
        }
    }
}

pub(super) fn collect_ackermann_arrays(script: &ParsedScript<'_>, kept: &KeptSet) -> AckermannPlan {
    let n = script.decls.len();
    let mut eligible: Vec<bool> = script
        .decls
        .iter()
        .enumerate()
        .map(|(d, decl)| kept.decls[d] && decl.is_array && decl.array_idx_bits.is_some())
        .collect();
    let mut reads: Vec<BTreeMap<(u16, u128), ()>> = vec![BTreeMap::new(); n];
    if eligible.iter().any(|&e| e) {
        for (a, expr) in script.asserts.iter().enumerate() {
            if kept.asserts[a] {
                scan_array_uses(expr, script, &mut eligible, &mut reads);
            }
        }
    }
    let mut arrays = HashMap::new();
    let mut val_sorts = HashMap::new();
    if !(0..n).any(|d| eligible[d] && !reads[d].is_empty()) {
        return AckermannPlan { arrays, val_sorts };
    }
    let mut used = HashSet::new();
    for (d, decl) in script.decls.iter().enumerate() {
        if kept.decls[d] {
            used.insert(decl.name);
        }
    }
    for (a, expr) in script.asserts.iter().enumerate() {
        if kept.asserts[a] {
            visit_atoms(expr, &mut |sym| {
                used.insert(sym);
            });
        }
    }
    let mut extra = HashSet::new();
    for (d, decl) in script.decls.iter().enumerate() {
        if !eligible[d] || reads[d].is_empty() {
            continue;
        }
        let Some((_, val_sort)) = parse_bv_array_sort(&decl.sort) else {
            continue;
        };
        let mut idx_map = BTreeMap::new();
        let mut suffix = 0usize;
        for &(w, val) in reads[d].keys() {
            let fresh = loop {
                let cand = format!("{}_ack_{suffix}", decl.name);
                suffix += 1;
                if !used.contains(cand.as_str()) && extra.insert(cand.clone()) {
                    break cand;
                }
            };
            idx_map.insert((w, val), fresh);
        }
        arrays.insert(d, idx_map);
        val_sorts.insert(d, val_sort);
    }
    AckermannPlan { arrays, val_sorts }
}

fn expr_contains_array_terms(
    expr: &SExpr<'_>,
    script: &ParsedScript<'_>,
    ack: &AckermannPlan,
) -> bool {
    match expr {
        SExpr::Atom(s) => matches!(s.as_ref(), "store" | "select" | "Array"),
        SExpr::List(items) => {
            if items.len() == 3
                && items[0].is_atom("select")
                && let Some(arr_sym) = items[1].as_atom()
                && let Some(&d_idx) = script.decl_map.get(arr_sym)
                && ack.arrays.contains_key(&d_idx)
                && let Some((val, w)) = parse_sexpr_bv_lit(&items[2])
                && ack.arrays[&d_idx].contains_key(&(w, val))
            {
                return false;
            }
            items
                .iter()
                .any(|item| expr_contains_array_terms(item, script, ack))
        }
    }
}

fn is_extract_31_0(expr: &SExpr<'_>) -> bool {
    let SExpr::List(parts) = expr else {
        return false;
    };
    parts.len() == 4
        && parts[0].is_atom("_")
        && parts[1].is_atom("extract")
        && parts[2].is_atom("31")
        && parts[3].is_atom("0")
}

fn format_extract31_0(
    arg: &SExpr<'_>,
    script: &ParsedScript<'_>,
    ack: &AckermannPlan,
    out: &mut String,
) {
    if let SExpr::List(items) = arg
        && items.len() == 3
        && let Some(op) = items[0].as_atom()
        && matches!(op, "bvmul" | "bvadd" | "bvsub")
    {
        out.push('(');
        out.push_str(op);
        out.push(' ');
        format_extract31_0(&items[1], script, ack, out);
        out.push(' ');
        format_extract31_0(&items[2], script, ack, out);
        out.push(')');
        return;
    }
    if let Some((val, w)) = parse_sexpr_bv_lit(arg)
        && (32..=128).contains(&w)
    {
        out.push_str(&bv_u128(val & 0xffff_ffff, 32));
        return;
    }
    out.push_str("((_ extract 31 0) ");
    format_rewritten_expr(arg, script, ack, out);
    out.push(')');
}

fn match_bvult_eq_pair<'a>(
    u: &'a SExpr<'a>,
    eq: &'a SExpr<'a>,
) -> Option<(&'a SExpr<'a>, &'a SExpr<'a>)> {
    let SExpr::List(u_items) = u else {
        return None;
    };
    let SExpr::List(eq_items) = eq else {
        return None;
    };
    if u_items.len() != 3
        || !u_items[0].is_atom("bvult")
        || eq_items.len() != 3
        || !eq_items[0].is_atom("=")
    {
        return None;
    }
    let x = &u_items[1];
    let y = &u_items[2];
    let same = (&eq_items[1] == x && &eq_items[2] == y) || (&eq_items[1] == y && &eq_items[2] == x);
    same.then_some((x, y))
}

fn match_not_bvult_or_eq<'a>(items: &'a [SExpr<'a>]) -> Option<(&'a SExpr<'a>, &'a SExpr<'a>)> {
    if items.len() != 2 || !items[0].is_atom("not") {
        return None;
    }
    let SExpr::List(or_items) = &items[1] else {
        return None;
    };
    if or_items.len() != 3 || !or_items[0].is_atom("or") {
        return None;
    }
    match_bvult_eq_pair(&or_items[1], &or_items[2])
        .or_else(|| match_bvult_eq_pair(&or_items[2], &or_items[1]))
}

fn match_ite_bvult_min<'a>(
    items: &'a [SExpr<'a>],
    script: &ParsedScript<'a>,
    ack: &AckermannPlan,
) -> Option<(String, String)> {
    if items.len() != 4 || !items[0].is_atom("ite") {
        return None;
    }
    let SExpr::List(cond_items) = &items[1] else {
        return None;
    };
    let (raw_a, raw_b) = if cond_items.len() == 3 && cond_items[0].is_atom("bvult") {
        (&cond_items[1], &cond_items[2])
    } else if let Some((x, y)) = match_not_bvult_or_eq(cond_items) {
        (y, x)
    } else {
        return None;
    };
    let mut a_s = String::new();
    let mut b_s = String::new();
    let mut t_s = String::new();
    let mut f_s = String::new();
    format_rewritten_expr(raw_a, script, ack, &mut a_s);
    format_rewritten_expr(raw_b, script, ack, &mut b_s);
    format_rewritten_expr(&items[2], script, ack, &mut t_s);
    format_rewritten_expr(&items[3], script, ack, &mut f_s);
    if a_s != t_s || b_s != f_s {
        return None;
    }
    let a_lit = parse_sexpr_bv_lit(raw_a).is_some();
    let b_lit = parse_sexpr_bv_lit(raw_b).is_some();
    if (b_lit && !a_lit) || (a_lit == b_lit && b_s < a_s) {
        Some((b_s, a_s))
    } else {
        Some((a_s, b_s))
    }
}

fn format_rewritten_expr(
    node: &SExpr<'_>,
    script: &ParsedScript<'_>,
    ack: &AckermannPlan,
    out: &mut String,
) {
    if let SExpr::List(items) = node
        && items.len() == 3
        && items[0].is_atom("select")
        && let Some(arr_sym) = items[1].as_atom()
        && let Some(&d_idx) = script.decl_map.get(arr_sym)
        && let Some(idx_map) = ack.arrays.get(&d_idx)
        && let Some((val, w)) = parse_sexpr_bv_lit(&items[2])
        && let Some(fresh) = idx_map.get(&(w, val))
    {
        out.push_str(fresh);
        return;
    }
    if let SExpr::List(items) = node
        && items.len() == 2
        && is_extract_31_0(&items[0])
    {
        format_extract31_0(&items[1], script, ack, out);
        return;
    }
    if let SExpr::List(items) = node
        && let Some((x, y)) = match_not_bvult_or_eq(items)
    {
        out.push_str("(bvult ");
        format_rewritten_expr(y, script, ack, out);
        out.push(' ');
        format_rewritten_expr(x, script, ack, out);
        out.push(')');
        return;
    }
    if let SExpr::List(items) = node
        && let Some((first_s, second_s)) = match_ite_bvult_min(items, script, ack)
    {
        out.push_str("(ite (bvult ");
        out.push_str(&first_s);
        out.push(' ');
        out.push_str(&second_s);
        out.push_str(") ");
        out.push_str(&first_s);
        out.push(' ');
        out.push_str(&second_s);
        out.push(')');
        return;
    }

    match node {
        SExpr::Atom(s) => out.push_str(s.as_ref()),
        SExpr::List(items) => {
            out.push('(');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(' ');
                }
                format_rewritten_expr(item, script, ack, out);
            }
            out.push(')');
        }
    }
}

fn is_pure_bv_or_bool_sort(sort: &SExpr<'_>) -> bool {
    sort.is_atom("Bool") || parse_bv_sort_bits(sort).is_some()
}

fn expr_uses_fp_or_nonbv(expr: &SExpr<'_>) -> bool {
    match expr {
        SExpr::Atom(s) => {
            let a = s.as_ref();
            matches!(
                a,
                "Float32"
                    | "FloatingPoint"
                    | "RNE"
                    | "RNA"
                    | "RTP"
                    | "RTN"
                    | "RTZ"
                    | "roundNearestTiesToEven"
                    | "+zero"
                    | "-zero"
                    | "+oo"
                    | "-oo"
                    | "NaN"
                    | "to_fp"
                    | "to_fp_unsigned"
                    | "Real"
                    | "Int"
            ) || a.starts_with("fp.")
        }
        SExpr::List(items) => items.iter().any(expr_uses_fp_or_nonbv),
    }
}

pub(super) fn render_pruned_script(
    script: &ParsedScript<'_>,
    kept: &KeptSet,
    ack: &AckermannPlan,
) -> String {
    let any_array_decl_left = script.decls.iter().enumerate().any(|(d_idx, decl)| {
        kept.decls[d_idx] && decl.is_array && !ack.arrays.contains_key(&d_idx)
    });
    let any_array_term_left =
        script.asserts.iter().enumerate().any(|(a_idx, expr)| {
            kept.asserts[a_idx] && expr_contains_array_terms(expr, script, ack)
        });
    let can_drop_array_logic = !any_array_decl_left && !any_array_term_left;
    let pure_bv_decls = script.decls.iter().enumerate().all(|(d_idx, decl)| {
        if !kept.decls[d_idx] {
            return true;
        }
        if ack.arrays.contains_key(&d_idx) {
            return matches!(&decl.sort, SExpr::List(items) if items.len() == 3 && is_pure_bv_or_bool_sort(&items[2]));
        }
        is_pure_bv_or_bool_sort(&decl.sort)
    });
    let any_fp_assert = script
        .asserts
        .iter()
        .enumerate()
        .any(|(a_idx, expr)| kept.asserts[a_idx] && expr_uses_fp_or_nonbv(expr));
    let no_fp_decls = script.decls.iter().enumerate().all(|(d_idx, decl)| {
        !kept.decls[d_idx] || !sort_has_atom(&decl.sort, &["Float32", "FloatingPoint"])
    });
    let is_pure_bv = can_drop_array_logic && pure_bv_decls && !any_fp_assert;
    let no_fp = !any_fp_assert && no_fp_decls;

    let mut out = String::with_capacity(64 * 1024);
    if let Some(logic) = script.logic {
        let final_logic =
            if is_pure_bv && matches!(logic, "QF_ABV" | "ALL" | "QF_BVFP" | "QF_ABVFP") {
                "QF_BV"
            } else if logic == "ALL" && no_fp && !can_drop_array_logic {
                "QF_ABV"
            } else if logic == "ALL" && can_drop_array_logic && !no_fp {
                "QF_BVFP"
            } else {
                logic
            };
        out.push_str("(set-logic ");
        out.push_str(final_logic);
        out.push_str(")\n");
    }
    for opt in &script.options {
        format_sexpr_into(opt, &mut out);
        out.push('\n');
    }
    for (d_idx, decl) in script.decls.iter().enumerate() {
        if !kept.decls[d_idx] {
            continue;
        }
        if let Some(idx_map) = ack.arrays.get(&d_idx) {
            let val_sort = &ack.val_sorts[&d_idx];
            for fresh in idx_map.values() {
                out.push_str("(declare-const ");
                out.push_str(fresh);
                out.push(' ');
                out.push_str(val_sort);
                out.push_str(")\n");
            }
        } else {
            out.push_str("(declare-const ");
            out.push_str(decl.name);
            out.push(' ');
            format_sexpr_into(&decl.sort, &mut out);
            out.push_str(")\n");
        }
    }
    for (a_idx, expr) in script.asserts.iter().enumerate() {
        if !kept.asserts[a_idx] {
            continue;
        }
        out.push_str("(assert ");
        format_rewritten_expr(expr, script, ack, &mut out);
        out.push_str(")\n");
    }
    out
}
