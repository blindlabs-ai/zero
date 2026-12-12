//! Direct COI/Boolean-fact script rendering and ground array initializers.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use crate::tv::sexpr::{SExpr, parse_all_sexprs};

use super::eval::{Expr, ScriptData, parse_expr_bv_lit};
use super::fp_cut;
use super::probe::BoolFacts;
use super::render::{
    SubstLut, build_subst_lut, emit_frontier_skolem_assert, emit_frontier_skolem_decl, fmt_sym_lut,
};

fn is_bool_cmp_op(op: &str) -> bool {
    matches!(
        op,
        "=" | "distinct"
            | "bvult"
            | "bvule"
            | "bvugt"
            | "bvuge"
            | "bvslt"
            | "bvsle"
            | "bvsgt"
            | "bvsge"
    ) || super::fp_cut::is_fp_cmp_op(op)
}

fn eval_known_bool(
    e: &Expr,
    lut: &SubstLut,
    bool_facts: &BoolFacts,
    script: &ScriptData,
) -> Option<bool> {
    match e {
        Expr::Sym(idx) => (lut.extract_lo[*idx] == 0)
            .then(|| bool_facts.atoms.get(&lut.target[*idx]).copied())
            .flatten(),
        Expr::Atom(s) => match s.as_str() {
            "true" => Some(true),
            "false" => Some(false),
            _ => script.decl_map.get(s.as_str()).and_then(|&idx| {
                (lut.extract_lo[idx] == 0)
                    .then(|| bool_facts.atoms.get(&lut.target[idx]).copied())
                    .flatten()
            }),
        },
        Expr::List(items) if !items.is_empty() => match items[0].as_atom() {
            Some("not") if items.len() == 2 => {
                eval_known_bool(&items[1], lut, bool_facts, script).map(|b| !b)
            }
            Some("and") => {
                let mut all_t = true;
                for arg in &items[1..] {
                    match eval_known_bool(arg, lut, bool_facts, script) {
                        Some(false) => return Some(false),
                        Some(true) => {}
                        None => all_t = false,
                    }
                }
                all_t.then_some(true)
            }
            Some("or") => {
                let mut all_f = true;
                for arg in &items[1..] {
                    match eval_known_bool(arg, lut, bool_facts, script) {
                        Some(true) => return Some(true),
                        Some(false) => {}
                        None => all_f = false,
                    }
                }
                all_f.then_some(false)
            }
            Some("ite") if items.len() == 4 => {
                let c = eval_known_bool(&items[1], lut, bool_facts, script)?;
                eval_known_bool(
                    if c { &items[2] } else { &items[3] },
                    lut,
                    bool_facts,
                    script,
                )
            }
            Some(op) if is_bool_cmp_op(op) && !bool_facts.exprs.is_empty() => {
                bool_facts.exprs.get(e).copied()
            }
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn pow2_mul_as_shl<'a>(items: &'a [Expr]) -> Option<(&'a Expr, u16, u16)> {
    if items.len() != 3 || !items[0].is_atom("bvmul") {
        return None;
    }
    fn check<'a>(lit: &Expr, other: &'a Expr) -> Option<(&'a Expr, u16, u16)> {
        let (val, w) = parse_expr_bv_lit(lit)?;
        if val.is_power_of_two() && val > 1 {
            let sh = u16::try_from(val.trailing_zeros()).ok()?;
            if sh < w {
                return Some((other, sh, w));
            }
        }
        None
    }
    check(&items[1], &items[2]).or_else(|| check(&items[2], &items[1]))
}

fn rewrite_with_facts(
    e: &Expr,
    lut: &SubstLut,
    bool_facts: &BoolFacts,
    script: &ScriptData,
    out: &mut String,
) {
    match e {
        Expr::Sym(idx) => {
            if lut.extract_lo[*idx] == 0
                && let Some(&b) = bool_facts.atoms.get(&lut.target[*idx])
            {
                out.push_str(if b { "true" } else { "false" });
            } else {
                fmt_sym_lut(*idx, lut, script, out);
            }
        }
        Expr::Atom(s) => {
            if let Some(b) = eval_known_bool(e, lut, bool_facts, script) {
                out.push_str(if b { "true" } else { "false" });
                return;
            }
            if let Some(&idx) = script.decl_map.get(s.as_str()) {
                fmt_sym_lut(idx, lut, script, out);
                return;
            }
            out.push_str(s);
        }
        Expr::List(items) => {
            let head = items.first().and_then(Expr::as_atom);
            if matches!(head, Some("not")) && items.len() == 2 {
                if let Some(b) = eval_known_bool(e, lut, bool_facts, script) {
                    out.push_str(if b { "true" } else { "false" });
                    return;
                }
            } else if head.is_some_and(is_bool_cmp_op)
                && !bool_facts.exprs.is_empty()
                && let Some(&b) = bool_facts.exprs.get(e)
            {
                out.push_str(if b { "true" } else { "false" });
                return;
            } else if head == Some("ite")
                && items.len() == 4
                && let Some(b) = eval_known_bool(&items[1], lut, bool_facts, script)
            {
                let chosen = if b { &items[2] } else { &items[3] };
                rewrite_with_facts(chosen, lut, bool_facts, script, out);
                return;
            } else if let Some(op @ ("and" | "or")) = head {
                let triv = op == "and";
                let mut kept = Vec::new();
                for arg in &items[1..] {
                    match eval_known_bool(arg, lut, bool_facts, script) {
                        Some(b) if b != triv => {
                            out.push_str(if triv { "false" } else { "true" });
                            return;
                        }
                        Some(_) => {}
                        None => kept.push(arg),
                    }
                }
                if kept.is_empty() {
                    out.push_str(if triv { "true" } else { "false" });
                    return;
                }
                if kept.len() == 1 {
                    rewrite_with_facts(kept[0], lut, bool_facts, script, out);
                    return;
                }
                out.push('(');
                out.push_str(op);
                for arg in kept {
                    out.push(' ');
                    rewrite_with_facts(arg, lut, bool_facts, script, out);
                }
                out.push(')');
                return;
            } else if let Some((arg, sh, w)) = pow2_mul_as_shl(items) {
                out.push_str("(bvshl ");
                rewrite_with_facts(arg, lut, bool_facts, script, out);
                let _ = write!(out, " (_ bv{sh} {w}))");
                return;
            }
            out.push('(');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                rewrite_with_facts(item, lut, bool_facts, script, out);
            }
            out.push(')');
        }
    }
}

fn visit_rewritten_refs(
    e: &Expr,
    lut: &SubstLut,
    bool_facts: &BoolFacts,
    script: &ScriptData,
    on_ref: &mut impl FnMut(usize, usize) -> bool,
) -> bool {
    match e {
        Expr::Sym(idx) => {
            let t = lut.target[*idx];
            (lut.extract_lo[*idx] == 0 && bool_facts.atoms.contains_key(&t)) || on_ref(*idx, t)
        }
        Expr::Atom(s) => {
            eval_known_bool(e, lut, bool_facts, script).is_some()
                || script
                    .decl_map
                    .get(s.as_str())
                    .is_none_or(|&idx| on_ref(idx, lut.target[idx]))
        }
        Expr::List(items) => {
            let head = items.first().and_then(Expr::as_atom);
            if matches!(head, Some("not")) && items.len() == 2 {
                if eval_known_bool(e, lut, bool_facts, script).is_some() {
                    return true;
                }
            } else if head.is_some_and(is_bool_cmp_op)
                && !bool_facts.exprs.is_empty()
                && bool_facts.exprs.contains_key(e)
            {
                return true;
            } else if head == Some("ite")
                && items.len() == 4
                && let Some(b) = eval_known_bool(&items[1], lut, bool_facts, script)
            {
                return visit_rewritten_refs(
                    if b { &items[2] } else { &items[3] },
                    lut,
                    bool_facts,
                    script,
                    on_ref,
                );
            } else if let Some(op @ ("and" | "or")) = head {
                let triv = op == "and";
                let mut kept = Vec::new();
                for arg in &items[1..] {
                    match eval_known_bool(arg, lut, bool_facts, script) {
                        Some(b) if b != triv => return true,
                        Some(_) => {}
                        None => kept.push(arg),
                    }
                }
                return kept
                    .into_iter()
                    .all(|arg| visit_rewritten_refs(arg, lut, bool_facts, script, on_ref));
            } else if let Some((arg, _, _)) = pow2_mul_as_shl(items) {
                return visit_rewritten_refs(arg, lut, bool_facts, script, on_ref);
            }
            items
                .iter()
                .all(|item| visit_rewritten_refs(item, lut, bool_facts, script, on_ref))
        }
    }
}

fn collect_rewritten_refs(
    e: &Expr,
    lut: &SubstLut,
    bool_facts: &BoolFacts,
    script: &ScriptData,
    needed: &mut [bool],
    work: &mut Vec<usize>,
    mut hit_via_subst: Option<&mut [bool]>,
) {
    visit_rewritten_refs(e, lut, bool_facts, script, &mut |orig, t| {
        if orig != t
            && let Some(hit) = hit_via_subst.as_deref_mut()
        {
            hit[t] = true;
        }
        if !needed[t] {
            needed[t] = true;
            work.push(t);
        }
        true
    });
}

fn all_rewritten_refs_needed(
    e: &Expr,
    lut: &SubstLut,
    bool_facts: &BoolFacts,
    script: &ScriptData,
    needed: &[bool],
) -> bool {
    visit_rewritten_refs(e, lut, bool_facts, script, &mut |_, t| needed[t])
}

fn drain_cell_needed_work(
    script: &ScriptData,
    lut: &SubstLut,
    bool_facts: &BoolFacts,
    frontier: Option<&HashSet<usize>>,
    needed: &mut [bool],
    work: &mut Vec<usize>,
    mut hit_via_subst: Option<&mut [bool]>,
) {
    while let Some(cur) = work.pop() {
        if frontier.is_some_and(|f| f.contains(&cur)) {
            continue;
        }
        if let Some(def) = &script.defs[cur] {
            collect_rewritten_refs(
                &def.rhs,
                lut,
                bool_facts,
                script,
                needed,
                work,
                hit_via_subst.as_deref_mut(),
            );
        }
    }
}

fn cell_needed_mask_with_frontier(
    script: &ScriptData,
    cell_expr: &Expr,
    goal_expr: &Expr,
    lut: &SubstLut,
    bool_facts: &BoolFacts,
    include_all_non_defs: bool,
    frontier: Option<&HashSet<usize>>,
    mut hit_via_subst: Option<&mut [bool]>,
) -> Vec<bool> {
    let mut needed = vec![false; script.decls.len()];
    let mut work = Vec::new();
    let empty_facts = BoolFacts::default();
    collect_rewritten_refs(
        cell_expr,
        lut,
        &empty_facts,
        script,
        &mut needed,
        &mut work,
        hit_via_subst.as_deref_mut(),
    );
    collect_rewritten_refs(
        goal_expr,
        lut,
        bool_facts,
        script,
        &mut needed,
        &mut work,
        hit_via_subst.as_deref_mut(),
    );
    if include_all_non_defs {
        for nd in &script.non_defs {
            collect_rewritten_refs(
                &nd.expr,
                lut,
                &empty_facts,
                script,
                &mut needed,
                &mut work,
                hit_via_subst.as_deref_mut(),
            );
        }
    }
    drain_cell_needed_work(
        script,
        lut,
        bool_facts,
        frontier,
        &mut needed,
        &mut work,
        hit_via_subst.as_deref_mut(),
    );
    if !include_all_non_defs && super::eval_parse::is_inductive_script(script) {
        for _ in 0..4 {
            let mut added = false;
            for nd in &script.non_defs {
                if super::render::is_pure_eq_coupling(script, nd)
                    && nd.refs.iter().any(|&r| needed[lut.target[r]])
                {
                    for &r in &nd.refs {
                        let t = lut.target[r];
                        if r != t
                            && let Some(hit) = hit_via_subst.as_deref_mut()
                        {
                            hit[t] = true;
                        }
                        if !needed[t] {
                            needed[t] = true;
                            work.push(t);
                            added = true;
                        }
                    }
                }
            }
            if !added {
                break;
            }
            drain_cell_needed_work(
                script,
                lut,
                bool_facts,
                frontier,
                &mut needed,
                &mut work,
                hit_via_subst.as_deref_mut(),
            );
        }
    }
    needed
}

pub(super) fn cell_needed_mask(
    script: &ScriptData,
    cell_expr: &Expr,
    goal_expr: &Expr,
    subst: &HashMap<usize, usize>,
    bool_facts: &BoolFacts,
    include_all_non_defs: bool,
) -> Vec<bool> {
    let lut = build_subst_lut(script, subst);
    cell_needed_mask_with_frontier(
        script,
        cell_expr,
        goal_expr,
        &lut,
        bool_facts,
        include_all_non_defs,
        None,
        None,
    )
}

pub(super) fn render_cell_script(
    script: &ScriptData,
    cell_expr: &Expr,
    goal_expr: &Expr,
    subst: &HashMap<usize, usize>,
    bool_facts: &BoolFacts,
    timeout_ms: u32,
    include_all_non_defs: bool,
) -> (String, bool) {
    let n = script.decls.len();
    let lut = build_subst_lut(script, subst);
    let cand_frontier: HashSet<usize> = if include_all_non_defs {
        HashSet::new()
    } else {
        subst
            .values()
            .copied()
            .filter(|&i| super::render::can_skolemize_frontier(script, i))
            .collect()
    };
    let (frontier, needed) = if cand_frontier.is_empty() {
        let needed = cell_needed_mask_with_frontier(
            script,
            cell_expr,
            goal_expr,
            &lut,
            bool_facts,
            include_all_non_defs,
            None,
            None,
        );
        (HashSet::new(), needed)
    } else {
        let mut hit_via_subst = vec![false; n];
        let cand_needed = cell_needed_mask_with_frontier(
            script,
            cell_expr,
            goal_expr,
            &lut,
            bool_facts,
            include_all_non_defs,
            Some(&cand_frontier),
            Some(&mut hit_via_subst),
        );
        let scoped: HashSet<usize> = cand_frontier
            .iter()
            .copied()
            .filter(|&i| hit_via_subst[i])
            .collect();
        if scoped.len() == cand_frontier.len() {
            (scoped, cand_needed)
        } else {
            let needed = cell_needed_mask_with_frontier(
                script,
                cell_expr,
                goal_expr,
                &lut,
                bool_facts,
                include_all_non_defs,
                (!scoped.is_empty()).then_some(&scoped),
                None,
            );
            (scoped, needed)
        }
    };
    let empty_facts = BoolFacts::default();
    let mut kept_nd = vec![false; script.non_defs.len()];
    let mut skipped_any_nd = false;
    for (ni, nd) in script.non_defs.iter().enumerate() {
        if include_all_non_defs
            || all_rewritten_refs_needed(&nd.expr, &lut, &empty_facts, script, &needed)
        {
            kept_nd[ni] = true;
        } else {
            skipped_any_nd = true;
        }
    }

    let uses_arr = (0..n).any(|i| needed[i] && script.decls[i].is_array);
    let mut body = String::new();
    for (idx, d) in script.decls.iter().enumerate() {
        if needed[idx] {
            let _ = writeln!(body, "(declare-const {} {})", d.name, d.sort_str);
            if frontier.contains(&idx) {
                emit_frontier_skolem_decl(&mut body, script, idx);
            }
        }
    }
    for &d_idx in &script.defs_order {
        if needed[d_idx]
            && let Some(def) = &script.defs[d_idx]
        {
            if frontier.contains(&d_idx) {
                skipped_any_nd = true;
                emit_frontier_skolem_assert(&mut body, script, d_idx);
            } else {
                body.push_str("(assert (= ");
                body.push_str(&script.decls[d_idx].name);
                body.push(' ');
                rewrite_with_facts(&def.rhs, &lut, bool_facts, script, &mut body);
                body.push_str("))\n");
            }
        }
    }
    for (ni, nd) in script.non_defs.iter().enumerate() {
        if kept_nd[ni] {
            body.push_str("(assert ");
            rewrite_with_facts(&nd.expr, &lut, &empty_facts, script, &mut body);
            body.push_str(")\n");
        }
    }
    body.push_str("(assert (and ");
    rewrite_with_facts(cell_expr, &lut, &empty_facts, script, &mut body);
    body.push(' ');
    rewrite_with_facts(goal_expr, &lut, bool_facts, script, &mut body);
    body.push_str("))\n");
    let uses_fp = script.uses_fp && super::fp_cut::is_fp_query(&body);
    let logic = super::fp_cut::smt_logic_for(uses_arr, uses_fp);
    let mut out = format!("(set-logic {logic})\n(set-option :timeout {timeout_ms})\n");
    out.push_str(&body);
    (out, skipped_any_nd)
}

fn ground_sort_val(sort: &SExpr<'_>, fill_byte: u8) -> Option<String> {
    match sort {
        SExpr::Atom(a) if a.as_ref() == "Bool" => {
            Some(if fill_byte == 0 { "false" } else { "true" }.to_owned())
        }
        SExpr::List(items)
            if items.len() == 4
                && items[0].is_atom("_")
                && items[1].is_atom("FloatingPoint")
                && items[2].is_atom("8")
                && items[3].is_atom("24") =>
        {
            Some(fp_cut::fp32_ground_val(fill_byte))
        }
        SExpr::List(items)
            if items.len() == 3 && items[0].is_atom("_") && items[1].is_atom("BitVec") =>
        {
            let w: u16 = items[2].as_atom()?.parse().ok()?;
            if w == 0 || w > 128 {
                return None;
            }
            let val: u128 = if fill_byte == 0 {
                0
            } else {
                let mut v = 0u128;
                for _ in 0..usize::from(w).div_ceil(8) {
                    v = (v << 8) | u128::from(fill_byte);
                }
                if w < 128 { v & ((1u128 << w) - 1) } else { v }
            };
            Some(format!("(_ bv{val} {w})"))
        }
        _ => None,
    }
}

fn bv_sort_width(sort: &SExpr<'_>) -> Option<u16> {
    match sort {
        SExpr::List(items)
            if items.len() == 3 && items[0].is_atom("_") && items[1].is_atom("BitVec") =>
        {
            let w: u16 = items[2].as_atom()?.parse().ok()?;
            (1..=128).contains(&w).then_some(w)
        }
        _ => None,
    }
}

pub(super) fn ground_array_const(sort_str: &str, fill_byte: u8) -> Option<String> {
    let sexprs = parse_all_sexprs(sort_str)?;
    if sexprs.len() != 1 {
        return None;
    }
    let SExpr::List(items) = &sexprs[0] else {
        return None;
    };
    if items.len() != 3 || !items[0].is_atom("Array") {
        return None;
    }
    let elem = ground_sort_val(&items[2], fill_byte)?;
    Some(format!("((as const {sort_str}) {elem})"))
}

pub(super) fn ground_array_splitmix(sort_str: &str, seed_salt: u64) -> Option<String> {
    let sexprs = parse_all_sexprs(sort_str)?;
    if sexprs.len() != 1 {
        return None;
    }
    let SExpr::List(items) = &sexprs[0] else {
        return None;
    };
    if items.len() != 3 || !items[0].is_atom("Array") {
        return None;
    }
    let idx_w = bv_sort_width(&items[1])?;
    let elem_w = bv_sort_width(&items[2])?;
    let mask = if elem_w < 128 {
        (1u128 << elem_w) - 1
    } else {
        u128::MAX
    };
    let mut expr = format!("((as const {sort_str}) (_ bv0 {elem_w}))");
    let mut s = seed_salt ^ 0x9e37_79b9_7f4a_7c15;
    for i in 0..32u64 {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let val = u128::from(z) & mask;
        expr = format!("(store {expr} (_ bv{i} {idx_w}) (_ bv{val} {elem_w}))");
    }
    Some(expr)
}
