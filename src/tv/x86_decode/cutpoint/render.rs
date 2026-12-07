//! Cut-point query emission and direct COI/Boolean-fact script rendering.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use crate::tv::sexpr::{SExpr, parse_all_sexprs};

use super::eval::{Expr, ScriptData, collect_expr_refs};
use super::fp_cut;
use super::probe::BoolFacts;

impl Expr {
    pub(super) fn fmt_into(
        &self,
        out: &mut String,
        subst: &HashMap<usize, usize>,
        script: &ScriptData,
    ) {
        match self {
            Self::Atom(s) => {
                if let Some(&idx) = script.decl_map.get(s.as_str())
                    && let Some(&rep) = subst.get(&idx)
                {
                    out.push_str(&script.decls[rep].name);
                    return;
                }
                out.push_str(s);
            }
            Self::List(items) => {
                out.push('(');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    item.fmt_into(out, subst, script);
                }
                out.push(')');
            }
        }
    }

    /// Formats an expression while lowering binary `distinct` to `(not (= a b))`
    /// so Z3 incremental bit-vector sessions never hit untranslated `distinct`.
    pub(super) fn fmt_no_distinct(
        &self,
        out: &mut String,
        subst: &HashMap<usize, usize>,
        script: &ScriptData,
    ) {
        if let Self::List(items) = self
            && items.len() == 3
            && items[0].is_atom("distinct")
        {
            out.push_str("(not (= ");
            items[1].fmt_no_distinct(out, subst, script);
            out.push(' ');
            items[2].fmt_no_distinct(out, subst, script);
            out.push_str("))");
            return;
        }
        match self {
            Self::Atom(_) => self.fmt_into(out, subst, script),
            Self::List(items) => {
                out.push('(');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    item.fmt_no_distinct(out, subst, script);
                }
                out.push(')');
            }
        }
    }
}

fn emit_frontier_skolem_decl(out: &mut String, script: &ScriptData, idx: usize) {
    if let Some(w) = script.decls[idx].bv_width
        && (1..=128).contains(&w)
    {
        let zb = script.zext_bits[idx].min(w);
        let sb = if zb == 0 {
            script.sext_bits[idx].min(w - 1)
        } else {
            0
        };
        let ext = if zb > 0 { zb } else { sb };
        if (1..w).contains(&ext) {
            let lo = w - ext;
            let _ = writeln!(out, "(declare-const __cp_lo_{idx} (_ BitVec {lo}))");
        }
    }
}

fn emit_frontier_skolem_assert(out: &mut String, script: &ScriptData, idx: usize) {
    let Some(w) = script.decls[idx].bv_width else {
        return;
    };
    if w == 0 || w > 128 {
        return;
    }
    let zb = script.zext_bits[idx].min(w);
    if zb == w {
        let _ = writeln!(out, "(assert (= {} (_ bv0 {w})))", script.decls[idx].name);
    } else if zb > 0 {
        let _ = writeln!(
            out,
            "(assert (= {} ((_ zero_extend {zb}) __cp_lo_{idx})))",
            script.decls[idx].name
        );
    } else {
        let sb = script.sext_bits[idx].min(w - 1);
        if sb > 0 {
            let _ = writeln!(
                out,
                "(assert (= {} ((_ sign_extend {sb}) __cp_lo_{idx})))",
                script.decls[idx].name
            );
        }
    }
}

fn mark_needed_from(
    script: &ScriptData,
    roots: &[usize],
    extra: &[&Expr],
    cell_guard: Option<&Expr>,
    subst: &HashMap<usize, usize>,
    frontier: &HashSet<usize>,
    needed: &mut [bool],
    expanded: &mut [bool],
    needed_list: &mut Vec<usize>,
) {
    let mut work = Vec::new();
    let push_tok = |idx: usize,
                    needed: &mut [bool],
                    expanded: &mut [bool],
                    needed_list: &mut Vec<usize>,
                    work: &mut Vec<usize>| {
        let t = subst.get(&idx).copied().unwrap_or(idx);
        if !needed[t] {
            needed[t] = true;
            needed_list.push(t);
            if script.defs[t].is_some() && !frontier.contains(&t) {
                expanded[t] = true;
                work.push(t);
            }
        }
    };
    for &r in roots {
        push_tok(r, needed, expanded, needed_list, &mut work);
    }
    let mut tmp_refs = Vec::new();
    for e in extra {
        tmp_refs.clear();
        collect_expr_refs(e, &script.decl_map, &mut tmp_refs);
        for &r in &tmp_refs {
            push_tok(r, needed, expanded, needed_list, &mut work);
        }
    }
    if let Some(cg) = cell_guard {
        tmp_refs.clear();
        collect_expr_refs(cg, &script.decl_map, &mut tmp_refs);
        for &r in &tmp_refs {
            push_tok(r, needed, expanded, needed_list, &mut work);
        }
    }
    while let Some(cur) = work.pop() {
        if let Some(def) = &script.defs[cur] {
            for &dep in &def.deps {
                push_tok(dep, needed, expanded, needed_list, &mut work);
            }
        }
    }
}

fn render_cutpoint_prefix(
    script: &ScriptData,
    roots: &[usize],
    extra: &[&Expr],
    subst: &HashMap<usize, usize>,
    frontier: &HashSet<usize>,
    cell_guard: Option<&Expr>,
) -> (&'static str, String, bool, bool, bool, bool) {
    let n = script.decls.len();
    let mut needed = vec![false; n];
    let mut expanded = vec![false; n];
    let mut needed_list = Vec::with_capacity(64);
    mark_needed_from(
        script,
        roots,
        extra,
        cell_guard,
        subst,
        frontier,
        &mut needed,
        &mut expanded,
        &mut needed_list,
    );
    needed_list.sort_unstable();

    let uses_arr = needed_list.iter().any(|&i| script.decls[i].is_array);
    let mut body = String::new();
    for &i in &needed_list {
        let _ = writeln!(
            body,
            "(declare-const {} {})",
            script.decls[i].name, script.decls[i].sort_str
        );
        if frontier.contains(&i) {
            emit_frontier_skolem_decl(&mut body, script, i);
        }
    }
    for nd in &script.non_defs {
        if !nd.refs.is_empty()
            && nd
                .refs
                .iter()
                .all(|&r| needed[subst.get(&r).copied().unwrap_or(r)])
        {
            body.push_str("(assert ");
            nd.expr.fmt_no_distinct(&mut body, subst, script);
            body.push_str(")\n");
        }
    }
    needed_list.sort_unstable_by_key(|&d| script.def_rank[d]);
    for &d_idx in &needed_list {
        if expanded[d_idx]
            && let Some(def) = &script.defs[d_idx]
        {
            body.push_str("(assert (= ");
            body.push_str(&script.decls[d_idx].name);
            body.push(' ');
            def.rhs.fmt_no_distinct(&mut body, subst, script);
            body.push_str("))\n");
        } else if frontier.contains(&d_idx) {
            emit_frontier_skolem_assert(&mut body, script, d_idx);
        }
    }
    if let Some(cg) = cell_guard {
        body.push_str("(assert ");
        cg.fmt_no_distinct(&mut body, subst, script);
        body.push_str(")\n");
    }
    for e in extra {
        body.push_str("(assert ");
        e.fmt_no_distinct(&mut body, subst, script);
        body.push_str(")\n");
    }
    let uses_fp = script.uses_fp && super::fp_cut::is_fp_query(&body);
    let logic = super::fp_cut::smt_logic_for(uses_arr, uses_fp);
    let has_sdiv_rem = body.contains("bvsrem") || body.contains("bvsdiv");
    let has_udiv_rem = body.contains("bvurem") || body.contains("bvudiv");
    (logic, body, uses_arr, has_sdiv_rem, has_udiv_rem, uses_fp)
}

pub(super) fn build_cutpoint_query(
    script: &ScriptData,
    roots: &[usize],
    extra: &[&Expr],
    subst: &HashMap<usize, usize>,
    frontier: &HashSet<usize>,
    cell_guard: Option<&Expr>,
    timeout_ms: u32,
    max_rem_ms: u32,
) -> String {
    let (logic, body, uses_arr, has_sdiv_rem, has_udiv_rem, uses_fp) =
        render_cutpoint_prefix(script, roots, extra, subst, frontier, cell_guard);
    let is_expanded = script.uses_fp || script.has_vec128 || script.has_sdiv_rem;
    let cap_ms = max_rem_ms.max(1);
    let eff_ms = if uses_fp || (uses_arr && is_expanded) {
        timeout_ms.max(180).min(cap_ms)
    } else if (has_sdiv_rem || (is_expanded && has_udiv_rem)) && !uses_fp && !uses_arr {
        timeout_ms.max(850).min(cap_ms)
    } else {
        timeout_ms.min(cap_ms)
    }
    .max(1);
    let mut out = format!("(set-logic {logic})\n(set-option :timeout {eff_ms})\n{body}");
    if eff_ms <= 5 || timeout_ms <= 5 {
        out.push_str("(check-sat)\n");
    } else if (has_sdiv_rem || (is_expanded && has_udiv_rem)) && !uses_fp && !uses_arr {
        let t_qfbv = eff_ms.min(260).max(5);
        let t_bb = eff_ms.saturating_sub(t_qfbv).max(5);
        let _ = writeln!(
            out,
            "(check-sat-using (or-else (try-for (then simplify propagate-values solve-eqs qfbv) {t_qfbv}) (try-for (then simplify propagate-values solve-eqs reduce-bv-size bit-blast sat) {t_bb}) default))"
        );
    } else if uses_fp || (uses_arr && is_expanded) {
        let t_fast = (eff_ms / 2).max(5);
        let tactic = if uses_fp || has_sdiv_rem || has_udiv_rem {
            "(then simplify propagate-values solve-eqs smt)"
        } else {
            "(then simplify propagate-values solve-eqs ackermannize_bv smt)"
        };
        let _ = writeln!(
            out,
            "(check-sat-using (or-else (try-for {tactic} {t_fast}) default))"
        );
    } else if uses_arr || has_udiv_rem {
        let t_fast = if uses_arr {
            eff_ms.min(25)
        } else {
            eff_ms.min(5)
        };
        let _ = writeln!(
            out,
            "(check-sat-using (or-else (try-for (then simplify solve-eqs smt) {t_fast}) default))"
        );
    } else {
        out.push_str("(check-sat)\n");
    }
    out
}

pub(super) fn cell_check_cmd(prepared: &str, ms: u32) -> String {
    if super::fp_cut::is_fp_query(prepared) {
        if ms <= 5 {
            return "(check-sat)\n".to_owned();
        }
        let t1 = (ms / 2).max(5);
        return format!(
            "(check-sat-using (or-else (try-for (then simplify propagate-values solve-eqs smt) {t1}) default))\n"
        );
    }
    if (6..350).contains(&ms) {
        let t1 = (ms / 2).max(5);
        let tactic = if prepared.contains("(set-logic QF_ABV)") {
            "(then simplify propagate-values solve-eqs ackermannize_bv smt)"
        } else {
            "(then simplify propagate-values solve-eqs bit-blast sat)"
        };
        format!("(check-sat-using (or-else (try-for {tactic} {t1}) default))\n")
    } else {
        crate::tv::smt2_tactics::check_sat_tactic_cmd(prepared, Some(ms), false)
    }
}

pub(super) fn collect_free_syms(script: &ScriptData, smt_src: &str) -> Vec<usize> {
    smt_src
        .lines()
        .filter_map(|line| {
            let rest = line.strip_prefix("(declare-const ")?;
            let name = rest.split_whitespace().next()?;
            let &idx = script.decl_map.get(name)?;
            script.defs[idx].is_none().then_some(idx)
        })
        .collect()
}

pub(super) fn build_cutpoint_batch_queries(
    script: &ScriptData,
    pairs: &[(usize, usize)],
    subst: &HashMap<usize, usize>,
    frontier: &HashSet<usize>,
    cell_guard: Option<&Expr>,
    timeout_ms: u32,
    max_rem_ms: u32,
) -> Option<Vec<String>> {
    if timeout_ms <= 5 || max_rem_ms <= 5 || pairs.is_empty() {
        return None;
    }
    let mut tmp_subst = subst.clone();
    let mut tmp_frontier = frontier.clone();
    let mut queries = Vec::with_capacity(pairs.len());
    let batch_cap_ms = max_rem_ms.min(900);
    for &(ir_idx, b_idx) in pairs {
        let ir_name = script.decls.get(ir_idx)?.name.clone();
        let b_name = script.decls.get(b_idx)?.name.clone();
        let distinct = Expr::List(vec![
            Expr::Atom("distinct".to_owned()),
            Expr::Atom(ir_name),
            Expr::Atom(b_name),
        ]);
        queries.push(build_cutpoint_query(
            script,
            &[ir_idx, b_idx],
            &[&distinct],
            &tmp_subst,
            &tmp_frontier,
            cell_guard,
            timeout_ms,
            batch_cap_ms,
        ));
        tmp_subst.insert(b_idx, ir_idx);
        tmp_frontier.insert(ir_idx);
    }
    Some(queries)
}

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
    subst: &HashMap<usize, usize>,
    bool_facts: &BoolFacts,
    script: &ScriptData,
) -> Option<bool> {
    match e {
        Expr::Atom(s) => match s.as_str() {
            "true" => Some(true),
            "false" => Some(false),
            _ => script.decl_map.get(s.as_str()).and_then(|&idx| {
                bool_facts
                    .atoms
                    .get(&subst.get(&idx).copied().unwrap_or(idx))
                    .copied()
            }),
        },
        Expr::List(items) if !items.is_empty() => match items[0].as_atom() {
            Some("not") if items.len() == 2 => {
                eval_known_bool(&items[1], subst, bool_facts, script).map(|b| !b)
            }
            Some("and") => {
                let mut all_t = true;
                for arg in &items[1..] {
                    match eval_known_bool(arg, subst, bool_facts, script) {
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
                    match eval_known_bool(arg, subst, bool_facts, script) {
                        Some(true) => return Some(true),
                        Some(false) => {}
                        None => all_f = false,
                    }
                }
                all_f.then_some(false)
            }
            Some("ite") if items.len() == 4 => {
                let c = eval_known_bool(&items[1], subst, bool_facts, script)?;
                eval_known_bool(
                    if c { &items[2] } else { &items[3] },
                    subst,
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

fn rewrite_with_facts(
    e: &Expr,
    subst: &HashMap<usize, usize>,
    bool_facts: &BoolFacts,
    script: &ScriptData,
    out: &mut String,
) {
    match e {
        Expr::Atom(s) => {
            if let Some(b) = eval_known_bool(e, subst, bool_facts, script) {
                out.push_str(if b { "true" } else { "false" });
                return;
            }
            if let Some(&idx) = script.decl_map.get(s.as_str()) {
                let t = subst.get(&idx).copied().unwrap_or(idx);
                out.push_str(&script.decls[t].name);
                return;
            }
            out.push_str(s);
        }
        Expr::List(items) => {
            let head = items.first().and_then(Expr::as_atom);
            if matches!(head, Some("not")) && items.len() == 2 {
                if let Some(b) = eval_known_bool(e, subst, bool_facts, script) {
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
                && let Some(b) = eval_known_bool(&items[1], subst, bool_facts, script)
            {
                let chosen = if b { &items[2] } else { &items[3] };
                rewrite_with_facts(chosen, subst, bool_facts, script, out);
                return;
            } else if let Some(op @ ("and" | "or")) = head {
                let triv = op == "and";
                let mut kept = Vec::new();
                for arg in &items[1..] {
                    match eval_known_bool(arg, subst, bool_facts, script) {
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
                    rewrite_with_facts(kept[0], subst, bool_facts, script, out);
                    return;
                }
                out.push('(');
                out.push_str(op);
                for arg in kept {
                    out.push(' ');
                    rewrite_with_facts(arg, subst, bool_facts, script, out);
                }
                out.push(')');
                return;
            }
            out.push('(');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                rewrite_with_facts(item, subst, bool_facts, script, out);
            }
            out.push(')');
        }
    }
}

fn visit_rewritten_refs(
    e: &Expr,
    subst: &HashMap<usize, usize>,
    bool_facts: &BoolFacts,
    script: &ScriptData,
    on_ref: &mut impl FnMut(usize) -> bool,
) -> bool {
    match e {
        Expr::Atom(s) => {
            eval_known_bool(e, subst, bool_facts, script).is_some()
                || script
                    .decl_map
                    .get(s.as_str())
                    .is_none_or(|&idx| on_ref(subst.get(&idx).copied().unwrap_or(idx)))
        }
        Expr::List(items) => {
            let head = items.first().and_then(Expr::as_atom);
            if matches!(head, Some("not")) && items.len() == 2 {
                if eval_known_bool(e, subst, bool_facts, script).is_some() {
                    return true;
                }
            } else if head.is_some_and(is_bool_cmp_op)
                && !bool_facts.exprs.is_empty()
                && bool_facts.exprs.contains_key(e)
            {
                return true;
            } else if head == Some("ite")
                && items.len() == 4
                && let Some(b) = eval_known_bool(&items[1], subst, bool_facts, script)
            {
                return visit_rewritten_refs(
                    if b { &items[2] } else { &items[3] },
                    subst,
                    bool_facts,
                    script,
                    on_ref,
                );
            } else if let Some(op @ ("and" | "or")) = head {
                let triv = op == "and";
                let mut kept = Vec::new();
                for arg in &items[1..] {
                    match eval_known_bool(arg, subst, bool_facts, script) {
                        Some(b) if b != triv => return true,
                        Some(_) => {}
                        None => kept.push(arg),
                    }
                }
                return kept
                    .into_iter()
                    .all(|arg| visit_rewritten_refs(arg, subst, bool_facts, script, on_ref));
            }
            items
                .iter()
                .all(|item| visit_rewritten_refs(item, subst, bool_facts, script, on_ref))
        }
    }
}

fn collect_rewritten_refs(
    e: &Expr,
    subst: &HashMap<usize, usize>,
    bool_facts: &BoolFacts,
    script: &ScriptData,
    needed: &mut [bool],
    work: &mut Vec<usize>,
) {
    visit_rewritten_refs(e, subst, bool_facts, script, &mut |t| {
        if !needed[t] {
            needed[t] = true;
            work.push(t);
        }
        true
    });
}

fn all_rewritten_refs_needed(
    e: &Expr,
    subst: &HashMap<usize, usize>,
    bool_facts: &BoolFacts,
    script: &ScriptData,
    needed: &[bool],
) -> bool {
    visit_rewritten_refs(e, subst, bool_facts, script, &mut |t| needed[t])
}

fn cell_needed_mask_with_frontier(
    script: &ScriptData,
    cell_expr: &Expr,
    goal_expr: &Expr,
    subst: &HashMap<usize, usize>,
    bool_facts: &BoolFacts,
    include_all_non_defs: bool,
    frontier: Option<&HashSet<usize>>,
) -> Vec<bool> {
    let mut needed = vec![false; script.decls.len()];
    let mut work = Vec::new();
    let empty_facts = BoolFacts::default();
    collect_rewritten_refs(
        cell_expr,
        subst,
        &empty_facts,
        script,
        &mut needed,
        &mut work,
    );
    collect_rewritten_refs(goal_expr, subst, bool_facts, script, &mut needed, &mut work);
    if include_all_non_defs {
        for nd in &script.non_defs {
            collect_rewritten_refs(
                &nd.expr,
                subst,
                &empty_facts,
                script,
                &mut needed,
                &mut work,
            );
        }
    }
    while let Some(cur) = work.pop() {
        if frontier.is_some_and(|f| f.contains(&cur)) {
            continue;
        }
        if let Some(def) = &script.defs[cur] {
            collect_rewritten_refs(&def.rhs, subst, bool_facts, script, &mut needed, &mut work);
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
    cell_needed_mask_with_frontier(
        script,
        cell_expr,
        goal_expr,
        subst,
        bool_facts,
        include_all_non_defs,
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
    let frontier: HashSet<usize> = if include_all_non_defs {
        HashSet::new()
    } else {
        subst.values().copied().collect()
    };
    let needed = cell_needed_mask_with_frontier(
        script,
        cell_expr,
        goal_expr,
        subst,
        bool_facts,
        include_all_non_defs,
        (!frontier.is_empty()).then_some(&frontier),
    );
    let empty_facts = BoolFacts::default();
    let mut kept_nd = vec![false; script.non_defs.len()];
    let mut skipped_any_nd = false;
    for (ni, nd) in script.non_defs.iter().enumerate() {
        if include_all_non_defs
            || all_rewritten_refs_needed(&nd.expr, subst, &empty_facts, script, &needed)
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
                rewrite_with_facts(&def.rhs, subst, bool_facts, script, &mut body);
                body.push_str("))\n");
            }
        }
    }
    for (ni, nd) in script.non_defs.iter().enumerate() {
        if kept_nd[ni] {
            body.push_str("(assert ");
            rewrite_with_facts(&nd.expr, subst, &empty_facts, script, &mut body);
            body.push_str(")\n");
        }
    }
    body.push_str("(assert (and ");
    rewrite_with_facts(cell_expr, subst, &empty_facts, script, &mut body);
    body.push(' ');
    rewrite_with_facts(goal_expr, subst, bool_facts, script, &mut body);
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
