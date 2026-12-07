//! Per-slice dead-definition cone-of-influence (COI) pruning and sound
//! read-only concrete-index array Ackermannization for SMT-LIB2 scripts.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::tv::sexpr::{SExpr, format_sexpr_into, parse_all_sexprs, parse_sexpr_bv_lit};

/// Applies per-slice dead-definition COI pruning followed by concrete-index
/// read-only array Ackermannization to a complete SMT-LIB2 query body
/// (without `(check-sat)`). Returns the original `body` unchanged if the
/// script contains unsupported top-level commands or variable-binding forms.
#[must_use]
pub(crate) fn prune_and_ackermannize(body: &str) -> String {
    let Some(cmds) = parse_all_sexprs(body) else {
        return body.to_owned();
    };
    let Some(parsed) = parse_script(&cmds) else {
        return body.to_owned();
    };

    let kept = prune_dead_definitions(&parsed);
    let ack = collect_ackermann_arrays(&parsed, &kept);
    render_pruned_script(&parsed, &kept, &ack)
}

struct Decl<'a> {
    name: &'a str,
    sort: SExpr<'a>,
    array_idx_bits: Option<u16>,
    is_array: bool,
}

struct ParsedScript<'a> {
    logic: Option<&'a str>,
    options: Vec<SExpr<'a>>,
    decls: Vec<Decl<'a>>,
    decl_map: HashMap<&'a str, usize>,
    asserts: Vec<SExpr<'a>>,
}

struct KeptSet {
    decls: Vec<bool>,
    asserts: Vec<bool>,
}

struct AckermannPlan {
    /// Maps `decl_idx` -> sorted map of `(width, value)` -> fresh BV constant name.
    arrays: HashMap<usize, BTreeMap<(u16, u128), String>>,
    /// Maps `decl_idx` -> value sort formatted string.
    val_sorts: HashMap<usize, String>,
}

fn contains_binder(expr: &SExpr<'_>) -> bool {
    match expr {
        SExpr::Atom(_) => false,
        SExpr::List(items) => {
            if let Some(head) = items.first().and_then(SExpr::as_atom)
                && matches!(head, "let" | "forall" | "exists" | "match" | "!")
            {
                return true;
            }
            items.iter().any(contains_binder)
        }
    }
}

fn sort_is_array(sort: &SExpr<'_>) -> bool {
    match sort {
        SExpr::Atom(s) => s.as_ref() == "Array",
        SExpr::List(items) => items.iter().any(sort_is_array),
    }
}

fn parse_bv_array_sort(sort: &SExpr<'_>) -> Option<(u16, String)> {
    let SExpr::List(items) = sort else {
        return None;
    };
    if items.len() != 3 || !items[0].is_atom("Array") {
        return None;
    }
    let idx_bits = parse_bv_sort_bits(&items[1])?;
    if !(1..=128).contains(&idx_bits) {
        return None;
    }
    let mut val_sort = String::new();
    format_sexpr_into(&items[2], &mut val_sort);
    Some((idx_bits, val_sort))
}

pub(crate) fn parse_bv_sort_bits(sort: &SExpr<'_>) -> Option<u16> {
    let SExpr::List(items) = sort else {
        return None;
    };
    if items.len() == 3 && items[0].is_atom("_") && items[1].is_atom("BitVec") {
        items[2].as_atom()?.parse::<u16>().ok()
    } else {
        None
    }
}

fn parse_script<'a>(cmds: &[SExpr<'a>]) -> Option<ParsedScript<'a>> {
    let mut logic = None;
    let mut options = Vec::new();
    let mut decls = Vec::new();
    let mut decl_map = HashMap::new();
    let mut asserts = Vec::new();

    for cmd in cmds {
        let SExpr::List(items) = cmd else {
            return None;
        };
        let head = items.first()?.as_atom()?;
        match head {
            "set-logic" => {
                if items.len() != 2 || logic.is_some() {
                    return None;
                }
                logic = Some(items[1].borrowed_atom()?);
            }
            "set-option" => {
                options.push(cmd.clone());
            }
            "declare-const" => {
                if items.len() != 3 {
                    return None;
                }
                let name = items[1].borrowed_atom()?;
                if decl_map.contains_key(name) {
                    return None;
                }
                let sort = items[2].clone();
                let is_array = sort_is_array(&sort);
                let array_idx_bits = parse_bv_array_sort(&sort).map(|(w, _)| w);
                let idx = decls.len();
                decls.push(Decl {
                    name,
                    sort,
                    array_idx_bits,
                    is_array,
                });
                decl_map.insert(name, idx);
            }
            "assert" => {
                if items.len() != 2 || contains_binder(&items[1]) {
                    return None;
                }
                asserts.push(items[1].clone());
            }
            _ => return None,
        }
    }

    Some(ParsedScript {
        logic,
        options,
        decls,
        decl_map,
        asserts,
    })
}

fn visit_atoms<'b, 'a>(expr: &'b SExpr<'a>, f: &mut impl FnMut(&'b str)) {
    match expr {
        SExpr::Atom(s) => f(s.as_ref()),
        SExpr::List(items) => {
            for item in items {
                visit_atoms(item, f);
            }
        }
    }
}

fn collect_refs<'a>(expr: &SExpr<'a>, decl_map: &HashMap<&'a str, usize>, out: &mut Vec<usize>) {
    visit_atoms(expr, &mut |sym| {
        if let Some(&idx) = decl_map.get(sym) {
            out.push(idx);
        }
    });
}

fn mark_cycles(
    node: usize,
    defs: &[Option<(usize, Vec<usize>)>],
    state: &mut [u8],
    stack: &mut Vec<usize>,
    in_cycle: &mut [bool],
) {
    state[node] = 1;
    stack.push(node);
    if let Some((_, deps)) = &defs[node] {
        for &dep in deps {
            if defs[dep].is_none() {
                continue;
            }
            if state[dep] == 0 {
                mark_cycles(dep, defs, state, stack, in_cycle);
            } else if state[dep] == 1 {
                if let Some(pos) = stack.iter().rposition(|&x| x == dep) {
                    for &cyc in &stack[pos..] {
                        in_cycle[cyc] = true;
                    }
                }
            }
        }
    }
    stack.pop();
    state[node] = 2;
}

/// Drops ONLY strictly definitional `(declare-const sym T)` + single acyclic
/// `(assert (= sym rhs))` bindings (plus completely unconstrained unreferenced
/// declarations) that are unreachable from non-definitional assertions and
/// multi-equation symbols.
fn prune_dead_definitions(script: &ParsedScript<'_>) -> KeptSet {
    let n_decls = script.decls.len();
    let n_asserts = script.asserts.len();

    let mut eq_counts = vec![0usize; n_decls];
    let mut candidate_def: Vec<Option<(usize, Vec<usize>)>> = vec![None; n_decls];
    let mut assert_def_sym: Vec<Option<usize>> = vec![None; n_asserts];

    for (a_idx, expr) in script.asserts.iter().enumerate() {
        if let SExpr::List(items) = expr
            && items.len() == 3
            && items[0].is_atom("=")
            && let Some(lhs) = items[1].as_atom()
            && let Some(&d_idx) = script.decl_map.get(lhs)
        {
            eq_counts[d_idx] += 1;
            let mut deps = Vec::new();
            collect_refs(&items[2], &script.decl_map, &mut deps);
            deps.sort_unstable();
            deps.dedup();
            // Self-referential `(= x f(x))` is a constraint, not a pure definition.
            if !deps.contains(&d_idx) {
                candidate_def[d_idx] = Some((a_idx, deps));
                assert_def_sym[a_idx] = Some(d_idx);
            }
        }
    }

    for d_idx in 0..n_decls {
        if eq_counts[d_idx] != 1 {
            candidate_def[d_idx] = None;
        }
    }

    let mut dfs_state = vec![0u8; n_decls];
    let mut dfs_stack = Vec::new();
    let mut in_cycle = vec![false; n_decls];
    for d_idx in 0..n_decls {
        if candidate_def[d_idx].is_some() && dfs_state[d_idx] == 0 {
            mark_cycles(
                d_idx,
                &candidate_def,
                &mut dfs_state,
                &mut dfs_stack,
                &mut in_cycle,
            );
        }
    }
    for d_idx in 0..n_decls {
        if in_cycle[d_idx] {
            candidate_def[d_idx] = None;
        }
    }

    let mut kept_decls = vec![false; n_decls];
    let mut kept_asserts = vec![false; n_asserts];
    let mut worklist = Vec::new();

    for (a_idx, expr) in script.asserts.iter().enumerate() {
        let is_pure_def = assert_def_sym[a_idx].is_some_and(|d| candidate_def[d].is_some());
        if !is_pure_def {
            kept_asserts[a_idx] = true;
            let mut refs = Vec::new();
            collect_refs(expr, &script.decl_map, &mut refs);
            for d_idx in refs {
                if !kept_decls[d_idx] {
                    kept_decls[d_idx] = true;
                    worklist.push(d_idx);
                }
            }
        }
    }

    while let Some(d_idx) = worklist.pop() {
        if let Some((a_idx, deps)) = &candidate_def[d_idx] {
            kept_asserts[*a_idx] = true;
            for &dep in deps {
                if !kept_decls[dep] {
                    kept_decls[dep] = true;
                    worklist.push(dep);
                }
            }
        }
    }

    KeptSet {
        decls: kept_decls,
        asserts: kept_asserts,
    }
}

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

fn collect_all_atoms(expr: &SExpr<'_>, out: &mut HashSet<String>) {
    visit_atoms(expr, &mut |sym| {
        out.insert(sym.to_owned());
    });
}

fn collect_ackermann_arrays(script: &ParsedScript<'_>, kept: &KeptSet) -> AckermannPlan {
    let n_decls = script.decls.len();
    let mut eligible = vec![false; n_decls];
    for (d_idx, decl) in script.decls.iter().enumerate() {
        if kept.decls[d_idx] && decl.is_array && decl.array_idx_bits.is_some() {
            eligible[d_idx] = true;
        }
    }

    let mut reads: Vec<BTreeMap<(u16, u128), ()>> = vec![BTreeMap::new(); n_decls];
    for (a_idx, expr) in script.asserts.iter().enumerate() {
        if kept.asserts[a_idx] {
            scan_array_uses(expr, script, &mut eligible, &mut reads);
        }
    }

    let mut used_names = HashSet::new();
    for (d_idx, decl) in script.decls.iter().enumerate() {
        if kept.decls[d_idx] {
            used_names.insert(decl.name.to_owned());
        }
    }
    for (a_idx, expr) in script.asserts.iter().enumerate() {
        if kept.asserts[a_idx] {
            collect_all_atoms(expr, &mut used_names);
        }
    }

    let mut arrays = HashMap::new();
    let mut val_sorts = HashMap::new();
    for (d_idx, decl) in script.decls.iter().enumerate() {
        if !eligible[d_idx] || reads[d_idx].is_empty() {
            continue;
        }
        let Some((_, val_sort)) = parse_bv_array_sort(&decl.sort) else {
            continue;
        };
        let mut idx_map = BTreeMap::new();
        let mut suffix = 0usize;
        for &(w, val) in reads[d_idx].keys() {
            let fresh = loop {
                let cand = format!("{}_ack_{suffix}", decl.name);
                suffix += 1;
                if used_names.insert(cand.clone()) {
                    break cand;
                }
            };
            idx_map.insert((w, val), fresh);
        }
        arrays.insert(d_idx, idx_map);
        val_sorts.insert(d_idx, val_sort);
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

fn render_pruned_script(script: &ParsedScript<'_>, kept: &KeptSet, ack: &AckermannPlan) -> String {
    let any_array_decl_left = script.decls.iter().enumerate().any(|(d_idx, decl)| {
        kept.decls[d_idx] && decl.is_array && !ack.arrays.contains_key(&d_idx)
    });
    let any_array_term_left =
        script.asserts.iter().enumerate().any(|(a_idx, expr)| {
            kept.asserts[a_idx] && expr_contains_array_terms(expr, script, ack)
        });
    let can_drop_array_logic = !any_array_decl_left && !any_array_term_left;

    let mut out = String::new();
    if let Some(logic) = script.logic {
        let final_logic = if logic == "QF_ABV" && can_drop_array_logic {
            "QF_BV"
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tv::smt2::{TvVerdict, run_z3_query};

    fn assert_prune_case(script: &str, needle: &str, absent: &[&str], expect_unsat: bool) {
        let pruned = prune_and_ackermannize(script);
        assert!(pruned.contains(needle), "missing {needle:?} in:\n{pruned}");
        for bad in absent {
            assert!(!pruned.contains(bad), "unexpected {bad:?} in:\n{pruned}");
        }
        let verdict = run_z3_query(&pruned).expect("z3");
        if expect_unsat {
            assert_eq!(verdict, TvVerdict::ProvenEquivalent);
        } else {
            assert!(matches!(verdict, TvVerdict::Counterexample(_)));
        }
    }

    #[test]
    fn coi_prunes_dead_defines_and_stores_while_keeping_non_defs_and_multi_eq() {
        let script = "\
(set-logic QF_ABV)
(set-option :timeout 5000)
(declare-const x (_ BitVec 64))
(declare-const dead_bv (_ BitVec 64))
(declare-const multi_eq (_ BitVec 64))
(declare-const mem0 (Array (_ BitVec 64) (_ BitVec 64)))
(declare-const mem_dead (Array (_ BitVec 64) (_ BitVec 64)))
(declare-const unused_in (_ BitVec 64))
(assert (= dead_bv (bvadd unused_in #x0000000000000001)))
(assert (= mem_dead (store mem0 #x0000000000000000 dead_bv)))
(assert (= multi_eq #x0000000000000001))
(assert (= multi_eq #x0000000000000002))
(assert (bvuge x #x0000000000000000))
(assert (distinct x x))
";
        let pruned = prune_and_ackermannize(script);
        assert!(pruned.contains("multi_eq"));
        assert!(pruned.contains("(bvuge x"));
        assert_prune_case(
            script,
            "(set-logic QF_BV)",
            &["dead_bv", "mem_dead", "mem0", "unused_in"],
            true,
        );
    }

    #[test]
    fn concrete_read_only_ackermannization_canonicalizes_index_forms_and_preserves_sat_mismatch() {
        let cases = [
            (
                "(assert (= a (select buf #x0000000000000000)))\n(assert (= b (select buf (_ bv0 64))))",
                &["(Array"][..],
                true,
            ),
            (
                "(assert (= a (select buf #x0000000000000000)))\n(assert (= b (select buf #x0000000000000001)))",
                &[][..],
                false,
            ),
        ];
        for (reads, absent, expect_unsat) in cases {
            let script = format!(
                "(set-logic QF_ABV)\n(set-option :timeout 5000)\n(declare-const buf (Array (_ BitVec 64) (_ BitVec 64)))\n(declare-const a (_ BitVec 64))\n(declare-const b (_ BitVec 64))\n{reads}\n(assert (distinct a b))\n"
            );
            assert_prune_case(&script, "(set-logic QF_BV)", absent, expect_unsat);
        }
    }

    #[test]
    fn leaves_store_symbolic_select_and_array_eq_unackermannized() {
        let cases = [
            (
                "(set-logic QF_ABV)\n(set-option :timeout 5000)\n(declare-const buf (Array (_ BitVec 64) (_ BitVec 64)))\n(declare-const buf2 (Array (_ BitVec 64) (_ BitVec 64)))\n(declare-const val (_ BitVec 64))\n(assert (= buf2 (store buf #x0000000000000000 #x0000000000000005)))\n(assert (= val (select buf2 #x0000000000000000)))\n(assert (distinct val #x0000000000000005))\n",
                "(store ",
            ),
            (
                "(set-logic QF_ABV)\n(set-option :timeout 5000)\n(declare-const buf (Array (_ BitVec 64) (_ BitVec 64)))\n(declare-const idx (_ BitVec 64))\n(declare-const a (_ BitVec 64))\n(declare-const b (_ BitVec 64))\n(assert (= a (select buf #x0000000000000000)))\n(assert (= b (select buf idx)))\n(assert (= idx #x0000000000000000))\n(assert (distinct a b))\n",
                "(select buf",
            ),
            (
                "(set-logic QF_ABV)\n(set-option :timeout 5000)\n(declare-const buf_a (Array (_ BitVec 64) (_ BitVec 64)))\n(declare-const buf_b (Array (_ BitVec 64) (_ BitVec 64)))\n(declare-const x (_ BitVec 64))\n(declare-const y (_ BitVec 64))\n(assert (= buf_a buf_b))\n(assert (= x (select buf_a #x0000000000000000)))\n(assert (= y (select buf_b (_ bv0 64))))\n(assert (distinct x y))\n",
                "(= buf_a buf_b)",
            ),
        ];
        for (script, needle) in cases {
            assert_prune_case(script, "(set-logic QF_ABV)", &[], true);
            assert_prune_case(script, needle, &[], true);
        }
    }

    #[test]
    fn cyclic_definitions_are_never_dropped() {
        let cyc = "\
(set-logic QF_BV)
(set-option :timeout 5000)
(declare-const a (_ BitVec 64))
(declare-const b (_ BitVec 64))
(assert (= a b))
(assert (= b (bvadd a #x0000000000000001)))
";
        let pruned = prune_and_ackermannize(cyc);
        assert!(pruned.contains("(= a b)"));
        assert!(pruned.contains("(= b (bvadd a"));
        assert_eq!(run_z3_query(&pruned), Ok(TvVerdict::ProvenEquivalent));
    }
}
