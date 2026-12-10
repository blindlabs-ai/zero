use std::collections::HashMap;

use crate::tv::sexpr::SExpr;

use super::{AcyclicDefs, KeptSet, ParsedScript, visit_atoms};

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

fn collect_acyclic_defs<'a>(
    script: &ParsedScript<'a>,
) -> (Vec<Option<(usize, Vec<usize>)>>, Vec<Option<usize>>) {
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
    (candidate_def, assert_def_sym)
}

/// Drops ONLY strictly definitional `(declare-const sym T)` + single acyclic
/// `(assert (= sym rhs))` bindings (plus completely unconstrained unreferenced
/// declarations) that are unreachable from non-definitional assertions and
/// multi-equation symbols.
pub(super) fn prune_dead_definitions(script: &ParsedScript<'_>) -> (KeptSet, AcyclicDefs) {
    let n = script.decls.len();
    let (cand_def, assert_sym) = collect_acyclic_defs(script);
    let mut kept_decls = vec![false; n];
    let mut kept_asserts = vec![false; script.asserts.len()];
    let mut worklist = Vec::new();
    let mut refs = Vec::new();
    for (a, expr) in script.asserts.iter().enumerate() {
        if assert_sym[a].is_none_or(|d| cand_def[d].is_none()) {
            kept_asserts[a] = true;
            refs.clear();
            collect_refs(expr, &script.decl_map, &mut refs);
            for &d in &refs {
                if !kept_decls[d] {
                    kept_decls[d] = true;
                    worklist.push(d);
                }
            }
        }
    }
    while let Some(d) = worklist.pop() {
        if let Some((a, deps)) = &cand_def[d] {
            kept_asserts[*a] = true;
            for &dep in deps {
                if !kept_decls[dep] {
                    kept_decls[dep] = true;
                    worklist.push(dep);
                }
            }
        }
    }
    let kept = KeptSet {
        decls: kept_decls,
        asserts: kept_asserts,
    };
    (kept, (cand_def, assert_sym))
}
