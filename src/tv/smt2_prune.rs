//! Per-slice dead-definition cone-of-influence (COI) pruning and sound
//! read-only concrete-index array Ackermannization for SMT-LIB2 scripts.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::tv::sexpr::{SExpr, format_sexpr_into, parse_all_sexprs, parse_sexpr_bv_lit};
use crate::tv::smt2::bv_u128;

/// Applies per-slice dead-definition COI pruning followed by concrete-index
/// read-only array Ackermannization to a complete SMT-LIB2 query body
/// (without `(check-sat)`). Returns the original `body` unchanged if the
/// script contains unsupported top-level commands or variable-binding forms.
#[must_use]
pub(crate) fn prune_and_ackermannize(body: &str) -> String {
    let Some(cmds) = parse_all_sexprs(body) else {
        return body.to_owned();
    };
    let Some(mut parsed) = parse_script(&cmds) else {
        return body.to_owned();
    };

    let (mut kept, (cand_def, assert_sym)) = prune_dead_definitions(&parsed);
    if simplify_bool_diamonds(&mut parsed, &kept.asserts, &cand_def, &assert_sym) {
        kept = prune_dead_definitions(&parsed).0;
    }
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

fn sort_has_atom(sort: &SExpr<'_>, targets: &[&str]) -> bool {
    match sort {
        SExpr::Atom(s) => targets.contains(&s.as_ref()),
        SExpr::List(items) => items.iter().any(|item| sort_has_atom(item, targets)),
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
                let is_array = sort_has_atom(&sort, &["Array"]);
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

fn resolve_bool_atom<'b, 'a>(
    mut expr: &'b SExpr<'a>,
    bool_defs: &'b HashMap<&'a str, SExpr<'a>>,
) -> &'b SExpr<'a> {
    for _ in 0..64 {
        let Some(sym) = expr.as_atom() else {
            break;
        };
        let Some(rhs) = bool_defs.get(sym) else {
            break;
        };
        if rhs.as_atom().is_none() {
            break;
        }
        expr = rhs;
    }
    expr
}

fn resolve_1hop_bool<'b, 'a>(
    expr: &'b SExpr<'a>,
    bool_defs: &'b HashMap<&'a str, SExpr<'a>>,
) -> &'b SExpr<'a> {
    let base = resolve_bool_atom(expr, bool_defs);
    if let Some(sym) = base.as_atom()
        && let Some(rhs) = bool_defs.get(sym)
    {
        return rhs;
    }
    base
}

fn sexpr_eq_bool(a: &SExpr<'_>, b: &SExpr<'_>, bool_defs: &HashMap<&str, SExpr<'_>>) -> bool {
    resolve_bool_atom(a, bool_defs) == resolve_bool_atom(b, bool_defs)
}

fn is_direct_neg(a: &SExpr<'_>, b: &SExpr<'_>, bool_defs: &HashMap<&str, SExpr<'_>>) -> bool {
    let check = |neg: &SExpr<'_>, pos: &SExpr<'_>| -> bool {
        matches!(
            neg,
            SExpr::List(items)
                if items.len() == 2
                    && items[0].is_atom("not")
                    && sexpr_eq_bool(&items[1], pos, bool_defs)
        )
    };
    check(a, b) || check(b, a)
}

fn is_bool_complement(a: &SExpr<'_>, b: &SExpr<'_>, bool_defs: &HashMap<&str, SExpr<'_>>) -> bool {
    let aa = resolve_bool_atom(a, bool_defs);
    let ab = resolve_bool_atom(b, bool_defs);
    let ha = resolve_1hop_bool(a, bool_defs);
    let hb = resolve_1hop_bool(b, bool_defs);
    is_direct_neg(aa, ab, bool_defs)
        || is_direct_neg(ha, hb, bool_defs)
        || is_direct_neg(aa, hb, bool_defs)
        || is_direct_neg(ha, ab, bool_defs)
}

fn try_merge_complementary_or<'a>(
    args: &mut Vec<SExpr<'a>>,
    bool_defs: &HashMap<&'a str, SExpr<'a>>,
    changed: &mut bool,
) -> Option<SExpr<'a>> {
    loop {
        let mut action: Option<(usize, usize, SExpr<'a>)> = None;
        'pair: for i in 0..args.len() {
            for j in (i + 1)..args.len() {
                if is_bool_complement(&args[i], &args[j], bool_defs) {
                    *changed = true;
                    return Some(SExpr::lit("true"));
                }
                let ai = resolve_1hop_bool(&args[i], bool_defs);
                let aj = resolve_1hop_bool(&args[j], bool_defs);
                if let (SExpr::List(la), SExpr::List(lb)) = (ai, aj)
                    && la.len() == 3
                    && lb.len() == 3
                    && la[0].is_atom("and")
                    && lb[0].is_atom("and")
                {
                    let a_pairs = [(&la[1], &la[2]), (&la[2], &la[1])];
                    let b_pairs = [(&lb[1], &lb[2]), (&lb[2], &lb[1])];
                    for (pa, ca) in a_pairs {
                        for (pb, cb) in b_pairs {
                            if sexpr_eq_bool(pa, pb, bool_defs)
                                && is_bool_complement(ca, cb, bool_defs)
                            {
                                action = Some((i, j, resolve_bool_atom(pa, bool_defs).clone()));
                                break 'pair;
                            }
                        }
                    }
                }
            }
        }
        if let Some((i, j, repl)) = action {
            args[i] = repl;
            args.remove(j);
            *changed = true;
        } else {
            break;
        }
    }
    None
}

fn flatten_and_dedup_bool_args<'a>(
    items: Vec<SExpr<'a>>,
    op: &str,
    identity: &str,
    absorber: &str,
    changed: &mut bool,
) -> Result<Vec<SExpr<'a>>, SExpr<'a>> {
    let mut flat = Vec::with_capacity(items.len().saturating_sub(1));
    for arg in items.into_iter().skip(1) {
        if let SExpr::List(sub) = &arg
            && sub.first().is_some_and(|h| h.is_atom(op))
        {
            *changed = true;
            flat.extend(sub.iter().skip(1).cloned());
        } else {
            flat.push(arg);
        }
    }
    let mut kept = Vec::with_capacity(flat.len());
    for arg in flat {
        if arg.is_atom(absorber) {
            *changed = true;
            return Err(SExpr::owned(absorber.to_owned()));
        }
        if arg.is_atom(identity) {
            *changed = true;
            continue;
        }
        if !kept.contains(&arg) {
            kept.push(arg);
        } else {
            *changed = true;
        }
    }
    Ok(kept)
}

fn finish_nary_bool<'a>(
    kept: Vec<SExpr<'a>>,
    op: &'a str,
    identity: &'a str,
    changed: &mut bool,
) -> SExpr<'a> {
    if kept.is_empty() {
        *changed = true;
        SExpr::lit(identity)
    } else if kept.len() == 1 {
        *changed = true;
        kept.into_iter().next().unwrap()
    } else {
        let mut out = Vec::with_capacity(kept.len() + 1);
        out.push(SExpr::lit(op));
        out.extend(kept);
        SExpr::List(out)
    }
}

fn simplify_bool_expr<'a>(
    expr: SExpr<'a>,
    bool_defs: &HashMap<&'a str, SExpr<'a>>,
    changed: &mut bool,
) -> SExpr<'a> {
    match expr {
        SExpr::Atom(_) => {
            let r = resolve_bool_atom(&expr, bool_defs);
            if r != &expr {
                *changed = true;
                r.clone()
            } else {
                expr
            }
        }
        SExpr::List(mut items) => {
            if items.is_empty() {
                return SExpr::List(items);
            }
            if items[0].is_atom("_") {
                return SExpr::List(items);
            }
            for child in items.iter_mut().skip(1) {
                let prev = std::mem::replace(child, SExpr::lit(""));
                *child = simplify_bool_expr(prev, bool_defs, changed);
            }
            let Some(head) = items[0].as_atom() else {
                return SExpr::List(items);
            };
            match head {
                "not" if items.len() == 2 => {
                    if items[1].is_atom("true") {
                        *changed = true;
                        return SExpr::lit("false");
                    }
                    if items[1].is_atom("false") {
                        *changed = true;
                        return SExpr::lit("true");
                    }
                    if let SExpr::List(mut inner) = items[1].clone()
                        && inner.len() == 2
                        && inner[0].is_atom("not")
                    {
                        *changed = true;
                        return inner.pop().unwrap();
                    }
                    SExpr::List(items)
                }
                "ite" if items.len() == 4 => {
                    if items[1].is_atom("true") {
                        *changed = true;
                        return items.swap_remove(2);
                    }
                    if items[1].is_atom("false") {
                        *changed = true;
                        return items.swap_remove(3);
                    }
                    if items[2] == items[3] {
                        *changed = true;
                        return items.swap_remove(2);
                    }
                    SExpr::List(items)
                }
                "and" if items.len() >= 2 => {
                    match flatten_and_dedup_bool_args(items, "and", "true", "false", changed) {
                        Err(abs) => abs,
                        Ok(kept) => finish_nary_bool(kept, "and", "true", changed),
                    }
                }
                "or" if items.len() >= 2 => {
                    match flatten_and_dedup_bool_args(items, "or", "false", "true", changed) {
                        Err(abs) => abs,
                        Ok(mut kept) => {
                            if let Some(c) =
                                try_merge_complementary_or(&mut kept, bool_defs, changed)
                            {
                                return c;
                            }
                            finish_nary_bool(kept, "or", "false", changed)
                        }
                    }
                }
                _ => SExpr::List(items),
            }
        }
    }
}

/// Sound fixed-point propositional diamond collapse across acyclic `Bool` definitions.
fn simplify_bool_diamonds<'a>(
    script: &mut ParsedScript<'a>,
    kept: &[bool],
    cand_def: &[Option<(usize, Vec<usize>)>],
    assert_sym: &[Option<usize>],
) -> bool {
    let bool_syms: Vec<(usize, usize)> = cand_def
        .iter()
        .enumerate()
        .filter_map(|(d, e)| {
            let (a, _) = e.as_ref()?;
            (kept[*a] && script.decls[d].sort.is_atom("Bool")).then_some((d, *a))
        })
        .collect();
    if bool_syms.is_empty()
        && !script
            .logic
            .is_some_and(|l| l == "ALL" || l.ends_with("FP"))
    {
        return false;
    }
    let rel: Vec<(usize, bool)> = (0..script.asserts.len())
        .filter_map(|a| {
            let is_def = assert_sym[a].is_some_and(|d| cand_def[d].is_some());
            let is_b =
                is_def && assert_sym[a].is_some_and(|d| script.decls[d].sort.is_atom("Bool"));
            (kept[a] && (is_b || !is_def || sort_has_atom(&script.asserts[a], &["ite"])))
                .then_some((a, is_def))
        })
        .collect();

    let mut any_changed = false;
    for _ in 0..16 {
        let mut bool_defs: HashMap<&'a str, SExpr<'a>> = HashMap::with_capacity(bool_syms.len());
        for &(d, a) in &bool_syms {
            if let SExpr::List(items) = &script.asserts[a]
                && items.len() == 3
            {
                bool_defs.insert(script.decls[d].name, items[2].clone());
            }
        }
        let mut changed = false;
        for &(a, is_def) in &rel {
            let expr = &mut script.asserts[a];
            if is_def {
                if let SExpr::List(items) = expr
                    && items.len() == 3
                {
                    let rhs = std::mem::replace(&mut items[2], SExpr::lit(""));
                    items[2] = simplify_bool_expr(rhs, &bool_defs, &mut changed);
                }
            } else {
                let prev = std::mem::replace(expr, SExpr::lit(""));
                *expr = simplify_bool_expr(prev, &bool_defs, &mut changed);
            }
        }
        if !changed {
            break;
        }
        any_changed = true;
    }
    any_changed
}

/// Drops ONLY strictly definitional `(declare-const sym T)` + single acyclic
/// `(assert (= sym rhs))` bindings (plus completely unconstrained unreferenced
/// declarations) that are unreachable from non-definitional assertions and
/// multi-equation symbols.
type AcyclicDefs = (Vec<Option<(usize, Vec<usize>)>>, Vec<Option<usize>>);

fn prune_dead_definitions(script: &ParsedScript<'_>) -> (KeptSet, AcyclicDefs) {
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

fn collect_ackermann_arrays(script: &ParsedScript<'_>, kept: &KeptSet) -> AckermannPlan {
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

fn render_pruned_script(script: &ParsedScript<'_>, kept: &KeptSet, ack: &AckermannPlan) -> String {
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

    #[test]
    fn propositional_diamond_collapse_prunes_dead_fp_ops() {
        let script = "\
(set-logic ALL)
(set-option :timeout 5000)
(declare-const a (_ BitVec 64))
(declare-const b (_ BitVec 64))
(declare-const x (_ BitVec 32))
(declare-const fpv (_ BitVec 32))
(declare-const tk0 Bool)
(declare-const fl0 Bool)
(declare-const tk1 Bool)
(declare-const fl1 Bool)
(declare-const pc1 Bool)
(declare-const tk2 Bool)
(declare-const fl2 Bool)
(declare-const pc2 Bool)
(declare-const pc_top Bool)
(assert (= tk0 (not (bvult a b))))
(assert (= fl0 (bvult a b)))
(assert (= fpv (fp.to_ieee_bv (fp.add RNE ((_ to_fp 8 24) x) ((_ to_fp 8 24) #x3f800000)))))
(assert (= tk1 (and fl0 (= #x00000000 fpv))))
(assert (= fl1 (and fl0 (not (= #x00000000 fpv)))))
(assert (= pc1 (or fl1 tk1)))
(assert (= tk2 (and pc1 (= #x00000001 fpv))))
(assert (= fl2 (and pc1 (not (= #x00000001 fpv)))))
(assert (= pc2 (or tk2 fl2)))
(assert (= pc_top (or tk0 pc2)))
(assert (distinct pc_top true))
";
        assert_prune_case(script, "(set-logic QF_BV)", &["fp.add", "to_fp"], true);
    }
}
