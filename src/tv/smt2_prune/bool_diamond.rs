use std::collections::HashMap;

use crate::tv::sexpr::SExpr;

use super::{ParsedScript, sort_has_atom};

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
pub(super) fn simplify_bool_diamonds<'a>(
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
