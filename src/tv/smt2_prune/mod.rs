//! Per-slice dead-definition cone-of-influence (COI) pruning and sound
//! read-only concrete-index array Ackermannization for SMT-LIB2 scripts.

mod ackermann;
mod bool_diamond;
mod coi;

use std::collections::{BTreeMap, HashMap};

use crate::tv::sexpr::{SExpr, format_sexpr_into, parse_all_sexprs};

use ackermann::{collect_ackermann_arrays, render_pruned_script};
use bool_diamond::simplify_bool_diamonds;
use coi::prune_dead_definitions;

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

pub(super) struct Decl<'a> {
    pub(super) name: &'a str,
    pub(super) sort: SExpr<'a>,
    pub(super) array_idx_bits: Option<u16>,
    pub(super) is_array: bool,
}

pub(super) struct ParsedScript<'a> {
    pub(super) logic: Option<&'a str>,
    pub(super) options: Vec<SExpr<'a>>,
    pub(super) decls: Vec<Decl<'a>>,
    pub(super) decl_map: HashMap<&'a str, usize>,
    pub(super) asserts: Vec<SExpr<'a>>,
}

pub(super) struct KeptSet {
    pub(super) decls: Vec<bool>,
    pub(super) asserts: Vec<bool>,
}

pub(super) struct AckermannPlan {
    /// Maps `decl_idx` -> sorted map of `(width, value)` -> fresh BV constant name.
    pub(super) arrays: HashMap<usize, BTreeMap<(u16, u128), String>>,
    /// Maps `decl_idx` -> value sort formatted string.
    pub(super) val_sorts: HashMap<usize, String>,
}

pub(super) type AcyclicDefs = (Vec<Option<(usize, Vec<usize>)>>, Vec<Option<usize>>);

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

pub(super) fn sort_has_atom(sort: &SExpr<'_>, targets: &[&str]) -> bool {
    match sort {
        SExpr::Atom(s) => targets.contains(&s.as_ref()),
        SExpr::List(items) => items.iter().any(|item| sort_has_atom(item, targets)),
    }
}

pub(super) fn parse_bv_array_sort(sort: &SExpr<'_>) -> Option<(u16, String)> {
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

pub(super) fn visit_atoms<'b, 'a>(expr: &'b SExpr<'a>, f: &mut impl FnMut(&'b str)) {
    match expr {
        SExpr::Atom(s) => f(s.as_ref()),
        SExpr::List(items) => {
            for item in items {
                visit_atoms(item, f);
            }
        }
    }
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
