//! Unit tests for incremental chordal liveness updates.

use crate::ir::{CmpKind, ElemTy, Function, Op, RegClass, ValueDomain};

use super::ops::abi::{is_register_allocated_def_static, node_reg_class};
use super::ops::liveness::{build_cmp_lhs_fallbacks, compute_liveness, exclude_node_from_liveness};

#[test]
fn exclude_node_from_liveness_matches_fresh_recompute() {
    let mut func = Function::new("excl_eq");
    let r = func.root_region;
    let p0 = func.add_param("p0", ElemTy::I64, ValueDomain::top());
    let p1 = func.add_param("p1", ElemTy::I64, ValueDomain::top());
    let c = func.push_node(r, ElemTy::I64, Op::ConstInt(1));
    let cmp = func.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Lt, c, p0));
    let sum = func.push_node(r, ElemTy::I64, Op::Add(p0, p1));
    let sel = func.push_node(
        r,
        ElemTy::I64,
        Op::Select {
            cond: cmp,
            t_val: sum,
            f_val: p1,
        },
    );
    func.return_tys = vec![ElemTy::I64];
    func.set_results(r, vec![sel]);

    let n = func.nodes.len();
    let node_class: Vec<Option<RegClass>> = (0..n).map(|i| node_reg_class(&func, i)).collect();
    let static_active: Vec<bool> = (0..n)
        .map(|i| is_register_allocated_def_static(&func, i))
        .collect();
    let mut excluded = vec![false; n];
    let cmp_lhs = build_cmp_lhs_fallbacks(&func);
    let before = compute_liveness(&func, &static_active, &excluded, &node_class);

    let mut inc = compute_liveness(&func, &static_active, &excluded, &node_class);
    excluded[c] = true;
    exclude_node_from_liveness(
        &mut inc,
        c,
        &node_class,
        &static_active,
        &excluded,
        &cmp_lhs,
    );
    let fresh = compute_liveness(&func, &static_active, &excluded, &node_class);

    assert_eq!(inc.nodes_by_class, fresh.nodes_by_class);
    assert_eq!(inc.adj, fresh.adj);
    assert_eq!(inc.coalesce_prefs, fresh.coalesce_prefs);
    assert!(inc.coalesce_prefs[cmp].contains(&p0));
    assert_ne!(inc.nodes_by_class, before.nodes_by_class);
    assert_ne!(inc.adj, before.adj);
}
