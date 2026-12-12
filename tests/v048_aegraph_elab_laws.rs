#![forbid(unsafe_code)]

//! Gate G-ELAB: Fallin single-pass `aegraph_elab` immutable `Union` + `ScopedMap`
//! dominance memoization, cost-guided `Theta`-invariant hoisting, 64-seed
//! SplitMix64 bit-exact parity, and fail-closed `Gamma`/effect barrier laws.

#[path = "common/rng.rs"]
mod rng;

use std::collections::BTreeMap;

use rng::splitmix64;
use zero::ir::{
    BufAccess, BufDecl, CmpKind, DangerSignal, ElemTy, Function, HostOracle, NodeId,
    ObligationKind, Op, RegionKind, ValueDomain,
};
use zero::opt::aegraph_elab::{
    EValKind, ElabConfig, RegionDominance, ScopedKey, ScopedMap, UnionDag, canonicalize_pure_op,
    cost_model, elaborate_function, elaborate_function_with_config, eval_to_op_id,
};

#[derive(Default)]
struct TraceOracle {
    calls: Vec<(u16, Vec<i64>)>,
}

impl HostOracle for TraceOracle {
    fn invoke(&mut self, op_tag: u16, args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        self.calls.push((op_tag, args.to_vec()));
        args.iter()
            .fold(i64::from(op_tag), |acc, &x| acc.wrapping_add(x))
    }
}

fn add_buf(func: &mut Function, name: &str, access: BufAccess, elem_ty: ElemTy) -> u8 {
    let id = func.bufs.len() as u8;
    func.add_buf(BufDecl {
        id,
        name: name.to_owned(),
        access,
        elem_ty,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: u16::from(id),
    })
}

fn count_ops_in_region(func: &Function, rid: usize, pred: impl Fn(&Op) -> bool) -> usize {
    func.regions[rid]
        .nodes
        .iter()
        .filter(|&&nid| pred(&func.nodes[nid].op))
        .count()
}

fn build_nested_theta_hoist_kernel() -> Function {
    let mut f = Function::new("theta_hoist_kernel");
    let x = f.add_param("x", ElemTy::I64, ValueDomain::range(-10_000, 10_000));
    let y = f.add_param("y", ElemTy::I64, ValueDomain::range(-10_000, 10_000));
    let n = f.add_param("n", ElemTy::I64, ValueDomain::range(1, 16));
    f.return_tys = vec![ElemTy::I64];

    let r = f.root_region;
    let c0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::I64, Op::ConstInt(1));
    let outer_inv = f.push_node(r, ElemTy::I64, Op::BitXor(x, y));

    let body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let a_i = f.add_region_arg(body, ElemTy::I64, None);
    let a_acc = f.add_region_arg(body, ElemTy::I64, None);
    let a_x = f.add_region_arg(body, ElemTy::I64, None);
    let a_n = f.add_region_arg(body, ElemTy::I64, None);

    // Pure loop-invariant subexpressions inside Theta:
    // 1. x * 4 (rewrites via Union to Shl(x, 2) AND hoists to Root!)
    // 2. y ^ x (commutatively matches outer_inv via ScopedMap!)
    // 3. (a_x + 0) ^ (y ^ x) -> simplifies Add(a_x, 0) to a_x and hoists!
    let bc0 = f.push_node(body, ElemTy::I64, Op::ConstInt(0));
    let bc4 = f.push_node(body, ElemTy::I64, Op::ConstInt(4));
    let bc_dead = f.push_node(body, ElemTy::I64, Op::ConstInt(999));
    let mul4 = f.push_node(body, ElemTy::I64, Op::Mul(a_x, bc4));
    let add0 = f.push_node(body, ElemTy::I64, Op::Add(a_x, bc0));
    let self_sub = f.push_node(body, ElemTy::I64, Op::Sub(bc_dead, bc_dead));
    let comm_xor = f.push_node(body, ElemTy::I64, Op::BitXor(y, x));
    let inv_mix = f.push_node(body, ElemTy::I64, Op::Add(mul4, comm_xor));
    let inv_mix2 = f.push_node(body, ElemTy::I64, Op::BitXor(inv_mix, add0));
    let inv_mix3 = f.push_node(body, ElemTy::I64, Op::Add(inv_mix2, self_sub));

    let bc1 = f.push_node(body, ElemTy::I64, Op::ConstInt(1));
    let next_i = f.push_node(body, ElemTy::I64, Op::Add(a_i, bc1));
    let step_acc = f.push_node(body, ElemTy::I64, Op::Add(a_acc, inv_mix3));
    let next_acc = f.push_node(body, ElemTy::I64, Op::Add(step_acc, outer_inv));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_i, a_n));
    f.set_results(body, vec![cont, next_i, next_acc, a_x, a_n]);

    let theta = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![c0, c0, x, n],
            body,
            output_tys: vec![ElemTy::I64, ElemTy::I64, ElemTy::I64, ElemTy::I64],
        },
    );
    let out_acc = f.push_node(
        r,
        ElemTy::I64,
        Op::Project {
            owner: theta,
            index: 1,
        },
    );
    let c_unused = f.push_node(r, ElemTy::I64, Op::ConstInt(12345));
    let _dead_add = f.push_node(r, ElemTy::I64, Op::Add(c_unused, c1));
    f.set_results(r, vec![out_acc]);
    f
}

fn build_gamma_theta_guarded_kernel() -> Function {
    let mut f = Function::new("gamma_theta_guarded");
    let d = f.add_param("d", ElemTy::I64, ValueDomain::top());
    let x = f.add_param("x", ElemTy::I64, ValueDomain::range(-1_000, 1_000));
    let y = f.add_param("y", ElemTy::I64, ValueDomain::range(-1_000, 1_000));
    let n = f.add_param("n", ElemTy::I64, ValueDomain::range(1, 8));
    let buf_id = add_buf(&mut f, "scratch", BufAccess::MutNoAlias, ElemTy::I64);
    f.return_tys = vec![ElemTy::I64];

    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let c1000 = f.push_node(r, ElemTy::I64, Op::ConstInt(1000));
    let d_nz = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ne, d, c0));

    let body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let t_mem = f.add_region_arg(body, ElemTy::MemToken, None);
    let t_i = f.add_region_arg(body, ElemTy::I64, None);
    let t_acc = f.add_region_arg(body, ElemTy::I64, None);

    // Pure Theta-invariant unguarded expression -> MUST hoist to Root.
    let c3 = f.push_node(body, ElemTy::I64, Op::ConstInt(3));
    let pure_inv = f.push_node(body, ElemTy::I64, Op::Mul(x, c3));
    let pure_inv2 = f.push_node(body, ElemTy::I64, Op::Add(pure_inv, y));

    // Effectful HostEffect + Store inside Theta -> MUST NOT hoist out of Theta.
    let h_mem = f.push_node(
        body,
        ElemTy::MemToken,
        Op::HostEffect {
            mem: t_mem,
            op_tag: 7,
            args: vec![t_i],
        },
    );
    let idx0 = f.push_node(body, ElemTy::I64, Op::ConstInt(0));
    let stored = f.push_node(
        body,
        ElemTy::MemToken,
        Op::Store {
            mem: h_mem,
            buf: buf_id,
            idx: idx0,
            val: t_acc,
        },
    );

    // Gamma-guarded branch inside Theta: Div(1000, d) and pure Add inside br1 MUST NOT hoist above Gamma!
    let br0 = f.new_region(
        body,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let b0_acc = f.add_region_arg(br0, ElemTy::I64, None);
    let b0_d = f.add_region_arg(br0, ElemTy::I64, None);
    let b0_zero = f.push_node(br0, ElemTy::I64, Op::ConstInt(0));
    let _ = (b0_acc, b0_d);
    f.set_results(br0, vec![b0_zero]);

    let br1 = f.new_region(
        body,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let b1_acc = f.add_region_arg(br1, ElemTy::I64, None);
    let b1_d = f.add_region_arg(br1, ElemTy::I64, None);
    let b1_c9 = f.push_node(br1, ElemTy::I64, Op::ConstInt(9));
    let b1_pure = f.push_node(br1, ElemTy::I64, Op::Add(b1_acc, b1_c9));
    let b1_div = f.push_node(br1, ElemTy::I64, Op::Div(c1000, b1_d));
    let b1_sum = f.push_node(br1, ElemTy::I64, Op::Add(b1_pure, b1_div));
    f.set_results(br1, vec![b1_sum]);

    let gamma = f.push_node(
        body,
        ElemTy::MemToken,
        Op::Gamma {
            pred: d_nz,
            inputs: vec![pure_inv2, d],
            branches: vec![br0, br1],
            output_tys: vec![ElemTy::I64],
        },
    );
    let g_val = f.push_node(
        body,
        ElemTy::I64,
        Op::Project {
            owner: gamma,
            index: 0,
        },
    );

    let t_c1 = f.push_node(body, ElemTy::I64, Op::ConstInt(1));
    let next_i = f.push_node(body, ElemTy::I64, Op::Add(t_i, t_c1));
    let next_acc = f.push_node(body, ElemTy::I64, Op::Add(t_acc, g_val));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_i, n));
    f.set_results(body, vec![cont, stored, next_i, next_acc]);

    let theta = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![mem0, c0, c0],
            body,
            output_tys: vec![ElemTy::MemToken, ElemTy::I64, ElemTy::I64],
        },
    );
    let out_acc = f.push_node(
        r,
        ElemTy::I64,
        Op::Project {
            owner: theta,
            index: 2,
        },
    );
    f.set_results(r, vec![out_acc]);
    f
}

#[test]
fn gate_g_elab_good_union_immutability_and_scoped_map_dominance() {
    let f = build_nested_theta_hoist_kernel();
    let dom = RegionDominance::from_function(&f).expect("dominance");

    let mut dag = UnionDag::new();
    let x = dag.add_root(0, ElemTy::I64, 0);
    let c0 = dag.add_pure(Op::ConstInt(0), ElemTy::I64, 0, None);
    let add0 = dag.add_pure(
        Op::Add(eval_to_op_id(x), eval_to_op_id(c0)),
        ElemTy::I64,
        1,
        None,
    );
    let snap_add = dag.get(add0).cloned();

    let u = dag.add_union(add0, x, 1).expect("union succeeds");
    // Immutable union check: prior nodes in UnionDag are never mutated in place.
    assert_eq!(dag.get(add0).cloned(), snap_add);
    assert!(
        matches!(dag.get(u), Some(EValKind::Union { lhs, rhs, .. }) if *lhs == add0 && *rhs == x)
    );

    let plan = dag.extract_best(&dom).expect("extract_best");
    assert_eq!(plan.best_choice[u as usize], x);
    assert!(plan.best_cost[u as usize] < plan.best_cost[add0 as usize]);

    // ScopedMap lexical dominance & sibling isolation check.
    let mut sm: ScopedMap<NodeId> = ScopedMap::new();
    let root_key = ScopedKey::new(ElemTy::I64, canonicalize_pure_op(&Op::Add(10, 20)), 0);
    sm.insert(root_key.clone(), 42);
    assert_eq!(sm.get(&root_key), Some(&42));

    sm.push_scope();
    let br0_key = ScopedKey::new(ElemTy::I64, Op::ConstInt(77), 1);
    sm.insert(br0_key.clone(), 101);
    assert_eq!(sm.get(&root_key), Some(&42));
    assert_eq!(sm.get(&br0_key), Some(&101));
    sm.pop_scope();

    // Sibling branch must not observe br0_key, while root_key remains visible.
    sm.push_scope();
    assert_eq!(sm.get(&br0_key), None);
    assert_eq!(sm.get(&root_key), Some(&42));
    sm.pop_scope();

    sm.clear();
    assert_eq!(sm.get(&root_key), None);
}

#[test]
fn gate_g_elab_good_theta_hoist_64_splitmix_parity_and_cost() {
    let f = build_nested_theta_hoist_kernel();
    let report = elaborate_function(&f).expect("elaborate_function");
    report.func.validate().expect("elaborated IR validates");

    let no_hoist = elaborate_function_with_config(
        &f,
        ElabConfig {
            enable_hoisting: false,
            ..ElabConfig::default()
        },
    )
    .expect("no-hoist config");

    assert!(report.pure_hoisted_count > 0);
    assert_eq!(report.guarded_hoisted_count, 0);
    assert!(report.unions_created > 0);
    assert!(report.dce_eliminated > 0);
    assert!(report.elab_cost < report.orig_cost);
    assert!(report.elab_cost < no_hoist.elab_cost);
    assert_eq!(cost_model(&report.func), report.elab_cost);

    // Check that Mul inside Theta was replaced by Shl and hoisted out of ThetaBody.
    let theta_shl = count_ops_in_region(&report.func, 1, |op| matches!(op, Op::Shl(..)));
    let root_shl = count_ops_in_region(&report.func, 0, |op| matches!(op, Op::Shl(..)));
    assert_eq!(theta_shl, 0);
    assert!(root_shl >= 1);

    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    for _ in 0..64 {
        let rx = (splitmix64(&mut seed) as i64) % 4096;
        let ry = (splitmix64(&mut seed) as i64) % 4096;
        let rn = ((splitmix64(&mut seed) % 12) + 1) as i64;
        let mut b1 = Vec::new();
        let mut b2 = Vec::new();
        let expected = f.eval(&[rx, ry, rn], &mut b1).expect("orig eval");
        let actual = report.func.eval(&[rx, ry, rn], &mut b2).expect("elab eval");
        assert_eq!(actual, expected);
    }
}

#[test]
fn gate_g_elab_sin_effect_and_gamma_barriers_forbid_hoisting() {
    let f = build_gamma_theta_guarded_kernel();
    let report = elaborate_function(&f).expect("elaborate_function");
    report
        .func
        .validate()
        .expect("guarded elaborated IR validates");

    // GOOD vs SIN counterfactual: pure Theta-invariant ops hoist (> 0),
    // while Gamma-guarded / effectful ops NEVER hoist (== 0).
    assert!(report.pure_hoisted_count > 0);
    assert_eq!(report.guarded_hoisted_count, 0);
    assert_ne!(report.pure_hoisted_count, report.guarded_hoisted_count);
    assert!(report.elab_cost < report.orig_cost);

    // Div MUST remain inside GammaBranch, NEVER hoisted to Root or ThetaBody.
    assert_eq!(
        count_ops_in_region(&report.func, report.func.root_region, |op| matches!(
            op,
            Op::Div(..) | Op::HostEffect { .. } | Op::Store { .. }
        )),
        0
    );
    let total_divs: usize = (0..report.func.regions.len())
        .map(|rid| count_ops_in_region(&report.func, rid, |op| matches!(op, Op::Div(..))))
        .sum();
    assert_eq!(total_divs, 1);

    // 64 SplitMix64 inputs including d == 0 (where speculative hoist would trap!).
    let mut seed = 0xD1B5_4A32_D192_ED03_u64;
    for case_idx in 0..64 {
        let rd = if case_idx % 4 == 0 {
            0
        } else {
            ((splitmix64(&mut seed) % 50) + 1) as i64
        };
        let rx = (splitmix64(&mut seed) as i64) % 500;
        let ry = (splitmix64(&mut seed) as i64) % 500;
        let rn = ((splitmix64(&mut seed) % 6) + 1) as i64;

        let mut b_orig = vec![vec![0i64; 4]];
        let mut b_elab = vec![vec![0i64; 4]];
        let mut o_orig = TraceOracle::default();
        let mut o_elab = TraceOracle::default();

        let expected = f
            .eval_with_host(&[rd, rx, ry, rn], &mut b_orig, &mut o_orig)
            .expect("orig eval_with_host");
        let actual = report
            .func
            .eval_with_host(&[rd, rx, ry, rn], &mut b_elab, &mut o_elab)
            .expect("elab eval_with_host");

        assert_eq!(actual, expected);
        assert_eq!(b_elab, b_orig);
        assert_eq!(o_elab.calls, o_orig.calls);
    }
}

#[test]
fn gate_g_elab_sin_tampered_union_and_proof_guard_rejected_fail_closed() {
    // 1. Tampered Union placing GammaBranch-only rhs into Root union MUST fail closed.
    let f = build_gamma_theta_guarded_kernel();
    let dom = RegionDominance::from_function(&f).expect("dom");
    let gamma_branch_rid = f
        .regions
        .iter()
        .find(|r| matches!(r.kind, RegionKind::GammaBranch { branch_idx: 1, .. }))
        .expect("gamma branch 1")
        .id;

    let mut bad_dag = UnionDag::new();
    let x_root = bad_dag.add_root(1, ElemTy::I64, f.root_region);
    let c_root = bad_dag.add_pure(Op::ConstInt(1), ElemTy::I64, f.root_region, None);
    let bad_branch_val = bad_dag.add_root(2, ElemTy::I64, gamma_branch_rid);
    let add_root = bad_dag.add_pure(
        Op::Add(eval_to_op_id(x_root), eval_to_op_id(c_root)),
        ElemTy::I64,
        f.root_region,
        None,
    );
    // Construct a dominance-violating Union: lhs=add_root (cost > 0, at Root), rhs=bad_branch_val (cost 0, at GammaBranch)
    // placed at Root! Wait: extract_best rejects rhs as invalid if lhs is valid, AND rejects if BOTH are non-dominating!
    let bad_only = bad_dag
        .add_union(bad_branch_val, bad_branch_val, gamma_branch_rid)
        .expect("id");
    let bad_user = bad_dag.add_pure(
        Op::Add(eval_to_op_id(bad_only), eval_to_op_id(c_root)),
        ElemTy::I64,
        f.root_region,
        None,
    );
    let bad_res = bad_dag.extract_best(&dom);
    assert!(matches!(
        bad_res,
        Err(DangerSignal::HoistedPastGuard { .. })
    ));

    // Valid dominance union succeeds (counterfactual contrast against bad_res).
    let mut good_dag = UnionDag::new();
    let gx = good_dag.add_root(1, ElemTy::I64, f.root_region);
    let gc = good_dag.add_pure(Op::ConstInt(1), ElemTy::I64, f.root_region, None);
    let gadd = good_dag.add_pure(
        Op::Add(eval_to_op_id(gx), eval_to_op_id(gc)),
        ElemTy::I64,
        f.root_region,
        None,
    );
    let gu = good_dag
        .add_union(gadd, gx, f.root_region)
        .expect("good union");
    let good_plan = good_dag.extract_best(&dom).expect("good extract_best");
    assert_ne!(bad_res.is_ok(), good_plan.best_choice[gu as usize] == gx);
    let _ = add_root;
    let _ = bad_user;

    // 2. Corrupted proof_guards dominance (op precedes guard) MUST fail closed.
    let mut gfn = Function::new("bad_guard_order");
    let p = gfn.add_param("p", ElemTy::I64, ValueDomain::top());
    gfn.return_tys = vec![ElemTy::I64];
    let r = gfn.root_region;
    let c1 = gfn.push_node(r, ElemTy::I64, Op::ConstInt(1));
    let op_node = gfn.push_node(r, ElemTy::I64, Op::Add(p, c1));
    let mem0 = gfn.push_node(r, ElemTy::MemToken, Op::MemInit);
    let late_guard = gfn.push_node(
        r,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: mem0,
            cond: p,
            kind: ObligationKind::ExplicitAssert,
        },
    );
    gfn.regions[r].proof_guards = BTreeMap::from([(op_node, late_guard)]);
    gfn.set_results(r, vec![op_node]);
    assert!(matches!(
        elaborate_function(&gfn),
        Err(DangerSignal::HoistedPastGuard { .. })
    ));

    // Also test non-hoisting of SafetyAssert inside GammaBranch in a valid proof_guards fn.
    let mut good_gfn = Function::new("valid_guard_gamma");
    let gp = good_gfn.add_param("gp", ElemTy::I64, ValueDomain::top());
    good_gfn.return_tys = vec![ElemTy::I64];
    let gr = good_gfn.root_region;
    let gc0 = good_gfn.push_node(gr, ElemTy::I64, Op::ConstInt(0));
    let gmem = good_gfn.push_node(gr, ElemTy::MemToken, Op::MemInit);
    let gpred = good_gfn.push_node(gr, ElemTy::Bool, Op::Cmp(CmpKind::Ne, gp, gc0));
    let br_f = good_gfn.new_region(
        gr,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let bf_c = good_gfn.push_node(br_f, ElemTy::I64, Op::ConstInt(0));
    good_gfn.set_results(br_f, vec![bf_c]);
    let br_t = good_gfn.new_region(
        gr,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let bt_assert = good_gfn.push_node(
        br_t,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: gmem,
            cond: gp,
            kind: ObligationKind::ExplicitAssert,
        },
    );
    let bt_c100 = good_gfn.push_node(br_t, ElemTy::I64, Op::ConstInt(100));
    let bt_div = good_gfn.push_node(br_t, ElemTy::I64, Op::Div(bt_c100, gp));
    good_gfn.regions[br_t]
        .proof_guards
        .insert(bt_div, bt_assert);
    good_gfn.set_results(br_t, vec![bt_div]);
    let gg = good_gfn.push_node(
        gr,
        ElemTy::MemToken,
        Op::Gamma {
            pred: gpred,
            inputs: vec![],
            branches: vec![br_f, br_t],
            output_tys: vec![ElemTy::I64],
        },
    );
    let gout = good_gfn.push_node(
        gr,
        ElemTy::I64,
        Op::Project {
            owner: gg,
            index: 0,
        },
    );
    good_gfn.set_results(gr, vec![gout]);

    let g_rep = elaborate_function(&good_gfn).expect("valid guarded gamma elaborates");
    assert_eq!(g_rep.guarded_hoisted_count, 0);
    assert_eq!(g_rep.func.eval(&[0], &mut []).expect("gp=0 safe"), vec![0]);
    assert_eq!(g_rep.func.eval(&[5], &mut []).expect("gp=5 safe"), vec![20]);
}
