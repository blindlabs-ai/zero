//! Counterfactual soundness tests directly inside `firmware/zero` for:
//! 1. `ValueDomain::meet` returning lattice bottom (`empty()`) on contradictions.
//! 2. `aegraph` failing closed on non-empty domain contradictions instead of emitting `empty()`.
//! 3. `aegraph` store-to-load forwarding requiring disjoint `alias_group` proof.
//! 4. `aegraph` `FmaFuse` defaulting to `--fp-contract=strict` and gating on `tree-fma-bound`.

use zero::cli::fp_contract::{FpContractMode, set_scoped_fp_contract};
use zero::ir::{
    AxiomId, BufAccess, BufDecl, DangerSignal, ElemTy, Function, Op, ValueDomain,
};
use zero::opt::{analyze_function, optimize_function};

fn add_buf(f: &mut Function, id: u8, name: &str, access: BufAccess, ty: ElemTy, alias_group: u16) {
    f.bufs.push(BufDecl {
        id,
        name: name.to_owned(),
        access,
        elem_ty: ty,
        lanes: 1,
        static_len: Some(16),
        domain: ty.natural_domain(),
        pre_init: true,
        alias_group,
    });
}

#[test]
fn law1_value_domain_meet_contradiction_returns_bottom() {
    let lo_side = ValueDomain::range(0, 10);
    let hi_side = ValueDomain::range(20, 30);
    let disjoint = lo_side.meet(hi_side);
    assert!(disjoint.is_empty());
    assert_ne!(disjoint, lo_side);

    let even = ValueDomain::congruent(0, 100, 2, 0);
    let odd = ValueDomain::congruent(0, 100, 2, 1);
    let parity_bot = even.meet(odd);
    assert!(parity_bot.is_empty());
    assert_ne!(parity_bot, even);

    let overlap = ValueDomain::range(0, 25).meet(ValueDomain::range(10, 30));
    assert_eq!(overlap, ValueDomain::range(10, 25));
    assert_ne!(overlap, disjoint);
}

#[test]
fn law2_aegraph_domain_contradiction_fails_closed_never_emits_empty() {
    let build = |conflict: bool| -> Function {
        let mut f = Function::new("aegraph_dom_contra");
        let root = f.root_region;
        let x = f.add_region_arg(root, ElemTy::I64, Some(ValueDomain::range(0, 100)));
        let c1 = f.push_node(root, ElemTy::I64, Op::ConstInt(1));
        let a = f.push_node(root, ElemTy::I64, Op::Add(x, c1));
        let b = f.push_node(root, ElemTy::I64, Op::Add(x, c1));
        f.nodes[a].domain_hint = Some(ValueDomain::range(0, 10));
        f.nodes[b].domain_hint = Some(if conflict {
            ValueDomain::range(50, 60)
        } else {
            ValueDomain::range(5, 20)
        });
        let s = f.push_node(root, ElemTy::I64, Op::Add(a, b));
        f.regions[root].results.push(s);
        f.return_tys.push(ElemTy::I64);
        f
    };

    let f_ok = build(false);
    let fix_ok = analyze_function(&f_ok).expect("consistent fixpoint");
    let ok_res = optimize_function(&f_ok, &fix_ok);
    assert!(ok_res.is_ok(), "consistent meet must succeed: {ok_res:?}");

    let f_bad = build(false);
    let mut fix_bad = analyze_function(&f_bad).expect("conflicting fixpoint");
    let root = f_bad.root_region;
    let a_id = f_bad.regions[root].nodes[1];
    let b_id = f_bad.regions[root].nodes[2];
    fix_bad.node_domains.insert(a_id, ValueDomain::range(1, 10));
    fix_bad.node_domains.insert(b_id, ValueDomain::range(50, 60));
    if let Some(inv) = fix_bad.witness.regions.get_mut(&root) {
        inv.exit_state.values.insert(a_id, ValueDomain::range(1, 10));
        inv.exit_state.values.insert(b_id, ValueDomain::range(50, 60));
    }
    let bad_res = optimize_function(&f_bad, &fix_bad);
    assert_ne!(ok_res.is_ok(), bad_res.is_ok());
    assert!(
        matches!(
            bad_res,
            Err(DangerSignal::MalformedBinary { ref detail })
                if detail.contains("domain contradiction")
        ),
        "contradictory non-empty meet must fail closed, got: {bad_res:?}"
    );
}

#[test]
fn law3_aegraph_store_to_load_forwarding_requires_disjoint_alias_group() {
    let build = |alias_group_b: u16| -> Function {
        let mut f = Function::new("store_load_alias");
        add_buf(&mut f, 0, "a", BufAccess::MutNoAlias, ElemTy::I64, 0);
        add_buf(&mut f, 1, "b", BufAccess::MutNoAlias, ElemTy::I64, alias_group_b);
        let root = f.root_region;
        let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
        let idx = f.push_node(root, ElemTy::I64, Op::ConstInt(0));
        let val = f.add_region_arg(root, ElemTy::I64, Some(ValueDomain::range(0, 1000)));
        let st_b = f.push_node(
            root,
            ElemTy::MemToken,
            Op::Store {
                mem: mem0,
                buf: 1,
                idx,
                val,
            },
        );
        let ld_a = f.push_node(
            root,
            ElemTy::I64,
            Op::Load {
                mem: st_b,
                buf: 0,
                idx,
            },
        );
        f.regions[root].results.push(ld_a);
        f.regions[root].results.push(st_b);
        f.return_tys.extend_from_slice(&[ElemTy::I64, ElemTy::MemToken]);
        f
    };

    let f_alias = build(0);
    let fix_alias = analyze_function(&f_alias).expect("alias fixpoint");
    let opt_alias = optimize_function(&f_alias, &fix_alias).expect("alias opt");
    let alias_forwarded = opt_alias
        .trace
        .steps
        .iter()
        .any(|s| s.axiom == AxiomId::StoreForward);
    assert!(
        !alias_forwarded,
        "shared alias_group must block StoreForward across distinct buf IDs"
    );

    let f_disjoint = build(1);
    let fix_disjoint = analyze_function(&f_disjoint).expect("disjoint fixpoint");
    let opt_disjoint = optimize_function(&f_disjoint, &fix_disjoint).expect("disjoint opt");
    let disjoint_forwarded = opt_disjoint
        .trace
        .steps
        .iter()
        .any(|s| s.axiom == AxiomId::StoreForward);
    assert!(
        disjoint_forwarded,
        "disjoint alias_group must permit StoreForward"
    );
    assert_ne!(alias_forwarded, disjoint_forwarded);
}

#[test]
fn law3b_aegraph_intervening_may_alias_store_blocks_store_forward() {
    let build = |mid_alias_group: u16| -> Function {
        let mut f = Function::new("intervening_alias_store");
        add_buf(&mut f, 0, "a", BufAccess::MutNoAlias, ElemTy::I64, 0);
        add_buf(&mut f, 1, "mid", BufAccess::MutNoAlias, ElemTy::I64, mid_alias_group);
        add_buf(&mut f, 2, "c", BufAccess::MutNoAlias, ElemTy::I64, 2);
        let root = f.root_region;
        let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
        let idx = f.push_node(root, ElemTy::I64, Op::ConstInt(0));
        let v1 = f.add_region_arg(root, ElemTy::I64, Some(ValueDomain::range(1, 50)));
        let v2 = f.add_region_arg(root, ElemTy::I64, Some(ValueDomain::range(51, 100)));
        let st_mid = f.push_node(
            root,
            ElemTy::MemToken,
            Op::Store {
                mem: mem0,
                buf: 1,
                idx,
                val: v1,
            },
        );
        let st_c = f.push_node(
            root,
            ElemTy::MemToken,
            Op::Store {
                mem: st_mid,
                buf: 2,
                idx,
                val: v2,
            },
        );
        // Load buf 0 at st_c: st_c (group 2) is disjoint from buf 0 (group 0),
        // but st_mid (buf 1) sits between mem0 and st_c.
        let ld_a = f.push_node(
            root,
            ElemTy::I64,
            Op::Load {
                mem: st_c,
                buf: 0,
                idx,
            },
        );
        f.regions[root].results.push(ld_a);
        f.regions[root].results.push(st_c);
        f.return_tys.extend_from_slice(&[ElemTy::I64, ElemTy::MemToken]);
        f
    };

    // mid shares alias_group 0 with buf 0 -> st_c can step back to st_mid (not past st_mid),
    // so load(buf 0) MUST NOT reach mem0.
    let f_alias = build(0);
    let opt_alias = optimize_function(&f_alias, &analyze_function(&f_alias).expect("fix")).expect("opt");
    let alias_reaches_mem0 = opt_alias.func.nodes.iter().any(|n| {
        matches!(n.op, Op::Load { mem, buf: 0, .. } if matches!(opt_alias.func.nodes[mem].op, Op::MemInit))
    });
    assert!(
        !alias_reaches_mem0,
        "intervening may-alias store must prevent load(buf 0) from forwarding past it to MemInit"
    );

    // mid has disjoint alias_group 1 -> load(buf 0) can forward past both st_c and st_mid to MemInit.
    let f_disjoint = build(1);
    let opt_disjoint =
        optimize_function(&f_disjoint, &analyze_function(&f_disjoint).expect("fix")).expect("opt");
    let disjoint_reaches_mem0 = opt_disjoint.func.nodes.iter().any(|n| {
        matches!(n.op, Op::Load { mem, buf: 0, .. } if matches!(opt_disjoint.func.nodes[mem].op, Op::MemInit))
    });
    assert!(
        disjoint_reaches_mem0,
        "disjoint intervening stores must permit load(buf 0) to forward to MemInit"
    );
    assert_ne!(alias_reaches_mem0, disjoint_reaches_mem0);
}

#[test]
fn law4_aegraph_fma_fuse_defaults_strict_and_gates_on_tree_fma_bound() {
    let mut f = Function::new("fma_gate_kernel");
    add_buf(&mut f, 0, "a", BufAccess::ReadOnly, ElemTy::F32, 0);
    add_buf(&mut f, 1, "b", BufAccess::ReadOnly, ElemTy::F32, 1);
    let root = f.root_region;
    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let idx = f.push_node(root, ElemTy::I64, Op::ConstInt(0));
    let acc = f.add_region_arg(root, ElemTy::F32, None);
    let la = f.push_node(root, ElemTy::F32, Op::Load { mem: mem0, buf: 0, idx });
    let lb = f.push_node(root, ElemTy::F32, Op::Load { mem: mem0, buf: 1, idx });
    let prod = f.push_node(root, ElemTy::F32, Op::Mul(la, lb));
    let sum = f.push_node(root, ElemTy::F32, Op::Add(prod, acc));
    f.regions[root].results.push(sum);
    f.return_tys.push(ElemTy::F32);

    let fix = analyze_function(&f).expect("fma fixpoint");

    let strict_opt = optimize_function(&f, &fix).expect("strict opt");
    let strict_fmas = strict_opt
        .func
        .nodes
        .iter()
        .filter(|n| matches!(n.op, Op::Fma(..)))
        .count();
    let strict_steps = strict_opt
        .trace
        .steps
        .iter()
        .filter(|s| s.axiom == AxiomId::FmaFuse)
        .count();
    assert_eq!(strict_fmas, 0, "strict default must emit 0 Op::Fma");
    assert_eq!(strict_steps, 0, "strict default must emit 0 FmaFuse steps");

    let _guard = set_scoped_fp_contract(FpContractMode::TreeFmaBound);
    let bound_opt = optimize_function(&f, &fix).expect("tree-fma-bound opt");
    let bound_fmas = bound_opt
        .func
        .nodes
        .iter()
        .filter(|n| matches!(n.op, Op::Fma(..)))
        .count();
    let bound_steps = bound_opt
        .trace
        .steps
        .iter()
        .filter(|s| s.axiom == AxiomId::FmaFuse)
        .count();
    assert!(bound_fmas > 0, "tree-fma-bound must fuse Op::Fma");
    assert!(bound_steps > 0, "tree-fma-bound must record FmaFuse step");
    assert_ne!(strict_fmas, bound_fmas);
}
