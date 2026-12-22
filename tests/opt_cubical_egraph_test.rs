// Copyright 2026 BlindLabs
//! `[ADM]` Rust Laws for `zero::opt::egraph`:
//! 1. Built-in Cubical E-Graph optimizes complex scalar+bitwise+shift+cmp+select
//!    RVSDG functions (`cost_after < cost_before`, `converged == true`, DAG CSE sharing).
//! 2. SplitMix64 256-vector differential equivalence across extreme 64-bit boundaries.
//! 3. Live Z3 `QF_BV` equivalence check across ARM64, Apple Metal 4, and Wasm32
//!    via `certify_rvsdg_all_targets` + `ZICF0001` verification.
//! 4. Counterfactual rule knockout (`&[]` vs `builtin_cubical_laws()`) and
//!    `agda/ZeroBeyondDagFlywheel.agda` ingestion (`agdaUnoptPoly` cost `16 -> 6`).

use std::path::PathBuf;

use zero::asm::{compile_x86_64_object, select_function};
use zero::cli::icf_cli::verify_icf_bytes;
use zero::fe::agda::{AgdaCheckOptions, lower_agda_file_to_rvsdg};
use zero::ir::{
    ArchProfile, CmpKind, ElemTy, Function, NodeId, Op, RegionKind, RvsdgModule, ValueDomain,
};
use zero::opt::egraph::{
    CubicalEGraphConfig, builtin_cubical_laws, optimize_function_with_agda_file,
    optimize_function_with_cubical_egraph, optimize_regions_with_cubical_egraph, rvsdg_dag_cost,
};
use zero::opt::{prove_and_optimize, prove_and_optimize_with_cubical, run_commutator_audit};
use zero::tcb::verify_all;
use zero::tv::universal_compiler::{certify_rvsdg_all_targets, eval_rvsdg_scalar_i64};

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn push_i64(f: &mut Function, op: Op) -> NodeId {
    let r = f.root_region;
    f.push_node(r, ElemTy::I64, op)
}

fn push_bool(f: &mut Function, op: Op) -> NodeId {
    let r = f.root_region;
    f.push_node(r, ElemTy::Bool, op)
}

fn finish_fn(mut f: Function, res: NodeId) -> Function {
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    f.set_results(r, vec![res]);
    f.validate().expect("constructed RVSDG must validate");
    f
}

/// Builds:
///   t = a ^ b                         (shared common subexpression!)
///   p = (a * 3) + (b * 3)             (factors to (a + b) * 3)
///   s = (p * 4) + ((b * 8) + ((a - a) ^ 0))
///   z = (t ^ t) | (t & t)             (reduces to t)
///   c = Cmp(Eq, a, b)
///   q = Select(c, s + z, s + z)       (collapses to s + z)
///   out = q + (t * 2)                 (shares t with z!)
fn build_complex_scalar_bitwise_select_fn() -> Function {
    let mut f = Function::new("complex_cubical");
    let a = f.add_param("a", ElemTy::I64, ValueDomain::top());
    let b = f.add_param("b", ElemTy::I64, ValueDomain::top());
    let c0 = push_i64(&mut f, Op::ConstInt(0));
    let c2 = push_i64(&mut f, Op::ConstInt(2));
    let c3 = push_i64(&mut f, Op::ConstInt(3));
    let c4 = push_i64(&mut f, Op::ConstInt(4));
    let c8 = push_i64(&mut f, Op::ConstInt(8));

    let t = push_i64(&mut f, Op::BitXor(a, b));
    let a3 = push_i64(&mut f, Op::Mul(a, c3));
    let b3 = push_i64(&mut f, Op::Mul(b, c3));
    let p = push_i64(&mut f, Op::Add(a3, b3));
    let p4 = push_i64(&mut f, Op::Mul(p, c4));
    let b8 = push_i64(&mut f, Op::Mul(b, c8));
    let aa = push_i64(&mut f, Op::Sub(a, a));
    let aa0 = push_i64(&mut f, Op::BitXor(aa, c0));
    let b8z = push_i64(&mut f, Op::Add(b8, aa0));
    let s = push_i64(&mut f, Op::Add(p4, b8z));

    let tt_xor = push_i64(&mut f, Op::BitXor(t, t));
    let tt_and = push_i64(&mut f, Op::BitAnd(t, t));
    let z = push_i64(&mut f, Op::BitOr(tt_xor, tt_and));

    let sz = push_i64(&mut f, Op::Add(s, z));
    let cmp = push_bool(&mut f, Op::Cmp(CmpKind::Eq, a, b));
    let q = push_i64(
        &mut f,
        Op::Select {
            cond: cmp,
            t_val: sz,
            f_val: sz,
        },
    );
    let t2 = push_i64(&mut f, Op::Mul(t, c2));
    let out = push_i64(&mut f, Op::Add(q, t2));
    finish_fn(f, out)
}

/// Builds a shared-DAG expression where `t` is referenced twice:
///   t = (a ^ b) + (a | b)
///   out = (t * 4) + (t * 8)
fn build_shared_cse_dag_fn() -> Function {
    let mut f = Function::new("shared_cse_dag");
    let a = f.add_param("a", ElemTy::I64, ValueDomain::top());
    let b = f.add_param("b", ElemTy::I64, ValueDomain::top());
    let c4 = push_i64(&mut f, Op::ConstInt(4));
    let c8 = push_i64(&mut f, Op::ConstInt(8));

    let x = push_i64(&mut f, Op::BitXor(a, b));
    let o = push_i64(&mut f, Op::BitOr(a, b));
    let t = push_i64(&mut f, Op::Add(x, o));
    let t4 = push_i64(&mut f, Op::Mul(t, c4));
    let t8 = push_i64(&mut f, Op::Mul(t, c8));
    let out = push_i64(&mut f, Op::Add(t4, t8));
    finish_fn(f, out)
}

/// Builds a function exercising `Cmp` + `Select` + `Shl` + `Ushr` + bitwise + wrapping math.
fn build_cmp_select_shift_fn(kind: CmpKind) -> Function {
    let mut f = Function::new("cmp_select_shift");
    let a = f.add_param("a", ElemTy::I64, ValueDomain::top());
    let b = f.add_param("b", ElemTy::I64, ValueDomain::top());
    let c0 = push_i64(&mut f, Op::ConstInt(0));
    let c1 = push_i64(&mut f, Op::ConstInt(1));
    let c2 = push_i64(&mut f, Op::ConstInt(2));
    let c3 = push_i64(&mut f, Op::ConstInt(3));
    let c4 = push_i64(&mut f, Op::ConstInt(4));
    let c7 = push_i64(&mut f, Op::ConstInt(7));

    let a_shl = push_i64(&mut f, Op::Shl(a, c3));
    let b_ushr = push_i64(&mut f, Op::Ushr(b, c2));
    let masked = push_i64(&mut f, Op::BitAnd(b_ushr, b_ushr));
    let branch_t = push_i64(&mut f, Op::Add(a_shl, masked));
    let branch_f_m = push_i64(&mut f, Op::Mul(b, c4));
    let branch_f_z = push_i64(&mut f, Op::Mul(a, c0));
    let branch_f = push_i64(&mut f, Op::Add(branch_f_m, branch_f_z));
    let branch_f1 = push_i64(&mut f, Op::Mul(branch_f, c1));

    let cond = push_bool(&mut f, Op::Cmp(kind, a, b));
    let picked = push_i64(
        &mut f,
        Op::Select {
            cond,
            t_val: branch_t,
            f_val: branch_f1,
        },
    );
    let fold_part = push_i64(&mut f, Op::Add(c7, c2));
    let extra = push_i64(&mut f, Op::Sub(fold_part, c7));
    let out = push_i64(&mut f, Op::Add(picked, extra));
    finish_fn(f, out)
}

/// Builds a pure-constant folding stress test in exact `Z/2^64Z` wrapping semantics.
fn build_wrapping_const_fold_fn() -> Function {
    let mut f = Function::new("wrapping_const_fold");
    let a = f.add_param("a", ElemTy::I64, ValueDomain::top());
    let b = f.add_param("b", ElemTy::I64, ValueDomain::top());

    let cmax = push_i64(&mut f, Op::ConstInt(u64::MAX as i64));
    let c1 = push_i64(&mut f, Op::ConstInt(1));
    let c0 = push_i64(&mut f, Op::ConstInt(0));
    let cimin = push_i64(&mut f, Op::ConstInt(i64::MIN));
    let cimax = push_i64(&mut f, Op::ConstInt(i64::MAX));
    let c63 = push_i64(&mut f, Op::ConstInt(63));

    // (u64::MAX + 1) == 0
    let wrap_zero = push_i64(&mut f, Op::Add(cmax, c1));
    // (i64::MAX + 1) == i64::MIN
    let wrap_min = push_i64(&mut f, Op::Add(cimax, c1));
    // (1 << 63) == i64::MIN
    let shl_sign = push_i64(&mut f, Op::Shl(c1, c63));
    // Cmp(Ult, 0, u64::MAX) == 1
    let ult_true = push_bool(&mut f, Op::Cmp(CmpKind::Ult, c0, cmax));
    // Cmp(Lt, 0, u64::MAX) == 0 (signed: 0 < -1 is false)
    let slt_false = push_bool(&mut f, Op::Cmp(CmpKind::Lt, c0, cmax));

    let same_min = push_bool(&mut f, Op::Cmp(CmpKind::Eq, wrap_min, cimin));
    let sel_a = push_i64(
        &mut f,
        Op::Select {
            cond: ult_true,
            t_val: a,
            f_val: b,
        },
    );
    let sel_b = push_i64(
        &mut f,
        Op::Select {
            cond: slt_false,
            t_val: a,
            f_val: b,
        },
    );
    let sel_s = push_i64(
        &mut f,
        Op::Select {
            cond: same_min,
            t_val: shl_sign,
            f_val: c0,
        },
    );
    let sum1 = push_i64(&mut f, Op::Add(sel_a, sel_b));
    let sum2 = push_i64(&mut f, Op::Add(sum1, wrap_zero));
    let out = push_i64(&mut f, Op::BitXor(sum2, sel_s));
    finish_fn(f, out)
}

/// Builds a `Select` soundness probe with raw non-boolean condition `a` and `a ^ 1`.
/// At `a = 2`, both `a != 0` and `(a ^ 1) = 3 != 0` select `t_val`; an unsound
/// `Select(c ^ 1, t, f) -> Select(c, f, t)` rewrite would break on `a = 2`.
fn build_select_truthy_non_one_fn() -> Function {
    let mut f = Function::new("select_truthy_non_one");
    let a = f.add_param("a", ElemTy::I64, ValueDomain::top());
    let b = f.add_param("b", ElemTy::I64, ValueDomain::top());
    let c1 = push_i64(&mut f, Op::ConstInt(1));
    let c0 = push_i64(&mut f, Op::ConstInt(0));
    let cond = push_i64(&mut f, Op::BitXor(a, c1));
    let t_val = push_i64(&mut f, Op::Add(b, c1));
    let f_val = push_i64(&mut f, Op::Add(a, c0));
    let picked = push_i64(
        &mut f,
        Op::Select {
            cond,
            t_val,
            f_val,
        },
    );
    let same_cmp = push_bool(&mut f, Op::Cmp(CmpKind::Ne, a, b));
    let sel_ne = push_i64(
        &mut f,
        Op::Select {
            cond: same_cmp,
            t_val: picked,
            f_val: b,
        },
    );
    finish_fn(f, sel_ne)
}

#[test]
fn cubical_egraph_optimizes_scalar_bitwise_select_and_preserves_cse() {
    let func = build_complex_scalar_bitwise_select_fn();
    let laws = builtin_cubical_laws();
    let cfg = CubicalEGraphConfig {
        max_iters: 16,
        max_enodes: 4096,
        fold_constants: true,
    };

    let (opt_fn, rec) =
        optimize_function_with_cubical_egraph(&func, &laws, &cfg).expect("cubical optimize");
    assert!(
        rec.converged,
        "expected fixed-point convergence, got iters={} enodes={}",
        rec.iterations, rec.enodes
    );
    assert!(
        rec.cost_after < rec.cost_before,
        "expected strict cost drop: before={} after={}",
        rec.cost_before,
        rec.cost_after
    );
    assert!(
        rec.nodes_after < rec.nodes_before,
        "expected fewer RVSDG nodes: before={} after={}",
        rec.nodes_before,
        rec.nodes_after
    );

    // Ensure `a ^ b` is shared (emitted at most once via DAG CSE memoization).
    let xor_count = opt_fn.regions[opt_fn.root_region]
        .nodes
        .iter()
        .filter(|&&nid| matches!(opt_fn.nodes[nid].op, Op::BitXor(..)))
        .count();
    assert_eq!(
        xor_count, 1,
        "shared BitXor subexpression must be emitted once, got {xor_count}"
    );

    // Pure shared-CSE DAG check: `t = (a ^ b) + (a | b); (t * 4) + (t * 8)`.
    let cse_fn = build_shared_cse_dag_fn();
    let (cse_opt, cse_rec) =
        optimize_function_with_cubical_egraph(&cse_fn, &laws, &cfg).expect("cse optimize");
    assert!(cse_rec.converged);
    assert!(cse_rec.cost_after < cse_rec.cost_before);
    let cse_xors = cse_opt.regions[cse_opt.root_region]
        .nodes
        .iter()
        .filter(|&&nid| matches!(cse_opt.nodes[nid].op, Op::BitXor(..)))
        .count();
    let cse_ors = cse_opt.regions[cse_opt.root_region]
        .nodes
        .iter()
        .filter(|&&nid| matches!(cse_opt.nodes[nid].op, Op::BitOr(..)))
        .count();
    assert_eq!(cse_xors, 1, "shared BitXor must not be duplicated");
    assert_eq!(cse_ors, 1, "shared BitOr must not be duplicated");
}

#[test]
fn cubical_egraph_splitmix64_256_differential_equivalence() {
    let laws = builtin_cubical_laws();
    let cfg = CubicalEGraphConfig::default();

    let boundaries: [u64; 8] = [
        0,
        1,
        2,
        u64::MAX,
        i64::MIN as u64,
        i64::MAX as u64,
        1u64 << 32,
        (1u64 << 32) - 1,
    ];
    let mut vectors: Vec<[u64; 2]> = Vec::with_capacity(256);
    for &x in &boundaries {
        for &y in &boundaries {
            vectors.push([x, y]);
        }
    }
    let mut rng = SplitMix64::new(0xC0B1_CA1E_5A7E_0001);
    while vectors.len() < 256 {
        vectors.push([rng.next_u64(), rng.next_u64()]);
    }
    assert_eq!(vectors.len(), 256);

    let fns = [
        build_complex_scalar_bitwise_select_fn(),
        build_shared_cse_dag_fn(),
        build_cmp_select_shift_fn(CmpKind::Eq),
        build_cmp_select_shift_fn(CmpKind::Ne),
        build_cmp_select_shift_fn(CmpKind::Lt),
        build_cmp_select_shift_fn(CmpKind::Ult),
        build_wrapping_const_fold_fn(),
        build_select_truthy_non_one_fn(),
    ];

    for func in &fns {
        let (opt_fn, rec) =
            optimize_function_with_cubical_egraph(func, &laws, &cfg).expect("optimize");
        assert!(
            rec.cost_after <= rec.cost_before,
            "optimizer regressed cost on {}: {} -> {}",
            func.name,
            rec.cost_before,
            rec.cost_after
        );
        let mut saw_distinct = false;
        let first_v = eval_rvsdg_scalar_i64(func, &vectors[0]).expect("eval before[0]");
        for pair in &vectors {
            let before = eval_rvsdg_scalar_i64(func, pair).expect("eval before");
            let after = eval_rvsdg_scalar_i64(&opt_fn, pair).expect("eval after");
            assert_eq!(
                before, after,
                "divergence in {} on ({:#x}, {:#x}): before={:#x} after={:#x}",
                func.name, pair[0], pair[1], before, after
            );
            if before != first_v {
                saw_distinct = true;
            }
        }
        assert!(
            saw_distinct,
            "function {} produced constant output across all 256 vectors",
            func.name
        );
    }

    // Check constant folding actually eliminated the constant-only subtrees in wrapping_const_fold.
    let wrap_fn = build_wrapping_const_fold_fn();
    let (_, wrap_rec) =
        optimize_function_with_cubical_egraph(&wrap_fn, &laws, &cfg).expect("wrap opt");
    assert!(wrap_rec.constant_folds > 0);
    assert!(wrap_rec.cost_after < wrap_rec.cost_before);
}

#[test]
fn cubical_egraph_z3_all_targets_certified() {
    let func = build_complex_scalar_bitwise_select_fn();
    let laws = builtin_cubical_laws();
    let cfg = CubicalEGraphConfig::default();

    let (opt_fn, rec) =
        optimize_function_with_cubical_egraph(&func, &laws, &cfg).expect("cubical optimize");
    assert!(rec.converged);
    assert!(rec.cost_after < rec.cost_before);

    let src_tag = b"zero::opt::egraph::complex_cubical_v1";
    let bundle = certify_rvsdg_all_targets(&opt_fn, src_tag)
        .expect("Z3 QF_BV certification across ARM64, Metal 4, and Wasm32");
    assert!(verify_icf_bytes(&bundle.arm64_macho_bundled, Some(src_tag)).is_ok());
    assert!(verify_icf_bytes(&bundle.metal_zmtl_bundled, Some(src_tag)).is_ok());
    assert!(verify_icf_bytes(&bundle.wasm32_bundled, Some(src_tag)).is_ok());
}

#[test]
fn cubical_egraph_counterfactual_rule_knockout_and_agda_file() {
    let cfg = CubicalEGraphConfig::default();

    // Part A: Empty rule set vs builtin_cubical_laws on symbolic complex kernel.
    let complex_fn = build_complex_scalar_bitwise_select_fn();
    let (_, empty_rec) =
        optimize_function_with_cubical_egraph(&complex_fn, &[], &cfg).expect("empty optimize");
    let (_, laws_rec) =
        optimize_function_with_cubical_egraph(&complex_fn, &builtin_cubical_laws(), &cfg)
            .expect("laws optimize");
    assert_ne!(
        empty_rec.cost_after, laws_rec.cost_after,
        "counterfactual rule knockout failed: empty rules matched full Cubical rule basis"
    );
    assert!(
        laws_rec.cost_after < empty_rec.cost_after,
        "Cubical laws must strictly beat empty rule set: laws={} empty={}",
        laws_rec.cost_after,
        empty_rec.cost_after
    );

    // Part B: Ingest agda/ZeroBeyondDagFlywheel.agda and optimize agdaUnoptPoly (16 -> 6).
    let agda_file = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("agda")
        .join("ZeroBeyondDagFlywheel.agda");
    let opts = AgdaCheckOptions::default();
    let (module, _) =
        lower_agda_file_to_rvsdg(&agda_file, Some("agdaUnoptPoly"), &opts).expect("lower poly");
    let poly_fn = &module.functions[0];

    let (_, poly_empty_rec) =
        optimize_function_with_cubical_egraph(poly_fn, &[], &cfg).expect("poly empty");
    let (poly_opt, poly_rec) =
        optimize_function_with_agda_file(poly_fn, &agda_file, &cfg).expect("poly agda opt");

    assert!(poly_rec.converged, "Agda law saturation must converge");
    assert_eq!(poly_rec.cost_before, 16, "agdaUnoptPoly cost_before must be 16");
    assert_eq!(poly_rec.cost_after, 6, "agdaUnoptPoly cost_after must be 6");
    assert_ne!(
        poly_empty_rec.cost_after, poly_rec.cost_after,
        "counterfactual Agda law knockout failed on agdaUnoptPoly"
    );

    for (a, b) in [(0u64, 0u64), (3, 5), (11, 17), (u64::MAX, 42)] {
        let before = eval_rvsdg_scalar_i64(poly_fn, &[a, b]).expect("eval poly before");
        let after = eval_rvsdg_scalar_i64(&poly_opt, &[a, b]).expect("eval poly after");
        assert_eq!(before, after, "agdaUnoptPoly mismatch on ({a}, {b})");
    }
}

/// Builds a Theta-loop + Gamma-branch function with homogeneous `U64` and `I64`
/// distributive/associative `x*c + y*c` expressions and bitwise cancellations.
fn build_theta_gamma_cubical_fn(ty: ElemTy) -> Function {
    let mut f = Function::new("theta_gamma_cubical");
    let a = f.add_param("a", ty, ValueDomain::top());
    let b = f.add_param("b", ty, ValueDomain::top());
    let n_param = f.add_param("n", ElemTy::I64, ValueDomain::range(1, 16));
    let root = f.root_region;
    let c0_i64 = f.push_node(root, ElemTy::I64, Op::ConstInt(0));
    let c0_ty = f.push_node(root, ty, Op::ConstInt(0));

    let body = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let iv = f.add_region_arg(body, ElemTy::I64, Some(ValueDomain::range(0, 16)));
    let acc = f.add_region_arg(body, ty, None);
    let ba = f.add_region_arg(body, ty, None);
    let bb = f.add_region_arg(body, ty, None);
    let bn = f.add_region_arg(body, ElemTy::I64, Some(ValueDomain::range(1, 16)));

    let c1 = f.push_node(body, ElemTy::I64, Op::ConstInt(1));
    let c3 = f.push_node(body, ty, Op::ConstInt(3));
    let c4 = f.push_node(body, ty, Op::ConstInt(4));
    let c0_b = f.push_node(body, ty, Op::ConstInt(0));
    let c5_b = f.push_node(body, ty, Op::ConstInt(5));

    // Branch predicate: (iv & 1) != 0
    let mask = f.push_node(body, ElemTy::I64, Op::BitAnd(iv, c1));
    let pred = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ne, mask, c0_i64));

    let br_then = f.new_region(
        body,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let t_acc = f.add_region_arg(br_then, ty, None);
    let t_a = f.add_region_arg(br_then, ty, None);
    let t_b = f.add_region_arg(br_then, ty, None);
    let tc3 = f.push_node(br_then, ty, Op::ConstInt(3));
    let tc4 = f.push_node(br_then, ty, Op::ConstInt(4));
    let t_a3 = f.push_node(br_then, ty, Op::Mul(t_a, tc3));
    let t_b3 = f.push_node(br_then, ty, Op::Mul(t_b, tc3));
    let t_sum = f.push_node(br_then, ty, Op::Add(t_a3, t_b3));
    let t_scaled = f.push_node(br_then, ty, Op::Mul(t_sum, tc4));
    let t_cancel = f.push_node(br_then, ty, Op::BitXor(t_a, t_a));
    let t_or = f.push_node(br_then, ty, Op::BitOr(t_scaled, t_cancel));
    let t_out = f.push_node(br_then, ty, Op::Add(t_acc, t_or));
    f.set_results(br_then, vec![t_out]);

    let br_else = f.new_region(
        body,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let e_acc = f.add_region_arg(br_else, ty, None);
    let e_a = f.add_region_arg(br_else, ty, None);
    let e_b = f.add_region_arg(br_else, ty, None);
    let ec5 = f.push_node(br_else, ty, Op::ConstInt(5));
    let ec0 = f.push_node(br_else, ty, Op::ConstInt(0));
    let e_a5 = f.push_node(br_else, ty, Op::Mul(e_a, ec5));
    let e_b5 = f.push_node(br_else, ty, Op::Mul(e_b, ec5));
    let e_p = f.push_node(br_else, ty, Op::Add(e_a5, e_b5));
    let e_sub = f.push_node(br_else, ty, Op::Sub(e_a, e_a));
    let e_z = f.push_node(br_else, ty, Op::BitXor(e_sub, ec0));
    let e_tot = f.push_node(br_else, ty, Op::Add(e_p, e_z));
    let e_out = f.push_node(br_else, ty, Op::Add(e_acc, e_tot));
    f.set_results(br_else, vec![e_out]);

    let gamma = f.push_node(
        body,
        ty,
        Op::Gamma {
            pred,
            inputs: vec![acc, ba, bb],
            branches: vec![br_then, br_else],
            output_tys: vec![ty],
        },
    );
    let g_val = f.push_node(
        body,
        ty,
        Op::Project {
            owner: gamma,
            index: 0,
        },
    );

    // Body-level distributive + cancellation terms using outer/arg nodes
    let b_a3 = f.push_node(body, ty, Op::Mul(ba, c3));
    let b_b3 = f.push_node(body, ty, Op::Mul(bb, c3));
    let b_sum = f.push_node(body, ty, Op::Add(b_a3, b_b3));
    let b_sh = f.push_node(body, ty, Op::Mul(b_sum, c4));
    let b_xor = f.push_node(body, ty, Op::BitXor(bb, bb));
    let b_and = f.push_node(body, ty, Op::BitAnd(b_sh, b_sh));
    let b_mix = f.push_node(body, ty, Op::BitOr(b_and, b_xor));
    let b_a5 = f.push_node(body, ty, Op::Mul(ba, c5_b));
    let b_b5 = f.push_node(body, ty, Op::Mul(bb, c5_b));
    let b_d5 = f.push_node(body, ty, Op::Add(b_a5, b_b5));
    let b_id = f.push_node(body, ty, Op::BitXor(b_d5, c0_b));
    let b_step = f.push_node(body, ty, Op::Add(b_mix, b_id));
    let next_acc = f.push_node(body, ty, Op::Add(g_val, b_step));

    let next_iv = f.push_node(body, ElemTy::I64, Op::Add(iv, c1));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_iv, bn));
    f.set_results(body, vec![cont, next_iv, next_acc, ba, bb, bn]);

    let theta = f.push_node(
        root,
        ty,
        Op::Theta {
            inputs: vec![c0_i64, c0_ty, a, b, n_param],
            body,
            output_tys: vec![ElemTy::I64, ty, ty, ty, ElemTy::I64],
        },
    );
    let res = f.push_node(
        root,
        ty,
        Op::Project {
            owner: theta,
            index: 1,
        },
    );
    f.return_tys = vec![ty];
    f.set_results(root, vec![res]);
    f.validate().expect("theta_gamma_cubical must validate");
    f
}

fn total_region_arith_cost(func: &Function) -> u64 {
    func.nodes
        .iter()
        .map(|n| match n.op {
            Op::Add(..)
            | Op::Sub(..)
            | Op::BitXor(..)
            | Op::BitAnd(..)
            | Op::BitOr(..)
            | Op::Shl(..)
            | Op::Ushr(..)
            | Op::Cmp(..) => 1u64,
            Op::Select { .. } => 2u64,
            Op::Mul(..) => 3u64,
            _ => 0u64,
        })
        .sum()
}

fn verify_live_pipeline_cubical_ab(func: &Function, inputs: &[[i64; 3]]) {
    let arch = ArchProfile::X86_64Avx2;
    let opt_on = prove_and_optimize(func, arch).expect("prove_and_optimize (cubical ON)");
    let opt_off = prove_and_optimize_with_cubical(func, arch, false)
        .expect("prove_and_optimize_with_cubical (OFF)");

    let cost_on = total_region_arith_cost(&opt_on.optimized.func);
    let cost_off = total_region_arith_cost(&opt_off.optimized.func);
    assert!(
        cost_on < cost_off,
        "{}: cubical ON cost ({cost_on}) must be strictly less than OFF ({cost_off})",
        func.name
    );
    assert_ne!(
        opt_on.optimized.func.nodes, opt_off.optimized.func.nodes,
        "{}: IR must strictly differ between cubical ON and OFF",
        func.name
    );

    // Verify full TCB pipeline including frozen check_rewrites.
    let low = select_function(
        &opt_on.optimized.func,
        Some(&opt_on.post_fixpoint.witness),
        Some(&opt_on.reg_map),
        arch,
    )
    .expect("select_function");
    let obj = compile_x86_64_object(&low).expect("compile_x86_64_object");
    let in_mod = RvsdgModule::single(func.clone());
    let opt_mod = RvsdgModule::single(opt_on.optimized.func.clone());
    let proof = verify_all(
        &in_mod,
        &opt_mod,
        &opt_on.pre_fixpoint.witness,
        &opt_on.trace,
        &obj.witness,
    )
    .expect("tcb::verify_all must pass with cubical ON");
    assert!(
        proof.rewrite_steps_checked > 0,
        "{}: expected rewrite_steps_checked > 0, got 0",
        func.name
    );

    // SplitMix64 differential evaluation parity between ON, OFF, and input.
    let mut saw_distinct = false;
    let mut first_val: Option<i64> = None;
    for args in inputs {
        let mut b0 = Vec::new();
        let mut b1 = Vec::new();
        let mut b2 = Vec::new();
        let v_in = func.eval(args, &mut b0).expect("eval input")[0];
        let v_on = opt_on
            .optimized
            .func
            .eval(args, &mut b1)
            .expect("eval ON")[0];
        let v_off = opt_off
            .optimized
            .func
            .eval(args, &mut b2)
            .expect("eval OFF")[0];
        assert_eq!(v_on, v_off, "{}: ON vs OFF mismatch on {args:?}", func.name);
        assert_eq!(v_on, v_in, "{}: ON vs input mismatch on {args:?}", func.name);
        if let Some(fv) = first_val {
            if v_on != fv {
                saw_distinct = true;
            }
        } else {
            first_val = Some(v_on);
        }
    }
    assert!(saw_distinct, "{}: outputs were constant", func.name);
}

#[test]
fn live_pipeline_cubical_straight_line_and_theta_gamma_and_idempotence() {
    let mut rng = SplitMix64::new(0xC0B1_CA10_2026_0001);
    let mut inputs = Vec::with_capacity(64);
    for _ in 0..64 {
        let a = rng.next_u64() as i64;
        let b = rng.next_u64() as i64;
        let n = 1 + (rng.next_u64() % 12) as i64;
        inputs.push([a, b, n]);
    }

    // 1. Straight-line complex function via default prove_and_optimize.
    let sl = build_complex_scalar_bitwise_select_fn();
    let arch = ArchProfile::X86_64Avx2;
    let sl_on = prove_and_optimize(&sl, arch).expect("sl ON");
    let sl_off = prove_and_optimize_with_cubical(&sl, arch, false).expect("sl OFF");
    let sl_r_on = sl_on.optimized.func.regions[sl_on.optimized.func.root_region].results[0];
    let sl_r_off = sl_off.optimized.func.regions[sl_off.optimized.func.root_region].results[0];
    assert!(
        rvsdg_dag_cost(&sl_on.optimized.func, sl_r_on)
            < rvsdg_dag_cost(&sl_off.optimized.func, sl_r_off),
        "straight-line cubical ON must strictly reduce cost vs OFF"
    );
    assert_ne!(sl_on.optimized.func.nodes, sl_off.optimized.func.nodes);
    let sl_low = select_function(
        &sl_on.optimized.func,
        Some(&sl_on.post_fixpoint.witness),
        Some(&sl_on.reg_map),
        arch,
    )
    .expect("sl select_function");
    let sl_obj = compile_x86_64_object(&sl_low).expect("sl compile");
    let sl_proof = verify_all(
        &RvsdgModule::single(sl.clone()),
        &RvsdgModule::single(sl_on.optimized.func.clone()),
        &sl_on.pre_fixpoint.witness,
        &sl_on.trace,
        &sl_obj.witness,
    )
    .expect("sl verify_all");
    assert!(sl_proof.rewrite_steps_checked > 0);
    for args in &inputs {
        let pair = [args[0] as u64, args[1] as u64];
        let v_on = eval_rvsdg_scalar_i64(&sl_on.optimized.func, &pair).expect("eval sl ON");
        let v_off = eval_rvsdg_scalar_i64(&sl_off.optimized.func, &pair).expect("eval sl OFF");
        assert_eq!(v_on, v_off);
    }

    // 2. Theta-loop + Gamma-branch functions (both I64 and U64 carriers).
    let tg_i64 = build_theta_gamma_cubical_fn(ElemTy::I64);
    verify_live_pipeline_cubical_ab(&tg_i64, &inputs);
    let tg_u64 = build_theta_gamma_cubical_fn(ElemTy::U64);
    verify_live_pipeline_cubical_ab(&tg_u64, &inputs);

    // 3. Idempotence: re-running region pass performs 0 splices.
    let laws = builtin_cubical_laws();
    let cfg = CubicalEGraphConfig::default();
    let pass1 = optimize_regions_with_cubical_egraph(&tg_i64, &laws, &cfg).expect("pass1");
    assert!(pass1.changed);
    assert!(pass1.cost_after < pass1.cost_before);
    assert!(pass1.regions_rewritten >= 2);
    let pass2 = optimize_regions_with_cubical_egraph(&pass1.func, &laws, &cfg).expect("pass2");
    assert!(!pass2.changed, "region pass must be idempotent");
    assert!(pass2.trace.steps.is_empty(), "idempotent pass must emit 0 steps");
    assert_eq!(pass2.regions_rewritten, 0);

    // Verify U64 carrier preservation across rewritten nodes.
    let u64_p1 = optimize_regions_with_cubical_egraph(&tg_u64, &laws, &cfg).expect("u64 pass1");
    assert!(u64_p1.changed);
    for step in &u64_p1.trace.steps {
        assert_eq!(
            tg_u64.nodes[step.before_node].ty,
            u64_p1.func.nodes[step.after_node].ty
        );
        assert_eq!(u64_p1.func.nodes[step.after_node].ty, ElemTy::U64);
    }

    // 4. Commutator audit safety.
    let report = run_commutator_audit(0x5EED_CAFE_0438);
    assert_eq!(report.defect_count, 0, "commutator audit defects: {report:?}");
    assert!(report.pass, "commutator audit must pass: {report:?}");
}
