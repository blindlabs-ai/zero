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

use zero::cli::icf_cli::verify_icf_bytes;
use zero::fe::agda::{AgdaCheckOptions, lower_agda_file_to_rvsdg};
use zero::ir::{CmpKind, ElemTy, Function, NodeId, Op, ValueDomain};
use zero::opt::egraph::{
    CubicalEGraphConfig, builtin_cubical_laws, optimize_function_with_agda_file,
    optimize_function_with_cubical_egraph,
};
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
