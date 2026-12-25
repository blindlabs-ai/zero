use std::collections::BTreeSet;
use std::time::Instant;

use zero::ir::BufAccess::{MutNoAlias as Mut, ReadOnly as Ro};
use zero::ir::CmpKind::{Eq, Le, Lt, Ne, Ult};
use zero::ir::ElemTy::{self, Bool as B, F32, I32, I64, U8, U16, U32, U64};
use zero::ir::{
    ArchProfile, AxiomId, DangerSignal, Function, HostOracle, NodeId, ObligationKind, Op, PhysReg,
    RegionId, RvsdgModule, ValueDomain,
};
use zero::opt::chordal_ra::allocate_registers;
use zero::opt::fixpoint::audit_fast::analyze_function_fast;
use zero::opt::{
    GUARDED_BAILOUT_HOST_TAG, VerificationRegime, analyze_function, count_divs_rems,
    prove_and_optimize, synthesize_guarded_bailout,
};
use zero::tcb::check_safety;

use crate::helpers::{Fb, assert_orig_opt_eval, count_ops, splitmix64};

const DEBUG_BOUND_MS: u128 = 5_000;
const AVX2: ArchProfile = ArchProfile::X86_64Avx2;

#[derive(Default)]
struct BailTracker(usize);

impl HostOracle for BailTracker {
    fn invoke(&mut self, op_tag: u16, _: &[i64], _: &mut [Vec<u8>]) -> i64 {
        if op_tag == GUARDED_BAILOUT_HOST_TAG {
            self.0 += 1;
            return 0xBA11_0001;
        }
        0
    }
}

fn check_with_tcb(func: &Function) -> Result<usize, DangerSignal> {
    let m = RvsdgModule::single(func.clone());
    check_safety(&m, &analyze_function(func)?.witness)
}

fn assert_parity_and_bail(raw: &Function, good: &[Vec<i64>], bad: &[Vec<i64>]) -> Function {
    assert!(check_with_tcb(raw).is_err(), "{} must fail raw", raw.name);
    let rep = synthesize_guarded_bailout(raw);
    assert!(rep.regime == VerificationRegime::GuardedSafeBailout && rep.guard_count >= 1);
    let guarded = rep.guarded_fn.expect("guarded_fn");
    assert!(check_with_tcb(&guarded).is_ok(), "{} guarded TCB", raw.name);

    let (mut prev, mut distinct) = (None::<Vec<i64>>, false);
    for inp in good {
        let g = guarded.eval(inp, &mut []).expect("guarded good eval");
        assert_eq!(g, raw.eval(inp, &mut []).expect("raw good eval"));
        distinct |= prev.as_ref().is_some_and(|p| p != &g);
        prev = Some(g);
    }
    assert!(distinct, "expected non-constant outputs for {}", raw.name);

    let mut tracker = BailTracker::default();
    for inp in bad {
        let before = tracker.0;
        let out = guarded.eval_with_host(inp, &mut [], &mut tracker).unwrap();
        assert!(tracker.0 == before + 1 && out.len() == raw.return_tys.len());
    }
    guarded
}

fn build_checked_binop_fn(name: String, ty: ElemTy, rhs_c: Option<i64>, is_mul: bool) -> Function {
    let mut b = Fb::new(name, &[ty]);
    let a = b.pt("a", ty);
    let rhs = match rhs_c {
        Some(c) => b.ci(ty, c),
        None => b.pt("b", ty),
    };
    let op = if is_mul {
        Op::Mul(a, rhs)
    } else {
        Op::Add(a, rhs)
    };
    let out = b.chk(ty, op);
    b.finish(vec![out])
}

fn bump_guard_const(func: &mut Function, target_val: i64, delta: i64) -> usize {
    let mut hits = 0usize;
    for node in &mut func.nodes {
        if let Op::ConstInt(v) = &mut node.op
            && *v == target_val
        {
            (*v, hits) = (v.wrapping_add(delta), hits + 1);
        }
    }
    hits
}

#[test]
fn law_unsigned_add_const_and_dynamic_parity_and_knockout() {
    let mut prng = 0xE1_A00D_51DE_0001u64;
    let cases = [
        (U8, 10i64, 246i64),
        (U16, 1000, 64536),
        (U32, 1_000_000, (u32::MAX as i64) - 999_999),
        (U64, 123_456, -123_456i64),
    ];
    for (ty, rhs_c, bad_a) in cases {
        let raw = build_checked_binop_fn(format!("uadd_const_{ty:?}"), ty, Some(rhs_c), false);
        let s1 = (splitmix64(&mut prng) % 100) as i64;
        let mut g = assert_parity_and_bail(&raw, &[vec![s1], vec![s1 + 17]], &[vec![bad_a]]);
        let max_lim = (ty.natural_domain().hi - i128::from(rhs_c)) as u64 as i64;
        assert!(bump_guard_const(&mut g, max_lim, 1) >= 1 && check_with_tcb(&g).is_err());
    }
    for ty in [U8, U16, U32, U64] {
        let raw = build_checked_binop_fn(format!("uadd_dyn_{ty:?}"), ty, None, false);
        let s1 = (splitmix64(&mut prng) % 50) as i64;
        let bad = (ty.natural_domain().hi as u64) as i64;
        assert_parity_and_bail(&raw, &[vec![s1, 3], vec![s1 + 7, 9]], &[vec![bad, 1]]);
    }
}

#[test]
fn law_mul_const_and_dynamic_parity_and_knockout() {
    let mut prng = 0xE2_9117_CAFE_0002u64;
    let s1 = ((splitmix64(&mut prng) % 200) as i64) - 100;
    let good = [vec![s1], vec![s1 + 31]];

    let raw_pos = build_checked_binop_fn("mul_const_I32_7".into(), I32, Some(7), true);
    let bp = [
        vec![i64::from(i32::MAX / 7 + 1)],
        vec![i64::from(i32::MIN / 7 - 1)],
    ];
    let mut gp = assert_parity_and_bail(&raw_pos, &good, &bp);
    let lim = i64::from(i32::MAX / 7);
    assert!(bump_guard_const(&mut gp, lim, 1) >= 1 && check_with_tcb(&gp).is_err());

    let raw_neg = build_checked_binop_fn("mul_const_I32_-5".into(), I32, Some(-5), true);
    assert_parity_and_bail(&raw_neg, &good, &[vec![i64::from(i32::MAX / -5 - 1)]]);

    let raw_u = build_checked_binop_fn("mul_const_U32_9".into(), U32, Some(9), true);
    let bu = [vec![i64::from(u32::MAX / 9 + 1)]];
    assert_parity_and_bail(&raw_u, &[vec![12], vec![45]], &bu);

    let raw_di = build_checked_binop_fn("mul_dyn_I32".into(), I32, None, true);
    let gdi = [vec![0, i64::from(i32::MAX)], vec![-40_000, 30_000]];
    let mut g_di = assert_parity_and_bail(&raw_di, &gdi, &[vec![100_000, 100_000]]);
    assert!(bump_guard_const(&mut g_di, 46340, 1) >= 1 && check_with_tcb(&g_di).is_err());

    let raw_du = build_checked_binop_fn("mul_dyn_U32".into(), U32, None, true);
    let gdu = [vec![0, i64::from(u32::MAX)], vec![65_535, 65_535]];
    let mut g_du = assert_parity_and_bail(&raw_du, &gdu, &[vec![70_000, 70_000]]);
    assert!(bump_guard_const(&mut g_du, 65535, 1) >= 1 && check_with_tcb(&g_du).is_err());
}

#[test]
fn law_eq_passthrough_uadd_parity_and_bail() {
    let mut b = Fb::new("eq_passthrough_uadd", &[U64]);
    let (a, bb, mem) = (b.pt("a", U64), b.pt("b", U64), b.mem0());
    let sum = b.chk(U64, Op::Add(a, bb));
    let ovf = b.cmp(Ult, sum, a);
    let no_ovf = b.cmp_c(Eq, ovf, 0);
    let ok = ObligationKind::IntegerOverflow {
        signed: false,
        bits: 64,
    };
    b.sa(mem, no_ovf, ok);
    let f = b.finish(vec![sum]);
    let good = [vec![100, 200], vec![555, 777]];
    assert_parity_and_bail(&f, &good, &[vec![u64::MAX as i64, 1]]);
}

#[test]
fn law_theta_loop_invariant_arg_parity_and_bail() {
    let mut b = Fb::new("theta_loop_inv_arg", &[U64]);
    let (n, d, mem, c0) = (b.pr("n", U64, 1, 8), b.pt("d", U64), b.mem0(), b.ci(U64, 0));
    let out = b.theta(&[mem, c0, n, d, c0], |b, a| {
        let q = b.u(Op::Div(a[1], a[3]));
        let (next_acc, (ni, cont)) = (b.u(Op::Add(a[4], q)), b.step(a[1], a[2]));
        vec![cont, a[0], ni, a[2], a[3], next_acc]
    });
    let f = b.finish(vec![out[4]]);
    assert_parity_and_bail(&f, &[vec![5, 2], vec![6, 3]], &[vec![5, 0]]);
}

#[test]
fn law_multiple_of_power_of_2_mir() {
    let mut b = Fb::new("multiple_of_power_of_2_mir", &[B]);
    let (v, p) = (b.pt("v", U64), b.pt("p", U32));
    let (m2, c0, c64, c1) = (b.mem0(), b.ci(U64, 0), b.ci(U32, 64), b.ci(U64, 1));
    let c4 = b.cmp(Ne, v, c0);
    let m5 = b.sa(m2, c4, ObligationKind::ExplicitAssert);
    let c7 = b.cmp(Ult, p, c64);
    let m8 = b.sa(m5, c7, ObligationKind::ExplicitAssert);
    let c10 = b.cmp(Ult, p, c64);
    let m11 = b.sa(m8, c10, ObligationKind::ShiftBounds { width: 64 });
    let sh = b.u(Op::Shl(c1, p));
    let (sub, lt) = (b.chk(U64, Op::Sub(sh, c1)), b.cmp(Ult, sh, c1));
    let eq = b.cmp_c(Eq, lt, 0);
    let ok = ObligationKind::IntegerOverflow {
        signed: true,
        bits: 64,
    };
    b.sa(m11, eq, ok);
    let masked = b.u(Op::BitAnd(v, sub));
    let out = b.cmp(Eq, masked, c0);
    let f = b.finish(vec![out]);
    let bad = [vec![0, 4], vec![16, 64]];
    assert_parity_and_bail(&f, &[vec![16, 4], vec![17, 4]], &bad);
}

#[test]
fn law_gamma_diamond_and_total_shift() {
    let mut b = Fb::new("gamma_diamond_and_total_shift", &[U32]);
    let (flag, x, s, mem) = (b.pt("flag", B), b.pt("x", U32), b.pt("s", U32), b.mem0());
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        let c1 = b.ci(U32, 1);
        vec![b.chk(U32, Op::Add(a[0], c1))]
    };
    let gp = b.gamma(flag, &[x], &[U32], |b, _| vec![b.ci(U32, 7)], f1);
    let c2 = b.ci(U32, 2);
    let sh = b.op(U32, Op::Shl(gp[0], s));
    let cond = b.cmp_c(Ult, sh, 100);
    b.sa(mem, cond, ObligationKind::ExplicitAssert);
    let out = b.chk(U32, Op::Add(sh, c2));
    let bad = [vec![1, 50, 2], vec![0, 5, 5], vec![1, u32::MAX as i64, 0]];
    assert_parity_and_bail(&b.finish(vec![out]), &[vec![0, 50, 2], vec![1, 5, 3]], &bad);
}

fn build_byte_cmp_ct_128_ir() -> Function {
    let mut b = Fb::new("byte_cmp_ct_128", &[]);
    let dom = ValueDomain::range(0, 255);
    let b0 = b.buf_np("lhs", Ro, U8, Some(128));
    let b1 = b.buf_np("rhs", Ro, U8, Some(128));
    let b2 = b.buf_np("out", Mut, U8, Some(128));
    for bid in [b0, b1, b2] {
        b.buf_dom(bid, 128, dom);
    }
    let (mut mem, c1, c0) = (b.mem0(), b.ci(U8, 1), b.ci(U8, 0));
    for k in 0..128i64 {
        let idx = b.ci(U64, k);
        let (x, y) = (b.ld(U8, mem, b0, idx), b.ld(U8, mem, b1, idx));
        let diff = b.op(U8, Op::BitXor(x, y));
        let cmp = b.cmp(Ult, diff, c1);
        let s = b.sel(U8, cmp, c1, c0);
        mem = b.st(mem, b2, idx, s);
    }
    b.finish(Vec::new())
}

fn build_sgemm_f32_ir(m: usize, n: usize, k: usize, unfused: bool) -> Function {
    let mut b = Fb::new(format!("sgemm_f32_{m}x{n}x{k}"), &[]);
    let b_a = b.buf_np("a", Ro, F32, Some(m * k));
    let b_b = b.buf_np("b", Ro, F32, Some(k * n));
    let b_c = b.buf_np("c", Mut, F32, Some(m * n));
    let (mem0, i0) = (b.mem0(), b.ci(U64, 0));
    let (cm, cn, ck) = (
        b.ci(U64, m as i64),
        b.ci(U64, n as i64),
        b.ci(U64, k as i64),
    );
    b.theta(&[mem0, i0, cm, cn, ck], |b, ia| {
        let j0 = b.ci(U64, 0);
        let j_out = b.theta(&[ia[0], j0, ia[1], ia[3], ia[4]], |b, ja| {
            let (k0, acc0) = (b.ci(U64, 0), b.op(F32, Op::ConstF32(0)));
            let k_out = b.theta(&[ja[0], k0, acc0, ja[2], ja[1], ja[3], ja[4]], |b, ka| {
                let (ar, br) = (b.u(Op::Mul(ka[3], ka[6])), b.u(Op::Mul(ka[1], ka[5])));
                let (ai, bi) = (b.u(Op::Add(ar, ka[1])), b.u(Op::Add(br, ka[4])));
                let (av, bv) = (b.ld(F32, ka[0], b_a, ai), b.ld(F32, ka[0], b_b, bi));
                let next_acc = if unfused {
                    let pr = b.op(F32, Op::Mul(av, bv));
                    b.op(F32, Op::Add(ka[2], pr))
                } else {
                    b.op(F32, Op::Fma(av, bv, ka[2]))
                };
                let (nk, kc) = b.step(ka[1], ka[6]);
                vec![kc, ka[0], nk, next_acc, ka[3], ka[4], ka[5], ka[6]]
            });
            let cr = b.u(Op::Mul(ja[2], ja[3]));
            let ci = b.u(Op::Add(cr, ja[1]));
            let (cst, (nj, jc)) = (b.st(k_out[0], b_c, ci, k_out[2]), b.step(ja[1], ja[3]));
            vec![jc, cst, nj, ja[2], ja[3], ja[4]]
        });
        let (ni, ic) = b.step(ia[1], ia[2]);
        vec![ic, j_out[0], ni, ia[2], ia[3], ia[4]]
    });
    b.finish(Vec::new())
}

#[test]
fn u64_high_bit_safety_and_fail_closed_barrett_mersenne() {
    let mut b_ok = Fb::new("u64_high_add_ok", &[U64]);
    let (hi_base, ten) = (b_ok.ci(U64, (u64::MAX - 10) as i64), b_ok.ci(U64, 10));
    let sum = b_ok.chk(U64, Op::Add(hi_base, ten));
    let ok_b = prove_and_optimize(&b_ok.finish(vec![sum]), AVX2).expect("u64 high add ok");
    assert_eq!(
        ok_b.pre_fixpoint.node_domains[&sum].is_const(),
        Some(i128::from(u64::MAX))
    );
    assert_eq!(ok_b.optimized.func.eval(&[], &mut []).unwrap(), vec![-1]);

    let mut b_ovf = Fb::new("u64_max_add_overflow", &[U64]);
    let (umax, one) = (b_ovf.ci(U64, u64::MAX as i64), b_ovf.ci(U64, 1));
    let bad_sum = b_ovf.chk(U64, Op::Add(umax, one));
    let e1 = analyze_function(&b_ovf.finish(vec![bad_sum])).unwrap_err();
    assert_eq!(e1, DangerSignal::FaultOverflow { node: bad_sum });

    let mut b_mul = Fb::new("u64_max_mul_overflow", &[U64]);
    let (lo, hi) = (i128::from(u64::MAX - 5), i128::from(u64::MAX));
    let (ua, ub) = (b_mul.pr("a", U64, lo, hi), b_mul.pr("b", U64, lo, hi));
    let bad_mul = b_mul.chk(U64, Op::Mul(ua, ub));
    let e2 = analyze_function(&b_mul.finish(vec![bad_mul])).unwrap_err();
    assert_eq!(e2, DangerSignal::FaultOverflow { node: bad_mul });

    let mut b_bar = Fb::new("u64_barrett_fail_closed", &[U64]);
    let (x, seven) = (b_bar.pr("x", U64, 0, hi), b_bar.ci(U64, 7));
    let q = b_bar.u(Op::Div(x, seven));
    let bb = prove_and_optimize(&b_bar.finish(vec![q]), AVX2).expect("barrett fail-closed");
    let no_bar = count_ops(&bb.optimized.func, |o| matches!(o, Op::BarrettDiv { .. })) == 0;
    assert!(count_divs_rems(&bb.optimized.func) == 1 && no_bar);

    let mut b_fold = Fb::new("u64_high_const_fold", &[U64]);
    let hi_c = b_fold.ci(U64, (1u64 << 63) as i64);
    let folded = b_fold.add_c(hi_c, 5);
    let fb = prove_and_optimize(&b_fold.finish(vec![folded]), AVX2).expect("u64 fold");
    assert_eq!(
        fb.optimized.func.eval(&[], &mut []).unwrap(),
        vec![((1u64 << 63) + 5) as i64]
    );
}

#[test]
fn constant_armed_select_short_circuit_and_byte_cmp_ct_128_zero_spills() {
    let mut b = Fb::new("select_const_256", &[U8]);
    let (x, c0, c1) = (b.pr("x", U8, 0, 255), b.ci(U8, 0), b.ci(U8, 1));
    let (mut sels, mut acc) = (Vec::with_capacity(256), c0);
    for lane in 0..256i64 {
        let mask = b.ci(U8, lane & 0xff);
        let xr = b.op(U8, Op::BitXor(x, mask));
        let cmp = b.cmp(Ult, xr, c1);
        let s = b.sel(U8, cmp, c1, c0);
        sels.push(s);
        acc = b.op(U8, Op::BitOr(acc, s));
    }
    let root = b.r;
    let f = b.finish(vec![acc]);
    let t0 = Instant::now();
    let fix = analyze_function(&f).expect("select_const_256 fixpoint");
    assert!(t0.elapsed().as_millis() < 200);
    let ev = &fix.witness.regions[&root].exit_state.values;
    assert!(
        sels.iter()
            .all(|id| ev.get(id).copied() == Some(ValueDomain::range(0, 1)))
    );

    let ct = build_byte_cmp_ct_128_ir();
    let t_fix = Instant::now();
    let _ = analyze_function(&ct).expect("byte_cmp_ct_128 fixpoint");
    assert!(t_fix.elapsed().as_millis() < 250);
    let rm = prove_and_optimize(&ct, AVX2)
        .expect("byte_cmp_ct_128 opt")
        .reg_map;
    assert!(rm.spills == 0 && rm.hot_spills == 0 && rm.stack_slots.is_empty());
}

#[test]
fn sgemm_f32_64x64x64_fuses_fma_and_mul_pow2_with_zero_spills() {
    let fma_b = prove_and_optimize(&build_sgemm_f32_ir(64, 64, 64, false), AVX2).unwrap();
    let rm1 = &fma_b.reg_map;
    assert!(rm1.spills == 0 && rm1.hot_spills == 0 && rm1.stack_slots.is_empty());
    assert!(count_ops(&fma_b.optimized.func, |o| matches!(o, Op::Shl(..))) > 0);

    // Default `--fp-contract=strict`: FAdd(FMul) MUST NOT fuse into Op::Fma.
    let strict_b = prove_and_optimize(&build_sgemm_f32_ir(64, 64, 64, true), AVX2).unwrap();
    assert!(
        !strict_b
            .trace
            .steps
            .iter()
            .any(|s| s.axiom == AxiomId::FmaFuse)
    );
    assert_eq!(count_ops(&strict_b.optimized.func, |o| matches!(o, Op::Fma(..))), 0);

    // Explicit `--fp-contract=tree-fma-bound`: FmaFuse enabled with zero spills.
    let _fp_guard = zero::cli::fp_contract::set_scoped_fp_contract(
        zero::cli::fp_contract::FpContractMode::TreeFmaBound,
    );
    let fused_b = prove_and_optimize(&build_sgemm_f32_ir(64, 64, 64, true), AVX2).unwrap();
    let rm2 = &fused_b.reg_map;
    assert!(rm2.spills == 0 && rm2.hot_spills == 0 && rm2.stack_slots.is_empty());
    assert!(
        fused_b
            .trace
            .steps
            .iter()
            .any(|s| s.axiom == AxiomId::FmaFuse)
    );
    let of = &fused_b.optimized.func;
    assert!(count_ops(of, |o| matches!(o, Op::Fma(..))) > 0);
    assert!(count_ops(of, |o| matches!(o, Op::Shl(..))) > 0);

    let small = build_sgemm_f32_ir(2, 2, 2, true);
    let small_b = prove_and_optimize(&small, AVX2).expect("small sgemm");
    let a_bits: Vec<_> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .map(|v| i64::from(v.to_bits()))
        .collect();
    let b_bits: Vec<_> = [5.0f32, 6.0, 7.0, 8.0]
        .iter()
        .map(|v| i64::from(v.to_bits()))
        .collect();
    assert_orig_opt_eval(&small, &small_b, &[], &[a_bits, b_bits, vec![0i64; 4]]);
}

fn build_dbm_gamma_level(
    b: &mut Fb,
    depth: usize,
    carried: &[NodeId],
    sel_n: NodeId,
) -> Vec<NodeId> {
    let (pred, n) = (b.cmp_c(Lt, sel_n, (depth + 10) as i64), carried.len());
    let inputs = [carried, &[sel_n]].concat();
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        if depth > 1 {
            build_dbm_gamma_level(b, depth - 1, &a[..n], a[n])
        } else {
            a[..n].to_vec()
        }
    };
    b.gamma(pred, &inputs, &vec![I64; n], |_, a| a[..n].to_vec(), f1)
}

fn build_nested_gamma_dbm_chain(
    depth: usize,
    indep: usize,
    constrain: bool,
    with_assert: bool,
) -> (Function, RegionId, NodeId, NodeId) {
    let nm = if constrain {
        "nested_gamma_dbm_con"
    } else {
        "nested_gamma_dbm_unc"
    };
    let mut b = Fb::new(nm, &[I64]);
    let vars: Vec<_> = (0..indep)
        .map(|i| b.pr(format!("v{i}"), I64, 0, 1_000_000))
        .collect();
    let (a, bb) = (b.pr("a", I64, 0, 1_000_000), b.pr("b", I64, 0, 1_000_000));
    let sel_p = b.pr("sel", I64, 0, 1_000);
    let (mem0, c0, c3) = (b.mem0(), b.ci(I64, 0), b.ci(I64, 3));
    let diff_ab = b.i(Op::Sub(a, bb));
    let pred = if constrain {
        b.cmp(Le, diff_ab, c3)
    } else {
        b.cmp_c(Lt, sel_p, 500)
    };
    let total = indep + 2;
    let outer_in = [vars.as_slice(), &[a, bb, sel_p, c3, diff_ab, mem0]].concat();
    let (mut outer_br1, mut a_out, mut b_out) = (0, 0, 0);
    let f0 = |b: &mut Fb, _: &[NodeId]| (0..total).map(|_| b.ci(I64, 0)).collect();
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        outer_br1 = b.r;
        let outs = build_dbm_gamma_level(b, depth, &a[..total], a[total]);
        (a_out, b_out) = (outs[indep], outs[indep + 1]);
        if with_assert {
            let bp3 = b.i(Op::Add(b_out, a[total + 1]));
            let ok = b.cmp(Le, a_out, bp3);
            b.sa(a[total + 3], ok, ObligationKind::ExplicitAssert);
        }
        outs
    };
    let gp = b.gamma(pred, &outer_in, &vec![I64; total], f0, f1);
    let sum = gp.into_iter().fold(c0, |acc, p| b.i(Op::Add(acc, p)));
    (b.finish(vec![sum]), outer_br1, a_out, b_out)
}

#[test]
fn law_nested_gamma_dbm_pack_sparsity_and_counterfactual() {
    let (depth, indep) = (28usize, 28usize);
    let (f_con, br1_con_id, a_con, b_con) = build_nested_gamma_dbm_chain(depth, indep, true, true);
    let (f_unc_a, _, _, _) = build_nested_gamma_dbm_chain(depth, indep, false, true);
    let (f_unc_p, br1_unc_id, a_unc, b_unc) =
        build_nested_gamma_dbm_chain(depth, indep, false, false);

    let t0 = Instant::now();
    let res_con = analyze_function_fast(&f_con).expect("constrained 28-deep Gamma");
    let con_ms = t0.elapsed().as_millis();
    let t1 = Instant::now();
    let res_unc_a = analyze_function_fast(&f_unc_a);
    let unc_ms = t1.elapsed().as_millis();
    let res_unc_p = analyze_function_fast(&f_unc_p).expect("unconstrained plain");

    let obs = &res_con.witness.obligations;
    assert!(
        obs.iter()
            .any(|ob| matches!(ob.kind, ObligationKind::ExplicitAssert))
    );
    assert!(matches!(
        res_unc_a,
        Err(DangerSignal::TcbRefinementFailure { .. })
    ));
    let br1_con = &res_con.witness.regions[&br1_con_id].exit_state;
    let br1_unc = &res_unc_p.witness.regions[&br1_unc_id].exit_state;
    let rel_con = br1_con.dbm.diff_bound(a_con, b_con);
    assert!(rel_con == Some(3) && rel_con != br1_unc.dbm.diff_bound(a_unc, b_unc));
    assert!(br1_con.dbm.max_pack_size() <= 4 && br1_con.dbm.pack_count() >= indep);
    assert!(con_ms < DEBUG_BOUND_MS && unc_ms < DEBUG_BOUND_MS);
}

fn build_ra_gamma_level(
    b: &mut Fb,
    depth: usize,
    cur: NodeId,
    step: NodeId,
    defs: &mut Vec<NodeId>,
) -> NodeId {
    let pred = b.cmp_c(Lt, cur, (depth + 4) as i64);
    let f0 = |b: &mut Fb, a: &[NodeId]| vec![b.i(Op::Add(a[0], a[1]))];
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        let m0 = b.i(Op::Add(a[0], a[1]));
        let m1 = b.i(Op::BitXor(m0, a[0]));
        let out = if depth > 1 {
            build_ra_gamma_level(b, depth - 1, m1, a[1], defs)
        } else {
            let t2 = b.i(Op::Add(m1, m0));
            let t3 = b.i(Op::BitXor(t2, a[0]));
            let u0 = b.i(Op::Add(t3, t2));
            let u1 = b.i(Op::Add(u0, m1));
            defs.extend_from_slice(&[m0, m1, t2, t3]);
            b.i(Op::Add(u1, m0))
        };
        vec![out]
    };
    b.gamma(pred, &[cur, step], &[I64], f0, f1)[0]
}

fn build_nested_gamma_ra_chain(
    depth: usize,
    k_live: usize,
    keep: bool,
) -> (Function, Vec<NodeId>, Vec<NodeId>) {
    let nm = if keep {
        "ra_live_across"
    } else {
        "ra_zero_live"
    };
    let mut b = Fb::new(nm, &[I64]);
    let live: Vec<_> = (0..k_live).map(|i| b.pt(format!("x{i}"), I64)).collect();
    let c1 = b.ci(I64, 1);
    let seed = if keep {
        b.ci(I64, 7)
    } else {
        live[1..]
            .iter()
            .fold(live[0], |s, &p| b.i(Op::BitXor(s, p)))
    };
    let mut defs = Vec::new();
    let gout = build_ra_gamma_level(&mut b, depth, seed, c1, &mut defs);
    let ret = if keep {
        live.iter().fold(gout, |acc, &p| b.i(Op::Add(acc, p)))
    } else {
        gout
    };
    (b.finish(vec![ret]), live, defs)
}

#[test]
fn law_nested_gamma_chordal_ra_live_across_and_counterfactual() {
    let (depth, k_live) = (32usize, 6usize);
    let (live_fn, live_params, inner_defs) = build_nested_gamma_ra_chain(depth, k_live, true);
    let (dead_fn, _, _) = build_nested_gamma_ra_chain(depth, k_live, false);

    let t0 = Instant::now();
    let lm = allocate_registers(&live_fn, AVX2).expect("live-across RA");
    let live_ms = t0.elapsed().as_millis();
    let t1 = Instant::now();
    let dm = allocate_registers(&dead_fn, AVX2).expect("zero-live RA");
    let dead_ms = t1.elapsed().as_millis();

    assert!(lm.spills == 0 && lm.hot_spills == 0 && dm.spills == 0 && dm.hot_spills == 0);
    let lrs: BTreeSet<PhysReg> = live_params.iter().map(|n| lm.assignments[n]).collect();
    let irs: BTreeSet<PhysReg> = inner_defs.iter().map(|n| lm.assignments[n]).collect();
    assert!(lrs.len() == k_live && irs.len() == 4 && lrs.is_disjoint(&irs));
    assert!(lm.peak_gprs > dm.peak_gprs && live_ms < DEBUG_BOUND_MS && dead_ms < DEBUG_BOUND_MS);
}
