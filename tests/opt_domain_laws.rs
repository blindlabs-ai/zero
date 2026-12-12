#![forbid(unsafe_code)]

#[path = "common/rng.rs"]
mod rng;

#[path = "opt_domain/helpers.rs"]
mod helpers;

#[path = "opt_domain/commutator_narrow.rs"]
mod commutator_narrow;
#[path = "opt_domain/knockouts_part1.rs"]
mod knockouts_part1;
#[path = "opt_domain/knockouts_part2.rs"]
mod knockouts_part2;
#[path = "opt_domain/monoid_vec.rs"]
mod monoid_vec;
#[path = "opt_domain/precision_monoid.rs"]
mod precision_monoid;
#[path = "opt_domain/soma_hot_split.rs"]
mod soma_hot_split;
#[path = "opt_domain/spill_pressure.rs"]
mod spill_pressure;
#[path = "opt_domain/triregime_conv.rs"]
mod triregime_conv;

use std::collections::BTreeSet;

use helpers::Fb;
use zero::ir::BufAccess::ReadOnly as Ro;
use zero::ir::CmpKind::{Eq, Gt, Lt, Ult};
use zero::ir::ElemTy::{Bool as B, I64, MemToken as M, U8, U64};
use zero::ir::{
    ArchProfile, DANGER_CALLER_LOOP, DANGER_OVERLAP, DANGER_REGIME1_FAIL, DANGER_SPILL,
    DangerSignal, Function, HostOracle, IrVariantId, Op, RvsdgModule, SccCallContext, ValueDomain,
    function_structural_hash,
};
use zero::opt::{
    GUARDED_BAILOUT_HOST_TAG, IrCandidate, batch_lift_0d_to_1d, compute_static_danger_flags,
    generate_ir_frontier, synthesize_guarded_bailout,
};
use zero::tcb::{check_rewrites, check_safety};

const AVX2: ArchProfile = ArchProfile::X86_64Avx2;

#[derive(Default)]
struct BailOracle {
    bails: usize,
    other_calls: usize,
}

impl HostOracle for BailOracle {
    fn invoke(&mut self, op_tag: u16, _args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        if op_tag == GUARDED_BAILOUT_HOST_TAG {
            self.bails += 1;
            return 0xBA11_0001;
        }
        self.other_calls += 1;
        0x77
    }
}

fn assert_frontier_sound(base: &Function, cands: &[IrCandidate]) {
    assert!(!cands.is_empty() && cands.len() <= 4);
    let mut seen = BTreeSet::new();
    for (idx, cand) in cands.iter().enumerate() {
        if idx > 0 {
            assert!(cands[idx - 1].variant < cand.variant);
        }
        assert!(seen.insert(cand.structural_hash));
        let opt_fn = &cand.result.optimized.func;
        assert!(opt_fn.validate().is_ok());
        assert_eq!(cand.structural_hash, function_structural_hash(opt_fn));
        assert!(check_safety(&RvsdgModule::single(opt_fn.clone()), &cand.result.witness).is_ok());
        if cand.variant == IrVariantId::Direct {
            assert_eq!(cand.multi_version_delta_bytes_est, 0);
        } else {
            assert!(cand.multi_version_delta_bytes_est > 0);
        }
        let trace_base = match cand.variant {
            IrVariantId::BatchLifted => batch_lift_0d_to_1d(base).expect("batch lift base"),
            IrVariantId::GuardedBailout => synthesize_guarded_bailout(base)
                .guarded_fn
                .expect("guarded base"),
            IrVariantId::Direct | IrVariantId::HotPathSplit | IrVariantId::StripMined => {
                base.clone()
            }
        };
        assert!(
            check_rewrites(
                &RvsdgModule::single(trace_base),
                &RvsdgModule::single(opt_fn.clone()),
                &cand.result.pre_fixpoint.witness,
                &cand.result.trace,
            )
            .is_ok(),
            "check_rewrites failed for {:?}",
            cand.variant
        );
    }
}

fn build_cold_mix_fn() -> Function {
    let mut b = Fb::new("cold_mix", &[I64]);
    let (x, y) = (b.pt("x", I64), b.pt("y", I64));
    let sum = b.i(Op::Add(x, y));
    let c3 = b.ci(I64, 3);
    let mul = b.i(Op::Mul(x, c3));
    let out = b.i(Op::BitXor(sum, mul));
    b.finish(vec![out])
}

fn build_div_fn() -> Function {
    let mut b = Fb::new("div_by_param", &[I64]);
    let d = b.pt("d", I64);
    let c100 = b.ci(I64, 100);
    let q = b.i(Op::Div(c100, d));
    b.finish(vec![q])
}

fn build_high_pressure_scalar_fn() -> Function {
    let mut b = Fb::new("high_pressure_scalar", &[I64]);
    let x = b.pt("x", I64);
    let mut vals = Vec::new();
    for k in 1..=16i64 {
        vals.push(b.add_c(x, k));
    }
    let mut acc = vals[0];
    for &v in &vals[1..] {
        acc = b.i(Op::BitXor(acc, v));
    }
    b.finish(vec![acc])
}

fn build_0d_fixed_tile_fn() -> Function {
    let mut b = Fb::new("tile_0d_dot", &[I64]);
    let buf = b.buf_np("xs", Ro, I64, Some(4));
    let k = b.pr("k", I64, -1_000, 1_000);
    let (mem0, c0, c2) = (b.mem0(), b.ci(I64, 0), b.ci(I64, 2));
    let v0 = b.ld(I64, mem0, buf, c0);
    let v2 = b.ld(I64, mem0, buf, c2);
    let s = b.i(Op::Add(v0, v2));
    let out = b.i(Op::Add(s, k));
    b.finish(vec![out])
}

fn build_counted_slice_theta_fn() -> Function {
    let mut b = Fb::new("cyclic_slice_acc_frontier", &[I64]);
    let bid = b.buf_np("xs", Ro, I64, None);
    b.buf_dom(bid, 0, ValueDomain::range(-100_000, 100_000));
    b.buf_ag(bid, 0);
    let n = b.pr("n", I64, 0, 1_000_000);
    let (mem0, len) = (b.mem0(), b.i(Op::SliceLen(bid)));
    let lim = b.i(Op::Min(n, len));
    let gd = b.cmp_c(Gt, lim, 0);
    let f0 = |b: &mut Fb, a: &[usize]| vec![a[0], b.ci(I64, 0)];
    let f1 = |b: &mut Fb, a: &[usize]| {
        let (i0, a0) = (b.ci(I64, 0), b.ci(I64, 0));
        let tp = b.theta(&[a[0], i0, a0, a[1]], |b, ta| {
            let (c1, c3) = (b.ci(I64, 1), b.ci(I64, 3));
            let xv = b.ld(I64, ta[0], bid, ta[1]);
            let m3 = b.i(Op::Mul(xv, c3));
            let p1 = b.i(Op::Add(m3, c1));
            let na = b.i(Op::Add(ta[2], p1));
            let (ni, ct) = b.step(ta[1], ta[3]);
            vec![ct, ta[0], ni, na, ta[3]]
        });
        vec![tp[0], tp[2]]
    };
    let gp = b.gamma(gd, &[mem0, lim], &[M, I64], f0, f1);
    b.finish(vec![gp[1]])
}

fn build_hot_cold_loop_fn() -> Function {
    let mut b = Fb::new("hot_cold_frontier_scan", &[U8]);
    let (buf, n) = (b.buf_ro("bytes", U8, None), b.pr("n", U64, 0, 4096));
    let (mem0, len, c0_u, c0_8) = (b.mem0(), b.slen(buf), b.ci(U64, 0), b.ci(U8, 0));
    let (p1, p2) = (b.cmp(Ult, c0_u, n), b.cmp(Ult, c0_u, len));
    let init_p = b.b(Op::BitAnd(p1, p2));
    let f0 = |_: &mut Fb, a: &[usize]| vec![a[0], a[2]];
    let f1 = |b: &mut Fb, a: &[usize]| {
        let th = b.theta(a, |b, ta| {
            let ld = b.ld_bc(U8, ta[0], buf, ta[1], len);
            let (nacc, ni) = (b.op(U8, Op::BitOr(ta[2], ld)), b.add_c(ta[1], 1));
            let ccond = b.cmp_c(Eq, ld, 0xFF);
            let hf = |b: &mut Fb, ha: &[usize]| vec![b.ci(B, 1), ha[0], ha[1]];
            let cf = |b: &mut Fb, ca: &[usize]| {
                vec![b.ci(B, 0), b.he(M, ca[0], 0x0202, vec![ca[2]]), ca[1]]
            };
            let ig = b.gamma(ccond, &[ta[0], nacc, ta[1]], &[B, M, U8], hf, cf);
            let (cn, cl) = (b.cmp(Ult, ni, ta[3]), b.cmp(Ult, ni, len));
            let bc = b.b(Op::BitAnd(cn, cl));
            vec![b.b(Op::BitAnd(ig[0], bc)), ig[1], ni, ig[2], ta[3]]
        });
        vec![th[0], th[2]]
    };
    let gp = b.gamma(init_p, &[mem0, c0_u, c0_8, n], &[M, U8], f0, f1);
    b.finish(vec![gp[1]])
}

fn build_opaque_oob_loop_fn() -> Function {
    let mut b = Fb::new("opaque_theta_oob_frontier", &[I64]);
    let buf = b.buf_np("xs", Ro, I64, None);
    let n = b.pt("n", I64);
    let (mem0, c0) = (b.mem0(), b.ci(I64, 0));
    let tp = b.theta(&[mem0, c0, n, c0], |b, ta| {
        let val = b.ld(I64, ta[0], buf, ta[1]);
        let na = b.i(Op::Add(ta[3], val));
        let c1 = b.ci(I64, 1);
        let ni = b.i(Op::Add(ta[1], c1));
        let cont = b.cmp(Lt, ni, ta[2]);
        vec![cont, ta[0], ni, ta[2], na]
    });
    b.finish(vec![tp[3]])
}

#[test]
fn law_v040_a_landauer_cold_gate_emits_direct_only() {
    let cold = build_cold_mix_fn();
    let ctx = SccCallContext::default_zipf();
    assert_eq!(compute_static_danger_flags(&cold, &ctx), 0);

    let cands = generate_ir_frontier(&cold, &ctx, AVX2).expect("cold frontier");
    assert_eq!(cands.len(), 1);
    assert_eq!(cands[0].variant, IrVariantId::Direct);
    assert_eq!(cands[0].multi_version_delta_bytes_est, 0);
    assert_eq!(cands[0].danger_flags, 0);
    assert_frontier_sound(&cold, &cands);

    let o1 = cands[0]
        .result
        .optimized
        .func
        .eval(&[7, 11], &mut [])
        .unwrap();
    let o2 = cands[0]
        .result
        .optimized
        .func
        .eval(&[13, 5], &mut [])
        .unwrap();
    assert_eq!(o1, cold.eval(&[7, 11], &mut []).unwrap());
    assert_eq!(o2, cold.eval(&[13, 5], &mut []).unwrap());
    assert_ne!(o1, o2);

    // Caller-refined cold division discharges Regime I and still hits the Landauer cold gate.
    let div_fn = build_div_fn();
    let div_ctx = SccCallContext {
        verified_arg_domains: vec![ValueDomain::range(1, 50)],
        ..SccCallContext::default_zipf()
    };
    assert_eq!(compute_static_danger_flags(&div_fn, &div_ctx), 0);
    let div_cands = generate_ir_frontier(&div_fn, &div_ctx, AVX2).expect("refined div frontier");
    assert_eq!(div_cands.len(), 1);
    assert_eq!(div_cands[0].variant, IrVariantId::Direct);
    assert_eq!(div_cands[0].multi_version_delta_bytes_est, 0);
    let mut contracted_div = div_fn.clone();
    contracted_div.params[0].domain = ValueDomain::range(1, 50);
    assert_frontier_sound(&contracted_div, &div_cands);
    assert_eq!(
        div_cands[0]
            .result
            .optimized
            .func
            .eval(&[5], &mut [])
            .unwrap(),
        vec![20]
    );

    // High-pressure scalar function trips DANGER_SPILL without panicking.
    let hp = build_high_pressure_scalar_fn();
    let hp_flags = compute_static_danger_flags(&hp, &ctx);
    assert_ne!(hp_flags & DANGER_SPILL, 0);
    let hp_cands = generate_ir_frontier(&hp, &ctx, AVX2).expect("high pressure frontier");
    assert_eq!(hp_cands[0].variant, IrVariantId::Direct);
    assert_ne!(hp_cands[0].danger_flags & DANGER_SPILL, 0);
    assert_frontier_sound(&hp, &hp_cands);
}

#[test]
fn law_v040_b_context_sensitivity_counterfactuals() {
    // 1. Same 0D kernel under caller_loop_depth == 0 vs caller_loop_depth == 1 -> BatchLifted counterfactual.
    let tile = build_0d_fixed_tile_fn();
    let ctx_d0 = SccCallContext::default_zipf();
    let ctx_d1 = SccCallContext {
        caller_loop_depth: 1,
        ..SccCallContext::default_zipf()
    };
    assert_eq!(compute_static_danger_flags(&tile, &ctx_d0), 0);
    let d1_flags = compute_static_danger_flags(&tile, &ctx_d1);
    assert_ne!(d1_flags & DANGER_CALLER_LOOP, 0);
    assert_ne!(d1_flags & DANGER_OVERLAP, 0);

    let f_d0 = generate_ir_frontier(&tile, &ctx_d0, AVX2).expect("0d depth 0");
    let f_d1 = generate_ir_frontier(&tile, &ctx_d1, AVX2).expect("0d depth 1");
    assert_frontier_sound(&tile, &f_d0);
    assert_frontier_sound(&tile, &f_d1);
    let v_d0: Vec<_> = f_d0.iter().map(|c| c.variant).collect();
    let v_d1: Vec<_> = f_d1.iter().map(|c| c.variant).collect();
    assert_eq!(v_d0, vec![IrVariantId::Direct]);
    assert_eq!(v_d1, vec![IrVariantId::Direct, IrVariantId::BatchLifted]);
    assert_ne!(v_d0, v_d1);
    assert_ne!(f_d0[0].structural_hash, f_d1[1].structural_hash);

    let batch_fn = &f_d1[1].result.optimized.func;
    let xs_all = vec![10, 20, 30, 40, 5, 6, 7, 8, 100, 1, 200, 2, -3, 9, 11, 4];
    let k_val = 17i64;
    let mut bufs = vec![xs_all, vec![0i64; 4]];
    let _ = batch_fn.eval(&[k_val, 4], &mut bufs).unwrap();
    for row in 0..4 {
        let slice = bufs[0][row * 4..(row + 1) * 4].to_vec();
        let expected = tile.eval(&[k_val], &mut [slice]).unwrap()[0];
        assert_eq!(bufs[1][row], expected);
    }

    // 2. Counted slice Theta under small-N vs large-N trip_dist -> StripMined counterfactual.
    let slice_theta = build_counted_slice_theta_fn();
    let small_ctx = SccCallContext {
        trip_dist: [(4, 700), (24, 300), (96, 0), (512, 0), (4096, 0)],
        ..SccCallContext::default_zipf()
    };
    let large_ctx = SccCallContext {
        trip_dist: [(4, 50), (24, 50), (96, 200), (512, 400), (4096, 300)],
        ..SccCallContext::default_zipf()
    };
    let small_f = generate_ir_frontier(&slice_theta, &small_ctx, AVX2).expect("small-N");
    let large_f = generate_ir_frontier(&slice_theta, &large_ctx, AVX2).expect("large-N");
    assert_frontier_sound(&slice_theta, &small_f);
    assert_frontier_sound(&slice_theta, &large_f);
    let vs_small: Vec<_> = small_f.iter().map(|c| c.variant).collect();
    let vs_large: Vec<_> = large_f.iter().map(|c| c.variant).collect();
    assert_eq!(vs_small, vec![IrVariantId::Direct]);
    assert_eq!(vs_large, vec![IrVariantId::Direct, IrVariantId::StripMined]);
    assert_ne!(vs_small, vs_large);
    let strip_fn = &large_f[1].result.optimized.func;
    for n in [0usize, 1, 7, 8, 9, 64, 65] {
        let xs: Vec<i64> = (0..n).map(|k| (k as i64) * 5 - 3).collect();
        assert_eq!(
            strip_fn.eval(&[n as i64], &mut [xs.clone()]).unwrap(),
            slice_theta.eval(&[n as i64], &mut [xs]).unwrap()
        );
    }
    let neon_large = generate_ir_frontier(&slice_theta, &large_ctx, ArchProfile::Aarch64Neon)
        .expect("neon large-N");
    assert!(
        neon_large
            .iter()
            .any(|c| c.variant == IrVariantId::StripMined)
    );
    assert_frontier_sound(&slice_theta, &neon_large);

    // 3. PureHotPathColdExit emits both [Direct, HotPathSplit] cleanly separated.
    let hot_cold = build_hot_cold_loop_fn();
    let hc_cands = generate_ir_frontier(&hot_cold, &ctx_d0, AVX2).expect("hot cold frontier");
    assert_frontier_sound(&hot_cold, &hc_cands);
    let vs_hc: Vec<_> = hc_cands.iter().map(|c| c.variant).collect();
    assert_eq!(vs_hc, vec![IrVariantId::Direct, IrVariantId::HotPathSplit]);
    assert_ne!(hc_cands[0].structural_hash, hc_cands[1].structural_hash);
    let mut b_hit = vec![1, 2, 0xFF, 4, 5, 6];
    let mut b_hit_copy = b_hit.clone();
    let mut b_miss = vec![1, 2, 4, 8, 16, 32];
    let mut b_miss_copy = b_miss.clone();
    let (mut o0, mut o1) = (BailOracle::default(), BailOracle::default());
    assert_eq!(
        hc_cands[0]
            .result
            .optimized
            .func
            .eval_with_host(&[6], std::slice::from_mut(&mut b_hit), &mut o0)
            .unwrap(),
        hc_cands[1]
            .result
            .optimized
            .func
            .eval_with_host(&[6], std::slice::from_mut(&mut b_hit_copy), &mut o1)
            .unwrap()
    );
    assert_eq!(o0.other_calls, 1);
    assert_eq!(o1.other_calls, 1);
    assert_eq!(
        hc_cands[0]
            .result
            .optimized
            .func
            .eval_with_host(&[6], std::slice::from_mut(&mut b_miss), &mut o0)
            .unwrap(),
        hc_cands[1]
            .result
            .optimized
            .func
            .eval_with_host(&[6], std::slice::from_mut(&mut b_miss_copy), &mut o1)
            .unwrap()
    );
    assert_eq!(o0.other_calls, 1);
    assert_eq!(o1.other_calls, 1);

    // 4. Regime I fail -> Regime II GuardedBailout, and Regime III fail-closed Err.
    let raw_div = build_div_fn();
    assert_ne!(
        compute_static_danger_flags(&raw_div, &ctx_d0) & DANGER_REGIME1_FAIL,
        0
    );
    let r2_cands = generate_ir_frontier(&raw_div, &ctx_d0, AVX2).expect("regime II bailout");
    assert_frontier_sound(&raw_div, &r2_cands);
    assert_eq!(r2_cands.len(), 1);
    assert_eq!(r2_cands[0].variant, IrVariantId::GuardedBailout);
    assert_ne!(r2_cands[0].danger_flags & DANGER_REGIME1_FAIL, 0);
    let gf = &r2_cands[0].result.optimized.func;
    assert_eq!(gf.eval(&[5], &mut []).unwrap(), vec![20]);
    assert_eq!(gf.eval(&[-4], &mut []).unwrap(), vec![-25]);
    let mut bail_oracle = BailOracle::default();
    assert!(gf.eval_with_host(&[0], &mut [], &mut bail_oracle).is_ok());
    assert_eq!(bail_oracle.bails, 1);

    let opaque = build_opaque_oob_loop_fn();
    let r3_err = generate_ir_frontier(&opaque, &ctx_d0, AVX2);
    assert!(matches!(r3_err, Err(DangerSignal::FaultOob { .. })));

    let bad_dist_ctx = SccCallContext {
        trip_dist: [(0, 500), (24, 500), (96, 0), (512, 0), (4096, 0)],
        ..SccCallContext::default_zipf()
    };
    assert!(matches!(
        generate_ir_frontier(&slice_theta, &bad_dist_ctx, AVX2),
        Err(DangerSignal::MalformedBinary { .. })
    ));
}

#[test]
fn law_v040_c_totality_tcb_soundness_and_buf_min_lens() {
    // 1. verified_buf_min_lens MUST NEVER overwrite BufDecl::static_len or drop BoundsCheck.
    let mut b = Fb::new("dyn_buf_min_len_guard", &[I64]);
    let bid = b.buf_ro("xs", I64, None);
    let idx = b.pr("idx", I64, 0, 15);
    let (mem0, len) = (b.mem0(), b.i(Op::SliceLen(bid)));
    let cond = b.cmp(Lt, idx, len);
    let f0 = |b: &mut Fb, _: &[usize]| vec![b.ci(I64, -1)];
    let f1 = |b: &mut Fb, a: &[usize]| {
        let chk = b.bc(I64, a[1], a[2]);
        let ld = b.ld(I64, a[0], bid, chk);
        let out = b.i(Op::Add(ld, a[2]));
        vec![out]
    };
    let gp = b.gamma(cond, &[mem0, idx, len], &[I64], f0, f1);
    let guarded_dyn = b.finish(vec![gp[0]]);

    let min_len_ctx = SccCallContext {
        verified_buf_min_lens: vec![Some(64)],
        ..SccCallContext::default_zipf()
    };
    let cands = generate_ir_frontier(&guarded_dyn, &min_len_ctx, AVX2).expect("dyn buf frontier");
    assert_frontier_sound(&guarded_dyn, &cands);
    let opt_dyn = &cands[0].result.optimized.func;
    assert_eq!(opt_dyn.bufs[0].static_len, None);
    let mut big_buf = vec![0i64; 100];
    big_buf[5] = 42;
    assert_eq!(opt_dyn.eval(&[5], &mut [big_buf]).unwrap(), vec![142]);
    let short_buf = vec![1, 2, 3];
    assert_eq!(opt_dyn.eval(&[5], &mut [short_buf]).unwrap(), vec![-1]);

    // Explicit BoundsCheck with verified_buf_min_lens=[Some(64)] must NOT be dropped/discharged.
    let mut b_bc = Fb::new("unguarded_dyn_bc", &[I64]);
    let bid_bc = b_bc.buf_ro("xs", I64, None);
    let idx_bc = b_bc.pr("idx", I64, 0, 7);
    let (mem_bc, len_bc) = (b_bc.mem0(), b_bc.i(Op::SliceLen(bid_bc)));
    let chk_bc = b_bc.bc(I64, idx_bc, len_bc);
    let ld_bc = b_bc.ld(I64, mem_bc, bid_bc, chk_bc);
    let raw_dyn_bc = b_bc.finish(vec![ld_bc]);
    assert!(matches!(
        generate_ir_frontier(&raw_dyn_bc, &min_len_ctx, AVX2),
        Err(DangerSignal::FaultOob { .. })
    ));

    // Unguarded dynamic load with verified_buf_min_lens=[Some(64)] MUST still fail Regime I -> GuardedBailout.
    let mut b2 = Fb::new("unguarded_dyn_load", &[I64]);
    let bid2 = b2.buf_ro("xs", I64, None);
    let idx2 = b2.pr("idx", I64, 0, 7);
    let mem2 = b2.mem0();
    let ld2 = b2.ld(I64, mem2, bid2, idx2);
    let raw_dyn = b2.finish(vec![ld2]);

    let dyn_bail = generate_ir_frontier(&raw_dyn, &min_len_ctx, AVX2).expect("dyn bailout");
    assert_frontier_sound(&raw_dyn, &dyn_bail);
    assert_eq!(dyn_bail[0].variant, IrVariantId::GuardedBailout);
    assert_eq!(dyn_bail[0].result.optimized.func.bufs[0].static_len, None);
    let mut oracle = BailOracle::default();
    assert!(
        dyn_bail[0]
            .result
            .optimized
            .func
            .eval_with_host(&[5], &mut [vec![1, 2, 3]], &mut oracle)
            .is_ok()
    );
    assert_eq!(oracle.bails, 1);

    // 2. verified_arg_domains narrows Function.params for TCB verification & fails closed on empty meet.
    let mut b3 = Fb::new("static_buf_param_refine", &[I64]);
    let bid3 = b3.buf_ro("xs", I64, Some(16));
    let idx3 = b3.pt("idx", I64);
    let (mem3, len3) = (b3.mem0(), b3.i(Op::SliceLen(bid3)));
    let chk3 = b3.bc(I64, idx3, len3);
    let ld3 = b3.ld(I64, mem3, bid3, chk3);
    let static_buf_fn = b3.finish(vec![ld3]);

    let refine_ctx = SccCallContext {
        verified_arg_domains: vec![ValueDomain::top(), ValueDomain::range(0, 15)],
        ..SccCallContext::default_zipf()
    };
    let refined = generate_ir_frontier(&static_buf_fn, &refine_ctx, AVX2).expect("refined direct");
    let mut contracted_static = static_buf_fn.clone();
    contracted_static.params[1].domain = ValueDomain::range(0, 15);
    assert_frontier_sound(&contracted_static, &refined);
    assert_eq!(refined.len(), 1);
    assert_eq!(refined[0].variant, IrVariantId::Direct);
    assert_eq!(
        refined[0].result.optimized.func.params[1].domain,
        ValueDomain::range(0, 15)
    );
    let mut arr16 = vec![0i64; 16];
    arr16[9] = 777;
    assert_eq!(
        refined[0]
            .result
            .optimized
            .func
            .eval(&[9], &mut [arr16])
            .unwrap(),
        vec![777]
    );

    // Conflicting domain meet must fail closed with DangerSignal::TcbRefinementFailure.
    let mut bounded = Function::new("bounded_u8_param");
    let _p = bounded.add_param("x", U8, ValueDomain::range(0, 10));
    bounded.return_tys = vec![U8];
    let rr = bounded.root_region;
    let arg0 = bounded.regions[rr].arguments[0];
    bounded.set_results(rr, vec![arg0]);

    let conflict_ctx = SccCallContext {
        verified_arg_domains: vec![ValueDomain::range(20, 30)],
        ..SccCallContext::default_zipf()
    };
    assert!(matches!(
        generate_ir_frontier(&bounded, &conflict_ctx, AVX2),
        Err(DangerSignal::TcbRefinementFailure { .. })
    ));

    let u8_overflow_ctx = SccCallContext {
        verified_arg_domains: vec![ValueDomain::range(300, 400)],
        ..SccCallContext::default_zipf()
    };
    assert!(matches!(
        generate_ir_frontier(&bounded, &u8_overflow_ctx, AVX2),
        Err(DangerSignal::TcbRefinementFailure { .. })
    ));
}

#[test]
fn v040_u64_divisor_widen_live_after_ctrl_soundness_and_counterfactual_laws() {
    use zero::ir::CmpKind::{Ne, Ugt};
    use zero::opt::fixpoint::analyze_function;
    use zero::opt::fixpoint::audit_fast::analyze_function_fast;
    use zero::opt::prove_and_optimize;

    let build_live_after_ctrl = |guarded: bool| -> Function {
        let mut b = Fb::new("u64_div_live_after_ctrl", &[U64]);
        let bid = b.buf_ro("xs", U64, Some(8));
        let d = if guarded {
            b.pr("d", U64, 1, u64::MAX as i128)
        } else {
            b.pn("d", U64)
        };
        let flag = b.pn("flag", U64);
        let mem0 = b.mem0();
        let len = b.slen(bid);
        let z = b.ci(U64, 0);
        let cond = b.cmp(Ne, flag, z);
        // Gamma branch does not reference `d`; `d` is only live after Gamma and Theta.
        let g_out = b.gamma(
            cond,
            &[mem0],
            &[M, U64],
            |b, a| vec![a[0], b.ci(U64, 7)],
            |b, a| vec![a[0], b.ci(U64, 13)],
        );
        let t_out = b.theta(&[g_out[0], z, g_out[1]], |b, a| {
            let (m_cur, i_cur, acc_cur) = (a[0], a[1], a[2]);
            let (ni, go) = b.step(i_cur, len);
            let chk = b.bc(U64, i_cur, len);
            let v = b.ld(U64, m_cur, bid, chk);
            let next_acc = b.u(Op::Add(acc_cur, v));
            vec![go, m_cur, ni, next_acc]
        });
        let q = b.u(Op::Div(t_out[2], d));
        b.finish(vec![q])
    };

    let f_guarded = build_live_after_ctrl(true);
    let f_unguarded = build_live_after_ctrl(false);
    let d_node = 1usize;
    let br0_id = 1usize;
    let theta_body_id = 3usize;

    let fp_fast = analyze_function_fast(&f_guarded).expect("fast fixpoint guarded");
    let fp_std = analyze_function(&f_guarded).expect("std fixpoint guarded");
    for (label, fp) in [("fast", &fp_fast), ("std", &fp_std)] {
        let br_in_dom = fp.witness.regions[&br0_id].entry_state.domain(d_node);
        let br_ex_dom = fp.witness.regions[&br0_id].exit_state.domain(d_node);
        let th_dom = fp.witness.regions[&theta_body_id]
            .loop_invariant
            .as_ref()
            .expect("theta invariant")
            .domain(d_node);
        assert!(
            br_in_dom.lo >= 1,
            "{label} br_entry lost d >= 1: {br_in_dom:?}"
        );
        assert!(
            br_ex_dom.lo >= 1,
            "{label} br_exit lost d >= 1: {br_ex_dom:?}"
        );
        assert!(th_dom.lo >= 1, "{label} theta inv lost d >= 1: {th_dom:?}");
    }
    let opt_g = prove_and_optimize(&f_guarded, AVX2).expect("opt guarded");
    let mod_g = RvsdgModule::single(opt_g.optimized.func.clone());
    assert!(check_safety(&mod_g, &opt_g.witness).is_ok());

    // Counterfactual: unguarded [0, u64::MAX] divisor must fail closed with FaultDiv0.
    assert!(matches!(
        analyze_function_fast(&f_unguarded),
        Err(DangerSignal::FaultDiv0 { .. })
    ));
    assert!(matches!(
        prove_and_optimize(&f_unguarded, AVX2),
        Err(DangerSignal::FaultDiv0 { .. })
    ));

    // Loop-carried u64 divisor: guarded bounded step stays >= 1; decrement to 0 widens to include 0.
    let build_loop_carried = |safe_back_edge: bool| -> (Function, usize) {
        let mut b = Fb::new("u64_loop_carried_div", &[U64]);
        let d_init = b.pr("d_init", U64, 1, u64::MAX as i128);
        let n = b.pr("n", U64, 0, 16);
        let mem0 = b.mem0();
        let z = b.ci(U64, 0);
        let one = b.ci(U64, 1);
        let mut d_arg_id = 0usize;
        let t_out = b.theta(&[mem0, z, d_init], |b, a| {
            let (m_cur, i_cur, d_cur) = (a[0], a[1], a[2]);
            d_arg_id = d_cur;
            let next_i = b.add_c(i_cur, 1);
            let sub1 = b.u(Op::Sub(d_cur, one));
            let (next_d, go) = if safe_back_edge {
                let d_gt1 = b.cmp(Ugt, d_cur, one);
                let sel_d = b.sel(U64, d_gt1, sub1, one);
                let i_lt = b.cmp(Ult, next_i, n);
                (sel_d, i_lt)
            } else {
                // Back-edge that can become 0: when d_cur == 1 and next_i < n, sub1 == 0!
                let d_gt0 = b.cmp(Ugt, d_cur, z);
                let i_lt = b.cmp(Ult, next_i, n);
                let go_both = b.b(Op::BitAnd(d_gt0, i_lt));
                (sub1, go_both)
            };
            vec![go, m_cur, next_i, next_d]
        });
        let q = b.u(Op::Div(n, t_out[2]));
        (b.finish(vec![q]), d_arg_id)
    };

    let (f_carry_safe, d_arg_safe) = build_loop_carried(true);
    let (f_carry_zero, _d_arg_zero) = build_loop_carried(false);

    let fp_safe = analyze_function_fast(&f_carry_safe).expect("safe carry div");
    let safe_inv_dom = fp_safe.witness.regions[&1usize]
        .loop_invariant
        .as_ref()
        .expect("safe theta inv")
        .domain(d_arg_safe);
    assert!(
        safe_inv_dom.lo >= 1,
        "safe carry inv lost lo>=1: {safe_inv_dom:?}"
    );
    let opt_safe = prove_and_optimize(&f_carry_safe, AVX2).expect("opt safe carry");
    let mod_safe = RvsdgModule::single(opt_safe.optimized.func.clone());
    assert!(check_safety(&mod_safe, &opt_safe.witness).is_ok());
    assert_eq!(
        opt_safe.optimized.func.eval(&[1, 5], &mut []).unwrap(),
        vec![5]
    );

    // Counterfactual: when back-edge can hit 0, fixpoint MUST widen to include 0 and reject Div.
    assert!(matches!(
        analyze_function_fast(&f_carry_zero),
        Err(DangerSignal::FaultDiv0 { .. })
    ));

    // Also inspect pre-Div loop invariant of the zero-reaching back-edge: lo MUST be 0 (assert_ne!).
    let mut b_zero_probe = Fb::new("u64_loop_carried_zero_probe", &[U64]);
    let d_init = b_zero_probe.pr("d_init", U64, 1, u64::MAX as i128);
    let n = b_zero_probe.pr("n", U64, 0, 16);
    let mem0 = b_zero_probe.mem0();
    let z = b_zero_probe.ci(U64, 0);
    let mut d_probe_arg = 0usize;
    let t_out = b_zero_probe.theta(&[mem0, z, d_init], |b, a| {
        d_probe_arg = a[2];
        let next_i = b.add_c(a[1], 1);
        let one = b.ci(U64, 1);
        let sub1 = b.u(Op::Sub(a[2], one));
        let d_gt0 = b.cmp(Ugt, a[2], z);
        let i_lt = b.cmp(Ult, next_i, n);
        let go_both = b.b(Op::BitAnd(d_gt0, i_lt));
        vec![go_both, a[0], next_i, sub1]
    });
    let f_zero_probe = b_zero_probe.finish(vec![t_out[2]]);
    let fp_zero_probe = analyze_function_fast(&f_zero_probe).expect("zero probe fixpoint");
    let zero_inv_dom = fp_zero_probe.witness.regions[&1usize]
        .loop_invariant
        .as_ref()
        .expect("zero probe inv")
        .domain(d_probe_arg);
    assert!(
        zero_inv_dom.contains(0),
        "back-edge reaching 0 must widen to 0: {zero_inv_dom:?}"
    );
    assert_ne!(safe_inv_dom, zero_inv_dom);

    // Gamma with Op::Cmp(Eq, d, 0) on guarded u64 divisor inside branch + nested Gamma + Theta:
    // proves d == 0 branch unreachable, keeps d >= 1 across Gamma/Theta, and matches concrete eval.
    let mut b_cmp = Fb::new("u64_cmp_eq_zero_gamma_theta", &[U64]);
    let bid = b_cmp.buf_ro("xs", U64, None);
    let d = b_cmp.pn("d", U64);
    let flag = b_cmp.pn("flag", U64);
    let mem0 = b_cmp.mem0();
    let len = b_cmp.slen(bid);
    let z = b_cmp.ci(U64, 0);
    let d_ne0 = b_cmp.cmp(Ne, d, z);
    let g = b_cmp.gamma(
        d_ne0,
        &[mem0, z],
        &[M, U64],
        |b, a| vec![a[0], b.ci(U64, 0)],
        |b, a| {
            // Inside d != 0 branch, pass through an unrelated Gamma (d only live-after-ctrl)
            // and check d == 0 again; Eq must evaluate to exact false (0).
            let f_nz = b.cmp(Ne, flag, z);
            let hop = b.gamma(
                f_nz,
                &[a[0]],
                &[M, U64],
                |b, ha| vec![ha[0], b.ci(U64, 0)],
                |b, ha| vec![ha[0], b.ci(U64, 1)],
            );
            let eq0 = b.cmp(Eq, d, z);
            let inner = b.gamma(
                eq0,
                &[hop[0]],
                &[M, U64],
                |b, ia| {
                    let has_elems = b.cmp(Ult, z, len);
                    let lg = b.gamma(
                        has_elems,
                        &[ia[0]],
                        &[M, U64],
                        |_b, la| vec![la[0], hop[1]],
                        |b, la| {
                            let t = b.theta(&[la[0], z, hop[1]], |b, ta| {
                                let (ni, go) = b.step(ta[1], len);
                                let chk = b.bc(U64, ta[1], len);
                                let v = b.ld(U64, ta[0], bid, chk);
                                let q = b.u(Op::Div(v, d));
                                let acc = b.u(Op::Add(ta[2], q));
                                vec![go, ta[0], ni, acc]
                            });
                            vec![t[0], t[2]]
                        },
                    );
                    vec![lg[0], lg[1]]
                },
                |b, ia| vec![ia[0], b.ci(U64, 999)],
            );
            vec![inner[0], inner[1]]
        },
    );
    let f_cmp = b_cmp.finish(vec![g[1]]);
    let opt_cmp = prove_and_optimize(&f_cmp, AVX2).expect("opt cmp eq0 gamma+theta");
    let mod_cmp = RvsdgModule::single(opt_cmp.optimized.func.clone());
    assert!(check_safety(&mod_cmp, &opt_cmp.witness).is_ok());
    let xs = vec![100u64, 250, 42, 7];
    let xs_i64: Vec<i64> = xs.iter().map(|&v| v as i64).collect();
    assert_eq!(
        opt_cmp
            .optimized
            .func
            .eval(&[0, 1], &mut [xs_i64.clone()])
            .unwrap(),
        vec![0]
    );
    let exp_sum: u64 = xs.iter().map(|&v| v / 7).sum();
    assert_eq!(
        opt_cmp.optimized.func.eval(&[7, 1], &mut [xs_i64]).unwrap(),
        vec![(exp_sum + 1) as i64]
    );
}

#[test]
fn law_h17_nested_theta_fixpoint_budget_and_frontier_speed_cliff_guard() {
    use std::time::Instant;
    use zero::fe::parse_rust_fn_permissive;
    use zero::opt::fixpoint::analyze_function;

    let forward_sub_src = r#"
  fn forward_sub_into(&self, mut y: Matrix) -> Matrix {
    // assuming self is lower triangular, solves for x in
    //   Self * x = y
    let h = self.h;
    assert_eq!(h, self.w);
    assert_eq!(h, y.h);
    let w = y.w;
    for k in 0..w {
      for j in 0..h {
        unsafe {
          let diag_value = y.get(j, k) / self.get(j, j);
          y.set(j, k, diag_value);
          for i in j + 1..h {
            y.set(
              i,
              k,
              y.get(i, k) - diag_value * self.get(i, j),
            );
          }
        }
      }
    }
    y
  }
"#;
    let f_sub = parse_rust_fn_permissive(forward_sub_src).expect("parse forward_sub_into");
    let ctx = SccCallContext::default_zipf();
    let t0 = Instant::now();
    let fix_sub = analyze_function(&f_sub);
    let frontier_sub = generate_ir_frontier(&f_sub, &ctx, AVX2);
    let elapsed_ms = t0.elapsed().as_millis();
    assert!(
        elapsed_ms < 15,
        "triple-nested forward_sub_into took {elapsed_ms} ms (cliff >= 15 ms)"
    );
    if let Ok(cands) = &frontier_sub {
        assert!(!cands.is_empty());
    }

    let nested_slices_src = r#"
pub fn nested_slice_dot(a: &[u8], b: &[u8]) -> u64 {
    let mut acc = 0_u64;
    for &x in a.iter() {
        for &y in b.iter() {
            acc = acc.wrapping_add(u64::from(x ^ y));
        }
    }
    acc
}
"#;
    let f_2d = parse_rust_fn_permissive(nested_slices_src).expect("parse nested_slice_dot");
    let fix_2d_res = analyze_function(&f_2d);
    assert_ne!(fix_sub.is_ok(), fix_2d_res.is_ok());
    let fix_2d = fix_2d_res.expect("2D nested_slice_dot must prove bounds safety");
    let mod_2d = RvsdgModule::single(f_2d.clone());
    assert!(check_safety(&mod_2d, &fix_2d.witness).is_ok());
    let frontier_2d = generate_ir_frontier(&f_2d, &ctx, AVX2).expect("nested_slice_dot frontier");
    assert_eq!(frontier_2d[0].variant, IrVariantId::Direct);
}

#[test]
fn law_h17_daachorse_depth3_nested_theta_and_tcb_subsumption_guard() {
    use std::time::Instant;
    use zero::ir::{BufAccess, BufDecl, CmpKind, ElemTy};
    use zero::opt::fixpoint::analyze_function;
    use zero::opt::prove_and_optimize;

    // 1. Depth-3 daachorse-shape nested Theta with 24 loop-carried scalars + inner Gammas.
    let mut b = Fb::new("daachorse_depth3_fails_shape", &[ElemTy::U32]);
    let n_states = b.pn("n_states", ElemTy::U32);
    let q_len = b.pn("q_len", ElemTy::U32);
    let buf_id = b.buf_ro("states", ElemTy::U32, None);
    let mem0 = b.mem0();
    let slen = b.slen(buf_id);
    let c0 = b.ci(ElemTy::U32, 0);
    let c1 = b.ci(ElemTy::U32, 1);
    let dead = b.ci(ElemTy::U32, 0xffff);
    let has_q = b.cmp(CmpKind::Ult, c0, q_len);
    let mut seed_inputs = vec![mem0, c0, c0];
    let extra_carry = 20usize;
    for k in 0..extra_carry {
        seed_inputs.push(b.ci(ElemTy::U32, i64::try_from(k + 2).unwrap()));
    }
    let mut carry_tys = vec![M, ElemTy::U32, ElemTy::U32];
    carry_tys.extend(std::iter::repeat_n(ElemTy::U32, extra_carry));
    let outer_g = b.gamma(
        has_q,
        &seed_inputs,
        &carry_tys,
        |_b, a| a.to_vec(),
        |b, a| {
            // Depth-1 Theta (BFS queue loop)
            b.theta(a, |b, ta| {
                let qi = ta[1];
                let qi_next = b.u(Op::Add(qi, c1));
                let has_edge = b.cmp(CmpKind::Ult, c0, n_states);
                // Gamma around depth-2 Theta
                let g2 = b.gamma(
                    has_edge,
                    ta,
                    &carry_tys,
                    |_b, ga| ga.to_vec(),
                    |b, ga| {
                        // Depth-2 Theta (edges loop)
                        b.theta(ga, |b, t2a| {
                            let e_i = t2a[2];
                            let e_next = b.u(Op::Add(e_i, c1));
                            let fail0 = t2a[3];
                            let not_dead = b.cmp(CmpKind::Ne, fail0, dead);
                            // Gamma around depth-3 Theta (fail-pointer walk)
                            let g3 = b.gamma(
                                not_dead,
                                t2a,
                                &carry_tys,
                                |_b, g3a| g3a.to_vec(),
                                |b, g3a| {
                                    // Depth-3 Theta (fail-link chase with inner Gamma)
                                    b.theta(g3a, |b, t3a| {
                                        let fid = t3a[3];
                                        let valid = b.cmp(CmpKind::Ult, fid, slen);
                                        let g_step = b.gamma(
                                            valid,
                                            &[t3a[0], fid],
                                            &[M, ElemTy::U32],
                                            |_b, sa| vec![sa[0], dead],
                                            |b, sa| {
                                                let chk = b.bc(ElemTy::U32, sa[1], slen);
                                                let nxt = b.ld(ElemTy::U32, sa[0], buf_id, chk);
                                                vec![sa[0], nxt]
                                            },
                                        );
                                        let keep_go = b.cmp(CmpKind::Ne, g_step[1], dead);
                                        let mut out =
                                            vec![keep_go, g_step[0], t3a[1], t3a[2], g_step[1]];
                                        out.extend_from_slice(&t3a[4..]);
                                        out
                                    })
                                },
                            );
                            let e_go = b.cmp(CmpKind::Ult, e_next, n_states);
                            let mut out = vec![e_go, g3[0], g3[1], e_next];
                            out.extend_from_slice(&g3[3..]);
                            out
                        })
                    },
                );
                let q_go = b.cmp(CmpKind::Ult, qi_next, q_len);
                let mut out = vec![q_go, g2[0], qi_next];
                out.extend_from_slice(&g2[2..]);
                out
            })
        },
    );
    let safe_fn = b.finish(vec![outer_g[1]]);

    let t0 = Instant::now();
    let fix = analyze_function(&safe_fn).expect("daachorse depth-3 fixpoint must succeed");
    let fix_us = t0.elapsed().as_micros();
    let module = RvsdgModule::single(safe_fn.clone());
    let tcb_res = check_safety(&module, &fix.witness);
    assert!(
        tcb_res.is_ok(),
        "daachorse depth-3 TCB subsumption preservation must pass: {tcb_res:?}"
    );
    let ctx = SccCallContext::default_zipf();
    let t1 = Instant::now();
    let frontier = generate_ir_frontier(&safe_fn, &ctx, AVX2).expect("daachorse depth-3 frontier");
    let frontier_us = t1.elapsed().as_micros();
    assert!(!frontier.is_empty());
    assert!(
        fix_us < 15_000 && frontier_us < 35_000,
        "daachorse depth-3 cliff exceeded: fix={fix_us}us frontier={frontier_us}us"
    );

    // 2. Counterfactual: dropping bounds check inside branch must fail closed in TCB/fixpoint.
    let mut bad_b = Fb::new("daachorse_depth3_oob_cf", &[ElemTy::U32]);
    let idx = bad_b.pn("idx", ElemTy::U32);
    let bad_buf = bad_b.f.add_buf(BufDecl {
        id: 0,
        name: "states".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::U32,
        lanes: 0,
        static_len: Some(4),
        domain: ValueDomain::range(0, i128::from(u32::MAX)),
        pre_init: true,
        alias_group: 0,
    });
    let bm0 = bad_b.mem0();
    let lv = bad_b.ld(ElemTy::U32, bm0, bad_buf, idx);
    let bad_fn = bad_b.finish(vec![lv]);
    assert!(matches!(
        prove_and_optimize(&bad_fn, AVX2),
        Err(DangerSignal::FaultOob { .. })
    ));
}
