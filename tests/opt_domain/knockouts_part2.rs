use zero::ir::BufAccess::{MutNoAlias, ReadOnly};
use zero::ir::CmpKind::{Gt, Lt, Ult};
use zero::ir::ElemTy::{Bool as B, I8, I16, I32, I64, MemToken as M, U8, U64};
use zero::ir::{ArchProfile, AxiomId, Function, Op, PhysReg, ValueDomain};
use zero::opt::{
    allocate_registers, optimize_function, prove_and_optimize, prove_and_optimize_strip_mined,
    verify_function,
};

use crate::helpers::{Fb, count_ops, has_ax, is_spill};

const AVX2: ArchProfile = ArchProfile::X86_64Avx2;

#[test]
fn knockout_12a_sysv_abi_zero_callee_saved() {
    let mut b = Fb::new("rans_refill_branchless", &[U64, U64]);
    let src = b.buf_np("src", ReadOnly, U8, None);
    b.buf_ag(src, 0);
    let st = b.pr("state", U64, 0, i128::from(i64::MAX));
    let pos = b.pr("pos", U64, 0, 65_535);
    let (_mem0, len) = (b.mem0(), b.i(Op::SliceLen(src)));
    let (thr, c8, c1) = (b.ci(U64, 1i64 << 31), b.ci(U64, 8), b.ci(U64, 1));
    let need = b.cmp(Ult, st, thr);
    let pos_i = b.cast(pos, I64, false);
    let ib = b.cmp(Ult, pos_i, len);
    let pred = b.b(Op::BitAnd(need, ib));
    let f0 = |_: &mut Fb, a: &[usize]| vec![a[0], a[1]];
    let f1 = |b: &mut Fb, a: &[usize]| {
        let s1 = b.u(Op::Shl(a[0], a[2]));
        let s2 = b.u(Op::BitOr(s1, a[3]));
        vec![s2, b.u(Op::Add(a[1], a[3]))]
    };
    let gp = b.gamma(pred, &[st, pos, c8, c1], &[U64, U64], f0, f1);
    let opt = prove_and_optimize(&b.finish(gp), AVX2).expect("rans refill");
    let rm = &opt.reg_map;
    assert!(rm.spills == 0 && rm.callee_saved.is_empty());
    assert_eq!(rm.buf_regs.get(&0).copied(), Some(PhysReg::gpr(4)));
    let rargs = &opt.optimized.func.regions[opt.optimized.func.root_region].arguments;
    assert_eq!(
        rm.assignments.get(&rargs[0]).copied(),
        Some(PhysReg::gpr(2))
    );
    assert_eq!(
        rm.assignments.get(&rargs[1]).copied(),
        Some(PhysReg::gpr(1))
    );
}

#[test]
fn knockout_12b_two_address_coalescing_vs_live_across() {
    let mut b = Fb::new("coalesce_vs_live_across", &[I64, I64]);
    let (x, y) = (b.pt("x", I64), b.pt("y", I64));
    let (k1, k2, k3) = (b.ci(I64, 3), b.ci(I64, 5), b.ci(I64, 7));
    let dead_lhs = b.i(Op::Add(x, k1));
    let t2 = b.i(Op::Mul(dead_lhs, k2));
    let res0 = b.i(Op::Add(t2, k3));
    let live_use = b.i(Op::Add(x, y));
    let cm = allocate_registers(&b.finish(vec![res0, live_use]), AVX2).expect("coalesce RA");
    assert!(cm.spills == 0 && cm.callee_saved.is_empty());
    assert_eq!(cm.assignments[&t2], cm.assignments[&dead_lhs]);
    assert_ne!(cm.assignments[&dead_lhs], cm.assignments[&x]);
}

#[test]
fn falsifier_20_live_vars_cold_add_both_operands_spilled() {
    let mut b = Fb::new("cold_20_live_add_spilled", &[I64]);
    let bid = b.buf_np("xs", ReadOnly, I64, Some(20));
    b.buf_ag(bid, 0);
    let mem0 = b.mem0();
    let loads: Vec<_> = (0..20i64)
        .map(|i| {
            let idx = b.ci(I64, i);
            b.ld(I64, mem0, bid, idx)
        })
        .collect();
    let mut acc = loads[2];
    for &ld in &loads[3..] {
        acc = b.i(Op::Add(acc, ld));
    }
    let cold_pair = b.i(Op::Add(loads[0], loads[1]));
    let total = b.i(Op::Add(acc, cold_pair));
    let f = b.finish(vec![total]);

    let opt = prove_and_optimize(&f, AVX2).expect("cold 20-live RA");
    let rm = &opt.reg_map;
    assert!(rm.hot_spills == 0 && rm.spills > 0 && rm.frame_bytes % 16 == 0);
    let slots = &rm.stack_slots;
    let is_sp =
        |o: &Op| matches!(o, Op::Add(a, bv) if slots.contains_key(a) && slots.contains_key(bv));
    assert!(count_ops(&opt.optimized.func, is_sp) > 0);
    let data: Vec<i64> = (1..=20).map(|k| k * 7 - 3).collect();
    let (mut b0, mut b1) = (vec![data.clone()], vec![data]);
    assert_eq!(
        opt.optimized.func.eval(&[], &mut b1).unwrap(),
        f.eval(&[], &mut b0).unwrap()
    );
}

#[test]
fn falsifier_hot_theta_over_14_gprs_fails_closed() {
    let mut b = Fb::new("hot_theta_15_gprs", &[I64]);
    let n = b.pt("n", I64);
    let seeds: Vec<_> = (0..15).map(|i| b.pt(format!("s{i}"), I64)).collect();
    let mut ti = vec![b.ci(I64, 0), n];
    ti.extend(seeds);
    let tp = b.theta(&ti, |b, ta| {
        let c1 = b.ci(I64, 1);
        let accs = &ta[2..];
        let next: Vec<_> = (0..15)
            .map(|k| {
                let mx = b.i(Op::BitXor(accs[k], accs[(k + 1) % 15]));
                b.i(Op::Add(mx, c1))
            })
            .collect();
        let ni = b.i(Op::Add(ta[0], c1));
        let mut r = vec![b.cmp(Lt, ni, ta[1]), ni, ta[1]];
        r.extend(next);
        r
    });
    let err = allocate_registers(&b.finish(vec![tp[2]]), AVX2).expect_err("must fail closed");
    assert!(is_spill(&err));
}

#[test]
fn falsifier_mut_no_alias_store_host_effect_load_no_forward() {
    let build = |with_he: bool| -> Function {
        let nm = if with_he {
            "store_host_effect_load"
        } else {
            "store_direct_load"
        };
        let mut b = Fb::new(nm, &[I64]);
        let bid = b.buf_np("buf", MutNoAlias, I64, Some(4));
        b.buf_ag(bid, 0);
        let (mem0, idx0, v42) = (b.mem0(), b.ci(I64, 0), b.ci(I64, 42));
        let st = b.st(mem0, bid, idx0, v42);
        let lmem = if with_he { b.he(M, st, 7, vec![]) } else { st };
        let ld = b.ld(I64, lmem, bid, idx0);
        b.finish(vec![ld])
    };
    let fd = build(false);
    let od = optimize_function(&fd, &verify_function(&fd).unwrap()).unwrap();
    assert_eq!(count_ops(&od.func, |o| matches!(o, Op::Load { .. })), 0);

    let fb = build(true);
    let ob = optimize_function(&fb, &verify_function(&fb).unwrap()).unwrap();
    assert_eq!(
        count_ops(&ob.func, |o| matches!(o, Op::HostEffect { .. })),
        1
    );
    assert_eq!(count_ops(&ob.func, |o| matches!(o, Op::Load { .. })), 1);
}

#[test]
fn falsifier_strip_mined_avx2_slice_loop_all_lengths() {
    let mut b = Fb::new("cyclic_slice_acc_strip", &[I64]);
    let bid = b.buf_np("xs", ReadOnly, I64, None);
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
    let f = b.finish(vec![gp[1]]);
    let opt = prove_and_optimize_strip_mined(&f, AVX2, 8).expect("strip-mined");
    assert!(has_ax(&opt, AxiomId::StripMineLoop) && opt.reg_map.spills == 0);
    let of = &opt.optimized.func;
    for n in [0usize, 1, 7, 8, 9, 63, 64, 65, 255, 256, 4096] {
        let xs: Vec<i64> = (0..n)
            .map(|k| ((k as i64).wrapping_mul(17) ^ 0x55) - 19)
            .collect();
        let (mut b0, mut b1) = (vec![xs.clone()], vec![xs]);
        assert_eq!(
            of.eval(&[n as i64], &mut b1).unwrap(),
            f.eval(&[n as i64], &mut b0).unwrap()
        );
    }
}

#[test]
fn regression_inlined_const_true_gamma_bounds_check_dominates_guarded_mem_op() {
    let mut b = Fb::new("inlined_gamma_guard_dom", &[I64]);
    let bid = b.buf_np("buf", MutNoAlias, I64, Some(4));
    b.buf_ag(bid, 0);
    let (idx, flag) = (b.pr("idx", I64, 0, 3), b.pr("flag", B, 0, 1));
    let (mem0, len, _c0) = (b.mem0(), b.i(Op::SliceLen(bid)), b.ci(I64, 0));
    let always_t = b.cmp_c(Lt, idx, 10);
    let f0 = |b: &mut Fb, a: &[usize]| vec![a[0], b.ci(I64, 0)];
    let f1 = |b: &mut Fb, a: &[usize]| {
        let c99 = b.ci(I64, 99);
        let bc = b.bc(I64, a[1], a[2]);
        let st = b.st(a[0], bid, a[1], c99);
        let ld = b.ld(I64, st, bid, a[1]);
        b.guard(st, bc);
        b.guard(ld, bc);
        vec![st, ld]
    };
    let gp = b.gamma(always_t, &[mem0, idx, len], &[M, I64], f0, f1);
    let lf0 = |_: &mut Fb, a: &[usize]| vec![a[0]];
    let lf1 = |b: &mut Fb, a: &[usize]| vec![b.add_c(a[0], 1)];
    let out = b.gamma(flag, &[gp[1], gp[0]], &[I64], lf0, lf1);
    let f = b.finish(out);

    let bundle = prove_and_optimize(&f, AVX2).expect("inlined const-true gamma");
    assert!(has_ax(&bundle, AxiomId::DeadBranch));
    let opt = &bundle.optimized.func;
    for reg in &opt.regions {
        for (&op_id, &gd_id) in &reg.proof_guards {
            assert!(opt.guard_dominates(reg.id, gd_id, op_id));
        }
    }
    let (mut b0, mut b1) = (vec![vec![1, 2, 3, 4]], vec![vec![1, 2, 3, 4]]);
    assert_eq!(
        f.eval(&[2, 1], &mut b0).unwrap(),
        opt.eval(&[2, 1], &mut b1).unwrap()
    );
    assert_eq!(b0, b1);
}

#[test]
fn falsifier_barrett_signed_neg1_div_7_eval_zero_ne_neg1() {
    let mut b = Fb::new("div_signed_7_i32", &[I32]);
    let x = b.pr("x", I32, -1_000, 1_000);
    let c7 = b.ci(I32, 7);
    let div = b.op(I32, Op::Div(x, c7));
    let opt = prove_and_optimize(&b.finish(vec![div]), AVX2).expect("barrett signed");
    let of = &opt.optimized.func;
    assert!(has_ax(&opt, AxiomId::BarrettSigned));
    assert!(count_ops(of, |o| matches!(o, Op::BarrettDiv { signed: true, .. })) > 0);
    let got_m1 = of.eval(&[-1], &mut []).unwrap()[0];
    assert!(got_m1 != -1 && got_m1 == 0);
    for v in [-14i64, -8, -7, -1, 0, 1, 7, 13, 14] {
        assert_eq!(of.eval(&[v], &mut []).unwrap()[0], v / 7);
    }
}

#[test]
fn falsifier_chordal_ra_1000_nodes_30_regions_under_3ms_zero_hot_spills() {
    let mut b = Fb::new("chordal_ra_1000n_30r", &[I64]);
    let (px, pflag) = (b.pt("x", I64), b.pr("flag", B, 0, 1));
    let (_c1, _c3) = (b.ci(I64, 1), b.ci(I64, 3));
    let mut cur = px;
    for g_idx in 0..14u32 {
        let f0 = |b: &mut Fb, a: &[usize]| {
            let k1 = b.ci(I64, 1);
            let mut s0 = a[0];
            for st in 0..34 {
                let t = b.i(Op::Add(s0, k1));
                s0 = if st % 2 == 0 {
                    b.i(Op::BitXor(t, k1))
                } else {
                    t
                };
            }
            vec![s0]
        };
        let f1 = |b: &mut Fb, a: &[usize]| {
            let k3 = b.ci(I64, 3 + i64::from(g_idx));
            let mut s1 = a[0];
            for _ in 0..20 {
                s1 = b.i(Op::Add(s1, k3));
            }
            vec![s1]
        };
        cur = b.gamma(pflag, &[cur], &[I64], f0, f1)[0];
    }
    let tp = b.theta(&[cur], |b, ta| {
        let nxt = b.add_c(ta[0], 1);
        vec![b.cmp_c(Lt, nxt, 100), nxt]
    });
    let f = b.finish(tp);
    assert!(f.regions.len() == 30 && f.nodes.len() >= 1_000);
    let t0 = std::time::Instant::now();
    let rm = allocate_registers(&f, AVX2).expect("chordal RA 1000n/30r");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(rm.hot_spills == 0 && rm.spills == 0);
    assert!(cfg!(debug_assertions) || ms < 3.0, "took {ms:.3} ms");
}

#[test]
fn regression_gamma_only_high_gpr_pressure_reserves_disjoint_scratch_gpr() {
    let mut b = Fb::new("gamma_only_cyclic_high_pressure", &[I64]);
    let n = 11usize;
    let ps: Vec<_> = (0..n).map(|i| b.pt(format!("p{i}"), I64)).collect();
    let c0 = b.ci(I64, 0);
    let pred = b.cmp(Lt, c0, ps[0]);
    let f0 = |_: &mut Fb, a: &[usize]| (0..n).map(|i| a[(i + 1) % n]).collect();
    let f1 = |_: &mut Fb, a: &[usize]| (0..n).map(|i| a[(i + n - 1) % n]).collect();
    let gp = b.gamma(pred, &ps, &[I64; 11], f0, f1);
    let mut sum = gp[0];
    for &p in &gp[1..] {
        sum = b.i(Op::Add(sum, p));
    }
    let rm = allocate_registers(&b.finish(vec![sum]), AVX2).expect("Gamma-only RA");
    let sg = rm.scratch_gpr.expect("must reserve scratch_gpr");
    assert!(!rm.assignments.values().any(|&r| r == sg) && !rm.buf_regs.values().any(|&r| r == sg));
}

#[test]
fn regression_u64_cast_signed_div_rem_never_emits_barrett_signed() {
    let mut br = Fb::new("u64_rem_cast_i8", &[U64]);
    let x = br.pn("x", I8);
    let (cx, c15) = (br.cast(x, U64, true), br.ci(U64, 15));
    let rem = br.u(Op::Rem(cx, c15));
    let rem_f = br.finish(vec![rem]);
    let ro = prove_and_optimize(&rem_f, AVX2).expect("u64 rem");
    let rof = &ro.optimized.func;
    assert!(!has_ax(&ro, AxiomId::BarrettSigned) && !has_ax(&ro, AxiomId::BarrettUnsigned));
    assert_eq!(count_ops(rof, |o| matches!(o, Op::BarrettDiv { .. })), 0);
    let o0 = rem_f.eval(&[-61], &mut []).unwrap()[0];
    let o1 = rof.eval(&[-61], &mut []).unwrap()[0];
    assert!(o0 == 0 && o1 != -1 && o1 == o0);
    for v in [-128i64, -61, -16, -15, -1, 0, 1, 14, 15, 16, 127] {
        assert_eq!(
            rof.eval(&[v], &mut []).unwrap(),
            rem_f.eval(&[v], &mut []).unwrap()
        );
    }

    let mut bd = Fb::new("u64_div_cast_i16", &[U64]);
    let y = bd.pn("y", I16);
    let (cy, c17) = (bd.cast(y, U64, true), bd.ci(U64, 17));
    let div = bd.u(Op::Div(cy, c17));
    let div_f = bd.finish(vec![div]);
    let do_ = prove_and_optimize(&div_f, AVX2).expect("u64 div");
    let dof = &do_.optimized.func;
    assert!(!has_ax(&do_, AxiomId::BarrettSigned) && !has_ax(&do_, AxiomId::BarrettUnsigned));
    for v in [-32_768i64, -1_000, -17, -1, 0, 1, 17, 32_767] {
        assert_eq!(
            dof.eval(&[v], &mut []).unwrap(),
            div_f.eval(&[v], &mut []).unwrap()
        );
    }
}

#[test]
fn regression_unsigned_max_neg_never_rewrites_to_abs() {
    let mut bc = Fb::new("u64_max_1_neg_1", &[U64]);
    let c1 = bc.ci(U64, 1);
    let neg1 = bc.u(Op::Neg(c1));
    let mx_c = bc.u(Op::Max(c1, neg1));
    let fc = bc.finish(vec![mx_c]);
    let oc = prove_and_optimize(&fc, AVX2).expect("const u64 max");
    let ocf = &oc.optimized.func;
    assert_eq!(count_ops(ocf, |o| matches!(o, Op::Abs(..))), 0);
    let c0 = fc.eval(&[], &mut []).unwrap()[0];
    let c1v = ocf.eval(&[], &mut []).unwrap()[0];
    assert!(c0 == u64::MAX as i64 && c1v == u64::MAX as i64 && c1v != 1);

    let mut bd = Fb::new("u64_max_x_neg_x", &[U64]);
    let x = bd.pn("x", U64);
    let nx = bd.u(Op::Neg(x));
    let mx_d = bd.u(Op::Max(x, nx));
    let fd = bd.finish(vec![mx_d]);
    let od = prove_and_optimize(&fd, AVX2).expect("dyn u64 max");
    let odf = &od.optimized.func;
    assert_eq!(count_ops(odf, |o| matches!(o, Op::Abs(..))), 0);
    let d1 = odf.eval(&[1], &mut []).unwrap()[0];
    let d2 = odf.eval(&[2], &mut []).unwrap()[0];
    assert!(d1 == u64::MAX as i64 && d1 != 1 && d2 == (-2i64) as u64 as i64 && d2 != 2);
}
