use std::collections::BTreeMap;

use zero::ir::BufAccess::{LookupTable, MutNoAlias, ReadOnly};
use zero::ir::CmpKind::{Gt, Lt, Ult};
use zero::ir::ElemTy::{Bool as B, I64, MemToken as M, U64};
use zero::ir::{ArchProfile, AxiomId, DangerSignal, Function, Op, RegionKind};
use zero::ir::{SideCondition, ValueDomain};
use zero::opt::{
    allocate_registers, count_bounds_checks, count_divs_rems, optimize_function,
    prove_and_optimize, synthesize_poc, unroll_function, verify_function,
};

use crate::helpers::{Fb, count_ops, has_ax, is_oob, is_spill};

const AVX2: ArchProfile = ArchProfile::X86_64Avx2;

fn build_cyclic_slice_acc(use_len_guard: bool) -> Function {
    let nm = if use_len_guard {
        "cyclic_slice_acc_safe"
    } else {
        "cyclic_slice_acc_oob"
    };
    let mut b = Fb::new(nm, &[I64]);
    let bid = b.buf_np("xs", ReadOnly, I64, None);
    b.buf_ag(bid, 0);
    let (mem0, len) = (b.mem0(), b.i(Op::SliceLen(bid)));
    let (c0, c1, c8) = (b.ci(I64, 0), b.ci(I64, 1), b.ci(I64, 8));
    let has = b.cmp(Lt, c0, len);
    let bnd = if use_len_guard { len } else { c8 };
    let f0 = |b: &mut Fb, _: &[usize]| vec![b.ci(I64, 0)];
    let f1 = |b: &mut Fb, a: &[usize]| {
        let ti = [a[1], a[1], a[3], a[2], a[0]];
        let tp = b.theta(&ti, |b, ta| {
            let ld = b.ld(I64, ta[4], bid, ta[0]);
            let na = b.i(Op::Add(ta[1], ld));
            let ni = b.i(Op::Add(ta[0], ta[3]));
            let ct = b.cmp(Lt, ni, ta[2]);
            vec![ct, ni, na, ta[2], ta[3], ta[4]]
        });
        vec![tp[1]]
    };
    let gi = [mem0, c0, c1, bnd];
    let out = b.gamma(has, &gi, &[I64], f0, f1);
    b.finish(out)
}

#[test]
fn knockout_1_barrett_and_mersenne_reduce_divs_and_rems_bit_exact() {
    let mut b = Fb::new("barrett_mersenne_combo", &[I64]);
    let x = b.pr("x", I64, 0, 65_535);
    let (c10, c1023) = (b.ci(I64, 10), b.ci(I64, 1023));
    let (q10, r10) = (b.i(Op::Div(x, c10)), b.i(Op::Rem(x, c10)));
    let r1023 = b.i(Op::Rem(x, c1023));
    let s1 = b.i(Op::Add(q10, r10));
    let s2 = b.i(Op::Add(s1, r1023));
    let f = b.finish(vec![s2]);
    let before = count_divs_rems(&f);
    assert_eq!(before, 3);
    let opt = prove_and_optimize(&f, AVX2).expect("barrett/mersenne");
    let of = &opt.optimized.func;
    let after = count_divs_rems(of);
    assert!(after == 0 && before != after);
    assert!(has_ax(&opt, AxiomId::BarrettUnsigned) && has_ax(&opt, AxiomId::MersenneRem));
    for v in [0i64, 1, 6, 7, 9, 10, 19, 99, 1000, 1022, 1023, 1024, 65_535] {
        assert_eq!(
            f.eval(&[v], &mut []).unwrap(),
            of.eval(&[v], &mut []).unwrap()
        );
    }
}

#[test]
fn knockout_2_sparse_dbm_discharges_cyclic_gamma_theta_vs_unguarded_oob() {
    let safe_f = build_cyclic_slice_acc(true);
    let unsafe_f = build_cyclic_slice_acc(false);
    let safe_res = prove_and_optimize(&safe_f, AVX2);
    let unsafe_res = verify_function(&unsafe_f);
    assert!(safe_res.is_ok() && unsafe_res.as_ref().is_err_and(is_oob));
    assert_ne!(safe_res.is_ok(), unsafe_res.is_ok());

    let bundle = safe_res.unwrap();
    let of = &bundle.optimized.func;
    let mut bufs = vec![vec![3, 5, 7, 11]];
    assert_eq!(of.eval(&[], &mut bufs).unwrap(), vec![26]);
    assert!(count_bounds_checks(of) == 0 && !bundle.witness.obligations.is_empty());

    let is_sl = |n: &&zero::ir::Node| matches!(n.op, Op::SliceLen(0));
    let is_tb = |r: &&zero::ir::Region| matches!(r.kind, RegionKind::ThetaBody { .. });
    let opt_len = of.nodes.iter().find(is_sl).unwrap().id;
    let treg = of.regions.iter().find(is_tb).unwrap();
    let tinv = &bundle.witness.regions[&treg.id];
    let linv = tinv.loop_invariant.as_ref().expect("loop_invariant");
    let idx = treg.arguments[0];
    let dom = linv.domain(idx);
    assert!(dom.lo == 0 && dom.hi < i128::from(i64::MAX));
    assert_eq!(linv.dbm.diff_bound(idx, opt_len), Some(-1));
    assert!(linv.subsumes(&tinv.entry_state));
}

#[test]
fn knockout_3_chordal_ra_zero_spill_remat_vs_irred_spill_and_cycle_parallel_move() {
    let mut br = Fb::new("remat_pressure", &[I64]);
    let ps: Vec<_> = (0..10).map(|i| br.pt(format!("p{i}"), I64)).collect();
    let cs: Vec<_> = (0..8).map(|i| br.ci(I64, 100 + i)).collect();
    let mut acc = br.i(Op::Add(ps[0], cs[0]));
    for i in 1..10 {
        let term = if i < 8 {
            br.i(Op::Add(ps[i], cs[i]))
        } else {
            ps[i]
        };
        acc = br.i(Op::Add(acc, term));
    }
    let rm = allocate_registers(&br.finish(vec![acc]), AVX2).expect("remat RA");
    assert!(rm.spills == 0 && rm.peak_gprs <= 14);
    for reg in rm.assignments.values() {
        assert!(reg.index < 14 && (!AVX2.is_callee_saved(*reg) || rm.callee_saved.contains(reg)));
    }

    let mut bs = Fb::new("irreducible_spill", &[I64]);
    let sps: Vec<_> = (0..16).map(|i| bs.pt(format!("q{i}"), I64)).collect();
    let mut sacc = bs.i(Op::Add(sps[0], sps[1]));
    for &p in &sps[2..] {
        sacc = bs.i(Op::Add(sacc, p));
    }
    let sr = allocate_registers(&bs.finish(vec![sacc]), AVX2);
    assert!(sr.as_ref().is_err_and(is_spill) && (rm.spills == 0) != sr.is_ok());

    let mut bc = Fb::new("theta_three_cycle", &[I64]);
    let (a0, b0) = (bc.pt("a0", I64), bc.pt("b0", I64));
    let (c0, n0, one) = (bc.pt("c0", I64), bc.pt("n0", I64), bc.ci(I64, 1));
    let (mut ba, mut bb, mut bcv) = (0, 0, 0);
    let (_, body, tp) = bc.theta_raw(&[a0, b0, c0, n0, one], |b, ta| {
        (ba, bb, bcv) = (ta[0], ta[1], ta[2]);
        let nn = b.i(Op::Sub(ta[3], ta[4]));
        let ct = b.cmp_c(Gt, nn, 0);
        vec![ct, ta[1], ta[2], ta[0], nn, ta[4]]
    });
    let cm = allocate_registers(&bc.finish(vec![tp[0]]), AVX2).expect("cycle RA");
    let moves = &cm.loop_back_edges[&body];
    assert!(moves.len() >= 4);
    let (ra, rb, rc) = (
        cm.assignments[&ba],
        cm.assignments[&bb],
        cm.assignments[&bcv],
    );
    let mut rv = BTreeMap::from([(ra, 11i64), (rb, 22), (rc, 33)]);
    for mv in moves {
        let v = rv.get(&mv.src).copied().unwrap_or(0);
        rv.insert(mv.dst, v);
    }
    assert_eq!((rv[&ra], rv[&rb], rv[&rc]), (22, 33, 11));
}

#[test]
fn knockout_4_defective_vs_guarded_poc_synthesis() {
    let defective = build_cyclic_slice_acc(false);
    let guarded = build_cyclic_slice_acc(true);
    let sig = verify_function(&defective).expect_err("defective must fail");
    let poc = synthesize_poc(&defective, &sig).expect("poc_synth");
    let src = &poc.rust_test_source;
    assert!(src.contains("#![forbid(unsafe_code)]") && src.contains("#[test]"));
    let (mut db, mut gb) = (poc.bufs.clone(), poc.bufs.clone());
    let de = defective.eval(&poc.scalar_args, &mut db);
    let ge = guarded.eval(&poc.scalar_args, &mut gb);
    assert!(de.is_err() && ge.is_ok() && de.is_err() != ge.is_err());
}

#[test]
fn aegraph_zigzag_paeth_shifts_and_store_forward() {
    let mut bz = Fb::new("zigzag", &[I64]);
    let err = bz.pr("err", I64, -128, 127);
    let (c1, m1) = (bz.ci(I64, 1), bz.ci(I64, -1));
    let is_neg = bz.cmp_c(Lt, err, 0);
    let twice = bz.i(Op::Shl(err, c1));
    let neg_arm = bz.i(Op::Sub(m1, twice));
    let sel = bz.sel(I64, is_neg, neg_arm, twice);
    let fz = bz.finish(vec![sel]);
    let oz = optimize_function(&fz, &verify_function(&fz).unwrap()).unwrap();
    assert!(
        oz.trace
            .steps
            .iter()
            .any(|s| s.axiom == AxiomId::ZigzagEncode)
    );
    for e in [-128i64, -1, 0, 1, 127] {
        assert_eq!(
            fz.eval(&[e], &mut []).unwrap(),
            oz.func.eval(&[e], &mut []).unwrap()
        );
    }

    let mut bs = Fb::new("shifts_and_store_forward", &[I64]);
    let bid = bs.buf_np("buf", MutNoAlias, I64, Some(4));
    bs.buf_ag(bid, 0);
    let x = bs.pr("x", I64, 0, 65_535);
    let (mem0, idx0) = (bs.mem0(), bs.ci(I64, 0));
    let (c2, c3, c8, c255) = (bs.ci(I64, 2), bs.ci(I64, 3), bs.ci(I64, 8), bs.ci(I64, 255));
    let sh1 = bs.i(Op::Shl(x, c2));
    let sh2 = bs.i(Op::Shl(sh1, c3));
    let hi8 = bs.i(Op::Ushr(x, c8));
    let masked = bs.i(Op::BitAnd(hi8, c255));
    let combo = bs.i(Op::Add(sh2, masked));
    let mem1 = bs.st(mem0, bid, idx0, combo);
    let loaded = bs.ld(I64, mem1, bid, idx0);
    let fs = bs.finish(vec![loaded]);
    let os = optimize_function(&fs, &verify_function(&fs).unwrap()).unwrap();
    for ax in [
        AxiomId::ShiftCoalesce,
        AxiomId::ShiftMask,
        AxiomId::StoreForward,
    ] {
        assert!(os.trace.steps.iter().any(|s| s.axiom == ax));
    }
    let (mut b1, mut b2) = (vec![vec![0; 4]], vec![vec![0; 4]]);
    assert_eq!(
        fs.eval(&[12345], &mut b1).unwrap(),
        os.func.eval(&[12345], &mut b2).unwrap()
    );
}

#[test]
fn knockout_5_short_circuit_select_conjunction_gamma_theta() {
    let mut b = Fb::new("select_conj_loop", &[I64]);
    let bid = b.buf_np("xs", ReadOnly, I64, None);
    b.buf_ag(bid, 0);
    let n = b.pr("n", I64, 0, i128::from(i64::MAX));
    let (mem0, len) = (b.mem0(), b.i(Op::SliceLen(bid)));
    let (c0, c1, fb) = (b.ci(I64, 0), b.ci(I64, 1), b.ci(B, 0));
    let (lt_n0, lt_l0) = (b.cmp(Lt, c0, n), b.cmp(Lt, c0, len));
    let entry = b.sel(B, lt_n0, lt_l0, fb);
    let f0 = |b: &mut Fb, _: &[usize]| vec![b.ci(I64, 0)];
    let f1 = |b: &mut Fb, a: &[usize]| {
        let ti = [a[1], a[1], a[3], a[4], a[2], a[0], a[5]];
        let tp = b.theta(&ti, |b, ta| {
            let ld = b.ld(I64, ta[5], bid, ta[0]);
            let na = b.i(Op::Add(ta[1], ld));
            let ni = b.i(Op::Add(ta[0], ta[4]));
            let (ln, ll) = (b.cmp(Lt, ni, ta[2]), b.cmp(Lt, ni, ta[3]));
            let ct = b.sel(B, ln, ll, ta[6]);
            vec![ct, ni, na, ta[2], ta[3], ta[4], ta[5], ta[6]]
        });
        vec![tp[1]]
    };
    let gi = [mem0, c0, c1, n, len, fb];
    let out = b.gamma(entry, &gi, &[I64], f0, f1);
    let opt = prove_and_optimize(&b.finish(out), AVX2).expect("select conj");
    let of = &opt.optimized.func;
    assert_eq!(opt.reg_map.spills, 0);
    let mut bufs = vec![vec![3, 5, 7, 11]];
    assert_eq!(of.eval(&[2], &mut bufs).unwrap(), vec![8]);
    assert_eq!(of.eval(&[99], &mut bufs).unwrap(), vec![26]);
}

fn build_guarded_load_fn(hoist: bool) -> Function {
    let nm = if hoist {
        "guarded_load_hoisted"
    } else {
        "guarded_load_valid"
    };
    let mut b = Fb::new(nm, &[I64]);
    let bid = b.buf_np("xs", ReadOnly, I64, None);
    b.buf_ag(bid, 0);
    let idx = b.pr("idx", I64, 0, i128::from(i64::MAX));
    let (mem0, len) = (b.mem0(), b.i(Op::SliceLen(bid)));
    let pred = b.cmp(Ult, idx, len);
    let f0 = |b: &mut Fb, _: &[usize]| vec![b.ci(I64, 0)];
    let f1 = |b: &mut Fb, a: &[usize]| {
        let (ld, gd) = if hoist {
            let l = b.ld(I64, a[0], bid, a[1]);
            (l, b.bc(I64, a[1], a[2]))
        } else {
            let g = b.bc(I64, a[1], a[2]);
            (b.ld(I64, a[0], bid, a[1]), g)
        };
        b.guard(ld, gd);
        vec![ld]
    };
    let out = b.gamma(pred, &[mem0, idx, len], &[I64], f0, f1);
    b.finish(out)
}

#[test]
fn knockout_6_proof_guard_dominance_survives_opt_vs_hoisted_past_guard() {
    let valid = build_guarded_load_fn(false);
    let hoisted = build_guarded_load_fn(true);
    let pre = verify_function(&valid).expect("valid verify");
    let opt = prove_and_optimize(&valid, AVX2).expect("valid opt");
    assert_eq!(opt.reg_map.spills, 0);
    let of = &opt.optimized.func;
    let total: usize = of.regions.iter().map(|r| r.proof_guards.len()).sum();
    assert!(total > 0);
    for reg in &of.regions {
        for (&op_id, &gd_id) in &reg.proof_guards {
            assert!(of.guard_dominates(reg.id, gd_id, op_id));
        }
    }
    let post = verify_function(of).expect("opt verify");
    assert!(!pre.witness.obligations.is_empty() && !post.witness.obligations.is_empty());
    let mut bufs = vec![vec![10, 20, 30]];
    assert_eq!(of.eval(&[1], &mut bufs).unwrap(), vec![20]);
    assert_eq!(of.eval(&[9], &mut bufs).unwrap(), vec![0]);
    let hv = verify_function(&hoisted);
    assert!(matches!(hv, Err(DangerSignal::HoistedPastGuard { .. })) && hv.is_err());
}

#[test]
fn knockout_7_cross_region_live_across_no_clobber() {
    let mut b = Fb::new("cross_region_live_across", &[I64]);
    let n = b.pr("n", I64, 1, 16);
    let (c0, c1) = (b.ci(I64, 0), b.ci(I64, 1));
    let (mut k, mut ea, mut eb, mut ga, mut gb) = (0, 0, 0, 0, 0);
    let tp = b.theta(&[c0, c0, c1, n], |b, ta| {
        k = ta[0];
        let s = b.i(Op::Add(ta[1], ta[3]));
        let pred = b.cmp(Lt, ta[3], s);
        let f0 = |b: &mut Fb, a: &[usize]| {
            ea = a[0];
            eb = b.i(Op::Add(a[0], a[0]));
            vec![eb]
        };
        let f1 = |b: &mut Fb, a: &[usize]| {
            ga = a[0];
            gb = b.i(Op::Mul(a[0], a[0]));
            vec![gb]
        };
        let clamped = b.gamma(pred, &[s], &[I64], f0, f1)[0];
        let kt = b.i(Op::Add(clamped, k));
        let na = b.i(Op::Add(ta[1], kt));
        let nk = b.i(Op::Add(k, ta[2]));
        let ct = b.cmp(Lt, nk, ta[3]);
        vec![ct, nk, na, ta[2], ta[3]]
    });
    let rm = allocate_registers(&b.finish(vec![tp[1]]), AVX2).expect("cross-region RA");
    assert_eq!(rm.spills, 0);
    for other in [ga, gb, ea, eb] {
        assert_ne!(rm.assignments[&k], rm.assignments[&other]);
    }
}

fn build_alias_commute_fn(ga: u16, gb: u16) -> Function {
    let mut b = Fb::new("alias_commute_load_cse", &[I64]);
    let b0 = b.buf_np("buf_a", MutNoAlias, I64, Some(4));
    let b1 = b.buf_np("buf_b", MutNoAlias, I64, Some(4));
    b.buf_ag(b0, ga);
    b.buf_ag(b1, gb);
    let x = b.pr("x", I64, 0, 1000);
    let (mem0, idx0) = (b.mem0(), b.ci(I64, 0));
    let l1 = b.ld(I64, mem0, b0, idx0);
    let s1 = b.st(mem0, b1, idx0, x);
    let l2 = b.ld(I64, s1, b0, idx0);
    let sum = b.i(Op::Add(l1, l2));
    b.finish(vec![sum])
}

#[test]
fn knockout_8_alias_zone_commutes_disjoint_and_fences_aliased() {
    let disj = build_alias_commute_fn(1, 2);
    let aliased = build_alias_commute_fn(1, 1);
    let unpart = build_alias_commute_fn(0, 0);
    let d_opt = prove_and_optimize(&disj, AVX2).expect("disjoint");
    let u_opt = prove_and_optimize(&unpart, AVX2).expect("unpart");
    let a_err = verify_function(&aliased);
    assert!(matches!(a_err, Err(DangerSignal::FaultAlias { .. })));
    let a_opt = optimize_function(&aliased, &d_opt.pre_fixpoint).expect("aliased");
    let is_ld = |o: &Op| matches!(o, Op::Load { .. });
    let dl = count_ops(&d_opt.optimized.func, is_ld);
    let al = count_ops(&a_opt.func, is_ld);
    let ul = count_ops(&u_opt.optimized.func, is_ld);
    assert!(dl == 1 && al == 2 && ul == 2 && dl != al && dl != ul);
    assert!(has_ax(&d_opt, AxiomId::CseIdentical));
    for func in [&d_opt.optimized.func, &u_opt.optimized.func, &a_opt.func] {
        let mut bufs = vec![vec![42, 0, 0, 0], vec![0, 0, 0, 0]];
        assert_eq!(func.eval(&[99], &mut bufs).unwrap(), vec![84]);
    }
}

fn build_nested_pure_vs_impure_gamma(impure: bool) -> Function {
    let nm = if impure {
        "impure_gamma_kept"
    } else {
        "pure_gamma_to_select"
    };
    let mut b = Fb::new(nm, &[I64, I64]);
    let bid = b.buf_np("tbl", LookupTable(4), I64, Some(4));
    b.buf_ag(bid, 0);
    let (x, y) = (b.pr("x", I64, -100, 100), b.pr("y", I64, -100, 100));
    let (mem0, c0, c1, c255) = (b.mem0(), b.ci(I64, 0), b.ci(I64, 1), b.ci(I64, 255));
    let lt = b.cmp(Lt, x, y);
    let f0 = |b: &mut Fb, a: &[usize]| vec![a[0], b.ci(I64, 0), a[4]];
    let f1 = |b: &mut Fb, a: &[usize]| {
        let neg = b.cmp(Lt, a[0], a[1]);
        let if0 = |b: &mut Fb, ia: &[usize]| {
            vec![if impure {
                b.ld(I64, ia[2], bid, ia[1])
            } else {
                ia[0]
            }]
        };
        let if1 = |_: &mut Fb, ia: &[usize]| vec![ia[1]];
        let ig = b.gamma(neg, &[a[0], a[1], a[4]], &[I64], if0, if1);
        vec![b.i(Op::Min(ig[0], a[3])), a[2], a[4]]
    };
    let gi = [x, c0, c1, c255, mem0];
    let gp = b.gamma(lt, &gi, &[I64, I64, M], f0, f1);
    b.finish(vec![gp[0], gp[1]])
}

#[test]
fn knockout_9_pure_gamma_to_select_and_bool_identity_vs_impure_gamma() {
    let pf = build_nested_pure_vs_impure_gamma(false);
    let imf = build_nested_pure_vs_impure_gamma(true);
    let po = prove_and_optimize(&pf, AVX2).expect("pure");
    let io = prove_and_optimize(&imf, AVX2).expect("impure");
    let (pof, iof) = (&po.optimized.func, &io.optimized.func);
    let is_g = |o: &Op| matches!(o, Op::Gamma { .. });
    let (pg, ig) = (count_ops(pof, is_g), count_ops(iof, is_g));
    assert!(pg == 0 && ig > 0 && pg != ig && has_ax(&po, AxiomId::PureGammaToSelect));

    let mut bs = Fb::new("select_bool_neg", &[B]);
    let (a, bv) = (bs.pt("a", I64), bs.pt("b", I64));
    let (c0, c1, lt) = (bs.ci(B, 0), bs.ci(B, 1), bs.cmp(Lt, a, bv));
    let sel = bs.sel(B, lt, c0, c1);
    let fs = bs.finish(vec![sel]);
    let fo = prove_and_optimize(&fs, AVX2).expect("select bool");
    let fof = &fo.optimized.func;
    assert_eq!(count_ops(fof, |o| matches!(o, Op::Select { .. })), 0);
    assert!(has_ax(&fo, AxiomId::SelectBoolIdentity));

    let mut bufs = vec![vec![7, 8, 9, 10]];
    for (xv, yv) in [(-5, 3), (0, 0), (12, 4), (4, 12)] {
        assert_eq!(
            pf.eval(&[xv, yv], &mut bufs).unwrap(),
            pof.eval(&[xv, yv], &mut bufs).unwrap()
        );
        assert_eq!(
            imf.eval(&[xv, yv], &mut bufs).unwrap(),
            iof.eval(&[xv, yv], &mut bufs).unwrap()
        );
        assert_eq!(
            fs.eval(&[xv, yv], &mut []).unwrap(),
            fof.eval(&[xv, yv], &mut []).unwrap()
        );
    }
}

#[test]
fn knockout_10_const_trip_theta_unroll_folds_lanes_vs_symbolic_theta() {
    let mut b = Fb::new("reverse_copy_8", &[I64]);
    let in_b = b.buf_np("src", ReadOnly, I64, Some(8));
    let out_b = b.buf_np("dst", MutNoAlias, I64, Some(8));
    b.buf_dom(in_b, 8, ValueDomain::top());
    b.buf_dom(out_b, 8, ValueDomain::top());
    b.buf_ag(in_b, 1);
    b.buf_ag(out_b, 2);
    let (mem0, c0, c1) = (b.mem0(), b.ci(I64, 0), b.ci(I64, 1));
    let (c7, c8) = (b.ci(I64, 7), b.ci(I64, 8));
    let (li, lo) = (b.i(Op::SliceLen(in_b)), b.i(Op::SliceLen(out_b)));
    let pred = b.cmp(Ult, c0, c8);
    let f0 = |b: &mut Fb, _: &[usize]| vec![b.ci(I64, 0)];
    let f1 = |b: &mut Fb, a: &[usize]| {
        let ti = [a[1], a[1], a[2], a[3], a[4], a[5], a[6], a[0]];
        let tp = b.theta(&ti, |b, ta| {
            let rev = b.i(Op::Sub(ta[3], ta[0]));
            let bci = b.bc(I64, rev, ta[5]);
            let val = b.ld(I64, ta[7], in_b, bci);
            b.guard(val, bci);
            let vp = b.i(Op::Add(val, ta[0]));
            let bco = b.bc(I64, ta[0], ta[6]);
            let nm = b.st(ta[7], out_b, bco, vp);
            b.guard(nm, bco);
            let na = b.i(Op::Add(ta[1], vp));
            let nk = b.i(Op::Add(ta[0], ta[2]));
            let ct = b.cmp(Ult, nk, ta[4]);
            vec![ct, nk, na, ta[2], ta[3], ta[4], ta[5], ta[6], nm]
        });
        vec![tp[1]]
    };
    let gi = [mem0, c0, c1, c7, c8, li, lo];
    let out = b.gamma(pred, &gi, &[I64], f0, f1);
    let f = b.finish(out);

    let fix = verify_function(&f).expect("verify");
    let st = unroll_function(&f, &fix).expect("unroll");
    let is_cf = |o: &Op| matches!(o, Op::Theta { .. } | Op::Gamma { .. });
    assert_eq!(count_ops(&st.func, is_cf), 0);

    let bundle = prove_and_optimize(&f, AVX2).expect("reverse_copy_8 opt");
    let opt = &bundle.optimized.func;
    let c_th = count_ops(opt, |o| matches!(o, Op::Theta { .. }));
    let c_gm = count_ops(opt, |o| matches!(o, Op::Gamma { .. }));
    assert_eq!((c_th, c_gm, count_bounds_checks(opt)), (0, 0, 0));

    let (mut llanes, mut slanes) = (Vec::new(), Vec::new());
    for &nid in &opt.regions[opt.root_region].nodes {
        match opt.nodes[nid].op {
            Op::Load { idx, .. } => match opt.nodes[idx].op {
                Op::ConstInt(lane) => llanes.push(lane),
                ref o => panic!("load idx: {o:?}"),
            },
            Op::Store { idx, .. } => match opt.nodes[idx].op {
                Op::ConstInt(lane) => slanes.push(lane),
                ref o => panic!("store idx: {o:?}"),
            },
            _ => {}
        }
    }
    assert!(llanes == vec![7, 6, 5, 4, 3, 2, 1, 0] && slanes == vec![0, 1, 2, 3, 4, 5, 6, 7]);
    let sc = SideCondition::ConstTripCount { trip_count: 8 };
    let u_ok = bundle.trace.steps.iter().any(|s| {
        s.axiom == AxiomId::ConstTripThetaUnroll
            && s.side_conditions.contains(&sc)
            && s.region != f.root_region
    });
    assert!(u_ok);

    let sym = build_cyclic_slice_acc(true);
    let sb = prove_and_optimize(&sym, AVX2).expect("sym opt");
    let s_th = count_ops(&sb.optimized.func, |o| matches!(o, Op::Theta { .. }));
    assert!(s_th == 1 && c_th != s_th);

    let mut ob0 = vec![vec![10, 20, 30, 40, 50, 60, 70, 80], vec![0; 8]];
    let mut ob1 = ob0.clone();
    assert_eq!(
        f.eval(&[], &mut ob0).unwrap(),
        opt.eval(&[], &mut ob1).unwrap()
    );
    assert_eq!(ob0[1], ob1[1]);
}

#[test]
fn knockout_11_u64_mersenne_rem_63_eliminates_rem() {
    let mk_diff = |nm: &str, lo: i128, hi: i128, hi_c: i128| {
        let mut b = Fb::new(nm, &[U64]);
        let last = b.pr("elem_idx_last", U64, lo, hi);
        let cur = b.pr("elem_idx", U64, 0, hi_c);
        let (diff, m63) = (b.u(Op::Sub(last, cur)), b.ci(U64, i64::MAX));
        let rem = b.u(Op::Rem(diff, m63));
        b.finish(vec![rem])
    };
    let is_m63 = |o: &Op| matches!(o, Op::MersenneRem { k: 63, .. });
    let f = mk_diff("u64_mersenne_63", 10, i128::from(i64::MAX), 10);
    let before = count_divs_rems(&f);
    assert_eq!(before, 1);
    let opt = prove_and_optimize(&f, AVX2).expect("mersenne63");
    let of = &opt.optimized.func;
    let after = count_divs_rems(of);
    assert!(after == 0 && before != after && count_ops(of, is_m63) > 0);
    let ms = opt
        .trace
        .steps
        .iter()
        .find(|s| s.axiom == AxiomId::MersenneRem)
        .unwrap();
    let m_ok = ms.side_conditions.iter().any(|sc| {
        matches!(sc, SideCondition::MersenneValid { k: 63, max_x } if *max_x <= i128::from(i64::MAX))
    });
    assert!(m_ok);
    for (a, bv) in [
        (10i64, 0),
        (i64::MAX, 0),
        (i64::MAX, 10),
        (100, 10),
        (10, 10),
    ] {
        assert_eq!(
            f.eval(&[a, bv], &mut []).unwrap(),
            of.eval(&[a, bv], &mut []).unwrap()
        );
    }

    let fw = mk_diff("u64_mersenne_63_wrapping", 0, 1_000_000, 1_000_000);
    let wo = prove_and_optimize(&fw, AVX2).expect("wrapping");
    let wof = &wo.optimized.func;
    assert!(count_divs_rems(wof) == 0 && count_ops(wof, is_m63) > 0);
    let ws = wo
        .trace
        .steps
        .iter()
        .find(|s| s.axiom == AxiomId::MersenneRem)
        .unwrap();
    let w_ok = ws.side_conditions.iter().any(|sc| {
        matches!(sc, SideCondition::MersenneValid { k: 63, max_x } if *max_x == i128::from(u64::MAX))
    });
    assert!(w_ok);
    assert!(
        fw.eval(&[0, 1], &mut []).unwrap() == vec![1]
            && wof.eval(&[0, 1], &mut []).unwrap() == vec![1]
    );

    let cases = [
        (
            "u64_m32",
            U64,
            ValueDomain::range(0, i128::from(u64::MAX)),
            32u8,
        ),
        (
            "u64_m13",
            U64,
            ValueDomain::range(0, i128::from(u64::MAX)),
            13u8,
        ),
        (
            "i64_m63",
            I64,
            ValueDomain::range(i128::from(i64::MIN), i128::from(i64::MAX)),
            63u8,
        ),
    ];
    for (nm, ty, dom, k) in cases {
        let mut bc = Fb::new(nm, &[ty]);
        let x = bc.p("x", ty, dom);
        let mc = bc.ci(ty, ((1u64 << u32::from(k)) - 1) as i64);
        let rem = bc.op(ty, Op::Rem(x, mc));
        let co = prove_and_optimize(&bc.finish(vec![rem]), AVX2).expect("cf");
        let cof = &co.optimized.func;
        assert!(
            count_divs_rems(cof) == 1
                && count_ops(cof, |o| matches!(o, Op::MersenneRem { .. })) == 0
        );
    }
}
