use std::time::Instant;

use zero::ir::BufAccess::{MutNoAlias as Mut, ReadOnly as Ro};
use zero::ir::CmpKind::{Eq, Ult};
use zero::ir::ElemTy::{I64, MemToken as M, U8, U16, U32, U64};
use zero::ir::{ArchProfile, Function, NodeId, Op};
use zero::opt::{
    MONOID_VEC_WIDTH_16, MONOID_VEC_WIDTH_32, MonoidEpilogueOp, MonoidFoldOp, MonoidVecKind,
    analyze_function, batch_lift_0d_to_1d, classify_monoid_theta,
    classify_monoid_theta_with_fixpoint, classify_vec_algebra, prove_and_optimize,
    strip_mine_monoid_function, verify_strip_mine_safety_dbm,
};

use crate::helpers::{Fb, afold, bps8, shell};

pub(super) fn build_conjunctive_ascii_bitor_loop(name: &str, unbounded: bool) -> Function {
    let mut b = Fb::new(name, &[U8]);
    let buf = b.buf_ro("bytes", U8, None);
    let (n, mem0, len) = (b.pr("n", U64, 0, 4096), b.mem0(), b.slen(buf));
    let (c0_u, c0_8) = (b.ci(U64, 0), b.ci(U8, 0));
    let (c1_8, c128_8) = (b.ci(U8, 1), b.ci(U8, 128));
    let p1 = b.cmp(Ult, c0_u, n);
    let ip = if unbounded {
        p1
    } else {
        let p2 = b.cmp(Ult, c0_u, len);
        b.b(Op::BitAnd(p1, p2))
    };
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        let th = b.theta(a, |b, ta| {
            let ld = b.ld_bc(U8, ta[0], buf, ta[1], len);
            let (nacc, (ni, cn)) = (b.op(U8, Op::BitOr(ta[2], ld)), b.step(ta[1], ta[3]));
            let cont = if unbounded {
                cn
            } else {
                let cl = b.cmp(Ult, ni, len);
                b.b(Op::BitAnd(cn, cl))
            };
            vec![cont, ta[0], ni, nacc, ta[3]]
        });
        vec![th[0], th[2]]
    };
    let f0 = |_: &mut Fb, a: &[NodeId]| vec![a[0], a[2]];
    let gp = b.gamma(ip, &[mem0, c0_u, c0_8, n], &[M, U8], f0, f1);
    let msk = b.op(U8, Op::BitAnd(gp[1], c128_8));
    let eq = b.cmp(Eq, msk, c0_8);
    let res = b.sel(U8, eq, c1_8, c0_8);
    b.finish(vec![res])
}

fn build_u16_add_rfc1071_loop() -> Function {
    let mut sh = shell(
        "opaque_u16_sum_fold",
        &[("words", U16, Ro)],
        &[(U32, 0)],
        U32,
    );
    let ld = sh.ld(0, U16);
    let wide = sh.cast(ld, U32);
    let nsum = sh.tb(U32, Op::Add(sh.t_accs[0], wide));
    let mut f = sh.close_mem(&[nsum]);
    let r = f.root_region;
    let s0 = f.regions[r].results[0];
    let c16 = f.push_node(r, U32, Op::ConstInt(16));
    let cm = f.push_node(r, U32, Op::ConstInt(65_535));
    let mut cur = s0;
    for _ in 0..2 {
        let lo = f.push_node(r, U32, Op::BitAnd(cur, cm));
        let hi = f.push_node(r, U32, Op::Ushr(cur, c16));
        cur = f.push_node(r, U32, Op::Add(lo, hi));
    }
    let inv = f.push_node(r, U32, Op::BitNot(cur));
    let res = f.push_node(r, U32, Op::BitAnd(inv, cm));
    f.set_results(r, vec![res]);
    f
}

fn build_u64_popcnt_loop() -> Function {
    let mut b = Fb::new("opaque_u64_popcnt_acc", &[U64]);
    let buf = b.buf_ro("bitmap", U64, None);
    let (mem0, len, c0) = (b.mem0(), b.slen(buf), b.ci(U64, 0));
    let pred = b.cmp(Ult, c0, len);
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        let th = b.theta(a, |b, ta| {
            let ld = b.ld(U64, ta[0], buf, ta[1]);
            let pop = b.op(U32, Op::Popcnt(ld));
            let pop64 = b.cast(pop, U64, false);
            let (nacc, (ni, cont)) = (b.u(Op::Add(ta[2], pop64)), b.step(ta[1], len));
            vec![cont, ta[0], ni, nacc]
        });
        vec![th[0], th[2]]
    };
    let f0 = |_: &mut Fb, a: &[NodeId]| vec![a[0], a[2]];
    let gp = b.gamma(pred, &[mem0, c0, c0], &[M, U64], f0, f1);
    b.finish(vec![gp[1]])
}

#[test]
fn positive_class1_assoc_fold_bitor_add_popcnt_and_name_invariance() {
    let fa = build_conjunctive_ascii_bitor_loop("alpha", false);
    let fb = build_conjunctive_ascii_bitor_loop("other_999", false);
    let t0 = Instant::now();
    let p1 = classify_monoid_theta(&fa).expect("BitOr");
    let us = t0.elapsed().as_micros();
    let p2 = classify_monoid_theta(&fb).expect("renamed");
    assert!(p1.kind == p2.kind && p1.branchless_inner == p2.branchless_inner && us < 10_000);
    let k_or = afold(MonoidFoldOp::BitOr, 8, 8, true);
    assert!(p1.kind == k_or && p1.branchless_inner && p1.dbm_bound_certified);
    let ep_ok = p1.epilogue_op == MonoidEpilogueOp::HighBitZeroBool;
    assert!(p1.vec_width_bytes == MONOID_VEC_WIDTH_32 && ep_ok);
    assert!(verify_strip_mine_safety_dbm(&fa, None, &p1));

    let opt = prove_and_optimize(&fa, ArchProfile::X86_64Avx2).expect("opt utf8");
    let popt = classify_monoid_theta_with_fixpoint(&opt.optimized.func, &opt.post_fixpoint);
    assert_eq!(popt.unwrap().kind, p1.kind);

    let bw_ops = [
        (MonoidFoldOp::BitAnd, Op::BitAnd as fn(NodeId, NodeId) -> Op),
        (MonoidFoldOp::BitXor, Op::BitXor),
    ];
    for (fop, mk) in bw_ops {
        let mut fu8 = build_conjunctive_ascii_bitor_loop("u8_bw", false);
        let pu8 = classify_monoid_theta(&fu8).unwrap();
        let bres = fu8.regions[pu8.theta_body].results[3];
        if let Op::BitOr(acc, ld) = fu8.nodes[bres].op {
            fu8.nodes[bres].op = mk(acc, ld);
        }
        let gid = pu8.outer_gamma.unwrap();
        let rns = &fu8.regions[fu8.root_region].nodes;
        let is_p1 = |&&id: &&usize| matches!(fu8.nodes[id].op, Op::Project { owner, index: 1 } if owner == gid);
        let aout = *rns.iter().find(is_p1).unwrap();
        fu8.set_results(fu8.root_region, vec![aout]);
        assert_eq!(
            classify_monoid_theta(&fu8).unwrap().kind,
            afold(fop, 8, 8, false)
        );

        let mut fu64 = build_u64_popcnt_loop();
        let tb = classify_monoid_theta(&fu64).unwrap().theta_body;
        let pres = fu64.regions[tb].results[3];
        if let Op::Add(acc, rhs) = fu64.nodes[pres].op
            && let Op::Cast { val, .. } = fu64.nodes[rhs].op
            && let Op::Popcnt(ld) = fu64.nodes[val].op
        {
            fu64.nodes[pres].op = mk(acc, ld);
        }
        let no_v = !classify_vec_algebra(&fu64).unwrap().is_avx2_lowerable();
        assert!(classify_monoid_theta(&fu64).is_none() && no_v);
    }

    let p_xdp = classify_monoid_theta(&build_u16_add_rfc1071_loop()).expect("Rfc1071");
    let ep_r = p_xdp.epilogue_op == MonoidEpilogueOp::Rfc1071Fold16;
    assert!(
        p_xdp.kind == afold(MonoidFoldOp::Add, 16, 32, false) && p_xdp.branchless_inner && ep_r
    );

    let f_pop = build_u64_popcnt_loop();
    let fix = analyze_function(&f_pop).expect("fix popcnt");
    let p_pop = classify_monoid_theta_with_fixpoint(&f_pop, &fix).expect("Popcnt");
    assert!(p_pop.kind == afold(MonoidFoldOp::Popcnt, 64, 64, false) && p_pop.branchless_inner);
    assert!(
        strip_mine_monoid_function(&f_pop, &fix)
            .unwrap()
            .unwrap()
            .changed
    );
}

#[test]
fn positive_class2_byte_pred_scan_and_class3_lut16_and_class4_masked_ring() {
    let mut bs = Fb::new("opaque_byte_find_first", &[U64]);
    let hay = bs.buf_ro("hay", U8, None);
    let (n, needle) = (bs.pr("n", U64, 0, 4096), bs.pr("needle", U8, 0, 255));
    let (m0, len, c0) = (bs.mem0(), bs.slen(hay), bs.ci(U64, 0));
    let (p1, p2) = (bs.cmp(Ult, c0, n), bs.cmp(Ult, c0, len));
    let pred = bs.b(Op::BitAnd(p1, p2));
    let sf0 = |_: &mut Fb, a: &[NodeId]| vec![a[0], a[2]];
    let sf1 = |b: &mut Fb, a: &[NodeId]| {
        let th = b.theta(a, |b, ta| {
            let ld = b.ld(U8, ta[0], hay, ta[1]);
            let (eqb, equ) = (b.cmp(Eq, ld, ta[4]), b.cmp(Eq, ta[2], ta[3]));
            let latch = b.b(Op::BitAnd(eqb, equ));
            let nf = b.sel(U64, latch, ta[1], ta[2]);
            let (ni, cn) = b.step(ta[1], ta[3]);
            let cl = b.cmp(Ult, ni, len);
            vec![b.b(Op::BitAnd(cn, cl)), ta[0], ni, nf, ta[3], ta[4]]
        });
        vec![th[0], th[2]]
    };
    let gp = bs.gamma(pred, &[m0, c0, n, n, needle], &[M, U64], sf0, sf1);
    let p_scan = classify_monoid_theta(&bs.finish(vec![gp[1]])).expect("BytePredScan");
    assert!(p_scan.kind == bps8() && !p_scan.branchless_inner);
    assert!(p_scan.dbm_bound_certified && p_scan.target_node.is_some());
    assert_eq!(p_scan.epilogue_op, MonoidEpilogueOp::FirstMatchIndexOrBound);

    let mut bh = Fb::new("opaque_hex_pair_0d", &[]);
    let src = bh.buf_ro("src", U8, Some(8));
    let outp = bh.buf_mut("out_pairs", U16, Some(8));
    (bh.f.bufs[0].lanes, bh.f.bufs[1].lanes) = (8, 8);
    bh.f.bufs[1].pre_init = false;
    let (mut hm, c4, c15) = (bh.mem0(), bh.ci(U8, 4), bh.ci(U8, 15));
    let (c10, c48, c87) = (bh.ci(U8, 10), bh.ci(U8, 48), bh.ci(U8, 87));
    let c8_16 = bh.ci(U16, 8);
    let nib_a = |b: &mut Fb, nib: NodeId| {
        let lt = b.cmp(Ult, nib, c10);
        let (d, h) = (b.op(U8, Op::Add(nib, c48)), b.op(U8, Op::Add(nib, c87)));
        b.sel(U8, lt, d, h)
    };
    for k in 0..8i64 {
        let idx = bh.ci(U64, k);
        let bv = bh.ld(U8, hm, src, idx);
        let (hi, lo) = (bh.op(U8, Op::Ushr(bv, c4)), bh.op(U8, Op::BitAnd(bv, c15)));
        let (hc, lc) = (nib_a(&mut bh, hi), nib_a(&mut bh, lo));
        let (h16, l16) = (bh.cast(hc, U16, false), bh.cast(lc, U16, false));
        let lsh = bh.op(U16, Op::Shl(l16, c8_16));
        let pk = bh.op(U16, Op::BitOr(h16, lsh));
        hm = bh.st(hm, outp, idx, pk);
    }
    let hex_1d = batch_lift_0d_to_1d(&bh.finish(vec![])).expect("batch_lift hex");
    let p_lut = classify_monoid_theta(&hex_1d).expect("Lut16Map");
    let k_lut = MonoidVecKind::Lut16Map {
        in_elem_bits: 8,
        out_elem_bits: 16,
    };
    assert!(p_lut.kind == k_lut && p_lut.branchless_inner && p_lut.dbm_bound_certified);
    assert!(p_lut.iv_stride == 8 && p_lut.vec_width_bytes == MONOID_VEC_WIDTH_16);
    assert_eq!(p_lut.epilogue_op, MonoidEpilogueOp::None);

    let mut br = Fb::new("opaque_ring_stride", &[U64]);
    let (r0, r1) = (br.buf_ro("avail", U16, None), br.buf_ro("flags", U16, None));
    let (rn, aidx) = (br.pr("n", U64, 0, 4096), br.pr("avail_idx", U16, 0, 65535));
    let rmask = br.pr("ring_mask", U16, 0, 255);
    let (rm0, l0, l1, rc0) = (br.mem0(), br.slen(r0), br.slen(r1), br.ci(U64, 0));
    let (pn, pl0) = (br.cmp(Ult, rc0, rn), br.cmp(Ult, rc0, l0));
    let pl1 = br.cmp(Ult, rc0, l1);
    let pa = br.b(Op::BitAnd(pn, pl0));
    let rpred = br.b(Op::BitAnd(pa, pl1));
    let rf1 = |b: &mut Fb, a: &[NodeId]| {
        let th = b.theta(a, |b, ta| {
            let iu16 = b.cast(ta[1], U16, false);
            let su16 = b.op(U16, Op::Add(ta[4], iu16));
            let slu16 = b.op(U16, Op::BitAnd(su16, ta[5]));
            let slot = b.cast(slu16, U64, false);
            let (g0, g1) = (b.cmp(Ult, slot, l0), b.cmp(Ult, slot, l1));
            let ib = b.b(Op::BitAnd(g0, g1));
            let if0 = |_: &mut Fb, ia: &[NodeId]| vec![ia[0], ia[1]];
            let if1 = |b: &mut Fb, ia: &[NodeId]| {
                let (v0, v1) = (b.ld(U16, ia[0], r0, ia[2]), b.ld(U16, ia[0], r1, ia[2]));
                let x0 = b.op(U16, Op::BitXor(v0, v1));
                let x1 = b.op(U16, Op::BitXor(x0, ia[3]));
                let x64 = b.cast(x1, U64, false);
                vec![ia[0], b.u(Op::Add(ia[1], x64))]
            };
            let ig = b.gamma(ib, &[ta[0], ta[2], slot, slu16], &[M, U64], if0, if1);
            let (ni, cn) = b.step(ta[1], ta[3]);
            let (cl0, cl1) = (b.cmp(Ult, ni, l0), b.cmp(Ult, ni, l1));
            let ca = b.b(Op::BitAnd(cn, cl0));
            let cc = b.b(Op::BitAnd(ca, cl1));
            vec![cc, ig[0], ni, ig[1], ta[3], ta[4], ta[5]]
        });
        vec![th[0], th[2]]
    };
    let rgi = [rm0, rc0, rc0, rn, aidx, rmask];
    let rgp = br.gamma(rpred, &rgi, &[M, U64], sf0, rf1);
    let p_ring = classify_monoid_theta(&br.finish(vec![rgp[1]])).expect("MaskedRingStride");
    let k_ring = MonoidVecKind::MaskedRingStride {
        op: MonoidFoldOp::Add,
        elem_bits: 16,
        acc_bits: 64,
    };
    assert!(p_ring.kind == k_ring && p_ring.branchless_inner);
    assert!(p_ring.target_node.is_some() && p_ring.mask_node.is_some());
}

fn build_bad_loop(kind: u8) -> Function {
    let mut b = Fb::new("counterfactual_bad", &[I64]);
    let b0 = b.buf_ex("a", if kind >= 6 { Mut } else { Ro }, I64, None, true);
    let b1 = b.buf_mut("b", I64, None);
    b.buf_ag(b1, 0);
    let (m0, l0, l1) = (b.mem0(), b.slen(b0), b.slen(b1));
    let (c0, c0_i) = (b.ci(U64, 0), b.ci(I64, 0));
    let (p0, p1) = (b.cmp(Ult, c0, l0), b.cmp(Ult, c0, l1));
    let pred = b.b(Op::BitAnd(p0, p1));
    let f0 = |_: &mut Fb, a: &[NodeId]| vec![a[0], a[2]];
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        let th = b.theta(a, |b, ta| {
            let (mut om, ld) = (ta[0], b.ld(I64, ta[0], b0, ta[1]));
            let na = match kind {
                0 => {
                    let c3 = b.ci(I64, 3);
                    let m = b.i(Op::Mul(ta[2], c3));
                    b.i(Op::Add(m, ld))
                }
                1 => b.i(Op::Sub(ta[2], ld)),
                2 => b.i(Op::Div(ta[2], ld)),
                3 => b.i(Op::Rem(ta[2], ld)),
                4 => {
                    let (x, c1) = (b.i(Op::BitXor(ta[2], ld)), b.ci(I64, 1));
                    let poly = b.ci(I64, 0x82F6_3B78);
                    let (sh, bit) = (b.i(Op::Ushr(x, c1)), b.i(Op::BitAnd(x, c1)));
                    let neg = b.i(Op::Neg(bit));
                    let msk = b.i(Op::BitAnd(poly, neg));
                    b.i(Op::BitXor(sh, msk))
                }
                5 => {
                    om = b.he(M, ta[0], 1, vec![ld]);
                    b.i(Op::Add(ta[2], ld))
                }
                6 => {
                    om = b.st(ta[0], b1, ta[1], ld);
                    b.i(Op::Add(ta[2], ld))
                }
                _ => {
                    let c1u = b.ci(U64, 1);
                    let pidx = b.u(Op::Sub(ta[1], c1u));
                    let pld = b.ld(I64, ta[0], b0, pidx);
                    let p1v = b.add_c(pld, 1);
                    om = b.st(ta[0], b0, ta[1], p1v);
                    ta[2]
                }
            };
            let (ni, q0) = b.step(ta[1], l0);
            let q1 = b.cmp(Ult, ni, l1);
            vec![b.b(Op::BitAnd(q0, q1)), om, ni, na]
        });
        vec![th[0], th[2]]
    };
    let gp = b.gamma(pred, &[m0, c0, c0_i], &[M, I64], f0, f1);
    b.finish(vec![gp[1]])
}

#[test]
fn negative_counterfactuals_fail_closed_none() {
    let unb = build_conjunctive_ascii_bitor_loop("unb", true);
    let bnd = build_conjunctive_ascii_bitor_loop("bnd", false);
    assert!(classify_monoid_theta(&bnd).is_some() && classify_monoid_theta(&unb).is_none());
    for kind in 0..8u8 {
        assert!(
            classify_monoid_theta(&build_bad_loop(kind)).is_none(),
            "kind {kind}"
        );
    }
}
