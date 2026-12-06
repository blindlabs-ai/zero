use std::collections::BTreeSet;

use zero::ir::BufAccess::MutNoAlias as Mut;
use zero::ir::CmpKind::{self, Eq, Ge, Gt, Lt, Uge, Ugt, Ult};
use zero::ir::ElemTy::{Bool as B, I64, MemToken as M, U8, U64};
use zero::ir::{ArchProfile, Function, NodeId, ObligationKind, Op, RvsdgModule, SafetyWitness};
use zero::opt::fixpoint::audit_fast::prove_audit_fast;
use zero::opt::hot_path_split::{
    ThetaHotPathClass, classify_theta_hot_path, split_pure_hot_path_cold_exit_thetas,
};
use zero::opt::{
    AlgebraFoldOp, MonoidEpilogueOp, VecAlgebraKind, classify_monoid_theta, classify_vec_algebra,
    monoid_plan_signature, prove_and_optimize, vec_algebra_kind_tag, vec_algebra_plan_signature,
};
use zero::tcb::check_safety;

use crate::helpers::{
    Fb, eval_with_oracle, find_thetas, fmf, is_oob, is_ovf, is_shift, splitmix64,
    verify_opt_and_tcb,
};
use crate::monoid_vec::build_conjunctive_ascii_bitor_loop;

const ORACLE_CFG: (u32, i64, i64, u16) = (12, 13, 7, 0x7F);

fn build_bitmap_shaped_fn(name: &str, bound: i64, mode: u8) -> Function {
    let mut b = Fb::new(name, &[I64]);
    let blen = if mode == 1 { 8 } else { 16 };
    for id in 0..2u8 {
        let bid = b.buf_np(&format!("arr_{id}"), Mut, U8, Some(blen));
        b.buf_dom(bid, blen as u16, U8.natural_domain());
        b.f.bufs[bid as usize].alias_group = u16::from(id) + 1;
    }
    let (mem0, c0) = (b.mem0(), b.ci(I64, 0));
    let cb = b.ci(I64, bound);
    let init_p = b.cmp(Lt, c0, cb);
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        b.theta(a, |b, ta| {
            let (tb_b, c15) = (b.ci(I64, bound), b.ci(I64, 15));
            let c4 = b.ci(I64, 4);
            let lo = b.i(Op::BitAnd(ta[0], c15));
            let hi = b.i(Op::Shr(ta[0], c4));
            let mc = if mode == 4 {
                let lt = b.cmp_c(Lt, ta[0], 128);
                b.sa(ta[1], lt, ObligationKind::ExplicitAssert)
            } else {
                ta[1]
            };
            let low_h = b.cmp_c(Lt, ta[0], 128);
            let arm = |buf: u8, arm_m: u8| {
                move |b: &mut Fb, ga: &[NodeId]| {
                    let c1 = b.ci(I64, 1);
                    let sh = match arm_m {
                        2 => ga[1],
                        3 => b.ci(I64, 64),
                        _ => ga[0],
                    };
                    let mask = b.i(Op::Shl(c1, sh));
                    let idx_u = b.cast(ga[2], U64, false);
                    let sl = b.slen(buf);
                    let chk = b.bc(U64, idx_u, sl);
                    let ld = b.ld(U8, ga[3], buf, chk);
                    let m8 = b.cast(mask, U8, false);
                    let or = b.op(U8, Op::BitOr(ld, m8));
                    vec![ga[1], b.st(ga[3], buf, chk, or)]
                }
            };
            let (a0, a1) = (arm(1, mode), arm(0, 0));
            let ig = b.gamma(low_h, &[hi, ta[0], lo, mc], &[I64, M], a0, a1);
            let (ni, cont) = b.step(ig[0], tb_b);
            vec![cont, ni, ig[1]]
        })
    };
    let f0 = |_: &mut Fb, a: &[NodeId]| vec![a[0], a[1]];
    let gp = b.gamma(init_p, &[c0, mem0], &[I64, M], f0, f1);
    b.finish(vec![gp[0]])
}

fn build_nested_theta_bitmap_fn(name: &str, ob: i64, ib: i64) -> Function {
    let mut b = Fb::new(name, &[I64]);
    let bid = b.buf_np("arr_0", Mut, U8, Some(16));
    b.buf_dom(bid, 16, U8.natural_domain());
    b.f.bufs[0].alias_group = 1;
    let (c0, mem0) = (b.ci(I64, 0), b.mem0());
    let oth = b.theta(&[c0, c0, mem0], |b, oa| {
        let ic0 = b.ci(I64, 0);
        let ith = b.theta(&[ic0, oa[1], oa[2]], |b, ia| {
            let (c15, c4) = (b.ci(I64, 15), b.ci(I64, 4));
            let c1 = b.ci(I64, 1);
            let lo = b.i(Op::BitAnd(ia[0], c15));
            let hi = b.i(Op::Shr(ia[0], c4));
            let mask = b.i(Op::Shl(c1, hi));
            let idx_u = b.cast(lo, U64, false);
            let sl = b.slen(0);
            let chk = b.bc(U64, idx_u, sl);
            let ld = b.ld(U8, ia[2], 0, chk);
            let m8 = b.cast(mask, U8, false);
            let or = b.op(U8, Op::BitOr(ld, m8));
            let st = b.st(ia[2], 0, chk, or);
            let nacc = b.i(Op::BitOr(ia[1], mask));
            let ilim = b.ci(I64, ib);
            let (nj, ic) = b.step(ia[0], ilim);
            vec![ic, nj, nacc, st]
        });
        let olim = b.ci(I64, ob);
        let (noi, oc) = b.step(oa[0], olim);
        vec![oc, noi, ith[1], ith[2]]
    });
    b.finish(vec![oth[1]])
}

#[test]
fn build_bitmap_shaped_and_nested_theta_pass_opt_and_tcb() {
    let bm = build_bitmap_shaped_fn("build_bitmap_shaped", 256, 0);
    let opt = verify_opt_and_tcb(&bm, false);
    let regs = opt.pre_fixpoint.witness.regions.values();
    let has_255 = regs
        .filter_map(|r| r.loop_invariant.as_ref())
        .flat_map(|st| st.values.values())
        .any(|d| d.lo == 0 && d.hi == 255);
    assert!(has_255);
    let nested = build_nested_theta_bitmap_fn("nested_theta_bitmap", 8, 256);
    verify_opt_and_tcb(&nested, false);
    verify_opt_and_tcb(&nested, true);
}

#[test]
fn vec_algebra_plan_signature_deterministic_and_distinct_across_5_oos_variants() {
    let add = AlgebraFoldOp::Add;
    let kinds = [
        fmf(add, 16, 64, 2),
        VecAlgebraKind::PopcountBitmap {
            elem_bits: 64,
            acc_bits: 64,
            slice_count: 2,
        },
        VecAlgebraKind::ArgMax {
            elem_bits: 32,
            idx_bits: 64,
            is_min: false,
            signed: true,
        },
        VecAlgebraKind::PrefixScan {
            op: add,
            elem_bits: 32,
            acc_bits: 32,
            inclusive: true,
        },
        VecAlgebraKind::TwoAccFold {
            op1: add,
            op2: add,
            elem_bits: 8,
            acc1_bits: 32,
            acc2_bits: 32,
            coupled_adler: true,
        },
    ];
    let f_ref = build_conjunctive_ascii_bitor_loop("sig_ref", false);
    let (leg, lifted) = (
        classify_monoid_theta(&f_ref).unwrap(),
        classify_vec_algebra(&f_ref).unwrap(),
    );
    assert_eq!(
        vec_algebra_plan_signature(&lifted),
        monoid_plan_signature(&leg)
    );

    let (mut sigs, mut tags) = (BTreeSet::new(), BTreeSet::new());
    for (idx, kind) in kinds.iter().enumerate() {
        let mut p = lifted.clone();
        (p.kind, p.theta_node, p.epilogue_op, p.legacy_plan) =
            (kind.clone(), 10 + idx, MonoidEpilogueOp::Identity, None);
        let sa = vec_algebra_plan_signature(&p);
        assert!(
            sa == vec_algebra_plan_signature(&p.clone())
                && sa.kind_tag == vec_algebra_kind_tag(kind)
        );
        sigs.insert((
            sa.kind_tag.clone(),
            sa.epilogue_tag,
            sa.iv_stride,
            sa.slice_count,
            sa.branchless_inner,
        ));
        tags.insert(sa.kind_tag);
    }
    assert!(sigs.len() == 5 && tags.len() == 5);
}

#[test]
fn splitmix64_counterfactual_theta_bounds_sensitivity() {
    let (mut s1, mut s2) = (0x9E37_79B9_7F4A_7C15, 0xBF58_476D_1CE4_E5B9);
    let b1 = 16 + (splitmix64(&mut s1) % 128) as i64;
    let mut b2 = 16 + (splitmix64(&mut s2) % 128) as i64;
    if b1 == b2 {
        b2 += 17;
    }
    let r1 = verify_opt_and_tcb(&build_bitmap_shaped_fn("s1", b1, 0), false);
    let r2 = verify_opt_and_tcb(&build_bitmap_shaped_fn("s2", b2, 0), false);
    let hi_set = |r: &zero::opt::VerifiedOptResult| -> BTreeSet<i128> {
        r.pre_fixpoint
            .witness
            .regions
            .values()
            .filter_map(|i| i.loop_invariant.as_ref())
            .flat_map(|st| st.values.values().map(|d| d.hi))
            .collect()
    };
    let (h1, h2) = (hi_set(&r1), hi_set(&r2));
    assert!(h1.contains(&(i128::from(b1) - 1)) && h2.contains(&(i128::from(b2) - 1)) && h1 != h2);
}

#[test]
fn negative_knockouts_reject_overflow_oob_shift_and_safety_assert() {
    let (arch, ew) = (ArchProfile::X86_64Avx2, SafetyWitness::default());
    let mut bo = Fb::new("theta_checked_overflow", &[I64]);
    let (c0, big) = (bo.ci(I64, 0), bo.ci(I64, i64::MAX / 2));
    let th = bo.theta(&[c0, big, big], |b, ta| {
        let (nacc, c8) = (b.chk(I64, Op::Add(ta[1], ta[2])), b.ci(I64, 8));
        let (ni, cont) = b.step(ta[0], c8);
        vec![cont, ni, nacc, ta[2]]
    });
    let ovf = bo.finish(vec![th[1]]);
    assert!(prove_and_optimize(&ovf, arch).as_ref().is_err_and(is_ovf));
    assert!(check_safety(&RvsdgModule::single(ovf), &ew).is_err());

    for (m, tag) in [(1u8, 0u8), (2, 1), (3, 1), (4, 2)] {
        let bad = build_bitmap_shaped_fn("ko", 256, m);
        let res = prove_and_optimize(&bad, arch);
        assert!(match tag {
            0 => res.as_ref().is_err_and(is_oob),
            1 => res.as_ref().is_err_and(is_shift),
            _ => res.is_err(),
        });
        assert!(check_safety(&RvsdgModule::single(bad), &ew).is_err());
    }
}

fn ld_u8_i(b: &mut Fb, mem: NodeId, buf: u8, idx: NodeId) -> NodeId {
    let len = b.op(I64, Op::SliceLen(buf));
    let u = b.ld_bc(U8, mem, buf, idx, len);
    b.cast(u, I64, false)
}

fn build_multiarm_cold_exit_fn(name: &str, arms: usize, cold_mask: u8, imp: bool) -> Function {
    let mut b = Fb::new(name, &[I64]);
    let buf = b.buf_mut("data", U8, Some(16));
    b.buf_dom(buf, 16, U8.natural_domain());
    b.f.bufs[0].alias_group = 1;
    let (key, mem0, c0) = (b.pr("key", I64, 0, 255), b.mem0(), b.ci(I64, 0));
    let th = b.theta(&[mem0, c0, c0, key], |b, ta| {
        let tlen = b.op(I64, Op::SliceLen(buf));
        let bi = ld_u8_i(b, ta[0], buf, ta[1]);
        let (xv, msk) = (b.i(Op::BitXor(bi, ta[3])), b.ci(I64, (arms as i64) - 1));
        let sel = b.i(Op::BitAnd(xv, msk));
        let mut brs = Vec::with_capacity(arms);
        for a in 0..arms {
            let br = b.br(a, &[M, I64, I64, I64], |b, ba| {
                if ((cold_mask >> a) & 1) != 0 {
                    let h = b.he(I64, ba[0], 0x0300 + a as u16, vec![ba[1], ba[2]]);
                    let nacc = b.i(Op::Add(ba[2], h));
                    let (cc, ni) = if imp {
                        let bl = b.op(I64, Op::SliceLen(buf));
                        (b.cmp(Lt, ba[1], bl), b.add_c(ba[1], 1))
                    } else {
                        (b.ci(B, 0), ba[1])
                    };
                    vec![cc, ba[0], ni, nacc]
                } else {
                    let term = b.add_c(ba[3], (a as i64) + 1);
                    vec![
                        b.ci(B, 1),
                        ba[0],
                        b.add_c(ba[1], 1),
                        b.i(Op::Add(ba[2], term)),
                    ]
                }
            });
            brs.push(br);
        }
        let (_, gp) = b.gamma_raw(sel, &[ta[0], ta[1], ta[2], bi], brs, &[B, M, I64, I64]);
        let ib = b.cmp(Lt, gp[2], tlen);
        vec![b.b(Op::BitAnd(gp[0], ib)), gp[1], gp[2], gp[3], ta[3]]
    });
    b.finish(vec![th[2]])
}

fn build_nested_cold_cascade_fn(name: &str, imp: bool) -> Function {
    let mut b = Fb::new(name, &[I64]);
    let buf = b.buf_mut("data", U8, Some(16));
    b.buf_dom(buf, 16, U8.natural_domain());
    b.f.bufs[0].alias_group = 1;
    let (t2, mem0, c0) = (b.pr("t2", I64, 0, 255), b.mem0(), b.ci(I64, 0));
    let th = b.theta(&[mem0, c0, c0, t2], |b, ta| {
        let tlen = b.op(I64, Op::SliceLen(buf));
        let byte = ld_u8_i(b, ta[0], buf, ta[1]);
        let opred = b.cmp_c(Ge, byte, 64);
        let f0 = |b: &mut Fb, a: &[NodeId]| {
            vec![b.ci(B, 1), a[0], b.add_c(a[1], 1), b.i(Op::Add(a[2], a[3]))]
        };
        let f1 = |b: &mut Fb, a: &[NodeId]| {
            let (pre, ipred) = (b.add_c(a[2], 3), b.cmp(Eq, a[3], a[4]));
            let if0 = |b: &mut Fb, ia: &[NodeId]| {
                vec![
                    b.ci(B, 1),
                    ia[0],
                    b.add_c(ia[1], 1),
                    b.i(Op::Add(ia[2], ia[3])),
                ]
            };
            let if1 = |b: &mut Fb, ia: &[NodeId]| {
                let h = b.he(I64, ia[0], 0x0401, vec![ia[1], ia[2]]);
                let ni = if imp { b.add_c(ia[1], 1) } else { ia[1] };
                vec![b.ci(B, i64::from(imp)), ia[0], ni, b.i(Op::Add(ia[2], h))]
            };
            let ig = b.gamma(ipred, &[a[0], a[1], pre, a[3]], &[B, M, I64, I64], if0, if1);
            vec![ig[0], ig[1], ig[2], b.add_c(ig[3], 5)]
        };
        let og = b.gamma(
            opred,
            &[ta[0], ta[1], ta[2], byte, ta[3]],
            &[B, M, I64, I64],
            f0,
            f1,
        );
        let ib = b.cmp(Lt, og[2], tlen);
        vec![b.b(Op::BitAnd(og[0], ib)), og[1], og[2], og[3], ta[3]]
    });
    b.finish(vec![th[2]])
}

fn check_split_parity(func: &Function, mut s: u64, extras: &[i64]) {
    let mut sp = func.clone();
    assert!(split_pure_hot_path_cold_exit_thetas(&mut sp).split_hot_cold >= 1);
    for n in &sp.nodes {
        if let Op::Gamma { branches, .. } = &n.op {
            assert_eq!(branches.len(), 2);
        }
    }
    assert!(
        find_thetas(&sp)
            .into_iter()
            .all(|t| classify_theta_hot_path(&sp, t) == ThetaHotPathClass::PureWhole)
    );
    let b0: Vec<_> = (0..16).map(|_| (splitmix64(&mut s) % 256) as i64).collect();
    let b1: Vec<_> = (0..16).map(|_| (splitmix64(&mut s) % 256) as i64).collect();
    assert_ne!(b0, b1);
    let mut outs = Vec::new();
    for buf in [&b0, &b1] {
        for &ex in extras {
            let sl = std::slice::from_ref(buf);
            let orig = eval_with_oracle(func, &[0, ex], sl, ORACLE_CFG);
            assert_eq!(orig, eval_with_oracle(&sp, &[0, ex], sl, ORACLE_CFG));
            outs.push(orig.0[0]);
        }
    }
    assert!(outs.windows(2).any(|w| w[0] != w[1]));
    verify_opt_and_tcb(func, false);
}

#[test]
fn multiarm_and_nested_hot_path_split_end_to_end_with_knockout() {
    let f3 = build_multiarm_cold_exit_fn("multiarm3", 3, 0b010, false);
    let c3 = classify_theta_hot_path(&f3, find_thetas(&f3)[0]);
    assert!(matches!(
        c3,
        ThetaHotPathClass::PureHotPathColdExit { cold_arm: 1, .. }
    ));
    check_split_parity(&f3, 0x1111_2222_3333_4444, &[0, 3, 7]);

    let f4 = build_multiarm_cold_exit_fn("multiarm4", 4, 0b1010, false);
    let c4 = classify_theta_hot_path(&f4, find_thetas(&f4)[0]);
    assert!(matches!(c4, ThetaHotPathClass::PureHotPathColdExit { .. }));
    check_split_parity(&f4, 0x5555_6666_7777_8888, &[0, 1, 5]);

    let fnest = build_nested_cold_cascade_fn("nested_cascade", false);
    let cn = classify_theta_hot_path(&fnest, find_thetas(&fnest)[0]);
    assert!(matches!(cn, ThetaHotPathClass::PureHotPathColdExit { .. }));
    check_split_parity(&fnest, 0x9999_AAAA_BBBB_CCCC, &[128, 200, 255]);

    let bads = [
        build_multiarm_cold_exit_fn("bad3", 3, 0b010, true),
        build_nested_cold_cascade_fn("badn", true),
    ];
    for mut bad in bads {
        assert_eq!(
            classify_theta_hot_path(&bad, find_thetas(&bad)[0]),
            ThetaHotPathClass::ImpureHotPath
        );
        assert_eq!(
            split_pure_hot_path_cold_exit_thetas(&mut bad).split_hot_cold,
            0
        );
    }
}

fn build_post_loop_gamma_vec_fn(name: &str, mode: u8) -> Function {
    let mut b = Fb::new(name, &[I64]);
    let buf = b.buf_ro("src", U8, Some(16));
    b.buf_dom(buf, 16, U8.natural_domain());
    let (flag, mem0, c0) = (b.pr("flag", B, 0, 1), b.mem0(), b.ci(I64, 0));
    let len = b.op(I64, Op::SliceLen(buf));
    let mk_th = |b: &mut Fb, im: NodeId, lim: NodeId| {
        let th = b.theta(&[c0, c0, im, lim], |b, ta| {
            let ld = ld_u8_i(b, ta[2], buf, ta[0]);
            let sh = b.add_c(ld, 1);
            let (nacc, (ni, cont)) = (b.i(Op::Add(ta[1], sh)), b.step(ta[0], ta[3]));
            vec![cont, ni, nacc, ta[2], ta[3]]
        });
        (th[1], th[2])
    };
    let mk_post = |b: &mut Fb, pred: NodeId, acc: NodeId, mem: NodeId, arms: usize| {
        let mut brs = Vec::with_capacity(arms);
        for bi in 0..arms {
            brs.push(b.br(bi, &[I64, M], |b, ba| {
                if bi == 0 {
                    vec![ba[0]]
                } else {
                    let h = b.he(I64, ba[1], 0x0500 + bi as u16, vec![ba[0]]);
                    vec![b.i(Op::Add(ba[0], h))]
                }
            }));
        }
        b.gamma_raw(pred, &[acc, mem], brs, &[I64]).1[0]
    };
    let out = match mode {
        0 => {
            let (a, m) = mk_th(&mut b, mem0, len);
            mk_post(&mut b, flag, a, m, 2)
        }
        1 => {
            let nz = b.cmp(Gt, len, c0);
            let f0 = |_: &mut Fb, ba: &[NodeId]| vec![ba[0]];
            let f1 = |b: &mut Fb, ba: &[NodeId]| {
                let (a, m) = mk_th(b, ba[1], ba[2]);
                vec![mk_post(b, ba[3], a, m, 2)]
            };
            b.gamma(nz, &[c0, mem0, len, flag], &[I64], f0, f1)[0]
        }
        2 => {
            let pre = mk_post(&mut b, flag, c0, mem0, 2);
            let (a, _) = mk_th(&mut b, mem0, len);
            b.i(Op::Add(pre, a))
        }
        _ => {
            let (a, m) = mk_th(&mut b, mem0, len);
            mk_post(&mut b, c0, a, m, 3)
        }
    };
    b.finish(vec![out])
}

#[test]
fn post_loop_gamma_locate_theta_site_vec_algebra_and_opt_asm_zero() {
    for (nm, m) in [("post_root", 0), ("post_br1", 1)] {
        let f = build_post_loop_gamma_vec_fn(nm, m);
        assert!(classify_monoid_theta(&f).is_none());
        let plan = classify_vec_algebra(&f).expect(nm);
        assert!(
            matches!(plan.kind, VecAlgebraKind::FusedMapFold { .. }) && plan.dbm_bound_certified
        );
        verify_opt_and_tcb(&f, false);
    }
    for (nm, m) in [("bad_pre", 2), ("bad_3arm", 3)] {
        let bad = build_post_loop_gamma_vec_fn(nm, m);
        assert!(classify_monoid_theta(&bad).is_none() && classify_vec_algebra(&bad).is_err());
    }
}

fn build_monotonic_u64_loop_fn(name: &str, use_sl: bool, cb: i64, start_z: bool) -> Function {
    let mut b = Fb::new(name, &[U64]);
    let buf = use_sl.then(|| {
        let id = b.buf_ro("arr", U8, Some(32));
        b.buf_dom(id, 32, U8.natural_domain());
        id
    });
    let (mem0, cs) = (b.mem0(), b.ci(U64, i64::from(!start_z)));
    let (c0, c1r) = (b.ci(U64, 0), b.ci(U64, 1));
    let bnd = match buf {
        Some(id) => {
            let sl = b.op(I64, Op::SliceLen(id));
            b.cast(sl, U64, false)
        }
        None => b.ci(U64, cb),
    };
    let gpred = b.cmp(Ult, c1r, bnd);
    let f1 = |b: &mut Fb, ba: &[NodeId]| {
        let th = b.theta(&[ba[3], ba[0], ba[1], ba[2]], |b, ta| {
            let c1 = b.ci(U64, 1);
            let im1 = b.chk(U64, Op::Sub(ta[0], c1));
            let term = match buf {
                Some(id) => {
                    let ii = b.cast(im1, I64, false);
                    let ld = ld_u8_i(b, ta[2], id, ii);
                    b.cast(ld, U64, false)
                }
                None => im1,
            };
            let (nacc, ni) = (b.u(Op::Add(ta[1], term)), b.chk(U64, Op::Add(ta[0], c1)));
            vec![b.cmp(Ult, ni, ta[3]), ni, nacc, ta[2], ta[3]]
        });
        vec![th[1]]
    };
    let f0 = |_: &mut Fb, ba: &[NodeId]| vec![ba[0]];
    let out = b.gamma(gpred, &[c0, mem0, bnd, cs], &[U64], f0, f1);
    b.finish(vec![out[0]])
}

#[test]
fn monotonic_u64_induction_lo_ge_1_and_knockout() {
    let sf = build_monotonic_u64_loop_fn("u64_sl_lo1", true, 0, false);
    let (full, fast) = (
        verify_opt_and_tcb(&sf, false),
        verify_opt_and_tcb(&sf, true),
    );
    let mut s = 0x243F_6A88_85A3_08D3u64;
    let b1: Vec<_> = (0..32).map(|_| (splitmix64(&mut s) % 256) as i64).collect();
    let b2: Vec<_> = (0..32).map(|_| (splitmix64(&mut s) % 256) as i64).collect();
    assert_ne!(b1, b2);
    let e1 = eval_with_oracle(&sf, &[0], &[b1], ORACLE_CFG).0;
    let e2 = eval_with_oracle(&sf, &[0], &[b2], ORACLE_CFG).0;
    assert_ne!(e1, e2);
    for res in [&full, &fast] {
        let regs = res.pre_fixpoint.witness.regions.values();
        let ok = regs.filter_map(|r| r.loop_invariant.as_ref()).any(|st| {
            st.values
                .values()
                .any(|d| d.lo == 1 && d.hi < i128::from(u64::MAX))
        });
        assert!(ok);
    }
    let cf = build_monotonic_u64_loop_fn("u64_const_lo1", false, 32, false);
    verify_opt_and_tcb(&cf, false);
    verify_opt_and_tcb(&cf, true);

    let bad = build_monotonic_u64_loop_fn("u64_bad0", true, 0, true);
    let arch = ArchProfile::X86_64Avx2;
    assert!(prove_and_optimize(&bad, arch).as_ref().is_err_and(is_ovf));
    assert!(prove_audit_fast(&bad, arch).as_ref().is_err_and(is_ovf));
    assert!(check_safety(&RvsdgModule::single(bad), &SafetyWitness::default()).is_err());
}

fn build_dbm_sub_gamma_fn(name: &str, cmp: CmpKind, guarded: bool) -> Function {
    let mut b = Fb::new(name, &[U64]);
    let (a, bb, c0) = (b.pn("a", U64), b.pn("b", U64), b.ci(U64, 0));
    if !guarded {
        let d = b.chk(U64, Op::Sub(a, bb));
        return b.finish(vec![d]);
    }
    let pred = b.cmp(cmp, a, bb);
    let f1 = |b: &mut Fb, x: &[NodeId]| vec![b.chk(U64, Op::Sub(x[0], x[1]))];
    let out = b.gamma(pred, &[a, bb, c0], &[U64], |_, x| vec![x[2]], f1);
    b.finish(out)
}

fn build_euclidean_rem_fn(name: &str, mode: u8) -> Function {
    let mut b = Fb::new(name, &[U64]);
    let x_hi = if mode == 1 { 10_000_000 } else { 1_000_000 };
    let d_lo = i128::from(mode != 2);
    let (x, d) = (b.pr("x", U64, 0, x_hi), b.pr("d", U64, d_lo, 63));
    let y = b.pr("y", U64, 0, x_hi);
    let q = b.u(Op::Div(x, d));
    let prod = b.chk(U64, Op::Mul(d, q));
    let rem = b.chk(U64, Op::Sub(if mode == 3 { y } else { x }, prod));
    let out = if mode == 1 {
        let c1 = b.ci(U64, 1);
        b.u(Op::Shl(c1, rem))
    } else {
        rem
    };
    b.finish(vec![out])
}

#[test]
fn dbm_ugt_uge_sub_with_dual_opt_tcb_knockouts() {
    for (nm, cmp) in [("dbm_ugt_sub", Ugt), ("dbm_uge_sub", Uge)] {
        let f = build_dbm_sub_gamma_fn(nm, cmp, true);
        verify_opt_and_tcb(&f, false);
        verify_opt_and_tcb(&f, true);
        let mut s = 0x1357_9BDF_2468_ACE0u64;
        let a1 = (splitmix64(&mut s) % 500_000 + 1000) as i64;
        let a2 = (splitmix64(&mut s) % 500_000 + 2000) as i64;
        let o1 = eval_with_oracle(&f, &[a1, a1 - 17], &[], ORACLE_CFG).0;
        let o2 = eval_with_oracle(&f, &[a2, a2 - 91], &[], ORACLE_CFG).0;
        assert_ne!(o1, o2);
    }
    let (ew, arch) = (SafetyWitness::default(), ArchProfile::X86_64Avx2);
    for bad in [
        build_dbm_sub_gamma_fn("ko_ult", Ult, true),
        build_dbm_sub_gamma_fn("ko_ung", Ugt, false),
    ] {
        assert!(prove_and_optimize(&bad, arch).is_err() && prove_audit_fast(&bad, arch).is_err());
        assert!(check_safety(&RvsdgModule::single(bad), &ew).is_err());
    }
    let cw = build_dbm_sub_gamma_fn("checked_w", Uge, true);
    assert!(check_safety(&RvsdgModule::single(cw), &ew).is_err());
}

#[test]
fn euclidean_rem_narrow_shl_with_dual_opt_tcb_knockouts() {
    let euclid = build_euclidean_rem_fn("euclid_rem_u64", 0);
    verify_opt_and_tcb(&euclid, false);
    verify_opt_and_tcb(&euclid, true);
    let shl = build_euclidean_rem_fn("euclid_shl", 1);
    verify_opt_and_tcb(&shl, false);
    verify_opt_and_tcb(&shl, true);

    let mut s = 0xCAFE_BABE_DEAD_BEEFu64;
    let x1 = (splitmix64(&mut s) % 900_000 + 100) as i64;
    let x2 = (splitmix64(&mut s) % 900_000 + 100) as i64;
    let o1 = eval_with_oracle(&euclid, &[x1, 7, 0], &[], ORACLE_CFG).0[0];
    let o2 = eval_with_oracle(&euclid, &[x2, 11, 0], &[], ORACLE_CFG).0[0];
    assert!(o1 == x1 % 7 && o2 == x2 % 11 && o1 != o2);

    let (ew, arch) = (SafetyWitness::default(), ArchProfile::X86_64Avx2);
    for bad in [
        build_euclidean_rem_fn("ko_div0", 2),
        build_euclidean_rem_fn("ko_mis", 3),
    ] {
        assert!(prove_and_optimize(&bad, arch).is_err() && prove_audit_fast(&bad, arch).is_err());
        assert!(check_safety(&RvsdgModule::single(bad), &ew).is_err());
    }
}
