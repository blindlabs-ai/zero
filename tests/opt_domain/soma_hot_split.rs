use zero::ir::BufAccess::ReadOnly as Ro;
use zero::ir::CmpKind::{Eq, Ge, Lt, Ne, Ugt, Ult};
use zero::ir::ElemTy::{Bool as B, I64, MemToken as M, U8, U64};
use zero::ir::{ArchProfile, Function, NodeId, Op, PhysReg, ValueDomain};
use zero::opt::chordal_ra::allocate_registers;
use zero::opt::hot_path_split::{
    ThetaHotPathClass, classify_theta_hot_path, split_pure_hot_path_cold_exit_thetas,
};
use zero::opt::{
    AlgebraFoldOp, MonoidFoldOp, MonoidVecKind, VecAlgebraKind, WhyNotMonoid,
    classify_monoid_theta, classify_vec_algebra, prove_and_optimize,
};

use crate::helpers::{
    Fb, assert_eval_parity, assert_orig_opt_eval, bps8, eval_with_oracle, find_thetas, fmf,
    is_spill, splitmix64, verify_opt_and_tcb,
};

const HOT_ORACLE: (u32, i64, i64, u16) = (16, 17, 3, 0xFF);
const AVX2: ArchProfile = ArchProfile::X86_64Avx2;

#[derive(Clone, Copy)]
enum GuardEffectMode {
    ColdFailHost,
    HotArmHost,
    InsideThetaHost,
    FailArmStore,
}

fn build_outer_guard_direct_scan_fn(mode: GuardEffectMode) -> Function {
    let mut b = Fb::new("outer_guard_direct_scan", &[B]);
    let (buf, gate) = (b.buf_np("arr", Ro, U8, Some(32)), b.pt("gate", B));
    let (mem0, c32, c0_u, c1_b) = (b.mem0(), b.ci(U64, 32), b.ci(U64, 0), b.ci(B, 1));
    let f0 = |b: &mut Fb, a: &[NodeId]| {
        let fm = match mode {
            GuardEffectMode::ColdFailHost => b.he(M, a[0], 0x5011, vec![]),
            GuardEffectMode::FailArmStore => {
                let (si, sv) = (b.ci(U64, 0), b.ci(U8, 0));
                b.st(a[0], buf, si, sv)
            }
            _ => a[0],
        };
        vec![b.ci(B, 0), fm]
    };
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        let hm = match mode {
            GuardEffectMode::HotArmHost => b.he(M, a[0], 0x5012, vec![]),
            _ => a[0],
        };
        let th = b.theta(&[c0_u, c1_b, hm], |b, ta| {
            let tm = match mode {
                GuardEffectMode::InsideThetaHost => b.he(M, ta[2], 0x5013, vec![]),
                _ => ta[2],
            };
            let byte = b.ld_bc(U8, tm, buf, ta[0], c32);
            let ((ni, ib), iz) = (b.step(ta[0], c32), b.cmp_c(Eq, byte, 0));
            vec![b.b(Op::BitAnd(iz, ib)), ni, iz, tm]
        });
        let (pr, pm) = b.post_cold_host_gamma(th[1], th[2], 0x5014);
        vec![pr, pm]
    };
    let outer = b.gamma(gate, &[mem0], &[B, M], f0, f1);
    b.finish(vec![outer[0]])
}

#[test]
fn law1_cold_outer_guard_host_effect_and_hot_arm_knockouts() {
    let cold_ok = build_outer_guard_direct_scan_fn(GuardEffectMode::ColdFailHost);
    assert!(classify_monoid_theta(&cold_ok).is_none());
    let plan = classify_vec_algebra(&cold_ok).expect("cold-only outer guard");
    assert_eq!(plan.kind, VecAlgebraKind::LegacyMonoid(bps8()));
    assert!(plan.legacy_plan.is_none() && plan.dbm_bound_certified);

    let (mut rng, s1, mut s2) = (0x50A5_1111_2222_3333u64, vec![0i64; 32], vec![0i64; 32]);
    let nz = (splitmix64(&mut rng) as usize) % 32;
    s2[nz] = i64::from(((splitmix64(&mut rng) as u8) % 250) + 1);
    assert_eval_parity(&cold_ok, &[1], vec![s1], vec![s2]);

    for mode in [
        GuardEffectMode::HotArmHost,
        GuardEffectMode::InsideThetaHost,
        GuardEffectMode::FailArmStore,
    ] {
        let bad = build_outer_guard_direct_scan_fn(mode);
        assert!(classify_monoid_theta(&bad).is_none() && classify_vec_algebra(&bad).is_err());
    }
    let bad_in = build_outer_guard_direct_scan_fn(GuardEffectMode::InsideThetaHost);
    assert_eq!(
        classify_vec_algebra(&bad_in),
        Err(WhyNotMonoid::UnsupportedMemoryEffect)
    );
}

fn build_slice_select_guarded_scan_fn() -> Function {
    let mut b = Fb::new("slice_select_guarded_scan", &[B]);
    let buf = b.buf_np("bytes", Ro, U8, None);
    let (mem0, slen, c0, c1_b) = (b.mem0(), b.slen(buf), b.ci(U64, 0), b.ci(B, 1));
    let non_empty = b.cmp(Ult, c0, slen);
    let f0 = |b: &mut Fb, a: &[NodeId]| vec![b.ci(B, 1), a[0]];
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        let th = b.theta(&[c0, c1_b, a[0]], |b, ta| {
            let (_, bval, mout, ni) = b.guarded_load_step(ta[2], buf, ta[0], slen);
            let (iz, nb) = (b.cmp_c(Eq, bval, 0), b.cmp(Ult, ni, slen));
            vec![b.b(Op::BitAnd(nb, iz)), ni, iz, mout]
        });
        vec![th[1], th[2]]
    };
    let outer = b.gamma(non_empty, &[mem0], &[B, M], f0, f1);
    let (pr, _) = b.post_cold_host_gamma(outer[0], outer[1], 0x5021);
    b.finish(vec![pr])
}

fn build_subslice_7_12_scan_fn(use_select: bool) -> Function {
    let mut b = Fb::new("subslice_7_12_scan", &[U64]);
    let buf = b.buf_np("hdr", Ro, U8, Some(32));
    let (mem0, c7, c12) = (b.mem0(), b.ci(U64, 7), b.ci(U64, 12));
    let init_acc = b.ci(U64, if use_select { 12 } else { 0 });
    let out = b.theta(&[c7, init_acc, mem0], |b, ta| {
        let byte = b.ld_bc(U8, ta[2], buf, ta[0], c12);
        let nacc = if use_select {
            let hit = b.cmp_c(Eq, byte, 0x2F);
            b.sel(U64, hit, ta[0], ta[1])
        } else {
            let ext = b.cast(byte, U64, false);
            b.u(Op::BitOr(ta[1], ext))
        };
        let (ni, cont) = b.step(ta[0], c12);
        vec![cont, ni, nacc, ta[2]]
    });
    b.finish(vec![out[1]])
}

#[test]
fn law2_fixed_const_bound_select_guarded_load_and_subslice_7_12() {
    let ss = build_slice_select_guarded_scan_fn();
    assert!(classify_monoid_theta(&ss).is_none());
    let sp = classify_vec_algebra(&ss).expect("Select+guarded-load slice scan");
    assert!(sp.kind == VecAlgebraKind::LegacyMonoid(bps8()) && sp.legacy_plan.is_none());

    let (mut rng, s1, mut s2) = (0x50A5_4444_5555_6666u64, vec![0i64; 48], vec![0i64; 48]);
    let nz = (splitmix64(&mut rng) as usize) % 48;
    s2[nz] = i64::from(((splitmix64(&mut rng) as u8) % 200) + 1);
    assert_eval_parity(&ss, &[], vec![s1], vec![s2]);

    let fold = build_subslice_7_12_scan_fn(false);
    let pred = build_subslice_7_12_scan_fn(true);
    assert!(classify_monoid_theta(&fold).is_none() && classify_monoid_theta(&pred).is_none());
    let fp = classify_vec_algebra(&fold).expect("7..12 fold");
    let pp = classify_vec_algebra(&pred).expect("7..12 BytePredScan");
    assert_eq!(fp.kind, fmf(AlgebraFoldOp::BitOr, 8, 64, 0));
    assert_eq!(pp.kind, VecAlgebraKind::LegacyMonoid(bps8()));
    assert!(fp.legacy_plan.is_none() && pp.legacy_plan.is_none());

    let mut h1 = vec![0i64; 32];
    h1[..7].fill(0x2F);
    let mut h2 = h1.clone();
    h2[7 + ((splitmix64(&mut rng) as usize) % 5)] = 0x2F;
    assert_eval_parity(&fold, &[], vec![h1.clone()], vec![h2.clone()]);
    assert_eval_parity(&pred, &[], vec![h1], vec![h2]);
}

fn build_two_slice_equal_fn(mismatch: bool) -> Function {
    let mut b = Fb::new("two_slice_equal_32", &[B]);
    let b0 = b.buf_np("lhs", Ro, U8, Some(32));
    let b1 = b.buf_np("rhs", Ro, U8, Some(32));
    let (mem0, c0_8, c0_u) = (b.mem0(), b.ci(U8, 0), b.ci(U64, 0));
    let (c32, c31) = (b.ci(U64, 32), b.ci(U64, 31));
    let init_p = b.cmp(Ult, c0_u, c32);
    let (_, v0, m1, iv0) = b.guarded_load_step(mem0, b0, c0_u, c32);
    let (_, v1, m2, iv1) = b.guarded_load_step(m1, b1, c0_u, c32);
    let f0 = |_: &mut Fb, _: &[NodeId]| vec![c0_8];
    let f1 = |b: &mut Fb, ga: &[NodeId]| {
        let th = b.theta(&[c0_8, ga[0], ga[1], ga[2], ga[3], ga[4]], |b, ta| {
            let diff = b.op(U8, Op::BitXor(ta[3], ta[4]));
            let nacc = b.op(U8, Op::BitOr(ta[0], diff));
            let lim1 = if mismatch { c31 } else { c32 };
            let (p0, nv0, mm, niv0) = b.guarded_load_step(ta[5], b0, ta[1], c32);
            let (p1, nv1, me, niv1) = b.guarded_load_step(mm, b1, ta[2], lim1);
            vec![b.b(Op::BitAnd(p0, p1)), nacc, niv0, niv1, nv0, nv1, me]
        });
        vec![th[0]]
    };
    let gi = [iv0, iv1, v0, v1, m2];
    let acc_out = b.gamma(init_p, &gi, &[U8], f0, f1);
    let eq_res = b.cmp(Eq, acc_out[0], c0_8);
    b.finish(vec![eq_res])
}

#[test]
fn law3_two_slice_u8_32_lockstep_equal_and_negative_knockouts() {
    let eq_fn = build_two_slice_equal_fn(false);
    assert!(classify_monoid_theta(&eq_fn).is_none());
    let plan = classify_vec_algebra(&eq_fn).expect("2-slice [u8; 32] equal");
    assert_eq!(plan.kind, fmf(AlgebraFoldOp::BitOr, 8, 8, 1));
    assert!(plan.slice_args.len() == 2 && plan.dbm_bound_certified && plan.legacy_plan.is_none());

    let mut rng = 0x50A5_7777_8888_9999u64;
    let lhs: Vec<_> = (0..32)
        .map(|_| i64::from(splitmix64(&mut rng) as u8))
        .collect();
    let mut rhs_diff = lhs.clone();
    rhs_diff[1 + ((splitmix64(&mut rng) as usize) % 31)] ^= 0x3C;
    let (s1, s2) = (vec![lhs.clone(), lhs.clone()], vec![lhs, rhs_diff]);
    assert_eval_parity(&eq_fn, &[], s1, s2);
    assert!(classify_vec_algebra(&build_two_slice_equal_fn(true)).is_err());
}

fn build_reclaimed_scratch_cycle_fn(cycle_len: usize, clique: usize) -> Function {
    let mut b = Fb::new("reclaimed_scratch_cycle", &[I64]);
    let (n, seed) = (b.pr("n", I64, 1, 64), b.pt("seed", I64));
    let (mem0, c0) = (b.mem0(), b.ci(I64, 0));
    let h_init = b.he(I64, mem0, 0x0101, vec![seed]);
    let mut inits = vec![mem0, c0, n];
    inits.extend((0..cycle_len).map(|k| b.add_c(h_init, (k as i64) + 1)));
    let th = b.theta(&inits, |b, ta| {
        let (cyc, extra) = (&ta[3..], clique.saturating_sub(cycle_len + 2));
        let lvs: Vec<_> = (0..extra)
            .map(|k| b.add_c(cyc[k % cycle_len], (k as i64) + 17))
            .collect();
        let sum = lvs
            .into_iter()
            .fold(b.ci(I64, 0), |s, v| b.i(Op::Add(s, v)));
        let (ni, cond) = b.step(ta[1], ta[2]);
        let mut res = vec![cond, ta[0], ni, ta[2]];
        res.extend((0..cycle_len).map(|idx| {
            let nc = cyc[(idx + 1) % cycle_len];
            if idx == 0 {
                b.i(Op::BitXor(nc, sum))
            } else {
                nc
            }
        }));
        res
    });
    b.finish(vec![th[3]])
}

#[test]
fn law_chordal_ra_reclaimed_scratch_no_oom() {
    let r15 = PhysReg::gpr(13);
    let ok = allocate_registers(&build_reclaimed_scratch_cycle_fn(4, 13), AVX2).unwrap();
    let no_r15 = ok.assignments.values().all(|&r| r != r15);
    assert!(ok.scratch_gpr != Some(r15) && no_r15 && !ok.loop_back_edges.is_empty());
    let mv_ok = ok
        .loop_back_edges
        .values()
        .all(|ms| !ms.is_empty() && ms.iter().all(|m| m.dst != r15 && m.src != r15));
    assert!(mv_ok);
    match allocate_registers(&build_reclaimed_scratch_cycle_fn(13, 13), AVX2) {
        Err(ref e) if is_spill(e) => {}
        Ok(rm) => {
            assert!(rm.scratch_gpr != Some(r15) && rm.assignments.values().all(|&r| r != r15))
        }
        Err(other) => panic!("unexpected signal on (13, 13) reclaim: {other:?}"),
    }
}

fn emit_multi_guard(
    b: &mut Fb,
    depth: usize,
    buf: u8,
    s: [NodeId; 6],
    impure: bool,
) -> Vec<NodeId> {
    let [mem, len, c0_i, c1_i, c0_u, c1_b] = s;
    if depth == 0 {
        let ic = b.cmp(Ult, c0_u, len);
        let ti = [c0_i, c0_i, mem, c0_u, ic, c0_u, len, c1_b];
        let out = b.theta(&ti, |b, ta| {
            let slen = b.slen(buf);
            let byte = b.ld_bc(U8, ta[2], buf, ta[3], slen);
            let is_nul = b.cmp_c(Eq, byte, 0);
            if impure {
                let be = b.cast(byte, I64, false);
                b.he(I64, ta[2], 0x0999, vec![be]);
            }
            let f0 = |b: &mut Fb, a: &[NodeId]| vec![a[0], a[1], b.add_c(a[2], 1), b.ci(B, 1)];
            let f1 = |b: &mut Fb, a: &[NodeId]| vec![b.ci(I64, 1), b.ci(I64, 4), a[2], b.ci(B, 0)];
            let gi = [ta[0], ta[1], ta[3], ta[7]];
            let gp = b.gamma(is_nul, &gi, &[I64, I64, U64, B], f0, f1);
            let nc = b.cmp(Ult, gp[2], slen);
            let cc = b.b(Op::BitAnd(gp[3], nc));
            vec![cc, gp[0], gp[1], ta[2], gp[2], nc, gp[2], slen, gp[3]]
        });
        return vec![out[0], out[1]];
    }
    let cond = if depth == 1 {
        let slen = b.slen(buf);
        let b0 = b.ld_bc(U8, mem, buf, c0_u, slen);
        b.cmp_c(Eq, b0, i64::from(b'/'))
    } else {
        b.cmp_c(Ugt, len, (depth as i64) - 1)
    };
    let f0 = |b: &mut Fb, _: &[NodeId]| vec![b.ci(I64, 1), b.ci(I64, (depth as i64) + 10)];
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        emit_multi_guard(
            b,
            depth - 1,
            buf,
            [a[0], a[1], a[2], a[3], a[4], a[5]],
            impure,
        )
    };
    let gi = [mem, len, c0_i, c1_i, c0_u, c1_b];
    b.gamma(cond, &gi, &[I64, I64], f0, f1)
}

fn build_multi_guard_scan_fn(depth: usize, impure: bool) -> Function {
    let mut b = Fb::new("check_guest_path_shape", &[I64, I64]);
    let buf = b.buf_ro("path", U8, None);
    let (m, l, c0i) = (b.mem0(), b.slen(buf), b.ci(I64, 0));
    let (c1i, c0u, c1b) = (b.ci(I64, 1), b.ci(U64, 0), b.ci(B, 1));
    let out = emit_multi_guard(&mut b, depth, buf, [m, l, c0i, c1i, c0u, c1b], impure);
    b.finish(out)
}

#[test]
fn law_multi_gamma_guard_descent_and_early_exit_byte_scan() {
    let f3 = build_multi_guard_scan_fn(3, false);
    let p3 = classify_monoid_theta(&f3).expect("3-guard scan");
    assert!(p3.kind == bps8() && p3.outer_gamma.is_some() && p3.dbm_bound_certified);
    assert!(p3.target_node.is_some() && classify_vec_algebra(&f3).unwrap().legacy_plan.is_some());

    let opt3 = prove_and_optimize(&f3, AVX2).expect("opt 3-guard");
    let mut rng = 0x503A_0303_CAFE_BEEFu64;
    for _ in 0..8 {
        let len = 8 + (splitmix64(&mut rng) as usize % 24);
        let mut s1 = vec![i64::from(b'/'); len];
        for slot in s1.iter_mut().skip(1) {
            *slot = i64::from(b'a' + (splitmix64(&mut rng) as u8 % 25));
        }
        let mut s2 = s1.clone();
        s2[1 + (splitmix64(&mut rng) as usize % (len - 1))] = 0;
        let o1 = assert_orig_opt_eval(&f3, &opt3, &[0], &[s1]);
        let o2 = assert_orig_opt_eval(&f3, &opt3, &[0], &[s2]);
        assert!(o1[0] == 0 && o2[0] == 1 && o1 != o2);
    }
    assert!(classify_monoid_theta(&build_multi_guard_scan_fn(16, false)).is_some());
    assert!(classify_monoid_theta(&build_multi_guard_scan_fn(17, false)).is_none());
    let imp = build_multi_guard_scan_fn(3, true);
    assert!(classify_monoid_theta(&imp).is_none());
    assert_eq!(
        classify_vec_algebra(&imp),
        Err(WhyNotMonoid::UnsupportedMemoryEffect)
    );
}

fn build_post_exit_gamma_monoid_fn(store: bool, host: bool) -> Function {
    let mut b = Fb::new("post_exit_gamma_monoid", &[U8]);
    let src = b.buf_ro("src", U8, Some(64));
    let dst = store.then(|| b.buf_mut("dst", U8, Some(64)));
    let flag = b.pr("flag", B, 0, 1);
    let (mem0, c0_i, c0_8) = (b.mem0(), b.ci(I64, 0), b.ci(U8, 0));
    let len = b.op(I64, Op::SliceLen(src));
    let th = b.theta(&[c0_i, c0_8, mem0, len], |b, ta| {
        let chk = b.bc(U64, ta[0], ta[3]);
        let ld = b.ld(U8, ta[2], src, chk);
        let (nacc, (ni, cont)) = (b.op(U8, Op::BitOr(ta[1], ld)), b.step(ta[0], ta[3]));
        vec![cont, ni, nacc, ta[2], ta[3]]
    });
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        let r = if let Some(d) = dst {
            let ix = b.ci(I64, 0);
            b.st(a[1], d, ix, a[0]);
            a[0]
        } else if host {
            let bi = b.cast(a[0], I64, false);
            let h = b.he(I64, a[1], 0x0555, vec![bi]);
            b.cast(h, U8, false)
        } else {
            let m = b.ci(U8, 0x80);
            b.op(U8, Op::BitAnd(a[0], m))
        };
        vec![r]
    };
    b.gamma(flag, &[th[1], th[2]], &[U8], |_, a| vec![a[0]], f1);
    b.finish(vec![th[1]])
}

#[test]
fn law_safe_post_exit_gamma_monoid_classifies_and_knockout() {
    let pure = build_post_exit_gamma_monoid_fn(false, false);
    let plan = classify_monoid_theta(&pure).expect("pure post-exit Gamma");
    let is_af = matches!(plan.kind, MonoidVecKind::AssocFold { .. });
    assert!(is_af && plan.dbm_bound_certified && classify_vec_algebra(&pure).is_ok());

    let mut rng = 0xDEAD_BEEF_0303_CAFEu64;
    let b1: Vec<_> = (0..64)
        .map(|_| i64::from((splitmix64(&mut rng) as u8) & 0x7F))
        .collect();
    let b2: Vec<_> = (0..64)
        .map(|_| i64::from((splitmix64(&mut rng) as u8) | 0x80))
        .collect();
    assert_eval_parity(&pure, &[0, 0, 1], vec![b1], vec![b2]);
    assert!(classify_monoid_theta(&build_post_exit_gamma_monoid_fn(true, false)).is_none());
    assert!(classify_monoid_theta(&build_post_exit_gamma_monoid_fn(false, true)).is_none());
}

fn build_cold_exit_scan_fn(
    name: &str,
    cold_one: bool,
    non_flat: bool,
    host_cont: bool,
) -> Function {
    let mut b = Fb::new(name, &[I64]);
    let buf = b.buf_np("data", Ro, U8, Some(16));
    b.buf_dom(buf, 16, ValueDomain::top());
    let (n, sent) = (b.pr("n", I64, 1, 16), b.pr("sentinel", I64, 0, 255));
    let (mem0, c0, len) = (b.mem0(), b.ci(I64, 0), b.op(I64, Op::SliceLen(buf)));
    let n_bnd = b.i(Op::Min(n, len));
    let th = b.theta(&[mem0, c0, c0, n_bnd, sent], |b, ta| {
        let tbl = b.op(I64, Op::SliceLen(buf));
        let b8 = b.ld_bc(U8, ta[0], buf, ta[1], tbl);
        let bi = b.cast(b8, I64, false);
        let pred = b.cmp(if cold_one { Eq } else { Ne }, bi, ta[4]);
        let hot = |b: &mut Fb, a: &[NodeId]| {
            let nacc = if non_flat {
                let hi = b.cmp_c(Ge, a[3], 128);
                let fa = |b: &mut Fb, ia: &[NodeId]| vec![b.i(Op::Add(ia[0], ia[1]))];
                let fx = |b: &mut Fb, ia: &[NodeId]| vec![b.i(Op::BitXor(ia[0], ia[1]))];
                b.gamma(hi, &[a[2], a[3]], &[I64], fa, fx)[0]
            } else {
                b.i(Op::Add(a[2], a[3]))
            };
            vec![b.ci(B, 1), a[0], b.add_c(a[1], 1), nacc]
        };
        let cold = |b: &mut Fb, a: &[NodeId]| {
            let hr = b.he(I64, a[0], 0x0107, vec![a[1], a[2], a[3]]);
            let nacc = b.i(Op::Add(a[2], hr));
            let (cc, ni) = if host_cont {
                (b.cmp(Lt, a[1], a[4]), b.add_c(a[1], 1))
            } else {
                (b.ci(B, 0), a[1])
            };
            vec![cc, a[0], ni, nacc]
        };
        let gi = [ta[0], ta[1], ta[2], bi, ta[3]];
        let gp = if cold_one {
            b.gamma(pred, &gi, &[B, M, I64, I64], hot, cold)
        } else {
            b.gamma(pred, &gi, &[B, M, I64, I64], cold, hot)
        };
        let ib = b.cmp(Lt, gp[2], ta[3]);
        let cc = b.b(Op::BitAnd(gp[0], ib));
        vec![cc, gp[1], gp[2], gp[3], ta[3], ta[4]]
    });
    let f = b.finish(vec![th[2]]);
    f.validate().unwrap();
    f
}

fn build_monoid_with_cold_guard(name: &str, dead_cold: bool) -> Function {
    let mut b = Fb::new(name, &[U8]);
    let (buf, n) = (b.buf_ro("bytes", U8, None), b.pr("n", U64, 0, 4096));
    let (mem0, len, c0_u, c0_8) = (b.mem0(), b.slen(buf), b.ci(U64, 0), b.ci(U8, 0));
    let (p1, p2) = (b.cmp(Ult, c0_u, n), b.cmp(Ult, c0_u, len));
    let init_p = b.b(Op::BitAnd(p1, p2));
    let f0 = |_: &mut Fb, a: &[NodeId]| vec![a[0], a[2]];
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        let th = b.theta(a, |b, ta| {
            let ld = b.ld_bc(U8, ta[0], buf, ta[1], len);
            let (nacc, ni) = (b.op(U8, Op::BitOr(ta[2], ld)), b.add_c(ta[1], 1));
            let ccond = if dead_cold {
                b.cmp_c(Ult, ta[1], 0)
            } else {
                b.cmp_c(Eq, ld, 0xFF)
            };
            let hf = |b: &mut Fb, ha: &[NodeId]| vec![b.ci(B, 1), ha[0], ha[1]];
            let cf = |b: &mut Fb, ca: &[NodeId]| {
                vec![b.ci(B, 0), b.he(M, ca[0], 0x0202, vec![ca[2]]), ca[1]]
            };
            let ig = b.gamma(ccond, &[ta[0], nacc, ta[1]], &[B, M, U8], hf, cf);
            let (cn, cl) = (b.cmp(Ult, ni, ta[3]), b.cmp(Ult, ni, len));
            let bc = b.b(Op::BitAnd(cn, cl));
            vec![b.b(Op::BitAnd(ig[0], bc)), ig[1], ni, ig[2], ta[3]]
        });
        vec![th[0], th[2]]
    };
    let gi = [mem0, c0_u, c0_8, n];
    let gp = b.gamma(init_p, &gi, &[M, U8], f0, f1);
    let f = b.finish(vec![gp[1]]);
    f.validate().unwrap();
    f
}

fn all_pure_whole(f: &Function) -> bool {
    find_thetas(f)
        .into_iter()
        .all(|th| classify_theta_hot_path(f, th) == ThetaHotPathClass::PureWhole)
}

#[test]
fn law1_live_replay_equivalence_32_splitmix64_counterfactual() {
    for &(cold_one, non_flat) in &[(true, false), (false, false), (true, true)] {
        let nm = format!("scan_{cold_one}_{non_flat}");
        let orig = build_cold_exit_scan_fn(&nm, cold_one, non_flat, false);
        let ths = find_thetas(&orig);
        let cls = classify_theta_hot_path(&orig, ths[0]);
        assert!(ths.len() == 1 && matches!(cls, ThetaHotPathClass::PureHotPathColdExit { .. }));

        let mut split = orig.clone();
        assert_eq!(
            split_pure_hot_path_cold_exit_thetas(&mut split).split_hot_cold,
            1
        );
        split.validate().unwrap();
        assert!(all_pure_whole(&split));

        let (mut rng, mut s1, mut s2) = (0xD1CE_5EED_CAFE_BEEFu64, None, None);
        for case_idx in 0..32usize {
            let mut bytes: Vec<_> = (0..16)
                .map(|_| (splitmix64(&mut rng) & 0x7F) as i64)
                .collect();
            let (n, force_cold) = (4 + (splitmix64(&mut rng) % 12) as i64, case_idx % 2 == 0);
            let sent = if force_cold {
                let pos = (splitmix64(&mut rng) as usize) % (n as usize);
                bytes[pos] = 200 + (splitmix64(&mut rng) % 50) as i64;
                bytes[pos]
            } else {
                250
            };
            let o = eval_with_oracle(&orig, &[n, sent], std::slice::from_ref(&bytes), HOT_ORACLE);
            let s = eval_with_oracle(&split, &[n, sent], &[bytes], HOT_ORACLE);
            assert_eq!(o, s, "case {case_idx} mismatch");
            if force_cold {
                assert!(!s.2.is_empty());
                s1 = Some((s.0[0], s.2));
            } else {
                assert!(s.2.is_empty());
                s2 = Some((s.0[0], s.2));
            }
        }
        let ((r1, l1), (r2, l2)) = (s1.unwrap(), s2.unwrap());
        assert!(r1 != r2 && l1 != l2);
    }
}

#[test]
fn law2_downstream_pure_theta_monoid_unlock_and_tcb_verify() {
    let coupled = build_monoid_with_cold_guard("monoid_cold_guard", true);
    let ths = find_thetas(&coupled);
    assert!(classify_monoid_theta(&coupled).is_none() && ths.len() == 1);
    let cls = classify_theta_hot_path(&coupled, ths[0]);
    assert!(matches!(cls, ThetaHotPathClass::PureHotPathColdExit { .. }));

    let mut sp = coupled.clone();
    assert!(
        split_pure_hot_path_cold_exit_thetas(&mut sp).split_hot_cold == 1 && all_pure_whole(&sp)
    );

    let opt_m = verify_opt_and_tcb(&coupled, false);
    let plan = classify_monoid_theta(&opt_m.optimized.func).expect("monoid unlocked");
    let ok_k = matches!(
        plan.kind,
        MonoidVecKind::AssocFold {
            op: MonoidFoldOp::BitOr,
            elem_bits: 8,
            acc_bits: 8,
            ..
        }
    );
    assert!(ok_k && plan.dbm_bound_certified && all_pure_whole(&opt_m.optimized.func));

    let rt = build_cold_exit_scan_fn("runtime_cold_tcb", true, false, false);
    let rt_opt = verify_opt_and_tcb(&rt, false);
    assert!(classify_monoid_theta(&rt).is_none() && all_pure_whole(&rt_opt.optimized.func));
}

#[test]
fn law3_negative_knockout_impure_backedge_rejected() {
    let mut impure = build_cold_exit_scan_fn("impure_cont", true, false, true);
    let cls = classify_theta_hot_path(&impure, find_thetas(&impure)[0]);
    assert_eq!(cls, ThetaHotPathClass::ImpureHotPath);
    let before = impure.clone();
    let rep = split_pure_hot_path_cold_exit_thetas(&mut impure);
    assert!(rep.split_hot_cold == 0 && rep.impure_hot_path == 1 && impure == before);

    let mut b = Fb::new("direct_host_theta", &[I64]);
    let (mem0, c0, c4) = (b.mem0(), b.ci(I64, 0), b.ci(I64, 4));
    let (th, _, projs) = b.theta_raw(&[mem0, c0], |b, ta| {
        let (hm, (ni, cont)) = (b.he(M, ta[0], 0x0303, vec![ta[1]]), b.step(ta[1], c4));
        vec![cont, hm, ni]
    });
    let mut direct = b.finish(vec![projs[1]]);
    direct.validate().unwrap();
    assert_eq!(
        classify_theta_hot_path(&direct, th),
        ThetaHotPathClass::ImpureHotPath
    );
    let rep2 = split_pure_hot_path_cold_exit_thetas(&mut direct);
    assert!(rep2.split_hot_cold == 0 && rep2.impure_hot_path == 1);
}

#[test]
fn law4_idempotence_and_disjoint_loop_weak_commutativity() {
    let mut once = build_cold_exit_scan_fn("idem_scan", true, false, false);
    assert_eq!(
        split_pure_hot_path_cold_exit_thetas(&mut once).split_hot_cold,
        1
    );
    let mut twice = once.clone();
    let r2 = split_pure_hot_path_cold_exit_thetas(&mut twice);
    assert!(
        r2.split_hot_cold == 0 && r2.pure_whole >= 1 && r2.impure_hot_path == 0 && once == twice
    );

    let mut b = Fb::new("disjoint_two_loops", &[I64]);
    let buf = b.buf_np("buf", Ro, U8, Some(16));
    b.buf_dom(buf, 16, ValueDomain::top());
    let (s1, s2) = (b.pr("s1", I64, 0, 255), b.pr("s2", I64, 0, 255));
    let (mut cm, mut ca) = (b.mem0(), b.ci(I64, 0));
    for (idx, (sent, tag)) in [(s1, 0x11u16), (s2, 0x22u16)].into_iter().enumerate() {
        let (si, ei) = (b.ci(I64, (idx as i64) * 8), b.ci(I64, (idx as i64 + 1) * 8));
        let th = b.theta(&[cm, si, ca, ei, sent], |b, ta| {
            let tbl = b.op(I64, Op::SliceLen(buf));
            let ld = b.ld_bc(U8, ta[0], buf, ta[1], tbl);
            let bi = b.cast(ld, I64, false);
            let hit = b.cmp(Eq, bi, ta[4]);
            let f0 = |b: &mut Fb, a: &[NodeId]| {
                let (ni, cc) = b.step(a[1], a[4]);
                vec![cc, a[0], ni, b.i(Op::Add(a[2], a[3]))]
            };
            let f1 = |b: &mut Fb, a: &[NodeId]| {
                let hr = b.he(I64, a[0], tag, vec![a[1], a[3]]);
                vec![b.ci(B, 0), a[0], a[1], b.i(Op::Add(a[2], hr))]
            };
            let gi = [ta[0], ta[1], ta[2], bi, ta[3]];
            let gp = b.gamma(hit, &gi, &[B, M, I64, I64], f0, f1);
            vec![gp[0], gp[1], gp[2], gp[3], ta[3], ta[4]]
        });
        (cm, ca) = (th[0], th[2]);
    }
    let two = b.finish(vec![ca]);
    two.validate().unwrap();
    let mut two_sp = two.clone();
    assert_eq!(
        split_pure_hot_path_cold_exit_thetas(&mut two_sp).split_hot_cold,
        2
    );
    let rep_a = split_pure_hot_path_cold_exit_thetas(&mut two_sp.clone());
    assert!(rep_a.split_hot_cold == 0 && rep_a.pure_whole == 2);

    let mut bytes = vec![10i64; 16];
    (bytes[3], bytes[11]) = (201, 202);
    let cases = [
        (201, 202, &[0x11u16, 0x22u16][..]),
        (201, 250, &[0x11u16][..]),
        (250, 202, &[0x22u16][..]),
        (250, 250, &[][..]),
    ];
    for &(v1, v2, exp) in &cases {
        let sl = std::slice::from_ref(&bytes);
        let o = eval_with_oracle(&two, &[v1, v2], sl, HOT_ORACLE);
        let s = eval_with_oracle(&two_sp, &[v1, v2], sl, HOT_ORACLE);
        let tags: Vec<_> = s.2.iter().map(|e| e.0).collect();
        assert!(o == s && tags.as_slice() == exp);
    }
}
