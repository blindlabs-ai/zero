use std::time::Instant;

use zero::ir::BufAccess::{LookupTable as Lut, MutNoAlias as Mut, ReadOnly as Ro};
use zero::ir::CmpKind::{Eq, Ugt, Ult};
use zero::ir::ElemTy::{self, Bool as B, MemToken as M, Ptr, U8, U16, U32, U64};
use zero::ir::{ArchProfile, DangerSignal, Function, NodeId, Op, ProofHint};
use zero::opt::fixpoint::audit_fast::analyze_function_fast;
use zero::opt::{
    AlgebraFoldOp, MonoidFoldOp, VecAlgebraKind, VerifiedOptResult, WhyNotMonoid,
    classify_monoid_theta, classify_monoid_theta_with_fixpoint, classify_vec_algebra,
    diagnose_monoid_eligibility, monoid_plan_signature, normalize_monoid_theta_ir,
    prove_and_optimize, run_commutator_audit,
};

use crate::helpers::{Fb, assert_orig_opt_eval, shell, splitmix64};

const NARROW_BOUND_MS: u128 = 500;

fn build_assoc(name: &str, ety: ElemTy, aty: ElemTy, op: MonoidFoldOp) -> Function {
    let mut sh = shell(name, &[("xs", ety, Ro)], &[(aty, 0)], aty);
    let l = sh.ld(0, ety);
    let (val, acc) = (if ety == aty { l } else { sh.cast(l, aty) }, sh.t_accs[0]);
    let next = match op {
        MonoidFoldOp::BitOr => sh.tb(aty, Op::BitOr(acc, val)),
        MonoidFoldOp::BitAnd => sh.tb(aty, Op::BitAnd(acc, val)),
        MonoidFoldOp::BitXor => sh.tb(aty, Op::BitXor(acc, val)),
        MonoidFoldOp::Add => sh.tb(aty, Op::Add(acc, val)),
        MonoidFoldOp::Popcnt => {
            let p = sh.tb(aty, Op::Popcnt(val));
            sh.tb(aty, Op::Add(acc, p))
        }
    };
    sh.close_mem(&[next])
}

fn build_byte_scan() -> Function {
    let mut sh = shell("scan", &[("hay", U8, Ro)], &[(U64, 0)], U64);
    let (needle, l) = (sh.ci(U8, 10), sh.ld(0, U8));
    let eq = sh.tb(B, Op::Cmp(Eq, l, needle));
    let next = sh.sel(U64, eq, sh.t_i, sh.t_accs[0]);
    sh.close_mem(&[next])
}

fn build_lut16_map() -> Function {
    let mut sh = shell(
        "lut16",
        &[("src", U8, Ro), ("dst", U16, Mut), ("lut", U8, Lut(16))],
        &[],
        U64,
    );
    let (l, m15) = (sh.ld(0, U8), sh.ci(U8, 15));
    let nib = sh.tb(U8, Op::BitAnd(l, m15));
    let nib64 = sh.cast(nib, U64);
    let mapped = sh.tb(
        U8,
        Op::Load {
            mem: sh.t_mem,
            buf: 2,
            idx: nib64,
        },
    );
    let m16 = sh.cast(mapped, U16);
    let st_mem = sh.st(1, m16);
    sh.close(&[], st_mem)
}

fn build_oos(case: u8) -> Function {
    match case {
        0 => {
            let mut sh = shell("argmax", &[("xs", U64, Ro)], &[(U64, 0), (U64, 0)], U64);
            let l = sh.ld(0, U64);
            let c = sh.tb(B, Op::Cmp(Ugt, l, sh.t_accs[0]));
            let (nv, ni) = (
                sh.sel(U64, c, l, sh.t_accs[0]),
                sh.sel(U64, c, sh.t_i, sh.t_accs[1]),
            );
            let (r, g) = (sh.f.root_region, sh.gamma);
            let out = sh.f.push_node(r, U64, Op::Project { owner: g, index: 2 });
            sh.f.set_results(r, vec![out]);
            sh.close_mem(&[nv, ni])
        }
        1 => {
            let mut sh = shell(
                "pscan",
                &[("xs", U64, Ro), ("out", U64, Mut)],
                &[(U64, 0)],
                U64,
            );
            let l = sh.ld(0, U64);
            let next = sh.u(Op::Add(sh.t_accs[0], l));
            let st_mem = sh.st(1, next);
            sh.close(&[next], st_mem)
        }
        2 => {
            let mut sh = shell("adler", &[("bytes", U8, Ro)], &[(U32, 1), (U32, 0)], U32);
            let l = sh.ld(0, U8);
            let wide = sh.cast(l, U32);
            let s1 = sh.tb(U32, Op::Add(sh.t_accs[0], wide));
            let s2 = sh.tb(U32, Op::Add(sh.t_accs[1], s1));
            sh.close_mem(&[s1, s2])
        }
        3 => {
            let mut sh = shell(
                "popmap",
                &[("a", U64, Ro), ("b", U64, Ro)],
                &[(U64, 0)],
                U64,
            );
            let (la, lb) = (sh.ld(0, U64), sh.ld(1, U64));
            let andv = sh.u(Op::BitAnd(la, lb));
            let pop = sh.u(Op::Popcnt(andv));
            let next = sh.u(Op::Add(sh.t_accs[0], pop));
            sh.close_mem(&[next])
        }
        _ => {
            let mut sh = shell("fused", &[("xs", U64, Ro)], &[(U64, 0)], U64);
            let (l, k) = (sh.ld(0, U64), sh.ci(U64, 5));
            let mul = sh.u(Op::Mul(l, k));
            let next = sh.u(Op::Add(sh.t_accs[0], mul));
            sh.close_mem(&[next])
        }
    }
}

fn build_non_assoc(mode: u8) -> Function {
    let mut sh = shell("non_assoc", &[("xs", U64, Ro)], &[(U64, 7)], U64);
    let (l, acc) = (sh.ld(0, U64), sh.t_accs[0]);
    let next = match mode {
        0 => sh.u(Op::Sub(acc, l)),
        1 => {
            let c1 = sh.ci(U64, 1);
            let nz = sh.u(Op::BitOr(l, c1));
            sh.u(Op::Div(acc, nz))
        }
        _ => {
            let sq = sh.u(Op::Mul(acc, acc));
            sh.u(Op::Add(sq, l))
        }
    };
    sh.close_mem(&[next])
}

#[test]
fn law1_multi_seed_commutator_audit_zero_defects_and_five_oos_hits() {
    let seeds = [
        0x517c_c1b7_2722_0a95,
        0xdead_beef_cafe_babe,
        0x5EED_0030_5AFE_0001,
        0xC0DE_0030_1145_0001,
        1,
        7,
        8,
        42,
    ];
    for seed in seeds {
        let r = run_commutator_audit(seed);
        assert!(
            r.seed == seed && r.defect_count == 0 && r.commutator_defect_rate == 0.0,
            "{r:?}"
        );
        assert!(
            r.oos_algebra_monoid_hits == (5, 5)
                && r.non_associative_rejected == r.non_associative_total
        );
        assert!(r.non_associative_total >= 4 && r.eval_parity_ok >= 17 && r.pass);
    }
}

#[test]
fn law2_normalize_idempotence_eval_parity_and_prove_and_optimize_commutator() {
    let cases = [
        build_assoc("u8_xor", U8, U8, MonoidFoldOp::BitXor),
        build_assoc("u16_add", U16, U32, MonoidFoldOp::Add),
        build_assoc("u64_pop", U64, U64, MonoidFoldOp::Popcnt),
    ];
    for f_base in cases {
        let p_base = classify_monoid_theta(&f_base).expect("base drawer must classify");
        let sig_base = monoid_plan_signature(&p_base);
        let mut f_pert = f_base.clone();
        for node in &mut f_pert.nodes {
            node.op = match &node.op {
                &Op::Cmp(Ult, l, r) => Op::Cmp(Ugt, r, l),
                &Op::Add(a, b) => Op::Add(b, a),
                &Op::BitXor(a, b) => Op::BitXor(b, a),
                other => other.clone(),
            };
        }
        let tb = p_base.theta_body;
        let (acc_res, acc_ty) = (
            f_pert.regions[tb].results[3],
            f_pert.nodes[f_pert.regions[tb].results[3]].ty,
        );
        let c0 = f_pert.push_node(tb, acc_ty, Op::ConstInt(0));
        f_pert.regions[tb].results[3] = f_pert.push_node(tb, acc_ty, Op::Add(c0, acc_res));

        let mut f_norm = f_pert.clone();
        assert!(
            normalize_monoid_theta_ir(&mut f_norm) > 0
                && normalize_monoid_theta_ir(&mut f_norm) == 0
        );
        let sig = |f: &Function| monoid_plan_signature(&classify_monoid_theta(f).unwrap());
        assert!(sig(&f_pert) == sig_base && sig(&f_norm) == sig_base);

        let opt = prove_and_optimize(&f_base, ArchProfile::X86_64Avx2).expect("prove_and_optimize");
        let p_fix =
            classify_monoid_theta_with_fixpoint(&opt.optimized.func, &opt.post_fixpoint).unwrap();
        assert!(sig(&opt.optimized.func) == sig_base && monoid_plan_signature(&p_fix) == sig_base);

        let data: Vec<i64> = (0..19).map(|i| ((i * 37 + 11) & 0xff) as i64).collect();
        let eval_d = |f: &Function| f.eval(&[19], &mut vec![data.clone()]).expect("eval");
        let out = eval_d(&f_base);
        assert!(
            out == eval_d(&f_pert) && out == eval_d(&f_norm) && out == eval_d(&opt.optimized.func)
        );
    }
}

#[test]
fn law3_vec_algebra_avx2_lowerable_separation_and_non_associative_knockouts() {
    let ok_fns = [
        build_assoc("u8_or", U8, U8, MonoidFoldOp::BitOr),
        build_assoc("u16_add", U16, U32, MonoidFoldOp::Add),
        build_assoc("u64_pop", U64, U64, MonoidFoldOp::Popcnt),
        build_byte_scan(),
        build_lut16_map(),
    ];
    for f_ok in ok_fns {
        let alg = classify_vec_algebra(&f_ok).expect("4-drawer lifts to VecAlgebra");
        assert!(alg.is_avx2_lowerable() && matches!(alg.kind, VecAlgebraKind::LegacyMonoid(_)));
    }
    for case in 0..5u8 {
        let f_oos = build_oos(case);
        assert!(
            classify_monoid_theta(&f_oos).is_none()
                && !classify_vec_algebra(&f_oos).unwrap().is_avx2_lowerable()
        );
    }
    for (ety, aty, op, exp) in [
        (U32, U32, MonoidFoldOp::Add, AlgebraFoldOp::Add),
        (U64, U64, MonoidFoldOp::Add, AlgebraFoldOp::Add),
        (U32, U32, MonoidFoldOp::BitOr, AlgebraFoldOp::BitOr),
        (U64, U64, MonoidFoldOp::BitXor, AlgebraFoldOp::BitXor),
    ] {
        let f_wide = build_assoc("wide", ety, aty, op);
        assert!(classify_monoid_theta(&f_wide).is_none());
        let alg = classify_vec_algebra(&f_wide).expect("wider fold");
        let kind = VecAlgebraKind::FusedMapFold {
            op: exp,
            elem_bits: ety.bits(),
            acc_bits: aty.bits(),
            map_ops: 0,
        };
        assert!(!alg.is_avx2_lowerable() && alg.kind == kind);
    }
    for mode in 0..3u8 {
        let f_bad = build_non_assoc(mode);
        assert!(classify_monoid_theta(&f_bad).is_none());
        assert_eq!(
            diagnose_monoid_eligibility(&f_bad),
            Err(WhyNotMonoid::NonAssociativeOp)
        );
        assert_eq!(
            classify_vec_algebra(&f_bad),
            Err(WhyNotMonoid::NonAssociativeOp)
        );
    }
}

fn build_nested_theta_probe(fail_fast: bool, exceed_budget: bool) -> Function {
    let mut b = Fb::new("nested_theta_lock1_probe", &[U64]);
    b.buf_ro("xs", U64, Some(64));
    let (n, mem0, len0, c0) = (b.pr("n", U64, 1, 32), b.mem0(), b.slen(0), b.ci(U64, 0));
    let (inner_count, inner_limit) = if exceed_budget { (5, 10_000) } else { (1, 4) };
    let out = b.theta(&[mem0, c0, c0, n, len0], |b, oa| {
        let (mut cur_mem, mut cur_acc) = (oa[0], oa[2]);
        for k in 0..inner_count {
            let c0_o = b.ci(U64, 0);
            let io = b.theta(&[cur_mem, c0_o, cur_acc, oa[4]], |b, ia| {
                let idx = b.ci(U64, if fail_fast { 999_999 } else { 0 });
                let val = b.ld(U64, ia[0], 0, idx);
                let (nacc, clim) = (b.u(Op::Add(ia[2], val)), b.ci(U64, inner_limit));
                let (nij, ic) = b.step(ia[1], clim);
                if exceed_budget {
                    for t in [3 + k, 17 + k] {
                        b.cmp_c(Ult, nij, t);
                    }
                }
                vec![ic, ia[0], nij, nacc, ia[3]]
            });
            (cur_mem, cur_acc) = (io[0], io[2]);
        }
        let (noi, oc) = b.step(oa[1], oa[3]);
        if exceed_budget {
            for t in [2, 4, 6, 8, 10, 12] {
                b.cmp_c(Ult, noi, t);
            }
        }
        vec![oc, cur_mem, noi, cur_acc, oa[3], oa[4]]
    });
    b.finish(vec![out[2]])
}

#[test]
fn law4_lock1_nested_theta_fail_fast_step_budget_and_m_obs_preservation() {
    let t0 = Instant::now();
    let fix = analyze_function_fast(&build_nested_theta_probe(false, false)).expect("valid nested");
    assert!(!fix.witness.obligations.is_empty() && t0.elapsed().as_millis() < 250);
    let t1 = Instant::now();
    let e_oob = analyze_function_fast(&build_nested_theta_probe(true, false)).expect_err("OOB");
    assert!(matches!(e_oob, DangerSignal::FaultOob { .. }) && t1.elapsed().as_millis() < 150);
    let t2 = Instant::now();
    let e_bud = analyze_function_fast(&build_nested_theta_probe(false, true)).expect_err("budget");
    assert!(
        matches!(e_bud, DangerSignal::TcbRefinementFailure { .. })
            && t2.elapsed().as_millis() < 250
    );
}

fn assert_all_dbm_hints_entry_scoped(func: &Function, res: &VerifiedOptResult) {
    let in_scope = |reg: usize, id: NodeId| {
        func.nodes[id].region != reg
            || matches!(func.nodes[id].op, Op::RegionArg { region, .. } if region == reg)
    };
    for w in [&res.pre_fixpoint.witness, &res.post_fixpoint.witness] {
        for ob in &w.obligations {
            if let ProofHint::DbmDiff { lhs, rhs, .. } = ob.proof_hint {
                assert!(in_scope(ob.region, lhs) && in_scope(ob.region, rhs));
            }
        }
    }
}

fn build_min_or_select_bound_fn(use_select: bool, oob_limit: bool) -> Function {
    let mut b = Fb::new(
        if use_select {
            "select_bound_load"
        } else {
            "min_bound_load"
        },
        &[U32],
    );
    let b0 = b.buf_ro("buf", U32, None);
    b.buf_dom(b0, 0, U32.natural_domain());
    let (idx, mem0, len, c1) = (b.pn("idx", U64), b.mem0(), b.slen(0), b.ci(U64, 1));
    let non_empty = b.cmp_c(Ugt, len, 0);
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        let lim = if oob_limit {
            len
        } else {
            b.u(Op::Sub(len, c1))
        };
        let bnd = if use_select {
            let cond = b.cmp(Ult, idx, lim);
            b.sel(U64, cond, idx, lim)
        } else {
            b.u(Op::Min(idx, lim))
        };
        vec![b.bc_ld(U32, a[0], 0, bnd, len), a[0]]
    };
    let gp = b.gamma(
        non_empty,
        &[mem0],
        &[U32, M],
        |b, a| vec![b.ci(U32, 0), a[0]],
        f1,
    );
    let f = b.finish(vec![gp[0]]);
    f.validate().unwrap();
    f
}

fn build_bitand_mask_and_shift_fn(idx_mask: i64, shift_mask: i64) -> Function {
    let mut b = Fb::new("bitand_mask_shift", &[U64]);
    let b0 = b.buf_ro("lut", U64, Some(256));
    b.buf_dom(b0, 256, U64.natural_domain());
    let (idx, sh, mem0) = (b.pn("idx", U64), b.pn("sh", U64), b.mem0());
    let (m_idx, len, m_sh) = (b.ci(U64, idx_mask), b.ci(U64, 256), b.ci(U64, shift_mask));
    let masked_idx = b.u(Op::BitAnd(idx, m_idx));
    let (val, masked_sh) = (
        b.bc_ld(U64, mem0, 0, masked_idx, len),
        b.u(Op::BitAnd(sh, m_sh)),
    );
    let shifted = b.u(Op::Ushr(val, masked_sh));
    let f = b.finish(vec![shifted]);
    f.validate().unwrap();
    f
}

fn build_multipack_theta_fn(num_carriers: usize, unguarded_oob: bool) -> Function {
    let mut b = Fb::new("multipack_video_theta", &[U32]);
    let b0 = b.buf_ro("pix", U32, None);
    b.buf_dom(b0, 0, U32.natural_domain());
    let seeds: Vec<_> = (0..num_carriers)
        .map(|c| b.pr(format!("s{c}"), U32, 0, 1_000 + (c as i128) * 17))
        .collect();
    let (mem0, len0, z0) = (b.mem0(), b.slen(0), b.ci(U64, 0));
    let init_cond = b.cmp(Ult, z0, len0);
    let g_in = [&[z0], seeds.as_slice(), &[mem0]].concat();
    let out_tys = [&[U64], vec![U32; num_carriers].as_slice(), &[M]].concat();
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        b.theta(a, |b, ta| {
            let (ti, tmem) = (ta[0], ta[1 + num_carriers]);
            let lidx = if unguarded_oob { b.add_c(ti, 1) } else { ti };
            let px = b.bc_ld(U32, tmem, 0, lidx, len0);
            let (ni, nc) = b.step(ti, len0);
            let mut nxt = vec![nc, ni];
            for (slot, &arg) in ta[1..=num_carriers].iter().enumerate() {
                let shifted = b.add_c(arg, (slot + 1) as i64);
                nxt.push(b.op(U32, Op::BitXor(arg, if slot == 0 { px } else { shifted })));
            }
            nxt.push(tmem);
            nxt
        })
    };
    let gp = b.gamma(init_cond, &g_in, &out_tys, |_, a| a.to_vec(), f1);
    let sum = gp[2..=num_carriers]
        .iter()
        .fold(gp[1], |acc, &p| b.op(U32, Op::BitXor(acc, p)));
    let f = b.finish(vec![sum]);
    f.validate().unwrap();
    f
}

fn build_shift_loop_fn(hoisted_op: bool) -> Function {
    let mut b = Fb::new("shift_loop", &[U32]);
    let b0 = b.buf_ro("xs", U32, None);
    b.buf_dom(b0, 0, U32.natural_domain());
    let (k, mem0, acc0, c31) = (b.pn("k", U32), b.mem0(), b.ci(U32, 0), b.ci(U32, 31));
    let (sh, _) = (b.op(U32, Op::BitAnd(k, c31)), b.op(Ptr, Op::BufPtr(0)));
    let len0 = b.slen(0);
    if let Some(last) = b.f.regions[b.r].nodes.pop() {
        b.f.regions[b.r].nodes.insert(0, last);
    }
    let z0 = b.ci(U64, 0);
    let init_cond = b.cmp(Ult, z0, len0);
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        b.theta(a, |b, ta| {
            b.op(Ptr, Op::BufPtr(0));
            let val = b.bc_ld(U32, ta[3], 0, ta[1], len0);
            let shifted = b.op(U32, Op::Shl(val, ta[2]));
            let g = if hoisted_op {
                b.cmp(Ult, ta[1], len0)
            } else {
                init_cond
            };
            b.guard(shifted, g);
            let (nacc, (ni, nc)) = (b.op(U32, Op::BitXor(ta[0], shifted)), b.step(ta[1], len0));
            vec![nc, nacc, ni, ta[2], ta[3]]
        })
    };
    let gp = b.gamma(
        init_cond,
        &[acc0, z0, sh, mem0],
        &[U32, U64, U32, M],
        |_, a| a.to_vec(),
        f1,
    );
    let f = b.finish(vec![gp[0]]);
    f.validate().unwrap();
    f
}

#[test]
fn law1_min_select_bound_entry_scoped_dbm_and_counterfactual() {
    for use_select in [false, true] {
        let safe = build_min_or_select_bound_fn(use_select, false);
        let opt = prove_and_optimize(&safe, ArchProfile::X86_64Avx2).expect("bounded idx");
        assert_all_dbm_hints_entry_scoped(&safe, &opt);
        let mut rng = 0x51A7_1001_u64 ^ u64::from(use_select);
        for trial in 0..8usize {
            let blen = if trial == 0 {
                0
            } else {
                ((splitmix64(&mut rng) % 12) + 1) as usize
            };
            let vals: Vec<i64> = (0..blen)
                .map(|_| (splitmix64(&mut rng) % 100_000) as i64)
                .collect();
            let raw_idx = (splitmix64(&mut rng) % 32) as i64;
            assert_orig_opt_eval(&safe, &opt, &[raw_idx], &[vals]);
        }
        let bad = build_min_or_select_bound_fn(use_select, true);
        assert!(matches!(
            prove_and_optimize(&bad, ArchProfile::X86_64Avx2),
            Err(DangerSignal::FaultOob { .. })
        ));
    }
}

#[test]
fn law2a_bitand_mask_parity_and_oob_counterfactual() {
    let safe = build_bitand_mask_and_shift_fn(255, 63);
    let opt = prove_and_optimize(&safe, ArchProfile::X86_64Avx2).expect("BitAnd(idx, 255)");
    let mut rng = 0xB17A_AD63_u64;
    let lut: Vec<i64> = (0..256).map(|_| splitmix64(&mut rng) as i64).collect();
    for _ in 0..16 {
        let (ri, rs) = (splitmix64(&mut rng) as i64, splitmix64(&mut rng) as i64);
        assert_orig_opt_eval(&safe, &opt, &[ri, rs], std::slice::from_ref(&lut));
    }
    let bad = build_bitand_mask_and_shift_fn(511, 63);
    assert!(matches!(
        prove_and_optimize(&bad, ArchProfile::X86_64Avx2),
        Err(DangerSignal::FaultOob { .. })
    ));
}

#[test]
fn law2b_bitand_shift_knockout() {
    let bad = build_bitand_mask_and_shift_fn(255, 64);
    assert!(matches!(
        prove_and_optimize(&bad, ArchProfile::X86_64Avx2),
        Err(DangerSignal::FaultShift { .. })
    ));
}

#[test]
fn law3_multipack_theta_speed_and_same_pack_bounds_preserved() {
    const CARRIERS: usize = 6;
    let safe = build_multipack_theta_fn(CARRIERS, false);
    let t0 = Instant::now();
    let opt = prove_and_optimize(&safe, ArchProfile::X86_64Avx2).expect("multipack Theta");
    assert!(t0.elapsed().as_millis() < NARROW_BOUND_MS);
    let mut rng = 0x5EED_0042_u64;
    let pix: Vec<i64> = (0..16)
        .map(|_| (splitmix64(&mut rng) & 0xFFFF_FFFF) as i64)
        .collect();
    let seeds: Vec<i64> = (0..CARRIERS)
        .map(|_| (splitmix64(&mut rng) % 500) as i64)
        .collect();
    assert_orig_opt_eval(&safe, &opt, &seeds, &[pix]);
    let bad = build_multipack_theta_fn(CARRIERS, true);
    assert!(matches!(
        prove_and_optimize(&bad, ArchProfile::X86_64Avx2),
        Err(DangerSignal::FaultOob { .. })
    ));
}

#[test]
fn law4_fix_d_dce_compact_preserves_region_owner_dominance_and_counterfactual() {
    let safe = build_shift_loop_fn(false);
    let opt = prove_and_optimize(&safe, ArchProfile::X86_64Avx2).expect("shift_loop");
    let mut rng = 0xD00D_F1D0_u64;
    let xs: Vec<i64> = (0..9)
        .map(|_| (splitmix64(&mut rng) & 0xFFFF_FFFF) as i64)
        .collect();
    for k in [0i64, 5, 31, 64] {
        assert_orig_opt_eval(&safe, &opt, &[k], std::slice::from_ref(&xs));
    }
    let hoisted = build_shift_loop_fn(true);
    assert!(matches!(
        prove_and_optimize(&hoisted, ArchProfile::X86_64Avx2),
        Err(DangerSignal::HoistedPastGuard { .. })
    ));
}
