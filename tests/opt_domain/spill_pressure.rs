use std::collections::BTreeSet;

use zero::ir::BufAccess::ReadOnly as Ro;
use zero::ir::CmpKind::{Gt, Le, Lt};
use zero::ir::ElemTy::{Bool as B, I32, I64, MemToken as M};
use zero::ir::{
    ArchProfile, DangerSignal, Function, NodeId, ObligationKind, Op, PackedDbm, RegionKind,
};
use zero::opt::chordal_ra::allocate_registers;
use zero::opt::fixpoint::audit_fast::{analyze_function_fast, prove_audit_fast};
use zero::opt::{analyze_function, prove_and_optimize};

use crate::helpers::{Fb, assert_orig_opt_eval, splitmix64};

fn shuffle_with_seed<T>(slice: &mut [T], mut seed: u64) {
    for i in (1..slice.len()).rev() {
        slice.swap(i, (splitmix64(&mut seed) as usize) % (i + 1));
    }
}

fn collect_hot_theta_nodes(func: &Function) -> BTreeSet<NodeId> {
    let mut in_theta = vec![false; func.regions.len()];
    for rid in 0..func.regions.len() {
        let mut cur = Some(rid);
        while let Some(r) = cur {
            if matches!(func.regions[r].kind, RegionKind::ThetaBody { .. }) {
                in_theta[rid] = true;
                break;
            }
            cur = func.regions[r].parent;
        }
    }
    let (mut hot, mut ops) = (BTreeSet::new(), Vec::new());
    for (_, reg) in func
        .regions
        .iter()
        .enumerate()
        .filter(|&(i, _)| in_theta[i])
    {
        hot.extend(reg.arguments.iter().chain(&reg.results).copied());
        for &nid in &reg.nodes {
            hot.insert(nid);
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            hot.extend(ops.iter().copied());
        }
    }
    hot
}

fn build_18_gpr_cold_spill_fn() -> (Function, NodeId, NodeId, NodeId, Vec<NodeId>) {
    let mut b = Fb::new("v042_18_gpr_cold_spill_gamma_theta", &[I64]);
    let bid = b.buf_np("xs", Ro, I64, Some(32));
    let (n, outer, sel) = (
        b.pr("n", I64, 1, 4),
        b.pr("outer", I64, 0, 1_000),
        b.pr("sel", I64, 0, 1_000),
    );
    let (mem0, len_n, idx_raw) = (b.mem0(), b.op(I64, Op::SliceLen(bid)), b.ci(I32, 5));
    let idx_cast = b.cast(idx_raw, I64, true);
    let chk = b.bc(B, idx_cast, len_n);
    let mem1 = b.sa(mem0, chk, ObligationKind::BufferBounds { buf: bid, k: 0 });
    let loads: Vec<_> = (0..18i64)
        .map(|i| {
            let ix = b.ci(I64, i);
            b.ld(I64, mem1, bid, ix)
        })
        .collect();
    let pred = b.cmp_c(Lt, sel, 500);
    let mut br1_outer = 0;
    let f0 = |b: &mut Fb, a: &[NodeId]| {
        let k11 = b.ci(I64, 11);
        vec![b.i(Op::Add(a[0], k11)), b.i(Op::BitXor(a[1], k11))]
    };
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        br1_outer = a[0];
        vec![b.i(Op::Add(a[0], a[1])), b.add_c(a[1], 29)]
    };
    let gp = b.gamma(pred, &[outer, loads[0]], &[I64, I64], f0, f1);
    let (live_p, dead_p, z0) = (gp[0], gp[1], b.ci(I64, 0));
    let mut hot_consts = Vec::with_capacity(14);
    let th = b.theta(&[z0, n, live_p, outer], |b, a| {
        let mut mix = b.i(Op::Add(a[2], a[3]));
        for k in 0..11i64 {
            let hk = b.ci(I64, 100 + k);
            hot_consts.push(hk);
            mix = b.i(Op::Add(mix, hk));
        }
        let hk32 = b.ci(I32, 7);
        let hkc = b.cast(hk32, I64, true);
        let c1 = b.ci(I64, 1);
        hot_consts.extend_from_slice(&[hk32, hkc, c1]);
        let (nacc, ni) = (b.i(Op::BitXor(mix, hkc)), b.i(Op::Add(a[0], c1)));
        vec![b.cmp(Lt, ni, a[1]), ni, a[1], nacc, a[3]]
    });
    let total = loads.iter().fold(th[2], |acc, &ld| b.i(Op::Add(acc, ld)));
    let total = b.i(Op::Add(total, outer));
    (b.finish(vec![total]), outer, br1_outer, dead_p, hot_consts)
}

#[test]
fn law_v042_18_gpr_cold_spill_gamma_passthrough_dead_proj_remat_and_eval_parity() {
    let (func, outer, br1_outer, dead_p, hot_consts) = build_18_gpr_cold_spill_fn();
    let rm = allocate_registers(&func, ArchProfile::X86_64Avx2).expect("18-GPR cold spill RA");
    assert!(rm.hot_spills == 0 && rm.spills > 0 && rm.stack_slots.len() == rm.spills);
    assert_eq!(rm.frame_bytes % 16, 0);
    let hot = collect_hot_theta_nodes(&func);
    assert!(rm.stack_slots.keys().all(|s| !hot.contains(s)));
    assert!(hot_consts.iter().all(|hk| !rm.stack_slots.contains_key(hk)));
    assert!(!rm.assignments.contains_key(&dead_p) && !rm.stack_slots.contains_key(&dead_p));
    assert_eq!(rm.assignments[&br1_outer], rm.assignments[&outer]);

    let bundle = prove_and_optimize(&func, ArchProfile::X86_64Avx2).expect("prove_and_optimize");
    assert_eq!(bundle.reg_map.hot_spills, 0);
    let buf: Vec<i64> = (1..=32).map(|k| k * 13 - 5).collect();
    for (nv, ov, sv) in [(1, 17, 100), (3, 42, 750), (4, 99, 499)] {
        assert_orig_opt_eval(&func, &bundle, &[nv, ov, sv], std::slice::from_ref(&buf));
    }
}

fn build_theta_pressure_fn(carried: usize, remat: usize) -> Function {
    let mut b = Fb::new(
        if remat == 0 {
            "theta_overflow"
        } else {
            "theta_remat"
        },
        &[I64],
    );
    let (n, z0) = (b.pr("n", I64, 1, 8), b.ci(I64, 0));
    let mut inits = vec![z0, n];
    inits.extend((0..carried).map(|i| b.pt(format!("s{i}"), I64)));
    let th = b.theta(&inits, |b, a| {
        let (c1, accs) = (b.ci(I64, 1), &a[2..]);
        let mut nxt = Vec::with_capacity(carried);
        for k in 0..carried {
            let mut mixed = b.i(Op::BitXor(accs[k], accs[(k + 1) % carried]));
            if k == 0 {
                for r in 0..remat {
                    mixed = b.add_c(mixed, 200 + r as i64);
                }
            }
            nxt.push(b.i(Op::Add(mixed, c1)));
        }
        let ni = b.i(Op::Add(a[0], c1));
        let mut res = vec![b.cmp(Lt, ni, a[1]), ni, a[1]];
        res.extend(nxt);
        res
    });
    b.finish(vec![th[2]])
}

#[test]
fn law_v042_counterfactual_hot_theta_over_14_gprs_still_fails_closed() {
    let arch = ArchProfile::X86_64Avx2;
    assert!(matches!(
        allocate_registers(&build_theta_pressure_fn(15, 0), arch),
        Err(DangerSignal::RegisterSpill { .. })
    ));
    let ok =
        allocate_registers(&build_theta_pressure_fn(8, 10), arch).expect("8 carried + 10 remat");
    assert!(ok.hot_spills == 0 && ok.spills == 0);
}

fn build_gamma_dead_proj_fn(use_extra: bool) -> (Function, Vec<NodeId>) {
    let mut b = Fb::new(
        if use_extra {
            "live_extra"
        } else {
            "dead_extra"
        },
        &[I64],
    );
    let (sel, x) = (b.pt("sel", I64), b.pt("x", I64));
    let pred = b.cmp_c(Lt, sel, 5);
    let mk = |b: &mut Fb, base: i64| {
        let f0 =
            |b: &mut Fb, a: &[NodeId]| (0..6i64).map(|k| b.add_c(a[0], base + k + 1)).collect();
        let f1 = |b: &mut Fb, a: &[NodeId]| {
            (0..6i64)
                .map(|k| {
                    let c = b.ci(I64, base + k + 21);
                    b.i(Op::BitXor(a[0], c))
                })
                .collect()
        };
        b.gamma(pred, &[x], &[I64; 6], f0, f1)
    };
    let (p1, p2) = (mk(&mut b, 0), mk(&mut b, 100));
    let mut ret = b.i(Op::Add(p1[0], p2[0]));
    if use_extra {
        ret = p1[1..]
            .iter()
            .chain(&p2[1..])
            .fold(ret, |acc, &p| b.i(Op::Add(acc, p)));
    }
    let extra = [&[p1[0]], &p1[1..], &p2[1..]].concat();
    (b.finish(vec![ret]), extra)
}

#[test]
fn law_v042_counterfactual_dead_project_peak_gprs() {
    let ((dead_fn, dead_p), (live_fn, live_p)) = (
        build_gamma_dead_proj_fn(false),
        build_gamma_dead_proj_fn(true),
    );
    let dm = allocate_registers(&dead_fn, ArchProfile::X86_64Avx2).expect("dead RA");
    let lm = allocate_registers(&live_fn, ArchProfile::X86_64Avx2).expect("live RA");
    assert!(dm.peak_gprs < lm.peak_gprs);
    assert!(
        dead_p[1..]
            .iter()
            .all(|p| !dm.assignments.contains_key(p) && !dm.stack_slots.contains_key(p))
    );
    assert!(live_p[1..].iter().all(|p| lm.assignments.contains_key(p)));
}

#[test]
fn law_v042_counterfactual_nested_gamma_passthrough_vs_disjointness() {
    let mut b = Fb::new("gamma_passthrough_vs_nested_disjoint", &[I64]);
    let (outer, sel0, sel1) = (b.pt("outer", I64), b.pt("sel0", I64), b.pt("sel1", I64));
    let p_out = b.cmp_c(Lt, sel0, 10);
    let (mut outer_br1_arg, mut inner_br1_arg) = (0, 0);
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        outer_br1_arg = a[0];
        let (derived, p_in) = (b.add_c(a[0], 1), b.cmp_c(Lt, a[1], 20));
        let if1 = |b: &mut Fb, ia: &[NodeId]| {
            inner_br1_arg = ia[0];
            let c3 = b.ci(I64, 3);
            vec![b.i(Op::BitXor(ia[0], c3))]
        };
        let ig = b.gamma(p_in, &[derived], &[I64], |_, ia| vec![ia[0]], if1);
        vec![b.i(Op::Add(a[0], ig[0]))]
    };
    let gp = b.gamma(p_out, &[outer, sel1], &[I64], |_, a| vec![a[0]], f1);
    let ret = b.i(Op::Add(gp[0], outer));
    let rm =
        allocate_registers(&b.finish(vec![ret]), ArchProfile::X86_64Avx2).expect("nested Gamma RA");
    assert!(rm.hot_spills == 0 && rm.spills == 0);
    let (ro, rd, rn) = (
        rm.assignments[&outer],
        rm.assignments[&outer_br1_arg],
        rm.assignments[&inner_br1_arg],
    );
    assert!(rd == ro && rn != ro && rd != rn);
}

fn build_bounded_sum_loop(off_by_one: bool) -> Function {
    let mut b = Fb::new(if off_by_one { "sum_0_eq_n" } else { "sum_0_n" }, &[I64]);
    let bid = b.buf_ro("buf", I64, None);
    let (mem0, len, z0) = (b.mem0(), b.op(I64, Op::SliceLen(bid)), b.ci(I64, 0));
    let non_empty = b.cmp(Gt, len, z0);
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        let th = b.theta(&[a[0], a[1], a[1], a[2]], |b, ta| {
            let v = b.ld(I64, ta[0], bid, ta[1]);
            let (nacc, ni) = (b.i(Op::Add(ta[2], v)), b.add_c(ta[1], 1));
            vec![
                b.cmp(if off_by_one { Le } else { Lt }, ni, ta[3]),
                ta[0],
                ni,
                nacc,
                ta[3],
            ]
        });
        vec![th[0], th[2]]
    };
    let gp = b.gamma(
        non_empty,
        &[mem0, z0, len],
        &[M, I64],
        |_, a| vec![a[0], a[1]],
        f1,
    );
    b.finish(vec![gp[1]])
}

#[test]
fn law1_bounds_and_audit_fast_commutation_counterfactual() {
    let (good, bad) = (build_bounded_sum_loop(false), build_bounded_sum_loop(true));
    good.validate().unwrap();
    bad.validate().unwrap();
    let (g_full, g_fast) = (
        analyze_function(&good).unwrap(),
        analyze_function_fast(&good).unwrap(),
    );
    assert!(
        g_full.witness.obligations.len() == g_fast.witness.obligations.len()
            && !g_fast.witness.obligations.is_empty()
    );
    let fast_b = prove_audit_fast(&good, ArchProfile::X86_64Avx2).expect("0..N fast");
    assert_eq!(fast_b.reg_map.hot_spills, 0);
    assert_eq!(
        assert_orig_opt_eval(&good, &fast_b, &[0], &[vec![3i64, 5, 7, 11, 13]]),
        vec![39]
    );
    assert!(matches!(
        analyze_function(&bad),
        Err(DangerSignal::FaultOob { .. })
    ));
    assert!(matches!(
        analyze_function_fast(&bad),
        Err(DangerSignal::FaultOob { .. })
    ));
}

#[test]
fn law2_wizard_spc_remat_trim_before_clique_counterfactual() {
    let arch = ArchProfile::X86_64Avx2;
    let mut b1 = Fb::new("gamma_15_14_const_passthrough_clique", &[I64]);
    let (cond, x) = (b1.pr("cond", I64, 0, 100), b1.pr("x", I64, 0, 1000));
    let pred = b1.cmp_c(Gt, cond, 0);
    let mut gin = vec![x];
    gin.extend((0..15i64).map(|k| b1.ci(I64, 100 + k)));
    let f0 = |b: &mut Fb, a: &[NodeId]| {
        [
            &[a[1..].iter().fold(a[0], |s, &v| b.i(Op::Add(s, v)))],
            &a[1..],
        ]
        .concat()
    };
    let f1 = |b: &mut Fb, a: &[NodeId]| {
        [
            &[a[1..].iter().fold(a[0], |s, &v| b.i(Op::BitXor(s, v)))],
            &a[1..],
        ]
        .concat()
    };
    let gp = b1.gamma(pred, &gin, &[I64; 16], f0, f1);
    let out = gp[1..].iter().fold(gp[0], |acc, &p| b1.i(Op::Add(acc, p)));
    let f_pass = b1.finish(vec![out]);
    f_pass.validate().unwrap();
    let (fast_r, full_r) = (
        prove_audit_fast(&f_pass, arch).unwrap(),
        prove_and_optimize(&f_pass, arch).unwrap(),
    );
    assert!(
        fast_r.reg_map.hot_spills == 0
            && fast_r.reg_map.spills == 0
            && full_r.reg_map.hot_spills == 0
    );
    for (c, xv) in [(0, 42), (7, 42)] {
        assert_orig_opt_eval(&f_pass, &fast_r, &[c, xv], &[]);
    }

    let mut b2 = Fb::new("gamma_15_local_const_clique", &[I64]);
    let (c2, x2) = (b2.pr("cond", I64, 0, 100), b2.pr("x", I64, 0, 1000));
    let p2 = b2.cmp_c(Gt, c2, 0);
    let loc = |b: &mut Fb, a: &[NodeId]| {
        let cs: Vec<_> = (0..15i64).map(|k| b.ci(I64, 200 + k)).collect();
        vec![cs.iter().fold(a[0], |s, &c| b.i(Op::Add(s, c)))]
    };
    let gp2 = b2.gamma(p2, &[x2], &[I64], |_, a| vec![a[0]], loc);
    let ra_loc = allocate_registers(&b2.finish(vec![gp2[0]]), arch).expect("15 local const Gamma");
    assert!(ra_loc.hot_spills == 0 && ra_loc.spills == 0);

    let mut b3 = Fb::new("theta_15_live_unremat_clique", &[I64]);
    let (n3, seed3, z3) = (
        b3.pr("n", I64, 1, 8),
        b3.pr("seed", I64, 0, 100),
        b3.ci(I64, 0),
    );
    let mut in3 = vec![z3, n3];
    in3.extend((0..14i64).map(|k| b3.add_c(seed3, k + 1)));
    let th3 = b3.theta(&in3, |b, a| {
        let nv: Vec<_> = (2..a.len())
            .map(|s| b.i(Op::Add(a[s], a[if s == 2 { a.len() - 1 } else { s - 1 }])))
            .collect();
        let (ni, cont) = b.step(a[0], a[1]);
        [&[cont, ni, a[1]], nv.as_slice()].concat()
    });
    let f_bad = b3.finish(vec![th3[2]]);
    f_bad.validate().unwrap();
    assert!(matches!(
        allocate_registers(&f_bad, arch),
        Err(DangerSignal::RegisterSpill { .. })
    ));
    assert!(matches!(
        prove_audit_fast(&f_bad, arch),
        Err(DangerSignal::RegisterSpill { .. })
    ));
    assert!(matches!(
        prove_and_optimize(&f_bad, arch),
        Err(DangerSignal::RegisterSpill { .. })
    ));
}

type RawDbmOp = (u8, NodeId, NodeId, i128);

fn eval_dbm_ops(
    vars: &[NodeId],
    ops: &[RawDbmOp],
    idx: NodeId,
    len: NodeId,
) -> (Vec<Option<(i128, i128)>>, Vec<Vec<Option<i128>>>, bool) {
    let mut dbm = PackedDbm::new();
    for &(tag, u, v, c) in ops {
        let ok = match tag {
            0 => dbm.track(u).is_some(),
            1 => dbm.add_lower(u, c),
            2 => dbm.add_upper(u, c),
            _ => dbm.add_diff(u, v, c),
        };
        assert!(ok, "consistent DBM must remain feasible");
    }
    assert!(dbm.close());
    let unaries = vars
        .iter()
        .map(|&v| dbm.unary_bounds(v).map(|iv| (iv.lo, iv.hi)))
        .collect();
    let matrix = vars
        .iter()
        .map(|&u| vars.iter().map(|&v| dbm.diff_bound(u, v)).collect())
        .collect();
    (unaries, matrix, dbm.discharge_oob(idx, 1, len))
}

#[test]
fn law3_titzer_click_church_rosser_packed_dbm_permutation_invariance() {
    let vars: Vec<NodeId> = (1..=10).collect();
    let base: Vec<RawDbmOp> = vec![
        (1, 1, 0, 0),
        (3, 1, 2, 1),
        (3, 2, 3, -1),
        (3, 3, 4, -1),
        (2, 4, 0, 256),
        (1, 4, 0, 1),
        (1, 5, 0, 10),
        (2, 5, 0, 20),
        (3, 5, 6, 4),
        (3, 6, 7, 2),
        (1, 8, 0, 0),
        (3, 8, 9, 0),
        (3, 9, 10, 3),
        (2, 10, 0, 50),
    ];
    let mut bad = base.clone();
    bad[3] = (3, 3, 4, 0);
    let (ref_ok, ref_bad) = (
        eval_dbm_ops(&vars, &base, 1, 4),
        eval_dbm_ops(&vars, &bad, 1, 4),
    );
    assert!(ref_ok.2 && !ref_bad.2);
    for p in 0..12u64 {
        let mut order = vars.clone();
        shuffle_with_seed(&mut order, 0xD1B5_4A32_C19F_0001 ^ p);
        let run = |src: &[RawDbmOp], salt: u64| {
            let mut ops: Vec<_> = order.iter().map(|&v| (0, v, 0, 0)).collect();
            let mut cs = src.to_vec();
            shuffle_with_seed(&mut cs, salt);
            ops.extend(cs);
            eval_dbm_ops(&vars, &ops, 1, 4)
        };
        assert_eq!(run(&base, 0x9E37_79B9_7F4A_7C15 ^ (p * 131)), ref_ok);
        assert_eq!(run(&bad, 0xA5A5_5A5A_1234_5678 ^ (p * 197)), ref_bad);
    }
}

#[test]
fn law4_orphaned_region_and_proof_guard_cleanup_compaction() {
    let mut b = Fb::new("orphaned_region_with_pure_project_result", &[I64]);
    let (x, c5) = (b.pr("x", I64, 0, 100), b.ci(I64, 5));
    let guard = b.cmp_c(Gt, x, 0);
    let mut br0_id = 0;
    let f0 = |b: &mut Fb, a: &[NodeId]| {
        br0_id = b.r;
        let s = b.i(Op::Add(a[0], a[1]));
        b.guard(s, guard);
        vec![s]
    };
    let gp = b.gamma(guard, &[x, c5], &[I64], f0, |_, a| vec![a[0]]);
    b.f.set_results(b.r, vec![gp[0]]);
    let orphan = b.br(0, &[I64], |b, _| {
        let og = b.gamma(
            guard,
            &[],
            &[B],
            |b, _| vec![b.ci(B, 1)],
            |b, _| vec![b.ci(B, 0)],
        );
        vec![og[0]]
    });
    let f = b.f;
    f.validate().expect("validates despite orphaned region");
    let (fast, full) = (
        prove_audit_fast(&f, ArchProfile::X86_64Avx2).unwrap(),
        prove_and_optimize(&f, ArchProfile::X86_64Avx2).unwrap(),
    );
    let or = &fast.optimized.func.regions[orphan];
    assert!(or.nodes.is_empty() && or.results.is_empty() && or.arguments.is_empty());
    assert!(!fast.optimized.func.regions[br0_id].proof_guards.is_empty());
    for res in [&fast, &full] {
        assert_eq!(assert_orig_opt_eval(&f, res, &[10], &[]), vec![10]);
        assert_eq!(assert_orig_opt_eval(&f, res, &[0], &[]), vec![5]);
    }
}
