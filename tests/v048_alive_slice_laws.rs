#![forbid(unsafe_code)]

//! Gate G-ALIVE (`v0.4.8` Cone V48-3): Regehr Alive2 7-slice `(value, poison/trap)`
//! translation validation, `< 5 ms` `w = 8` pre-filter, `CalleeSummary` linear
//! `O(|SCC|)` DAG composition, and strict fail-closed Z3 `unknown` handling.

use zero::ir::{
    BufAccess, BufDecl, CmpKind, ElemTy, Function, ObligationKind, Op, RegionId, RegionKind,
    ValueDomain,
};
use zero::tv::TvVerdict;
use zero::tv::alive_slice::{
    AliveSliceConfig, LatticeBinOp, PassSliceKind, PrefilterVerdict, SccDagNode, SliceOutcome,
    SymVal, TvStage, WrapFlags, can_soundly_shrink_width, check_w8_eligibility,
    encode_int_binop_lattice, enforce_fail_closed, run_w8_prefilter, summarize_pure_dag_callee,
    verify_pass_boundary, verify_pass_slice, verify_pure_dag_scc_compositional,
};

struct Ir<'a>(&'a mut Function, RegionId);

impl Ir<'_> {
    fn op(&mut self, ty: ElemTy, op: Op) -> usize {
        self.0.push_node(self.1, ty, op)
    }
    fn op_checked(&mut self, ty: ElemTy, op: Op) -> usize {
        let id = self.0.push_node(self.1, ty, op);
        self.0.nodes[id].checked_overflow = true;
        id
    }
    fn ci(&mut self, ty: ElemTy, v: i64) -> usize {
        self.op(ty, Op::ConstInt(v))
    }
    fn cmp(&mut self, k: CmpKind, a: usize, b: usize) -> usize {
        self.op(ElemTy::Bool, Op::Cmp(k, a, b))
    }
}

fn mk_fn(
    name: &str,
    params: &[(&str, ElemTy, ValueDomain)],
    ret_ty: ElemTy,
    build: impl FnOnce(&mut Ir<'_>, &[usize]) -> usize,
) -> Function {
    let mut f = Function::new(name);
    let ps: Vec<usize> = params
        .iter()
        .map(|(n, ty, dom)| f.add_param(*n, *ty, *dom))
        .collect();
    f.return_tys = vec![ret_ty];
    let out = build(&mut Ir(&mut f, 0), &ps);
    f.regions[0].results.push(out);
    f
}

fn assert_proven(res: &SliceOutcome, label: &str) {
    assert!(
        matches!(res, SliceOutcome::ProvenEquivalent { .. }),
        "{label}: expected ProvenEquivalent, got {res:?}"
    );
}

fn assert_sat(res: &SliceOutcome, label: &str) {
    assert!(
        matches!(res, SliceOutcome::Counterexample { model, .. } if !model.is_empty()),
        "{label}: expected Counterexample with SAT model, got {res:?}"
    );
}

#[test]
fn law1_constant_fold_good_vs_sin() {
    let cfg = AliveSliceConfig::default();
    let d = ElemTy::I64.natural_domain();
    let src = mk_fn("cf_src", &[("x", ElemTy::I64, d)], ElemTy::I64, |b, p| {
        let c3 = b.ci(ElemTy::I64, 3);
        let c4 = b.ci(ElemTy::I64, 4);
        let t = b.op(ElemTy::I64, Op::Add(p[0], c3));
        b.op(ElemTy::I64, Op::Add(t, c4))
    });
    let good = mk_fn("cf_good", &[("x", ElemTy::I64, d)], ElemTy::I64, |b, p| {
        let c7 = b.ci(ElemTy::I64, 7);
        b.op(ElemTy::I64, Op::Add(p[0], c7))
    });
    let sin = mk_fn("cf_sin", &[("x", ElemTy::I64, d)], ElemTy::I64, |b, p| {
        let c8 = b.ci(ElemTy::I64, 8);
        b.op(ElemTy::I64, Op::Add(p[0], c8))
    });

    let g_res = verify_pass_slice(PassSliceKind::ConstantFold, &src, &good, &cfg).unwrap();
    let s_res = verify_pass_slice(PassSliceKind::ConstantFold, &src, &sin, &cfg).unwrap();
    assert_proven(&g_res, "constant-fold good");
    assert_sat(&s_res, "constant-fold sin");
    assert_ne!(g_res, s_res);
}

#[test]
fn law2_strength_reduce_good_vs_sin() {
    let cfg = AliveSliceConfig::default();
    let d = ElemTy::U64.natural_domain();
    let src = mk_fn("sr_src", &[("x", ElemTy::U64, d)], ElemTy::U64, |b, p| {
        let c8 = b.ci(ElemTy::U64, 8);
        b.op(ElemTy::U64, Op::Mul(p[0], c8))
    });
    let good = mk_fn("sr_good", &[("x", ElemTy::U64, d)], ElemTy::U64, |b, p| {
        let c3 = b.ci(ElemTy::U64, 3);
        b.op(ElemTy::U64, Op::Shl(p[0], c3))
    });
    let sin = mk_fn("sr_sin", &[("x", ElemTy::U64, d)], ElemTy::U64, |b, p| {
        let c2 = b.ci(ElemTy::U64, 2);
        b.op(ElemTy::U64, Op::Shl(p[0], c2))
    });

    let g_res = verify_pass_slice(PassSliceKind::StrengthReduce, &src, &good, &cfg).unwrap();
    let s_res = verify_pass_slice(PassSliceKind::StrengthReduce, &src, &sin, &cfg).unwrap();
    assert_proven(&g_res, "strength-reduce good");
    assert_sat(&s_res, "strength-reduce sin");
    assert_ne!(g_res, s_res);
}

#[test]
fn law3_overflow_trap_value_vs_poison_split_good_vs_sin() {
    let cfg = AliveSliceConfig::default();
    let narrow = ValueDomain::range(0, 100);
    let src_narrow = mk_fn(
        "ov_nsrc",
        &[("x", ElemTy::I64, narrow)],
        ElemTy::I64,
        |b, p| {
            let c1 = b.ci(ElemTy::I64, 1);
            b.op_checked(ElemTy::I64, Op::Add(p[0], c1))
        },
    );
    let good_wrap = mk_fn(
        "ov_ngood",
        &[("x", ElemTy::I64, narrow)],
        ElemTy::I64,
        |b, p| {
            let c1 = b.ci(ElemTy::I64, 1);
            b.op(ElemTy::I64, Op::Add(p[0], c1))
        },
    );
    let g_res =
        verify_pass_slice(PassSliceKind::OverflowTrap, &src_narrow, &good_wrap, &cfg).unwrap();
    assert_proven(&g_res, "overflow-trap bounded drop good");

    // SIN 1: widening overflow trap from wrapping to trapping on unconstrained i64.
    let full = ElemTy::I64.natural_domain();
    let wrap_src = mk_fn(
        "ov_wsrc",
        &[("x", ElemTy::I64, full)],
        ElemTy::I64,
        |b, p| {
            let c1 = b.ci(ElemTy::I64, 1);
            b.op(ElemTy::I64, Op::Add(p[0], c1))
        },
    );
    let trap_sin = mk_fn(
        "ov_tsin",
        &[("x", ElemTy::I64, full)],
        ElemTy::I64,
        |b, p| {
            let c1 = b.ci(ElemTy::I64, 1);
            b.op_checked(ElemTy::I64, Op::Add(p[0], c1))
        },
    );
    let s_trap =
        verify_pass_slice(PassSliceKind::OverflowTrap, &wrap_src, &trap_sin, &cfg).unwrap();
    assert_sat(&s_trap, "widened overflow trap sin");
    assert_ne!(g_res, s_trap);

    // SIN 2: Alive2 PLDI 2021 Bug #1 -- (a +nsw b) +nsw c != (a +nsw c) +nsw b.
    let reassoc_src = mk_fn(
        "reassoc_src",
        &[
            ("a", ElemTy::I64, full),
            ("b", ElemTy::I64, full),
            ("c", ElemTy::I64, full),
        ],
        ElemTy::I64,
        |b, p| {
            let ab = b.op_checked(ElemTy::I64, Op::Add(p[0], p[1]));
            b.op_checked(ElemTy::I64, Op::Add(ab, p[2]))
        },
    );
    let reassoc_sin = mk_fn(
        "reassoc_sin",
        &[
            ("a", ElemTy::I64, full),
            ("b", ElemTy::I64, full),
            ("c", ElemTy::I64, full),
        ],
        ElemTy::I64,
        |b, p| {
            let ac = b.op_checked(ElemTy::I64, Op::Add(p[0], p[2]));
            b.op_checked(ElemTy::I64, Op::Add(ac, p[1]))
        },
    );
    let s_reassoc = verify_pass_slice(
        PassSliceKind::OverflowTrap,
        &reassoc_src,
        &reassoc_sin,
        &cfg,
    )
    .unwrap();
    assert_sat(&s_reassoc, "nsw reassociation sin");
    assert_ne!(g_res, s_reassoc);

    // Direct lattice helper check: (value, poison) split distinguishes Wrapping vs Nsw.
    let a = SymVal {
        bits: 8,
        val_smt: "#x7f".to_owned(),
        poison_smt: "false".to_owned(),
    };
    let b = SymVal {
        bits: 8,
        val_smt: "#x01".to_owned(),
        poison_smt: "false".to_owned(),
    };
    let w_v = encode_int_binop_lattice(LatticeBinOp::Add, WrapFlags::Wrapping, 8, &a, &b);
    let n_v = encode_int_binop_lattice(LatticeBinOp::Add, WrapFlags::Nsw, 8, &a, &b);
    assert_ne!(w_v.poison_smt, n_v.poison_smt);
}

#[test]
fn law4_shift_bounds_dropped_mask_good_vs_sin() {
    let cfg = AliveSliceConfig::default();
    let full = ElemTy::U64.natural_domain();
    let bounded_s = ValueDomain::range(0, 63);

    let src_bounded = mk_fn(
        "sh_bsrc",
        &[("x", ElemTy::U64, full), ("s", ElemTy::U64, bounded_s)],
        ElemTy::U64,
        |b, p| {
            let m = b.ci(ElemTy::U64, 63);
            let ms = b.op(ElemTy::U64, Op::BitAnd(p[1], m));
            b.op(ElemTy::U64, Op::Shl(p[0], ms))
        },
    );
    let good = mk_fn(
        "sh_bgood",
        &[("x", ElemTy::U64, full), ("s", ElemTy::U64, bounded_s)],
        ElemTy::U64,
        |b, p| b.op(ElemTy::U64, Op::Shl(p[0], p[1])),
    );
    let g_res = verify_pass_slice(PassSliceKind::ShiftBounds, &src_bounded, &good, &cfg).unwrap();
    assert_proven(&g_res, "shift-bounds proven-masked good");

    // SIN: dropped shift mask when shift amount `s` is unconstrained.
    let src_unb = mk_fn(
        "sh_usrc",
        &[("x", ElemTy::U64, full), ("s", ElemTy::U64, full)],
        ElemTy::U64,
        |b, p| {
            let m = b.ci(ElemTy::U64, 63);
            let ms = b.op(ElemTy::U64, Op::BitAnd(p[1], m));
            b.op(ElemTy::U64, Op::Shl(p[0], ms))
        },
    );
    let sin = mk_fn(
        "sh_usin",
        &[("x", ElemTy::U64, full), ("s", ElemTy::U64, full)],
        ElemTy::U64,
        |b, p| b.op(ElemTy::U64, Op::Shl(p[0], p[1])),
    );
    let s_res = verify_pass_slice(PassSliceKind::ShiftBounds, &src_unb, &sin, &cfg).unwrap();
    assert_sat(&s_res, "dropped shift mask sin");
    assert_ne!(g_res, s_res);
}

#[test]
fn law5_select_pred_flipped_predicate_good_vs_sin() {
    let cfg = AliveSliceConfig::default();
    let d = ElemTy::I64.natural_domain();
    let params = [
        ("a", ElemTy::I64, d),
        ("b", ElemTy::I64, d),
        ("x", ElemTy::I64, d),
        ("y", ElemTy::I64, d),
    ];
    let src = mk_fn("sel_src", &params, ElemTy::I64, |b, p| {
        let c = b.cmp(CmpKind::Lt, p[0], p[1]);
        b.op(
            ElemTy::I64,
            Op::Select {
                cond: c,
                t_val: p[2],
                f_val: p[3],
            },
        )
    });
    let good = mk_fn("sel_good", &params, ElemTy::I64, |b, p| {
        let c = b.cmp(CmpKind::Gt, p[1], p[0]);
        b.op(
            ElemTy::I64,
            Op::Select {
                cond: c,
                t_val: p[2],
                f_val: p[3],
            },
        )
    });
    let sin = mk_fn("sel_sin", &params, ElemTy::I64, |b, p| {
        let c = b.cmp(CmpKind::Le, p[0], p[1]);
        b.op(
            ElemTy::I64,
            Op::Select {
                cond: c,
                t_val: p[2],
                f_val: p[3],
            },
        )
    });

    let g_res = verify_pass_slice(PassSliceKind::SelectPred, &src, &good, &cfg).unwrap();
    let s_res = verify_pass_slice(PassSliceKind::SelectPred, &src, &sin, &cfg).unwrap();
    assert_proven(&g_res, "select-pred good");
    assert_sat(&s_res, "flipped predicate sin");
    assert_ne!(g_res, s_res);
}

fn build_guarded_load_fn(name: &str, cmp_kind: CmpKind, add_zero: bool) -> Function {
    let mut f = Function::new(name);
    let b_id = f.add_buf(BufDecl {
        id: 0,
        name: "buf".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::I64,
        lanes: 1,
        static_len: Some(16),
        domain: ElemTy::I64.natural_domain(),
        pre_init: true,
        alias_group: 0,
    });
    let mem = f.push_node(0, ElemTy::MemToken, Op::MemInit);
    let idx = f.add_param("idx", ElemTy::I64, ElemTy::I64.natural_domain());
    f.return_tys = vec![ElemTy::I64];

    let len = f.push_node(0, ElemTy::I64, Op::SliceLen(b_id));
    let zero = f.push_node(0, ElemTy::I64, Op::ConstInt(0));
    let nonneg = f.push_node(0, ElemTy::Bool, Op::Cmp(CmpKind::Ge, idx, zero));
    let in_hi = f.push_node(0, ElemTy::Bool, Op::Cmp(cmp_kind, idx, len));
    let guard = f.push_node(0, ElemTy::Bool, Op::BitAnd(nonneg, in_hi));

    let r_oob = f.new_region(
        0,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let _rm0 = f.add_region_arg(r_oob, ElemTy::MemToken, None);
    let _ri0 = f.add_region_arg(r_oob, ElemTy::I64, None);
    let oob_val = f.push_node(r_oob, ElemTy::I64, Op::ConstInt(-1));
    f.regions[r_oob].results.push(oob_val);

    let r_in = f.new_region(
        0,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let r_mem = f.add_region_arg(r_in, ElemTy::MemToken, None);
    let r_idx = f.add_region_arg(r_in, ElemTy::I64, None);
    let eff_idx = if add_zero {
        let z2 = f.push_node(r_in, ElemTy::I64, Op::ConstInt(0));
        f.push_node(r_in, ElemTy::I64, Op::Add(r_idx, z2))
    } else {
        r_idx
    };
    let ld = f.push_node(
        r_in,
        ElemTy::I64,
        Op::Load {
            mem: r_mem,
            buf: b_id,
            idx: eff_idx,
        },
    );
    f.regions[r_in].results.push(ld);

    let g_id = f.push_node(
        0,
        ElemTy::I64,
        Op::Gamma {
            pred: guard,
            inputs: vec![mem, idx],
            branches: vec![r_oob, r_in],
            output_tys: vec![ElemTy::I64],
        },
    );
    let proj = f.push_node(
        0,
        ElemTy::I64,
        Op::Project {
            owner: g_id,
            index: 0,
        },
    );
    f.regions[0].results.push(proj);
    f
}

#[test]
fn law6_affine_idx_weakened_ub_guard_good_vs_sin() {
    let cfg = AliveSliceConfig::default();
    let src = build_guarded_load_fn("aff_src", CmpKind::Lt, false);
    let good = build_guarded_load_fn("aff_good", CmpKind::Lt, true);
    let sin = build_guarded_load_fn("aff_sin", CmpKind::Le, false);

    let g_res = verify_pass_slice(PassSliceKind::AffineIdx, &src, &good, &cfg).unwrap();
    let s_res = verify_pass_slice(PassSliceKind::AffineIdx, &src, &sin, &cfg).unwrap();
    assert_proven(&g_res, "affine-idx guarded good");
    assert_sat(&s_res, "weakened UB guard sin");
    assert_ne!(g_res, s_res);
}

fn build_mem_commute_fn(name: &str, alias_b1: u16, store_first: bool) -> Function {
    let mut f = Function::new(name);
    let b0 = f.add_buf(BufDecl {
        id: 0,
        name: "b0".to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty: ElemTy::I64,
        lanes: 1,
        static_len: Some(8),
        domain: ElemTy::I64.natural_domain(),
        pre_init: true,
        alias_group: 0,
    });
    let b1 = f.add_buf(BufDecl {
        id: 1,
        name: "b1".to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty: ElemTy::I64,
        lanes: 1,
        static_len: Some(8),
        domain: ElemTy::I64.natural_domain(),
        pre_init: true,
        alias_group: alias_b1,
    });
    let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
    let d_idx = ValueDomain::range(0, 7);
    let i = f.add_param("i", ElemTy::I64, d_idx);
    let j = f.add_param("j", ElemTy::I64, d_idx);
    let v = f.add_param("v", ElemTy::I64, ElemTy::I64.natural_domain());
    f.return_tys = vec![ElemTy::I64];

    let loaded = if store_first {
        let m_after = f.push_node(
            0,
            ElemTy::MemToken,
            Op::Store {
                mem: mem0,
                buf: b0,
                idx: i,
                val: v,
            },
        );
        f.push_node(
            0,
            ElemTy::I64,
            Op::Load {
                mem: m_after,
                buf: b1,
                idx: j,
            },
        )
    } else {
        let ld = f.push_node(
            0,
            ElemTy::I64,
            Op::Load {
                mem: mem0,
                buf: b1,
                idx: j,
            },
        );
        let _m_after = f.push_node(
            0,
            ElemTy::MemToken,
            Op::Store {
                mem: mem0,
                buf: b0,
                idx: i,
                val: v,
            },
        );
        ld
    };
    f.regions[0].results.push(loaded);
    f
}

#[test]
fn law7_mem_commute_disjoint_good_vs_aliasing_sin() {
    let cfg = AliveSliceConfig::default();
    let src_disj = build_mem_commute_fn("mc_disj_src", 1, true);
    let tgt_disj = build_mem_commute_fn("mc_disj_tgt", 1, false);
    let g_res = verify_pass_slice(PassSliceKind::MemCommute, &src_disj, &tgt_disj, &cfg).unwrap();
    assert_proven(&g_res, "mem-commute disjoint alias_group good");

    let src_alias = build_mem_commute_fn("mc_alias_src", 0, true);
    let sin_alias = build_mem_commute_fn("mc_alias_sin", 0, false);
    let s_res = verify_pass_slice(PassSliceKind::MemCommute, &src_alias, &sin_alias, &cfg).unwrap();
    assert_sat(&s_res, "mem-commute aliasing sin");
    assert_ne!(g_res, s_res);
}

#[test]
fn law8_w8_fast_prefilter_catches_bug_under_5ms_solver_budget() {
    let cfg = AliveSliceConfig::default();
    assert!(can_soundly_shrink_width(&[1, 2, -1], 64, 8, false));
    assert!(!can_soundly_shrink_width(&[1024], 64, 8, false));
    assert!(!can_soundly_shrink_width(&[1], 64, 8, true));

    let d = ElemTy::I64.natural_domain();
    let src = mk_fn(
        "pf_src",
        &[("x", ElemTy::I64, d), ("y", ElemTy::I64, d)],
        ElemTy::I64,
        |b, p| b.op(ElemTy::I64, Op::Add(p[0], p[1])),
    );
    let good = mk_fn(
        "pf_good",
        &[("x", ElemTy::I64, d), ("y", ElemTy::I64, d)],
        ElemTy::I64,
        |b, p| b.op(ElemTy::I64, Op::Add(p[1], p[0])),
    );
    let sin = mk_fn(
        "pf_sin",
        &[("x", ElemTy::I64, d), ("y", ElemTy::I64, d)],
        ElemTy::I64,
        |b, p| {
            let c1 = b.ci(ElemTy::I64, 1);
            let t = b.op(ElemTy::I64, Op::Add(p[0], p[1]));
            b.op(ElemTy::I64, Op::Add(t, c1))
        },
    );

    assert!(matches!(
        check_w8_eligibility(&src, &sin),
        zero::tv::alive_slice::WidthEligibility::Eligible
    ));
    let p_good = run_w8_prefilter(&src, &good, &Default::default(), None, &cfg).unwrap();
    let p_sin = run_w8_prefilter(&src, &sin, &Default::default(), None, &cfg).unwrap();
    assert!(
        matches!(p_good, PrefilterVerdict::PassedW8 { .. }),
        "got {p_good:?}"
    );
    assert!(
        matches!(p_sin, PrefilterVerdict::CaughtBug { .. }),
        "got {p_sin:?}"
    );
    assert_ne!(p_good, p_sin);

    let full_sin = verify_pass_boundary(&src, &sin, &cfg).unwrap();
    assert!(matches!(
        full_sin,
        SliceOutcome::Counterexample {
            stage: TvStage::PrefilterW8,
            ..
        }
    ));
}

#[test]
fn law9_callee_summary_linear_scc_dag_composition_and_cycle_rejection() {
    let cfg = AliveSliceConfig::default();
    let dom = ValueDomain::range(0, 100);
    // Pure-DAG callee `inc(x) = x + 1` returning [1, 101].
    let leaf_src = mk_fn(
        "leaf_src",
        &[("x", ElemTy::I64, dom)],
        ElemTy::I64,
        |b, p| {
            let c1 = b.ci(ElemTy::I64, 1);
            b.op(ElemTy::I64, Op::Add(p[0], c1))
        },
    );
    let leaf_tgt = mk_fn(
        "leaf_tgt",
        &[("x", ElemTy::I64, dom)],
        ElemTy::I64,
        |b, p| {
            let c1 = b.ci(ElemTy::I64, 1);
            b.op(ElemTy::I64, Op::Add(c1, p[0]))
        },
    );
    let ret_dom = ValueDomain::range(1, 101);
    let summary = summarize_pure_dag_callee(7, &leaf_tgt, &[ret_dom], &cfg).unwrap();
    assert!(summary.is_pure_dag && !summary.has_internal_ub && !summary.is_cyclic);

    // Caller calls pure-DAG callee twice on identical argument `x`; tgt CSEs second call.
    let caller_src = mk_fn(
        "caller_src",
        &[("x", ElemTy::I64, dom)],
        ElemTy::I64,
        |b, p| {
            let m = b.op(ElemTy::MemToken, Op::MemInit);
            let c1 = b.op(
                ElemTy::I64,
                Op::HostEffect {
                    mem: m,
                    op_tag: 7,
                    args: vec![p[0]],
                },
            );
            let c2 = b.op(
                ElemTy::I64,
                Op::HostEffect {
                    mem: m,
                    op_tag: 7,
                    args: vec![p[0]],
                },
            );
            b.op(ElemTy::I64, Op::Add(c1, c2))
        },
    );
    let caller_good = mk_fn(
        "caller_good",
        &[("x", ElemTy::I64, dom)],
        ElemTy::I64,
        |b, p| {
            let m = b.op(ElemTy::MemToken, Op::MemInit);
            let c1 = b.op(
                ElemTy::I64,
                Op::HostEffect {
                    mem: m,
                    op_tag: 7,
                    args: vec![p[0]],
                },
            );
            b.op(ElemTy::I64, Op::Add(c1, c1))
        },
    );
    let caller_sin = mk_fn(
        "caller_sin",
        &[("x", ElemTy::I64, dom)],
        ElemTy::I64,
        |b, p| {
            let m = b.op(ElemTy::MemToken, Op::MemInit);
            let c1 = b.op(
                ElemTy::I64,
                Op::HostEffect {
                    mem: m,
                    op_tag: 7,
                    args: vec![p[0]],
                },
            );
            let k1 = b.ci(ElemTy::I64, 1);
            let xp1 = b.op(ElemTy::I64, Op::Add(p[0], k1));
            let c2 = b.op(
                ElemTy::I64,
                Op::HostEffect {
                    mem: m,
                    op_tag: 7,
                    args: vec![xp1],
                },
            );
            b.op(ElemTy::I64, Op::Add(c1, c2))
        },
    );

    let dag_good = vec![
        SccDagNode {
            op_tag: 7,
            src: leaf_src.clone(),
            tgt: leaf_tgt.clone(),
            callees: vec![],
            return_domains: vec![ret_dom],
        },
        SccDagNode {
            op_tag: 8,
            src: caller_src.clone(),
            tgt: caller_good,
            callees: vec![7],
            return_domains: vec![ValueDomain::range(2, 202)],
        },
    ];
    let rep_good = verify_pure_dag_scc_compositional(&dag_good, &cfg).unwrap();
    assert!(rep_good.all_proven);
    assert_eq!(rep_good.queries_executed, 4); // Linear 2 * |SCC| queries, zero exponential inlining

    let dag_sin = vec![
        SccDagNode {
            op_tag: 7,
            src: leaf_src.clone(),
            tgt: leaf_tgt.clone(),
            callees: vec![],
            return_domains: vec![ret_dom],
        },
        SccDagNode {
            op_tag: 8,
            src: caller_src,
            tgt: caller_sin,
            callees: vec![7],
            return_domains: vec![ValueDomain::range(2, 202)],
        },
    ];
    let rep_sin = verify_pure_dag_scc_compositional(&dag_sin, &cfg).unwrap();
    assert!(!rep_sin.all_proven);
    assert!(rep_sin.first_counterexample.is_some());
    assert_ne!(rep_good.all_proven, rep_sin.all_proven);

    // Cyclic SCC rejected fail-closed (Err).
    let dag_cycle = vec![
        SccDagNode {
            op_tag: 1,
            src: leaf_src.clone(),
            tgt: leaf_tgt.clone(),
            callees: vec![2],
            return_domains: vec![ret_dom],
        },
        SccDagNode {
            op_tag: 2,
            src: leaf_src,
            tgt: leaf_tgt,
            callees: vec![1],
            return_domains: vec![ret_dom],
        },
    ];
    assert!(verify_pure_dag_scc_compositional(&dag_cycle, &cfg).is_err());
}

#[test]
fn law10_forced_z3_unknown_and_timeout_fail_closed() {
    let unk = enforce_fail_closed(
        TvVerdict::Unknown("forced unknown".to_owned()),
        PassSliceKind::ConstantFold,
        TvStage::FullWidth64,
    );
    assert!(unk.is_err(), "Z3 unknown must fail closed with Err");

    let mut zero_to_cfg = AliveSliceConfig::default();
    zero_to_cfg.full_timeout_ms = 0;
    zero_to_cfg.enable_w8_prefilter = false;
    let d = ElemTy::U64.natural_domain();
    let f_hard = mk_fn(
        "hard_mul",
        &[("x", ElemTy::U64, d), ("y", ElemTy::U64, d)],
        ElemTy::U64,
        |b, p| {
            let prod = b.op(ElemTy::U64, Op::Mul(p[0], p[1]));
            let c7 = b.ci(ElemTy::U64, 7);
            b.op(ElemTy::U64, Op::Div(prod, c7))
        },
    );
    let f_hard_diff = mk_fn(
        "hard_mul_2",
        &[("x", ElemTy::U64, d), ("y", ElemTy::U64, d)],
        ElemTy::U64,
        |b, p| {
            let prod = b.op(ElemTy::U64, Op::Mul(p[0], p[1]));
            let c11 = b.ci(ElemTy::U64, 11);
            b.op(ElemTy::U64, Op::Div(prod, c11))
        },
    );
    assert!(verify_pass_boundary(&f_hard, &f_hard_diff, &zero_to_cfg).is_err());

    // Live 1ms Z3 timeout on 64-bit nonlinear Mul/Div query must fail closed (Err).
    let mut one_ms_cfg = AliveSliceConfig::default();
    one_ms_cfg.full_timeout_ms = 1;
    one_ms_cfg.enable_w8_prefilter = false;
    let f_div_src = mk_fn(
        "div_src",
        &[("x", ElemTy::U64, d), ("y", ElemTy::U64, d)],
        ElemTy::U64,
        |b, p| {
            let c1 = b.ci(ElemTy::U64, 1);
            let yp1 = b.op(ElemTy::U64, Op::BitOr(p[1], c1));
            let q = b.op(ElemTy::U64, Op::Div(p[0], yp1));
            let r = b.op(ElemTy::U64, Op::Rem(p[0], yp1));
            let m = b.op(ElemTy::U64, Op::Mul(q, yp1));
            b.op(ElemTy::U64, Op::Add(m, r))
        },
    );
    let f_div_tgt = mk_fn(
        "div_tgt",
        &[("x", ElemTy::U64, d), ("y", ElemTy::U64, d)],
        ElemTy::U64,
        |_b, p| p[0],
    );
    let res_1ms = verify_pass_boundary(&f_div_src, &f_div_tgt, &one_ms_cfg);
    assert!(
        res_1ms.is_err(),
        "1ms Z3 timeout on 64-bit div/mul must fail closed with Err, got {res_1ms:?}"
    );

    // Silence unused import warning for ObligationKind while checking SafetyAssert trap split.
    let f_sa_src = mk_fn(
        "sa_src",
        &[("x", ElemTy::I64, ValueDomain::range(0, 10))],
        ElemTy::I64,
        |b, p| {
            let m = b.op(ElemTy::MemToken, Op::MemInit);
            let c10 = b.ci(ElemTy::I64, 10);
            let ok = b.cmp(CmpKind::Le, p[0], c10);
            let _sa = b.op(
                ElemTy::MemToken,
                Op::SafetyAssert {
                    mem: m,
                    cond: ok,
                    kind: ObligationKind::IntegerOverflow {
                        signed: true,
                        bits: 64,
                    },
                },
            );
            p[0]
        },
    );
    let f_sa_tgt = mk_fn(
        "sa_tgt",
        &[("x", ElemTy::I64, ValueDomain::range(0, 10))],
        ElemTy::I64,
        |_, p| p[0],
    );
    assert_proven(
        &verify_pass_boundary(&f_sa_src, &f_sa_tgt, &AliveSliceConfig::default()).unwrap(),
        "SafetyAssert proven",
    );
}
