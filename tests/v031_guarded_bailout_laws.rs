#![forbid(unsafe_code)]

#[path = "common/rng.rs"]
mod rng;
#[path = "common/workspace.rs"]
mod workspace;

use std::collections::BTreeSet;

use rng::splitmix64;
use workspace::workspace_root;
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, ElemTy, Function, HostOracle, NodeId, ObligationKind,
    Op, PhysReg, RegionKind, RvsdgModule, ValueDomain,
};
use zero::opt::{
    GUARDED_BAILOUT_HOST_TAG, LEAN_GUARDED_BAILOUT_SHA256, VerificationRegime, allocate_registers,
    analyze_function, synthesize_guarded_bailout,
};
use zero::tcb::{check_safety, sha256_hex};

#[derive(Default)]
struct BailTracker {
    bail_calls: usize,
}

impl HostOracle for BailTracker {
    fn invoke(&mut self, op_tag: u16, _args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        if op_tag == GUARDED_BAILOUT_HOST_TAG {
            self.bail_calls += 1;
            return 0xBA11_0001;
        }
        0
    }
}

fn check_with_tcb(func: &Function) -> Result<usize, zero::ir::DangerSignal> {
    let fix = analyze_function(func)?;
    let module = RvsdgModule {
        name: func.name.clone(),
        functions: vec![func.clone()],
        entry: 0,
    };
    check_safety(&module, &fix.witness)
}

fn add_ro_buf(f: &mut Function, name: &str, static_len: Option<usize>) -> u8 {
    f.add_buf(BufDecl {
        id: 0,
        name: name.to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::I64,
        lanes: 0,
        static_len,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    })
}

fn build_regime_i_mask_shift() -> Function {
    let mut f = Function::new("mask_and_shift_safe");
    let x = f.add_param("x", ElemTy::I64, ValueDomain::top());
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    let mask = f.push_node(r, ElemTy::I64, Op::ConstInt(255));
    let m = f.push_node(r, ElemTy::I64, Op::BitAnd(x, mask));
    let sh = f.push_node(r, ElemTy::I64, Op::ConstInt(2));
    let res = f.push_node(r, ElemTy::I64, Op::Shl(m, sh));
    f.set_results(r, vec![res]);
    f
}

fn build_slice_index_fn() -> Function {
    let mut f = Function::new("slice_index_raw");
    let buf = add_ro_buf(&mut f, "xs", None);
    let idx = f.add_param("idx", ElemTy::I64, ValueDomain::top());
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    let mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let len = f.push_node(r, ElemTy::I64, Op::SliceLen(buf));
    let val = f.push_node(r, ElemTy::I64, Op::Load { mem, buf, idx });
    let out = f.push_node(r, ElemTy::I64, Op::Add(val, len));
    f.set_results(r, vec![out]);
    f
}

fn build_cursor_assert_fn() -> Function {
    let mut f = Function::new("cursor_assert_raw");
    let cur = f.add_param("cur", ElemTy::I64, ValueDomain::top());
    let end = f.add_param("end", ElemTy::I64, ValueDomain::top());
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    let mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let cmp = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Le, cur, end));
    let _sa = f.push_node(
        r,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem,
            cond: cmp,
            kind: ObligationKind::BufferBounds { buf: 0, k: 1 },
        },
    );
    let diff = f.push_node(r, ElemTy::I64, Op::Sub(end, cur));
    f.set_results(r, vec![diff]);
    f
}

fn build_div_fn() -> Function {
    let mut f = Function::new("div_nonzero_raw");
    let a = f.add_param("a", ElemTy::I64, ValueDomain::top());
    let d = f.add_param("d", ElemTy::I64, ValueDomain::top());
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    let q = f.push_node(r, ElemTy::I64, Op::Div(a, d));
    f.set_results(r, vec![q]);
    f
}

fn build_signed_sub_fn() -> Function {
    let mut f = Function::new("signed_sub_checked_raw");
    let a = f.add_param("a", ElemTy::I32, ValueDomain::top());
    let b = f.add_param("b", ElemTy::I32, ValueDomain::top());
    f.return_tys = vec![ElemTy::I32];
    let r = f.root_region;
    let diff = f.push_node_checked(r, ElemTy::I32, Op::Sub(a, b), true);
    f.set_results(r, vec![diff]);
    f
}

fn build_conjunctive_slice_div_fn() -> Function {
    let mut f = Function::new("conjunctive_slice_and_div");
    let buf = add_ro_buf(&mut f, "xs", None);
    let idx = f.add_param(
        "idx",
        ElemTy::U64,
        ValueDomain::range(0, i128::from(i64::MAX)),
    );
    let d = f.add_param(
        "d",
        ElemTy::U64,
        ValueDomain::range(0, i128::from(i64::MAX)),
    );
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    let mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let len = f.push_node(r, ElemTy::I64, Op::SliceLen(buf));
    let idx_i = f.push_node(
        r,
        ElemTy::I64,
        Op::Cast {
            val: idx,
            to: ElemTy::I64,
            signed: false,
        },
    );
    let elem = f.push_node(
        r,
        ElemTy::I64,
        Op::Load {
            mem,
            buf,
            idx: idx_i,
        },
    );
    let d_i = f.push_node(
        r,
        ElemTy::I64,
        Op::Cast {
            val: d,
            to: ElemTy::I64,
            signed: false,
        },
    );
    let q = f.push_node(r, ElemTy::I64, Op::Div(elem, d_i));
    let out = f.push_node(r, ElemTy::I64, Op::Add(q, len));
    f.set_results(r, vec![out]);
    f
}

fn build_opaque_loop_fn() -> Function {
    let mut f = Function::new("opaque_theta_oob");
    let buf = add_ro_buf(&mut f, "xs", None);
    let n = f.add_param("n", ElemTy::I64, ValueDomain::top());
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    let mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let bm = f.add_region_arg(body, ElemTy::MemToken, None);
    let bi = f.add_region_arg(body, ElemTy::I64, None);
    let bn = f.add_region_arg(body, ElemTy::I64, None);
    let bacc = f.add_region_arg(body, ElemTy::I64, None);
    let val = f.push_node(
        body,
        ElemTy::I64,
        Op::Load {
            mem: bm,
            buf,
            idx: bi,
        },
    );
    let next_acc = f.push_node(body, ElemTy::I64, Op::Add(bacc, val));
    let c1 = f.push_node(body, ElemTy::I64, Op::ConstInt(1));
    let next_i = f.push_node(body, ElemTy::I64, Op::Add(bi, c1));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_i, bn));
    f.set_results(body, vec![cont, bm, next_i, bn, next_acc]);
    let theta = f.push_node(
        r,
        ElemTy::I64,
        Op::Theta {
            inputs: vec![mem, c0, n, c0],
            body,
            output_tys: vec![ElemTy::MemToken, ElemTy::I64, ElemTy::I64, ElemTy::I64],
        },
    );
    let res = f.push_node(
        r,
        ElemTy::I64,
        Op::Project {
            owner: theta,
            index: 3,
        },
    );
    f.set_results(r, vec![res]);
    f
}

fn build_high_pressure_fn(with_host_effect: bool) -> Function {
    let mut f = Function::new(if with_host_effect {
        "high_pressure_with_host"
    } else {
        "high_pressure_pure"
    });
    let x = f.add_param("x", ElemTy::I64, ValueDomain::top());
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    let mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let mut vals: Vec<NodeId> = Vec::new();
    for k in 1..=16i64 {
        let ck = f.push_node(r, ElemTy::I64, Op::ConstInt(k));
        vals.push(f.push_node(r, ElemTy::I64, Op::Add(x, ck)));
    }
    let barrier = if with_host_effect {
        Some(f.push_node(
            r,
            ElemTy::I64,
            Op::HostEffect {
                mem,
                op_tag: 0x1234,
                args: vec![vals[0]],
            },
        ))
    } else {
        None
    };
    let mut acc = barrier.unwrap_or(vals[0]);
    for &v in &vals {
        acc = f.push_node(r, ElemTy::I64, Op::BitXor(acc, v));
    }
    f.set_results(r, vec![acc]);
    f
}

#[test]
fn law_lean_guarded_bailout_sha256_lock() {
    let lean_path = workspace_root().join("lean/ZeroGuardedBailoutSpec.lean");
    let bytes = std::fs::read(&lean_path).expect("read lean/ZeroGuardedBailoutSpec.lean");
    assert_eq!(sha256_hex(&bytes), LEAN_GUARDED_BAILOUT_SHA256);
}

#[test]
fn law_regime_i_stays_uncond_proven_zero_guards() {
    let f = build_regime_i_mask_shift();
    assert!(check_with_tcb(&f).is_ok());
    let report = synthesize_guarded_bailout(&f);
    assert_eq!(report.regime, VerificationRegime::UncondProven);
    assert_eq!(report.guard_count, 0);
    assert!(report.guarded_fn.is_none());
    assert_eq!(report.residual_obligations, 0);
}

#[test]
fn law_regime_ii_four_rust_obligations_pass_unmodified_tcb() {
    let mut prng = 0x5A17_BEEF_CAFE_0031u64;

    // 1. slice[idx]
    let slice_raw = build_slice_index_fn();
    assert!(check_with_tcb(&slice_raw).is_err());
    let slice_rep = synthesize_guarded_bailout(&slice_raw);
    assert_eq!(slice_rep.regime, VerificationRegime::GuardedSafeBailout);
    assert!(slice_rep.guard_count >= 1);
    let slice_guarded = slice_rep.guarded_fn.expect("guarded slice fn");
    assert!(check_with_tcb(&slice_guarded).is_ok());
    let buf_s1 = vec![10, 20, 30, 40, 50];
    let buf_s2 = buf_s1.clone();
    let idx1 = (splitmix64(&mut prng) % 5) as i64;
    let idx2 = ((idx1 + 2) % 5) as i64;
    assert_ne!(idx1, idx2);
    assert_eq!(
        slice_guarded.eval(&[idx1], &mut [buf_s1.clone()]).unwrap(),
        slice_raw.eval(&[idx1], &mut [buf_s1.clone()]).unwrap(),
    );
    assert_eq!(
        slice_guarded.eval(&[idx2], &mut [buf_s2.clone()]).unwrap(),
        slice_raw.eval(&[idx2], &mut [buf_s2]).unwrap(),
    );
    let mut tracker = BailTracker::default();
    let bail_out = slice_guarded
        .eval_with_host(&[5], &mut [vec![10, 20, 30, 40, 50]], &mut tracker)
        .expect("unsafe slice idx must bail closed");
    assert_eq!(tracker.bail_calls, 1);
    assert_eq!(bail_out, vec![0xBA11_0001]);

    // 2. cur <= end cursor
    let cur_raw = build_cursor_assert_fn();
    assert!(check_with_tcb(&cur_raw).is_err());
    let cur_rep = synthesize_guarded_bailout(&cur_raw);
    assert_eq!(cur_rep.regime, VerificationRegime::GuardedSafeBailout);
    let cur_guarded = cur_rep.guarded_fn.expect("guarded cursor fn");
    assert!(check_with_tcb(&cur_guarded).is_ok());
    assert_eq!(
        cur_guarded.eval(&[3, 19], &mut []).unwrap(),
        cur_raw.eval(&[3, 19], &mut []).unwrap(),
    );
    assert_eq!(
        cur_guarded.eval(&[7, 7], &mut []).unwrap(),
        cur_raw.eval(&[7, 7], &mut []).unwrap(),
    );
    let mut t_cur = BailTracker::default();
    assert!(
        cur_guarded
            .eval_with_host(&[9, 4], &mut [], &mut t_cur)
            .is_ok()
    );
    assert_eq!(t_cur.bail_calls, 1);

    // 3. a / d
    let div_raw = build_div_fn();
    assert!(check_with_tcb(&div_raw).is_err());
    let div_rep = synthesize_guarded_bailout(&div_raw);
    assert_eq!(div_rep.regime, VerificationRegime::GuardedSafeBailout);
    let div_guarded = div_rep.guarded_fn.expect("guarded div fn");
    assert!(check_with_tcb(&div_guarded).is_ok());
    assert_eq!(
        div_guarded.eval(&[99, -3], &mut []).unwrap(),
        div_raw.eval(&[99, -3], &mut []).unwrap(),
    );
    assert_eq!(
        div_guarded.eval(&[i64::MIN, -2], &mut []).unwrap(),
        div_raw.eval(&[i64::MIN, -2], &mut []).unwrap(),
    );
    let mut t_div = BailTracker::default();
    assert!(
        div_guarded
            .eval_with_host(&[42, 0], &mut [], &mut t_div)
            .is_ok()
    );
    assert!(
        div_guarded
            .eval_with_host(&[i64::MIN, -1], &mut [], &mut t_div)
            .is_ok()
    );
    assert_eq!(t_div.bail_calls, 2);

    // 4. signed sub overflow
    let sub_raw = build_signed_sub_fn();
    assert!(check_with_tcb(&sub_raw).is_err());
    let sub_rep = synthesize_guarded_bailout(&sub_raw);
    assert_eq!(sub_rep.regime, VerificationRegime::GuardedSafeBailout);
    let sub_guarded = sub_rep.guarded_fn.expect("guarded sub fn");
    assert!(check_with_tcb(&sub_guarded).is_ok());
    assert_eq!(
        sub_guarded.eval(&[120, -45], &mut []).unwrap(),
        sub_raw.eval(&[120, -45], &mut []).unwrap(),
    );
    assert_eq!(
        sub_guarded.eval(&[-500, -120], &mut []).unwrap(),
        sub_raw.eval(&[-500, -120], &mut []).unwrap(),
    );
    let mut t_sub = BailTracker::default();
    assert!(
        sub_guarded
            .eval_with_host(&[i64::from(i32::MIN), 1], &mut [], &mut t_sub)
            .is_ok()
    );
    assert_eq!(t_sub.bail_calls, 1);

    // 5. conjunctive idx < len && d != 0
    let conj_raw = build_conjunctive_slice_div_fn();
    assert!(check_with_tcb(&conj_raw).is_err());
    let conj_rep = synthesize_guarded_bailout(&conj_raw);
    assert_eq!(conj_rep.regime, VerificationRegime::GuardedSafeBailout);
    assert!(conj_rep.guard_count >= 2);
    let conj_guarded = conj_rep.guarded_fn.expect("guarded conj fn");
    assert!(check_with_tcb(&conj_guarded).is_ok());
    let arr = vec![100, 200, 300, 400];
    let s1 = conj_guarded.eval(&[1, 5], &mut [arr.clone()]).unwrap();
    let s2 = conj_guarded.eval(&[2, 3], &mut [arr.clone()]).unwrap();
    assert_ne!(s1, s2);
    assert_eq!(s1, conj_raw.eval(&[1, 5], &mut [arr.clone()]).unwrap());
    assert_eq!(s2, conj_raw.eval(&[2, 3], &mut [arr.clone()]).unwrap());
    let mut t_conj = BailTracker::default();
    assert!(
        conj_guarded
            .eval_with_host(&[4, 5], &mut [arr.clone()], &mut t_conj)
            .is_ok()
    );
    assert!(
        conj_guarded
            .eval_with_host(&[1, 0], &mut [arr], &mut t_conj)
            .is_ok()
    );
    assert_eq!(t_conj.bail_calls, 2);
}

#[test]
fn law_negative_knockout_weakened_guard_rejected_by_tcb() {
    // Knockout A: weaken `idx < len` to `idx <= len`
    let slice_raw = build_slice_index_fn();
    let mut weakened_slice = synthesize_guarded_bailout(&slice_raw)
        .guarded_fn
        .expect("guarded slice fn");
    let mut mutated_lt = false;
    for node in &mut weakened_slice.nodes {
        if let Op::Cmp(k @ CmpKind::Lt, _, _) = &mut node.op {
            *k = CmpKind::Le;
            mutated_lt = true;
        }
    }
    assert!(mutated_lt);
    assert!(check_with_tcb(&weakened_slice).is_err());

    // Knockout B: drop one conjunct from `P1 && P2`
    let conj_raw = build_conjunctive_slice_div_fn();
    let mut dropped_conj = synthesize_guarded_bailout(&conj_raw)
        .guarded_fn
        .expect("guarded conj fn");
    let mut dropped = false;
    let root = dropped_conj.root_region;
    let pred_id = dropped_conj.regions[root]
        .nodes
        .iter()
        .find_map(|&nid| match dropped_conj.nodes[nid].op {
            Op::Gamma { pred, .. } => Some(pred),
            _ => None,
        })
        .expect("outer gamma pred");
    if let Op::BitAnd(lhs, _) = dropped_conj.nodes[pred_id].op {
        for node in &mut dropped_conj.nodes {
            if let Op::Gamma { pred, .. } = &mut node.op
                && *pred == pred_id
            {
                *pred = lhs;
                dropped = true;
            }
        }
    }
    assert!(dropped);
    assert!(check_with_tcb(&dropped_conj).is_err());
}

#[test]
fn law_anti_inflation_unprovable_loop_stays_opaque() {
    let opaque = build_opaque_loop_fn();
    assert!(check_with_tcb(&opaque).is_err());
    let report = synthesize_guarded_bailout(&opaque);
    assert_eq!(report.regime, VerificationRegime::UnprovenOpaque);
    assert_eq!(report.guard_count, 0);
    assert!(report.guarded_fn.is_none());
    assert!(report.residual_obligations >= 1);
}

#[test]
fn law_chordal_ra_reserves_r15_when_host_effect_present() {
    let with_host = build_high_pressure_fn(true);
    let reg_map_host = allocate_registers(&with_host, ArchProfile::X86_64Avx2)
        .expect("high-pressure host function must allocate");
    let r15 = PhysReg::gpr(13);
    assert!(
        !reg_map_host.assignments.values().any(|&r| r == r15),
        "chordal_ra must never assign R15 (gpr(13)) when Op::HostEffect is present"
    );
    assert!(
        !reg_map_host.buf_regs.values().any(|&r| r == r15),
        "chordal_ra must never reserve R15 for buf_regs when Op::HostEffect is present"
    );
    assert_ne!(reg_map_host.scratch_gpr, Some(r15));
    assert!(!reg_map_host.callee_saved.contains(&r15));

    // Counterfactual: pure high-pressure function with 0 HostEffect still uses R15 normally.
    let pure = build_high_pressure_fn(false);
    let reg_map_pure = allocate_registers(&pure, ArchProfile::X86_64Avx2)
        .expect("pure high-pressure function must allocate");
    let used_pure: BTreeSet<PhysReg> = reg_map_pure.assignments.values().copied().collect();
    assert!(
        used_pure.contains(&r15),
        "pure high-pressure function should still utilize R15 (gpr(13))"
    );
}

#[test]
fn law_const_operand_mul_and_div_splits_panic_free() {
    // 1. Constant-operand NoMulOverflow: x * 7 (b is Op::ConstInt(7), skipped by push_mapped_expr)
    let mut f_mul = Function::new("const_mul_split");
    let x = f_mul.add_param("x", ElemTy::I64, ValueDomain::top());
    f_mul.return_tys = vec![ElemTy::I64];
    let r = f_mul.root_region;
    let c7 = f_mul.push_node(r, ElemTy::I64, Op::ConstInt(7));
    let prod = f_mul.push_node_checked(r, ElemTy::I64, Op::Mul(x, c7), true);
    f_mul.set_results(r, vec![prod]);

    assert!(check_with_tcb(&f_mul).is_err());
    let mul_rep = synthesize_guarded_bailout(&f_mul);
    assert_eq!(mul_rep.regime, VerificationRegime::GuardedSafeBailout);
    let mul_guarded = mul_rep.guarded_fn.expect("guarded const mul fn");
    assert!(check_with_tcb(&mul_guarded).is_ok());
    assert_eq!(mul_guarded.eval(&[100], &mut []).unwrap(), vec![700]);
    assert_ne!(
        mul_guarded.eval(&[100], &mut []).unwrap(),
        mul_guarded.eval(&[-100], &mut []).unwrap()
    );
    let mut t_mul = BailTracker::default();
    assert!(
        mul_guarded
            .eval_with_host(&[i64::MAX], &mut [], &mut t_mul)
            .is_ok()
    );
    assert_eq!(t_mul.bail_calls, 1);

    // 2. Constant-operand Divisor: 100 / d (numerator is Op::ConstInt(100))
    let mut f_div = Function::new("const_div_split");
    let d = f_div.add_param("d", ElemTy::I64, ValueDomain::top());
    f_div.return_tys = vec![ElemTy::I64];
    let rd = f_div.root_region;
    let c100 = f_div.push_node(rd, ElemTy::I64, Op::ConstInt(100));
    let q = f_div.push_node(rd, ElemTy::I64, Op::Div(c100, d));
    f_div.set_results(rd, vec![q]);

    assert!(check_with_tcb(&f_div).is_err());
    let div_rep = synthesize_guarded_bailout(&f_div);
    assert_eq!(div_rep.regime, VerificationRegime::GuardedSafeBailout);
    let div_guarded = div_rep.guarded_fn.expect("guarded const div fn");
    assert!(check_with_tcb(&div_guarded).is_ok());
    assert_eq!(div_guarded.eval(&[5], &mut []).unwrap(), vec![20]);
    assert_eq!(div_guarded.eval(&[-4], &mut []).unwrap(), vec![-25]);
    let mut t_div = BailTracker::default();
    assert!(
        div_guarded
            .eval_with_host(&[0], &mut [], &mut t_div)
            .is_ok()
    );
    assert_eq!(t_div.bail_calls, 1);
}

#[test]
fn law_theta_upper_bound_bailout_and_fastpath_parity() {
    // Theta loop loads a masked U16 index [0, 15] and indexes dynamic buffer `dst`.
    let mut f = Function::new("theta_finite_domain_upper_bound");
    let vals_buf = f.add_buf(BufDecl {
        id: 0,
        name: "vals".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::I64,
        lanes: 0,
        static_len: Some(4),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let dst_buf = f.add_buf(BufDecl {
        id: 1,
        name: "dst".to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty: ElemTy::I64,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 1,
    });
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let c4 = f.push_node(r, ElemTy::I64, Op::ConstInt(4));
    let body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let bm = f.add_region_arg(body, ElemTy::MemToken, None);
    let bi = f.add_region_arg(body, ElemTy::I64, None);
    let bacc = f.add_region_arg(body, ElemTy::I64, None);
    let dst_len = f.push_node(body, ElemTy::U64, Op::SliceLen(dst_buf));
    let bi_u = f.push_node(
        body,
        ElemTy::U64,
        Op::Cast {
            val: bi,
            to: ElemTy::U64,
            signed: false,
        },
    );
    let c4_u = f.push_node(body, ElemTy::U64, Op::ConstInt(4));
    let bc_v = f.push_node(
        body,
        ElemTy::U64,
        Op::BoundsCheck {
            idx: bi_u,
            len: c4_u,
        },
    );
    let raw_v = f.push_node(
        body,
        ElemTy::I64,
        Op::Load {
            mem: bm,
            buf: vals_buf,
            idx: bc_v,
        },
    );
    let mask = f.push_node(body, ElemTy::I64, Op::ConstInt(15));
    let masked = f.push_node(body, ElemTy::I64, Op::BitAnd(raw_v, mask));
    let idx_u = f.push_node(
        body,
        ElemTy::U64,
        Op::Cast {
            val: masked,
            to: ElemTy::U64,
            signed: false,
        },
    );
    let bc_dst = f.push_node(
        body,
        ElemTy::U64,
        Op::BoundsCheck {
            idx: idx_u,
            len: dst_len,
        },
    );
    let dval = f.push_node(
        body,
        ElemTy::I64,
        Op::Load {
            mem: bm,
            buf: dst_buf,
            idx: bc_dst,
        },
    );
    let c1_i64 = f.push_node(body, ElemTy::I64, Op::ConstInt(1));
    let bumped = f.push_node(body, ElemTy::I64, Op::Add(dval, c1_i64));
    let mem1 = f.push_node(
        body,
        ElemTy::MemToken,
        Op::Store {
            mem: bm,
            buf: dst_buf,
            idx: bc_dst,
            val: bumped,
        },
    );
    let next_acc = f.push_node(body, ElemTy::I64, Op::Add(bacc, dval));
    let next_i = f.push_node(body, ElemTy::I64, Op::Add(bi, c1_i64));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_i, c4));
    f.set_results(body, vec![cont, mem1, next_i, next_acc]);
    let theta = f.push_node(
        r,
        ElemTy::I64,
        Op::Theta {
            inputs: vec![mem0, c0, c0],
            body,
            output_tys: vec![ElemTy::MemToken, ElemTy::I64, ElemTy::I64],
        },
    );
    let res = f.push_node(
        r,
        ElemTy::I64,
        Op::Project {
            owner: theta,
            index: 2,
        },
    );
    f.set_results(r, vec![res]);

    assert!(check_with_tcb(&f).is_err());
    let rep = synthesize_guarded_bailout(&f);
    assert_eq!(rep.regime, VerificationRegime::GuardedSafeBailout);
    let guarded = rep.guarded_fn.expect("guarded upper-bound fn");
    assert!(check_with_tcb(&guarded).is_ok());

    // Counterfactual 1: dst shorter than 16 (len == 15) must bail out & leave dst untouched.
    let vals = vec![1i64, 2, 3, 4];
    let dst_short = vec![77i64; 15];
    let mut dst_bail = dst_short.clone();
    let mut tracker = BailTracker::default();
    let mut bufs_bail = [vals.clone(), dst_bail.clone()];
    assert!(
        guarded
            .eval_with_host(&[], &mut bufs_bail, &mut tracker)
            .is_ok()
    );
    dst_bail = bufs_bail[1].clone();
    assert_eq!(tracker.bail_calls, 1);
    assert_eq!(dst_bail, dst_short);

    // Counterfactual 2: dst len >= 16 matches raw bit-exact with 0 bail calls.
    let mut prng = 0xD15C_A040_0001_5EEDu64;
    let vals_rnd: Vec<i64> = (0..4)
        .map(|_| (splitmix64(&mut prng) & 15) as i64)
        .collect();
    let dst_init: Vec<i64> = (0..16).map(|i| (i * 10) as i64).collect();
    let mut bufs_raw = [vals_rnd.clone(), dst_init.clone()];
    let mut bufs_g = [vals_rnd, dst_init];
    let raw_ret = f.eval(&[], &mut bufs_raw).unwrap();
    let g_ret = guarded
        .eval_with_host(&[], &mut bufs_g, &mut tracker)
        .unwrap();
    assert_eq!(tracker.bail_calls, 1);
    assert_eq!(g_ret, raw_ret);
    assert_eq!(bufs_g[1], bufs_raw[1]);

    // Negative knockout: weakening Ult/Lt to Ule/Le on UpperBound must fail TCB.
    let mut weakened = guarded;
    let mut flipped = false;
    for node in &mut weakened.nodes {
        match &mut node.op {
            Op::Cmp(k @ CmpKind::Ult, _, _) => {
                *k = CmpKind::Ule;
                flipped = true;
            }
            Op::Cmp(k @ CmpKind::Lt, _, _) => {
                *k = CmpKind::Le;
                flipped = true;
            }
            _ => {}
        }
    }
    assert!(flipped);
    assert!(check_with_tcb(&weakened).is_err());
}

#[test]
fn law_divisor_positive_non_entry_numerator_and_min_neg1() {
    // Non-entry-computable numerator (loaded from buf[0]) divided by entry-computable `den`.
    let mut f = Function::new("non_entry_num_div_pos");
    let buf = f.add_buf(BufDecl {
        id: 0,
        name: "io".to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty: ElemTy::I64,
        lanes: 0,
        static_len: Some(2),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let den = f.add_param("den", ElemTy::I64, ValueDomain::top());
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    let mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::I64, Op::ConstInt(1));
    let num = f.push_node(r, ElemTy::I64, Op::Load { mem, buf, idx: c0 });
    let q = f.push_node(r, ElemTy::I64, Op::Div(num, den));
    let _st = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Store {
            mem,
            buf,
            idx: c1,
            val: q,
        },
    );
    f.set_results(r, vec![q]);

    assert!(check_with_tcb(&f).is_err());
    let rep = synthesize_guarded_bailout(&f);
    assert_eq!(rep.regime, VerificationRegime::GuardedSafeBailout);
    let guarded = rep.guarded_fn.expect("guarded DivisorPositive fn");
    assert!(check_with_tcb(&guarded).is_ok());

    // Counterfactual 1: div == 0 -> 0xBA11 bailout, dst untouched.
    let mut tracker = BailTracker::default();
    let orig_zero = vec![123i64, 999];
    let mut bufs_zero = [orig_zero.clone()];
    let out_zero = guarded
        .eval_with_host(&[0], &mut bufs_zero, &mut tracker)
        .unwrap();
    assert_eq!(tracker.bail_calls, 1);
    assert_eq!(out_zero, vec![0xBA11_0001]);
    assert_eq!(bufs_zero[0], orig_zero);

    // Counterfactual 2: signed i64::MIN / -1 with non-entry numerator -> bailout, dst untouched.
    let orig_min = vec![i64::MIN, 555];
    let mut bufs_min = [orig_min.clone()];
    let out_min = guarded
        .eval_with_host(&[-1], &mut bufs_min, &mut tracker)
        .unwrap();
    assert_eq!(tracker.bail_calls, 2);
    assert_eq!(out_min, vec![0xBA11_0001]);
    assert_eq!(bufs_min[0], orig_min);

    // Counterfactual 3: div > 0 -> 0 bail calls and bit-exact fast-path parity.
    let mut prng = 0x9E37_79B9_7F4A_7C15u64;
    for (num_v, den_v) in [
        (i64::MIN, 2i64),
        (
            splitmix64(&mut prng) as i64,
            ((splitmix64(&mut prng) % 97) + 1) as i64,
        ),
    ] {
        let mut bufs_raw = [vec![num_v, 0]];
        let mut bufs_g = [vec![num_v, 0]];
        let raw_ret = f.eval(&[den_v], &mut bufs_raw).unwrap();
        let g_ret = guarded
            .eval_with_host(&[den_v], &mut bufs_g, &mut tracker)
            .unwrap();
        assert_eq!(tracker.bail_calls, 2);
        assert_eq!(g_ret, raw_ret);
        assert_eq!(bufs_g[0], bufs_raw[0]);
    }

    // Negative knockout: weakening Gt to Ge or Ne must fail immutable TCB.
    for bad_cmp in [CmpKind::Ge, CmpKind::Ne] {
        let mut bad = guarded.clone();
        let mut patched = false;
        for node in &mut bad.nodes {
            if let Op::Cmp(k @ CmpKind::Gt, _, _) = &mut node.op {
                *k = bad_cmp;
                patched = true;
            }
        }
        assert!(patched);
        assert!(check_with_tcb(&bad).is_err());
    }
}

#[test]
fn law_const_offset_proven_bcs_guard_and_parity() {
    let mut f = Function::new("const_offset_bc_load");
    let buf = add_ro_buf(&mut f, "xs", None);
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    let mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c2 = f.push_node(r, ElemTy::U64, Op::ConstInt(2));
    let len = f.push_node(r, ElemTy::U64, Op::SliceLen(buf));
    let bc = f.push_node(r, ElemTy::U64, Op::BoundsCheck { idx: c2, len });
    let val = f.push_node(r, ElemTy::I64, Op::Load { mem, buf, idx: bc });
    f.set_results(r, vec![val]);

    assert!(check_with_tcb(&f).is_err());
    let rep = synthesize_guarded_bailout(&f);
    assert_eq!(rep.regime, VerificationRegime::GuardedSafeBailout);
    let guarded = rep.guarded_fn.expect("guarded const bc fn");
    assert!(check_with_tcb(&guarded).is_ok());

    let mut tracker = BailTracker::default();
    let short = vec![10i64, 20];
    let _ = guarded
        .eval_with_host(&[], &mut [short], &mut tracker)
        .unwrap();
    assert_eq!(tracker.bail_calls, 1);

    let ok_buf = vec![10i64, 20, 42];
    let ret = guarded
        .eval_with_host(&[], &mut [ok_buf.clone()], &mut tracker)
        .unwrap();
    assert_eq!(tracker.bail_calls, 1);
    assert_eq!(ret, f.eval(&[], &mut [ok_buf]).unwrap());
}
