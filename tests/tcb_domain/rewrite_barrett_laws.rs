#![forbid(unsafe_code)]

use std::time::Instant;

use zero::ir::AluKind::{Add, Div, Rem, Sub};
use zero::ir::AxiomId::{
    AddZero, BarrettSigned, BarrettUnsigned, ConstTripThetaUnroll, MersenneRem,
    MulSmallConstShiftAdd, PureGammaToSelect, SelectBoolIdentity,
};
use zero::ir::CmpKind::{Ge, Lt, Ult};
use zero::ir::ElemTy::{F32, I8, I16, I64, MemToken, U64};
use zero::ir::util::sha256_hex;
use zero::ir::{
    AllocState, AluKind, AxiomId, BufAccess, CmpKind, DangerSignal, ElemTy, Function, MachineOp,
    NodeId, ObligationKind, Op, PhysReg, ReducedState, RegClass, RegionKind, RvsdgModule,
    SideCondition, ValueDomain, barrett_params,
};
use zero::tcb::{ZERO_AXIOMS_SHA256, check_rewrites, verify_all, verify_zero_axioms_digest};

use super::helpers::{
    LowRes, RwRes, alu, assert_lean_hygiene, bc, bcr, br, buf_decl, chk, chkb, chkr, dom,
    empty_reg_map, eq_x86, ex, fn1, g, gamma_br, imm, is_mal, is_ref, ld, m_cmp, m_fma,
    make_kernel_with_rewrites, meets, mi, mi_n, mk_st, mov, mut_buf, nd, nop, p_add, p_barrett,
    p_c, p_cast, p_cmp, p_gm, p_ld, p_sel, p_st, p_th, proj, rargs, reg, ret, rinv, rm_avx2,
    rw_step, rw_trace, safety_wit, sc_bv, sc_ir, sc_mv, single_safety, v,
};

#[test]
fn knockout_c_rewrite_trace_side_conditions_and_axiom_tamper() {
    let (in_m, opt_m, safety, rws, eq) = make_kernel_with_rewrites();
    let ok = check_rewrites(&in_m, &opt_m, &safety, &rws);
    assert_eq!(ok, Ok(3));
    assert!(verify_all(&in_m, &opt_m, &safety, &rws, &eq).is_ok());

    let tampers: [fn(&mut zero::ir::RewriteTrace); 4] = [
        |rw| {
            if let SideCondition::BarrettValid { mul_const, .. } =
                &mut rw.steps[0].side_conditions[0]
            {
                *mul_const += 1;
            }
        },
        |rw| rw.steps[1].side_conditions[0] = sc_mv(4, 300),
        |rw| {
            if let SideCondition::InRange { hi, .. } = &mut rw.steps[2].side_conditions[0] {
                *hi = 256;
            }
        },
        |rw| {
            rw.steps[0].axiom = AddZero;
            rw.steps[0].side_conditions.clear();
        },
    ];
    for mutate in tampers {
        let mut bad = rws.clone();
        mutate(&mut bad);
        let res = check_rewrites(&in_m, &opt_m, &safety, &bad);
        assert!(ok != res && is_ref(&res));
    }
}

#[derive(Clone, Copy)]
enum GammaImpurity {
    Pure,
    Store,
    Load,
    BoundsCheck,
    SafetyAssert,
    Div,
    Rem,
    NestedStore,
    NestedPureMemPassthrough,
    NestedDivergentMemToken,
}

fn check_gamma_to_select(imp: GammaImpurity) -> RwRes {
    let (mut f, r, x) = fn1("gamma_select_case", I64, dom(-100, 100));
    let bid = f.add_buf(mut_buf(0, "buf", I64, Some(8)));
    let mem0 = f.push_node(r, MemToken, Op::MemInit);
    let (z, o) = (p_c(&mut f, r, 0), p_c(&mut f, r, 1));
    let (len, pred) = (
        f.push_node(r, I64, Op::SliceLen(bid)),
        p_cmp(&mut f, r, Lt, x, z),
    );

    let (br0, br1) = (gamma_br(&mut f, r, 0, 0), gamma_br(&mut f, r, 0, 1));
    let a0 = rargs(&mut f, br0, &[MemToken, I64, I64, I64, I64]);
    f.set_results(br0, vec![a0[1], a0[0]]);
    let a1 = rargs(&mut f, br1, &[MemToken, I64, I64, I64, I64]);
    let (m1, x1, z1, o1, l1) = (a1[0], a1[1], a1[2], a1[3], a1[4]);

    let d100 = dom(-100, 100);
    let mut r_ent = mk_st(&[(x, d100), (z, ex(0)), (o, ex(1)), (len, ex(8))]);
    r_ent.memory.allocs.insert(0, AllocState::initial(8, true));
    let mut b1_ent = r_ent.clone();
    meets(
        &mut b1_ent,
        &[(x1, d100), (z1, ex(0)), (o1, ex(1)), (l1, ex(8))],
    );
    let _ = (
        b1_ent.dbm.add_lower(z1, 0),
        b1_ent.dbm.add_constraint(z1, l1, -1),
    );
    b1_ent.reduce();

    let mut invs = vec![
        rinv(r, r_ent.clone(), r_ent.clone(), None),
        rinv(br0, r_ent.clone(), r_ent, None),
        rinv(br1, b1_ent.clone(), b1_ent.clone(), None),
    ];
    let (rv, rm) = match imp {
        GammaImpurity::Pure => (f.push_node(br1, I64, Op::Neg(x1)), m1),
        GammaImpurity::Store => (x1, p_st(&mut f, br1, m1, bid, z1, x1)),
        GammaImpurity::Load => (p_ld(&mut f, br1, I64, m1, bid, z1), m1),
        GammaImpurity::BoundsCheck => (
            f.push_node(br1, I64, Op::BoundsCheck { idx: z1, len: l1 }),
            m1,
        ),
        GammaImpurity::SafetyAssert => {
            let cond = p_cmp(&mut f, br1, Lt, z1, l1);
            let kind = ObligationKind::BufferBounds { buf: 0, k: 1 };
            (
                x1,
                f.push_node(
                    br1,
                    MemToken,
                    Op::SafetyAssert {
                        mem: m1,
                        cond,
                        kind,
                    },
                ),
            )
        }
        GammaImpurity::Div => (f.push_node(br1, I64, Op::Div(x1, o1)), m1),
        GammaImpurity::Rem => (f.push_node(br1, I64, Op::Rem(x1, o1)), m1),
        _ => {
            let np = p_cmp(&mut f, br1, Lt, x1, z1);
            let (n0, n1) = (gamma_br(&mut f, br1, 0, 0), gamma_br(&mut f, br1, 0, 1));
            let p0 = rargs(&mut f, n0, &[MemToken, I64, I64]);
            f.set_results(n0, vec![p0[1], p0[0]]);
            let p1 = rargs(&mut f, n1, &[MemToken, I64, I64]);
            let nm = match imp {
                GammaImpurity::NestedStore => p_st(&mut f, n1, p1[0], bid, p1[2], p1[1]),
                GammaImpurity::NestedPureMemPassthrough => p1[0],
                _ => f.push_node(n1, MemToken, Op::MemInit),
            };
            f.set_results(n1, vec![p1[1], nm]);
            let mut n1_e = b1_ent.clone();
            n1_e.meet_domain(p1[2], ex(0));
            invs.extend([
                rinv(n0, b1_ent.clone(), b1_ent, None),
                rinv(n1, n1_e.clone(), n1_e, None),
            ]);
            let ng = p_gm(&mut f, br1, np, &[m1, x1, z1], &[n0, n1], &[I64, MemToken]);
            (
                proj(&mut f, br1, I64, ng, 0),
                proj(&mut f, br1, MemToken, ng, 1),
            )
        }
    };
    f.set_results(br1, vec![rv, rm]);
    let gm = p_gm(
        &mut f,
        r,
        pred,
        &[mem0, x, z, o, len],
        &[br0, br1],
        &[I64, MemToken],
    );
    let out_v = proj(&mut f, r, I64, gm, 0);
    f.set_results(r, vec![out_v]);

    let (mut of, or, ox) = fn1("gamma_select_case", I64, d100);
    of.bufs = f.bufs.clone();
    let oz = p_c(&mut of, or, 0);
    let (op, on) = (
        p_cmp(&mut of, or, Lt, ox, oz),
        of.push_node(or, I64, Op::Neg(ox)),
    );
    let os = p_sel(&mut of, or, I64, op, on, ox);
    of.set_results(or, vec![os]);

    let safety = safety_wit("gamma_select_case", invs, Vec::new());
    chkr(
        f,
        of,
        &safety,
        vec![rw_step(r, gm, os, PureGammaToSelect, Vec::new())],
    )
}

fn check_theta_unroll(
    lim: i64,
    init: i64,
    step: i64,
    trip: u16,
    n_st: usize,
    imut: Option<bool>,
) -> RwRes {
    let mut f = Function::new("theta_unroll_case");
    let bid = f.add_buf(mut_buf(0, "dst", I64, Some(32)));
    f.return_tys = vec![I64];
    let r = f.root_region;
    let mem0 = f.push_node(r, MemToken, Op::MemInit);
    let (c_i, c_s, c_l) = (
        p_c(&mut f, r, init),
        p_c(&mut f, r, step),
        p_c(&mut f, r, lim),
    );
    let has = p_cmp(&mut f, r, Ult, c_i, c_l);

    let (br0, br1) = (gamma_br(&mut f, r, 0, 0), gamma_br(&mut f, r, 0, 1));
    let a0 = rargs(&mut f, br0, &[MemToken, I64, I64, I64]);
    f.set_results(br0, vec![a0[0], a0[1]]);
    let a1 = rargs(&mut f, br1, &[MemToken, I64, I64, I64]);
    let body = f.new_region(br1, RegionKind::ThetaBody { theta_node: 0 });
    let tb = rargs(&mut f, body, &[I64, I64, I64, MemToken]);
    let (iv, stp, lm, tm) = (tb[0], tb[1], tb[2], tb[3]);

    let ((u_iv, u_s, u_l, u_m), inner) = if let Some(mut_iv) = imut {
        let p = p_cmp(&mut f, body, Lt, iv, lm);
        let (ib0, ib1) = (gamma_br(&mut f, body, 0, 0), gamma_br(&mut f, body, 0, 1));
        let p0 = rargs(&mut f, ib0, &[I64, I64, I64, MemToken]);
        f.set_results(ib0, p0.clone());
        let p1 = rargs(&mut f, ib1, &[I64, I64, I64, MemToken]);
        let p1_o = if mut_iv {
            p_add(&mut f, ib1, p1[0], p1[1])
        } else {
            p1[0]
        };
        f.set_results(ib1, vec![p1_o, p1[1], p1[2], p1[3]]);
        let ig = p_gm(
            &mut f,
            body,
            p,
            &[iv, stp, lm, tm],
            &[ib0, ib1],
            &[I64, I64, I64, MemToken],
        );
        let o = (
            proj(&mut f, body, I64, ig, 0),
            proj(&mut f, body, I64, ig, 1),
            proj(&mut f, body, I64, ig, 2),
            proj(&mut f, body, MemToken, ig, 3),
        );
        (
            o,
            Some(((ib0, p0[0], p0[1], p0[2]), (ib1, p1[0], p1_o, p1[1], p1[2]))),
        )
    } else {
        ((iv, stp, lm, tm), None)
    };
    let nmem = p_st(&mut f, body, u_m, bid, iv, iv);
    let niv = p_add(&mut f, body, u_iv, u_s);
    let cont = p_cmp(&mut f, body, Ult, niv, u_l);
    f.set_results(body, vec![cont, niv, u_s, u_l, nmem]);

    let th = p_th(
        &mut f,
        br1,
        body,
        &[a1[1], a1[2], a1[3], a1[0]],
        &[I64, I64, I64, MemToken],
    );
    let (tom, toi) = (
        proj(&mut f, br1, MemToken, th, 3),
        proj(&mut f, br1, I64, th, 0),
    );
    f.set_results(br1, vec![tom, toi]);
    let gm = p_gm(
        &mut f,
        r,
        has,
        &[mem0, c_i, c_s, c_l],
        &[br0, br1],
        &[MemToken, I64],
    );
    let oi = proj(&mut f, r, I64, gm, 1);
    f.set_results(r, vec![oi]);

    let mut of = Function::new("theta_unroll_case");
    (of.bufs, of.return_tys) = (f.bufs.clone(), vec![I64]);
    let or = of.root_region;
    let mut om = of.push_node(or, MemToken, Op::MemInit);
    for k in 0..n_st {
        let kn = p_c(&mut of, or, k as i64);
        om = p_st(&mut of, or, om, bid, kn, kn);
    }
    let _ = om;
    let od = p_c(&mut of, or, lim);
    of.set_results(or, vec![od]);

    let (ei, es, el, lhi) = (
        ex(init.into()),
        ex(step.into()),
        ex(lim.into()),
        i128::from(lim.max(0)),
    );
    let mut r_st = mk_st(&[(c_i, ei), (c_s, es), (c_l, el)]);
    r_st.memory.allocs.insert(0, AllocState::initial(32, true));
    let mut b1_st = r_st.clone();
    meets(&mut b1_st, &[(a1[1], ei), (a1[2], es), (a1[3], el)]);
    let mut binv = r_st.clone();
    meets(&mut binv, &[(iv, dom(0, lhi)), (stp, es), (lm, el)]);

    let mut invs = vec![
        rinv(r, r_st.clone(), r_st, None),
        rinv(br0, b1_st.clone(), b1_st.clone(), None),
        rinv(br1, b1_st.clone(), b1_st, None),
        rinv(body, binv.clone(), binv.clone(), Some(binv.clone())),
    ];
    if let Some(((ib0, i0, s0, l0), (ib1, i1, i1o, s1, l1))) = inner {
        let mut st0 = binv.clone();
        meets(&mut st0, &[(i0, dom(0, lhi)), (s0, es), (l0, el)]);
        let mut e1 = binv;
        meets(&mut e1, &[(i1, dom(0, lhi)), (s1, es), (l1, el)]);
        let mut x1 = e1.clone();
        if i1o != i1 {
            x1.meet_domain(i1o, dom(step.into(), lhi + i128::from(step)));
        }
        invs.extend([rinv(ib0, st0.clone(), st0, None), rinv(ib1, e1, x1, None)]);
    }

    let safety = safety_wit("theta_unroll_case", invs, Vec::new());
    let sc = SideCondition::ConstTripCount { trip_count: trip };
    chkr(
        f,
        of,
        &safety,
        vec![rw_step(br1, th, od, ConstTripThetaUnroll, vec![sc])],
    )
}

#[test]
fn knockout_10_forged_unroll_and_impure_gamma_to_select_rejected() {
    use GammaImpurity::*;
    let has_msg = |r: &RwRes, msg: &str| matches!(r, Err(DangerSignal::TcbRefinementFailure { detail, .. }) if detail.contains(msg));
    assert_eq!(
        (
            check_gamma_to_select(Pure),
            check_gamma_to_select(NestedPureMemPassthrough)
        ),
        (Ok(1), Ok(1))
    );
    assert!(has_msg(
        &check_gamma_to_select(NestedDivergentMemToken),
        "not pure pass-through"
    ));
    for imp in [
        Store,
        Load,
        BoundsCheck,
        SafetyAssert,
        Div,
        Rem,
        NestedStore,
    ] {
        assert!(has_msg(
            &check_gamma_to_select(imp),
            "impure or trapping op"
        ));
    }

    assert_eq!(
        (
            check_theta_unroll(8, 0, 1, 8, 8, None),
            check_theta_unroll(8, 0, 1, 8, 8, Some(false))
        ),
        (Ok(1), Ok(1))
    );
    assert!(has_msg(
        &check_theta_unroll(8, 0, 1, 8, 8, Some(true)),
        "step must increment induction arg by +1"
    ));
    for (l, i, s, t, n) in [
        (8, 0, 1, 4, 8),
        (3, 0, 1, 3, 3),
        (8, 1, 1, 8, 8),
        (8, 0, 2, 8, 8),
        (8, 0, 1, 8, 7),
    ] {
        assert!(is_ref(&check_theta_unroll(l, i, s, t, n, None)));
    }

    let sel_bool = |tc: i64, fc: i64, cmp: CmpKind, cast: bool| {
        let top = ValueDomain::top();
        let (mut f, r, a) = fn1("sel_bool", I64, top);
        let (mut of, or, oa) = fn1("sel_bool", I64, top);
        let (b, ob) = (f.add_param("b", I64, top), of.add_param("b", I64, top));
        let c = p_cmp(&mut f, r, Lt, a, b);
        let cond = if cast {
            p_cast(&mut f, r, c, I64, false)
        } else {
            c
        };
        let (tv, fv) = (p_c(&mut f, r, tc), p_c(&mut f, r, fc));
        let sel = p_sel(&mut f, r, I64, cond, tv, fv);
        f.set_results(r, vec![sel]);
        let oc = p_cmp(&mut of, or, cmp, oa, ob);
        let oa_n = if cast {
            p_cast(&mut of, or, oc, I64, false)
        } else {
            oc
        };
        of.set_results(or, vec![oa_n]);
        let wit = single_safety("sel_bool", r, ReducedState::top(), ReducedState::top());
        chkr(
            f,
            of,
            &wit,
            vec![rw_step(r, sel, oa_n, SelectBoolIdentity, Vec::new())],
        )
    };
    assert_eq!(
        (sel_bool(0, 1, Ge, false), sel_bool(0, 1, Ge, true)),
        (Ok(1), Ok(1))
    );
    for (tv, fv, cmp, c) in [(0, 1, Lt, false), (0, 1, Lt, true), (2, 0, Ge, false)] {
        assert!(is_ref(&sel_bool(tv, fv, cmp, c)));
    }

    let mers = |ty: ElemTy, k: u8, xd: ValueDomain, mx: i128| {
        let ((mut f, r, x), (mut of, or, ox)) =
            (fn1("mersenne_u64", ty, xd), fn1("mersenne_u64", ty, xd));
        let mc = f.push_node(r, ty, Op::ConstInt(((1u64 << u32::from(k)) - 1) as i64));
        let rem = f.push_node(r, ty, Op::Rem(x, mc));
        f.set_results(r, vec![rem]);
        let om = of.push_node(or, ty, Op::MersenneRem { val: ox, k });
        of.set_results(or, vec![om]);
        let st = mk_st(&[(x, xd)]);
        let wit = single_safety("mersenne_u64", r, st.clone(), st);
        chkr(
            f,
            of,
            &wit,
            vec![rw_step(r, rem, om, MersenneRem, vec![sc_mv(k, mx)])],
        )
    };
    let (umax, imax) = (i128::from(u64::MAX), i128::from(i64::MAX));
    let ufull = dom(0, umax);
    let ok_m = mers(U64, 63, ufull, umax);
    assert_eq!(ok_m, Ok(1));
    let bad_m = [
        (U64, 63, ufull, imax),
        (U64, 63, ValueDomain::top(), umax),
        (I64, 63, dom(i128::from(i64::MIN), imax), imax),
        (U64, 32, ufull, umax),
        (U64, 13, ufull, umax),
    ];
    bad_m.into_iter().for_each(|(ty, k, d, mx)| {
        let bad = mers(ty, k, d, mx);
        assert!(bad.is_err() && ok_m != bad);
    });

    let (mut lf, lr, na) = fn1("cmp_branch_vex", I64, dom(0, 16));
    lf.set_results(lr, vec![na]);
    let lmod = RvsdgModule::single(lf);
    let mut l_rm = rm_avx2(&[(na, g(0))], 2, 2);
    l_rm.callee_saved = vec![g(8)];
    let shuf = MachineOp::SimdShuffle {
        dst: v(3),
        lhs: v(3),
        rhs: v(4),
        lanes: 8,
    };
    let b0 = vec![
        bc(v(3), 8, "C4E27D58DB"),
        bcr(v(4), v(3), 8, "C4E27D58E3"),
        mi(shuf, "C4E36502DCF0"),
        mi(m_cmp(Lt, g(0), g(0), imm(0)), "0F9CC0"),
        br(Lt, g(0), imm(0), 2, "4883F800"),
        br(Lt, g(0), imm(0), 2, "0F8C00000000"),
    ];
    let b2 = vec![mov(g(0), imm(1), "48C7C001000000"), ret(&[g(0)])];
    let r0 = || vec![ret(&[g(0)])];
    assert!(
        chkb(
            &lmod,
            l_rm.clone(),
            vec![(0, lr, b0), (1, lr, r0()), (2, lr, b2)]
        )
        .is_ok()
    );
    let no_j = vec![br(Lt, g(0), imm(0), 2, "4883F800")];
    assert!(is_mal(&chkb(
        &lmod,
        l_rm.clone(),
        vec![(0, lr, no_j), (1, lr, r0()), (2, lr, r0())]
    )));
    let un_b = vec![
        br(Lt, g(8), imm(0), 2, "4983F800"),
        br(Lt, g(8), imm(0), 2, "0F8C00000000"),
    ];
    assert!(is_ref(&chkb(
        &lmod,
        l_rm,
        vec![(0, lr, un_b), (1, lr, r0()), (2, lr, r0())]
    )));
}

fn unary_i64_rw(
    name: &str,
    xd: ValueDomain,
    rk: i64,
    od: ValueDomain,
    mk_in: impl FnOnce(NodeId, NodeId) -> Op,
    mk_opt: impl FnOnce(&mut Function, usize, NodeId) -> NodeId,
    ax: AxiomId,
    scs: Vec<SideCondition>,
) -> RwRes {
    let ((mut f, r, x), (mut of, or, ox)) = (fn1(name, I64, xd), fn1(name, I64, xd));
    let ck = p_c(&mut f, r, rk);
    let bef = f.push_node(r, I64, mk_in(x, ck));
    f.set_results(r, vec![bef]);
    let aft = mk_opt(&mut of, or, ox);
    of.set_results(or, vec![aft]);
    let ent = mk_st(&[(x, xd)]);
    let mut ext = ent.clone();
    meets(&mut ext, &[(ck, ex(rk.into())), (bef, od)]);
    chkr(
        f,
        of,
        &single_safety(name, r, ent, ext),
        vec![rw_step(r, bef, aft, ax, scs)],
    )
}

fn barrett_case(b: (i64, i64, i64), p: (i64, i64, u8, bool), ax: AxiomId) -> RwRes {
    let ((lo, hi, mx), (div, mc, sh, _)) = (b, p);
    let mk = |f: &mut Function, or, ox| p_barrett(f, or, ox, p);
    unary_i64_rw(
        "barrett_case",
        dom(lo.into(), hi.into()),
        div,
        ValueDomain::top(),
        Op::Div,
        mk,
        ax,
        vec![sc_bv(div, mx, mc, sh)],
    )
}

#[test]
fn knockout_w6_1_barrett_signed_bounds_and_bad_params() {
    let (m7, s7) = barrett_params(7, 255).expect("barrett(7, 255)");
    let pos = barrett_case((-255, 255, 255), (7, m7, s7, true), BarrettSigned);
    assert_eq!(pos, Ok(1));
    let bads = [
        ((-1, 1, -1), (7, m7, s7, true)),
        ((-1, 1, i64::MIN), (7, m7, s7, true)),
        ((-255, 255, 255), (7, 0, s7, true)),
        ((-255, 255, 255), (7, m7 - 1, s7, true)),
        ((-255, 255, 255), (7, m7, 127, true)),
        ((-255, 255, 255), (8, m7, s7, true)),
        ((-256, 255, 255), (7, m7, s7, true)),
        ((-255, 255, 255), (7, m7, s7, false)),
    ];
    bads.into_iter().for_each(|(b, p)| {
        let neg = barrett_case(b, p, BarrettSigned);
        assert!(neg.is_err() && pos.is_ok() != neg.is_ok());
    });
}

fn stack_arg_case(arg_index: u16, disp: u8, ok_pro: bool) -> LowRes {
    let mut f = Function::new("stack_arg_buf_init");
    let b0 = f.add_buf(buf_decl(
        0,
        "a",
        BufAccess::ReadOnly,
        I64,
        0,
        Some(4),
        true,
        0,
    ));
    let b1 = f.add_buf(buf_decl(
        1,
        "b",
        BufAccess::ReadOnly,
        I64,
        0,
        Some(4),
        true,
        1,
    ));
    f.return_tys = vec![I64];
    let r = f.root_region;
    let (mem0, idx0) = (f.push_node(r, MemToken, Op::MemInit), p_c(&mut f, r, 0));
    let (v0, v1) = (
        p_ld(&mut f, r, I64, mem0, b0, idx0),
        p_ld(&mut f, r, I64, mem0, b1, idx0),
    );
    let sum = p_add(&mut f, r, v0, v1);
    f.set_results(r, vec![sum]);
    let mut rm = empty_reg_map(&[(idx0, g(2)), (v0, g(3)), (v1, g(4)), (sum, g(5))], 6);
    rm.buf_regs.extend([(0, g(0)), (1, g(1))]);
    let sal = MachineOp::StackArgLoad {
        dst: g(1),
        arg_index,
    };
    let ops = vec![
        nop(if ok_pro { "55" } else { "90" }),
        nop("4889E5"),
        mi(sal, &[0x48, 0x8B, 0x4D, disp][..]),
        nd(mov(g(2), imm(0), "BA00000000"), idx0),
        nd(ld(g(3), b0, reg(2), I64, "488B18"), v0),
        nd(ld(g(4), b1, reg(2), I64, "488B21"), v1),
        nd(alu(Add, g(5), g(3), reg(4), 64, "4801D8"), sum),
        ret(&[g(5)]),
    ];
    chk(&RvsdgModule::single(f), r, rm, ops)
}

#[test]
fn knockout_w6_2_stack_arg_load_prologue_disp_and_buf_regs() {
    let pos = stack_arg_case(6, 0x10, true);
    assert!(pos.is_ok(), "StackArgLoad: {pos:?}");
    for (idx, disp, ok) in [(6, 0x18, true), (5, 8, true), (6, 0x10, false)] {
        let bad = stack_arg_case(idx, disp, ok);
        assert!(bad.is_err() && pos.is_ok() != bad.is_ok());
    }
}

fn simd_fma_case(h: &str) -> LowRes {
    let (mut f, r, x) = fn1("simd_fma_kernel", I64, dom(0, 64));
    let (fma, out) = (
        f.push_node(r, F32, Op::Fma(x, x, x)),
        p_add(&mut f, r, x, x),
    );
    f.set_results(r, vec![out]);
    let mut rm = empty_reg_map(&[(x, g(0)), (fma, v(0)), (out, g(0))], 1);
    rm.peak_vecs = 3;
    let ops = vec![
        bc(v(0), 8, "C5FC57C0"),
        bc(v(1), 8, "C5F457C9"),
        bc(v(2), 8, "C5EC57D2"),
        mi_n(m_fma(v(0), v(1), v(2), v(0)), fma, h),
        nd(alu(Add, g(0), g(0), reg(0), 64, "4801C0"), out),
        ret(&[g(0)]),
    ];
    chk(&RvsdgModule::single(f), r, rm, ops)
}

fn barrett_ms_case(dst: PhysReg, src: PhysReg, mc: i64, sh: u8, sgn: bool, h: &str) -> LowRes {
    let (mut f, r, x) = fn1("barrett_mul_shift_case", I64, dom(0, 100));
    let bn = p_barrett(&mut f, r, x, (7, 1, 3, sgn));
    f.set_results(r, vec![bn]);
    let mut rm = empty_reg_map(&[(x, g(0)), (bn, dst)], 2);
    rm.peak_vecs = usize::from(dst.class == RegClass::Vec || src.class == RegClass::Vec);
    let mut ops = if src.class == RegClass::Vec {
        vec![bc(src, 8, "C5FC57C0")]
    } else {
        vec![]
    };
    let ms = MachineOp::BarrettMulShift {
        dst,
        src,
        mul_const: mc,
        shift: sh,
        signed: sgn,
    };
    ops.extend([
        mi_n(ms, bn, h),
        ret(&[if dst.class == RegClass::Vec {
            g(0)
        } else {
            dst
        }]),
    ]);
    chk(&RvsdgModule::single(f), r, rm, ops)
}

#[test]
fn knockout_w6_3_simd_fma_vex_and_barrett_mul_shift_guards() {
    let pos = simd_fma_case("C4E275B8C2");
    assert!(pos.is_ok(), "SimdFma: {pos:?}");
    ["C4E27558C2", "C5FC10C0"].into_iter().for_each(|h| {
        let b = simd_fma_case(h);
        assert!(b.is_err() && pos.is_ok() != b.is_ok());
    });
    assert!(
        barrett_ms_case(g(0), g(0), 10, 35, true, "48F7E1").is_ok()
            && barrett_ms_case(g(0), g(0), 10, 35, true, "48F7E9").is_err()
    );
    let vb = "C5FDF4C0";
    assert!(
        barrett_ms_case(v(0), v(0), 10, 35, false, vb).is_ok()
            && barrett_ms_case(v(0), v(0), 10, 35, true, vb).is_err()
    );
    assert!(
        barrett_ms_case(v(0), v(0), i64::from(u32::MAX) + 1, 35, false, vb).is_err()
            && barrett_ms_case(v(0), v(0), 10, 64, false, vb).is_err()
    );
}

#[test]
fn knockout_w6_4_barrett_signed_neg1_div_7_parity_and_lean_spec() {
    let (mx, mc, sh) = (2_147_483_647i64, 2_454_267_027i64, 34u8);
    assert_eq!(
        barrett_case((-mx, mx, mx), (7, mc, sh, true), BarrettSigned),
        Ok(1)
    );
    let (mi, si) = barrett_params(7, 1_000_000).expect("barrett(7, 1M)");
    assert_eq!(
        barrett_case(
            (-1_000_000, 1_000_000, 1_000_000),
            (7, mi, si, true),
            BarrettSigned
        ),
        Ok(1)
    );

    let (mut f, r, x) = fn1("barrett_signed_tdiv_7", I64, dom((-mx).into(), mx.into()));
    let bn = p_barrett(&mut f, r, x, (7, mc, sh, true));
    f.set_results(r, vec![bn]);
    let mut bufs = Vec::new();
    let n1 = f.eval(&[-1], &mut bufs).expect("eval(-1)");
    assert!(n1 == vec![0] && n1[0] != -1);
    for s in [-mx, -14, -8, -7, -6, -1, 0, 1, 6, 7, 8, 14, mx] {
        assert_eq!(f.eval(&[s], &mut bufs).expect("eval"), vec![s / 7], "x={s}");
    }
    let lean = assert_lean_hygiene(
        "ZeroAxioms.lean",
        false,
        &["theorem barrett_signed_neg1_div_7"],
    );
    verify_zero_axioms_digest(&lean).expect("SHA-256");
    assert_eq!(sha256_hex(&lean), ZERO_AXIOMS_SHA256);
}

fn alu_x86_case(kind: AluKind, h: &str) -> LowRes {
    let (mut f, r, x) = fn1("x86_opcode_check", I64, dom(0, 100));
    let out = p_add(&mut f, r, x, x);
    f.set_results(r, vec![out]);
    chk(
        &RvsdgModule::single(f),
        r,
        empty_reg_map(&[(x, g(0)), (out, g(0))], 3),
        vec![
            mov(g(1), reg(0), "4889C1"),
            mov(g(2), reg(0), "4889C2"),
            nd(alu(kind, g(0), g(0), reg(1), 64, h), out),
            nop("C9"),
            ret(&[g(0)]),
        ],
    )
}

#[test]
fn knockout_w6_5_mul_small_const_shift_add_and_x86_opcodes() {
    let mk_mul = |fac: i64, sh: i64, sub: bool| {
        let mk = |f: &mut Function, or, ox| {
            let sa = p_c(f, or, sh);
            let shl = f.push_node(or, I64, Op::Shl(ox, sa));
            f.push_node(
                or,
                I64,
                if sub {
                    Op::Sub(shl, ox)
                } else {
                    Op::Add(shl, ox)
                },
            )
        };
        unary_i64_rw(
            "mul_small_const",
            dom(-1000, 1000),
            fac,
            dom(-9000, 9000),
            Op::Mul,
            mk,
            MulSmallConstShiftAdd,
            Vec::new(),
        )
    };
    [(3, 1, false), (5, 2, false), (7, 3, true), (9, 3, false)]
        .into_iter()
        .for_each(|(f, s, sub)| assert_eq!(mk_mul(f, s, sub), Ok(1)));
    [(6, 2, false), (3, 2, false), (7, 3, false), (9, 3, true)]
        .into_iter()
        .for_each(|(f, s, sub)| assert!(mk_mul(f, s, sub).is_err()));
    assert!(alu_x86_case(Sub, "48F7F1").is_err() && alu_x86_case(Sub, "48F7F9").is_err());
    for h in [
        "480FACD001",
        "480FADD0",
        "48D1E0",
        "48D1E8",
        "48D1F8",
        "482BC1",
        "4833C1",
    ] {
        let res = alu_x86_case(Sub, h);
        assert!(res.is_ok(), "{h}: {res:?}");
    }
}

#[test]
fn knockout_w6_6_large_1000_node_30_region_perf_under_2ms() {
    let (mut f, r, x) = fn1("large_31_region_kernel", I64, dom(0, 100));
    let (z, o) = (p_c(&mut f, r, 0), p_c(&mut f, r, 1));
    let pred = p_cmp(&mut f, r, Lt, z, x);
    let (mut cur, mut invs, mut asgn) = (x, Vec::new(), vec![(x, g(0))]);
    let mut ops = vec![
        nd(mov(g(1), imm(0), "B900000000"), z),
        nd(mov(g(2), imm(1), "BA01000000"), o),
    ];

    for gi in 0..15usize {
        let mut brs = Vec::with_capacity(2);
        for bi in 0..2usize {
            let br = gamma_br(&mut f, r, gi, bi);
            let ba = rargs(&mut f, br, &[I64, I64]);
            let mut acc = ba[0];
            for _ in 0..31usize {
                acc = p_add(&mut f, br, acc, ba[1]);
            }
            f.set_results(br, vec![acc]);
            invs.push(rinv(br, ReducedState::top(), ReducedState::top(), None));
            brs.push(br);
        }
        let gm = p_gm(&mut f, r, pred, &[cur, o], &brs, &[I64]);
        cur = proj(&mut f, r, I64, gm, 0);
        asgn.push((cur, g(0)));
        for _ in 0..32usize {
            ops.push(alu(Add, g(0), g(0), reg(2), 64, "4801D0"));
        }
    }
    f.set_results(r, vec![cur]);
    ops.push(ret(&[g(0)]));
    invs.push(rinv(r, ReducedState::top(), ReducedState::top(), None));

    assert!(f.regions.len() >= 31 && f.nodes.len() >= 1000);
    let (m, safety, rws) = (
        RvsdgModule::single(f),
        safety_wit("large_31_region_kernel", invs, Vec::new()),
        rw_trace(Vec::new()),
    );
    let eq = eq_x86(r, empty_reg_map(&asgn, 3), ops);
    assert!(verify_all(&m, &m, &safety, &rws, &eq).is_ok());
    let t0 = Instant::now();
    let proof = verify_all(&m, &m, &safety, &rws, &eq).expect("verify_all");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(proof.blocks_checked >= 1);
    #[cfg(not(debug_assertions))]
    assert!(ms < 2.0, "release verify_all {ms:.3} ms >= 2.0 ms");
    #[cfg(debug_assertions)]
    assert!(ms < 100.0, "debug verify_all {ms:.3} ms >= 100.0 ms");
}

#[test]
fn knockout_w6_barrett_signed_rejects_unsigned_u64_cast_and_barrett_unsigned_rejects_signed_neg() {
    let forged = |is_rem: bool, sty: ElemTy, div: i64| {
        let (mx, sd) = (if sty == I8 { 128 } else { 32_768 }, sty.natural_domain());
        let (mc, sh) = barrett_params(div, mx).expect("barrett");
        let (mut f, mut of) = (
            Function::new("u64_cast_barrett_forged"),
            Function::new("u64_cast_barrett_forged"),
        );
        let (x, ox) = (f.add_param("x", sty, sd), of.add_param("x", sty, sd));
        (f.return_tys, of.return_tys) = (vec![U64], vec![U64]);
        let (r, or) = (f.root_region, of.root_region);
        let (cx, cd) = (
            p_cast(&mut f, r, x, U64, true),
            f.push_node(r, U64, Op::ConstInt(div)),
        );
        let opn = f.push_node(
            r,
            U64,
            if is_rem {
                Op::Rem(cx, cd)
            } else {
                Op::Div(cx, cd)
            },
        );
        f.set_results(r, vec![opn]);

        let ocx = p_cast(&mut of, or, ox, U64, true);
        let ob = of.push_node(
            or,
            U64,
            Op::BarrettDiv {
                val: ocx,
                divisor: div,
                mul_const: mc,
                shift: sh,
                signed: true,
            },
        );
        let oaft = if is_rem {
            let ocd = of.push_node(or, U64, Op::ConstInt(div));
            let om = of.push_node(or, U64, Op::Mul(ob, ocd));
            of.push_node(or, U64, Op::Sub(ocx, om))
        } else {
            ob
        };
        of.set_results(or, vec![oaft]);
        let ent = mk_st(&[(x, sd)]);
        let mut ext = ent.clone();
        meets(
            &mut ext,
            &[(cx, sd), (cd, ex(div.into())), (opn, ValueDomain::top())],
        );
        let wit = single_safety("u64_cast_barrett_forged", r, ent, ext);
        let scs = vec![sc_ir(cx, sd.lo, sd.hi), sc_bv(div, mx, mc, sh)];
        chkr(f, of, &wit, vec![rw_step(r, opn, oaft, BarrettSigned, scs)])
    };
    let rem_err = forged(true, I8, 15);
    assert!(is_ref(&rem_err) && is_ref(&forged(false, I16, 17)));
    let (m15, s15) = barrett_params(15, 128).expect("barrett(15, 128)");
    let ok_s = barrett_case((-128, 127, 128), (15, m15, s15, true), BarrettSigned);
    assert!(ok_s == Ok(1) && ok_s.is_ok() != rem_err.is_ok());
    assert!(is_ref(&barrett_case(
        (-10, 10, 128),
        (15, m15, s15, false),
        BarrettUnsigned
    )));
}

#[test]
fn knockout_w6_7_f7_div_idiv_allowed_only_for_alu_div_rem() {
    for k in [Div, Rem] {
        ["48F7F1", "48F7F9", "49F7F3", "49F7FB"]
            .into_iter()
            .for_each(|h| assert!(alu_x86_case(k, h).is_ok(), "{k:?} {h}"));
        assert!(alu_x86_case(k, "48F7C9").is_err());
    }
    let (ok_d, ok_r) = (alu_x86_case(Div, "48F7F1"), alu_x86_case(Rem, "48F7F9"));
    for k in [Sub, Add] {
        ["48F7F1", "48F7F9"].into_iter().for_each(|h| {
            let e = alu_x86_case(k, h);
            assert!(e.is_err() && ok_d.is_ok() != e.is_ok() && ok_r.is_ok() != e.is_ok());
        });
    }
    for sgn in [false, true] {
        ["48F7F1", "48F7F9"]
            .into_iter()
            .for_each(|h| assert!(barrett_ms_case(g(0), g(0), 10, 35, sgn, h).is_err()));
    }
}
