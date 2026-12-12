#![forbid(unsafe_code)]

use std::time::Instant;

use zero::ir::AxiomId::{
    BarrettUnsigned, ColdPathSpill, HostEffectBarrier, IsleBasisRule, StoreForward, StripMineLoop,
};
use zero::ir::CmpKind::{Eq, Ge, Gt, Lt, Uge, Ugt, Ult};
use zero::ir::ElemTy::{I64, MemToken, U8, U64};
use zero::ir::util::sha256_hex;
use zero::ir::{
    AllocState, BufAccess, CmpKind, DangerSignal, ElemTy, Function, Op, ReducedState, RegionKind,
    RvsdgModule, SafetyWitness, SideCondition, TOP_HI, ValueDomain,
};
use zero::tcb::{
    ZERO_AXIOMS_SHA256, axiom_lean_spec, check_rewrites, check_safety, verify_zero_axioms_digest,
};

use crate::rng::splitmix64;

use super::helpers::{
    assert_lean_hygiene, buf_decl, dom, ex, fn1, gamma_br, is_mal, is_ref, make_sum_slice_theta_ir,
    meets, mk_st, mut_buf, p_add, p_c, p_cmp, p_gm, p_he, p_ld, p_sel, p_st, p_th, proj, rargs,
    rinv, ro_buf, rw_step, rw_trace, safety_wit, single_safety,
};

fn build_gamma_cmp_sub(
    ty: ElemTy,
    cmp: CmpKind,
    da: ValueDomain,
    db: ValueDomain,
) -> (RvsdgModule, SafetyWitness, usize, usize) {
    let (mut f, r, a) = fn1("gamma_cmp_checked_sub", ty, da);
    let b = f.add_param("b", ty, db);
    let pred = p_cmp(&mut f, r, cmp, a, b);

    let (br_f, br_t) = (gamma_br(&mut f, r, 0, 0), gamma_br(&mut f, r, 0, 1));
    let fa = rargs(&mut f, br_f, &[ty, ty]);
    let c0 = f.push_node(br_f, ty, Op::ConstInt(0));
    f.set_results(br_f, vec![c0]);

    let ta = rargs(&mut f, br_t, &[ty, ty]);
    let diff = f.push_node(br_t, ty, Op::Sub(ta[0], ta[1]));
    f.nodes[diff].checked_overflow = true;
    f.set_results(br_t, vec![diff]);

    let gm = p_gm(&mut f, r, pred, &[a, b], &[br_f, br_t], &[ty]);
    let out = proj(&mut f, r, ty, gm, 0);
    f.set_results(r, vec![out]);

    let r_ent = mk_st(&[(a, da), (b, db)]);
    let mut f_ent = r_ent.clone();
    f_ent.refine_cmp(cmp, a, b, false);
    if !f_ent.is_bottom() {
        let (da0, db0) = (f_ent.domain(a), f_ent.domain(b));
        meets(&mut f_ent, &[(fa[0], da0), (fa[1], db0)]);
        let _ = (
            f_ent.dbm.assign_offset(fa[0], a, 0),
            f_ent.dbm.assign_offset(fa[1], b, 0),
        );
        f_ent.reduce();
    }
    let mut f_ext = f_ent.clone();
    if !f_ext.is_bottom() {
        f_ext.meet_domain(c0, ex(0));
    }

    let mut t_par = r_ent.clone();
    t_par.refine_cmp(cmp, a, b, true);
    let mut t_ent = t_par.clone();
    meets(
        &mut t_ent,
        &[(ta[0], t_par.domain(a)), (ta[1], t_par.domain(b))],
    );
    let _ = (
        t_ent.dbm.assign_offset(ta[0], a, 0),
        t_ent.dbm.assign_offset(ta[1], b, 0),
    );
    if let Some(c) = t_par.dbm.diff_bound(a, b) {
        let _ = t_ent.dbm.add_constraint(ta[0], ta[1], c);
    }
    if let Some(c) = t_par.dbm.diff_bound(b, a) {
        let _ = t_ent.dbm.add_constraint(ta[1], ta[0], c);
    }
    t_ent.reduce();

    let mut t_ext = t_ent.clone();
    let (min_d, max_d) = (
        i128::from(matches!(cmp, Ugt | Gt)),
        da.hi.saturating_sub(db.lo).min(ty.natural_domain().hi),
    );
    t_ext.meet_domain(diff, dom(min_d, max_d));
    let mut r_ext = r_ent.clone();
    r_ext.meet_domain(
        out,
        dom(
            0,
            if f_ent.is_bottom() {
                max_d
            } else {
                max_d.max(0)
            },
        ),
    );

    let regs = [
        rinv(r, r_ent, r_ext, None),
        rinv(br_f, f_ent, f_ext, None),
        rinv(br_t, t_ent, t_ext, None),
    ];
    (
        RvsdgModule::single(f),
        safety_wit("gamma_cmp_checked_sub", regs, Vec::new()),
        br_t,
        diff,
    )
}

fn build_euclid_rem(
    tys: (ElemTy, ElemTy, ElemTy),
    dx: ValueDomain,
    dd: ValueDomain,
    commute: bool,
    mismatch_y: bool,
    buf_len: Option<usize>,
) -> (RvsdgModule, SafetyWitness) {
    let (x_ty, d_ty, sub_ty) = tys;
    let mut f = Function::new("euclid_rem_kernel");
    let (x, d) = (f.add_param("x", x_ty, dx), f.add_param("d", d_ty, dd));
    let y = mismatch_y.then(|| f.add_param("y", x_ty, dx));
    let r = f.root_region;
    let mem = buf_len.map(|len| {
        f.add_buf(ro_buf(0, "digits", U8, Some(len)));
        f.push_node(r, MemToken, Op::MemInit)
    });
    let q = f.push_node(r, x_ty, Op::Div(x, d));
    let prod = f.push_node(
        r,
        x_ty,
        if commute {
            Op::Mul(q, d)
        } else {
            Op::Mul(d, q)
        },
    );
    let rem = f.push_node(r, sub_ty, Op::Sub(y.unwrap_or(x), prod));
    f.nodes[rem].checked_overflow = true;

    let mut ent = mk_st(&[(x, dx), (d, dd)]);
    if let Some(yi) = y {
        ent.meet_domain(yi, dx);
    }
    let mut ext = ent.clone();
    ext.meet_domain(rem, dom(0, dx.hi.min(dd.hi.saturating_sub(1)).max(0)));
    if let Some(m) = mem {
        let ld = p_ld(&mut f, r, U8, m, 0, rem);
        (
            f.return_tys = vec![U8],
            f.set_results(r, vec![ld]),
            ext.meet_domain(ld, U8.natural_domain()),
        );
    } else {
        (f.return_tys = vec![sub_ty], f.set_results(r, vec![rem]));
    }
    (
        RvsdgModule::single(f),
        single_safety("euclid_rem_kernel", r, ent, ext),
    )
}

fn assert_splitmix_sensitivity(
    mut s1: u64,
    mut s2: u64,
    mut mk: impl FnMut(u64, bool) -> (i128, RvsdgModule, SafetyWitness, usize),
) {
    for _ in 0..8 {
        let ((v1, m1, w1, r1), (v2, m2, w2, r2)) = (
            mk(splitmix64(&mut s1), false),
            mk(splitmix64(&mut s2), true),
        );
        if v1 == v2 {
            continue;
        }
        assert!(check_safety(&m1, &w1).is_ok() && check_safety(&m2, &w2).is_ok());
        assert_ne!(
            w1.regions[&r1].exit_state.values,
            w2.regions[&r2].exit_state.values
        );
    }
}

#[test]
fn tcb_gamma_ugt_uge_checked_sub_u64_and_splitmix_sensitivity() {
    let full = dom(0, TOP_HI);
    for c in [Ugt, Uge] {
        let (m, w, _, _) = build_gamma_cmp_sub(U64, c, full, full);
        assert!(check_safety(&m, &w).is_ok());
    }
    assert_splitmix_sensitivity(0xdead_beef_cafe_0001, 0xdead_beef_cafe_0002, |rnd, _| {
        let hi = i128::from(i64::MAX) + 1 + i128::from(rnd >> 1);
        let (m, w, br, _) = build_gamma_cmp_sub(U64, Ugt, dom(0, hi), dom(0, hi));
        (hi, m, w, br)
    });
}

#[test]
fn tcb_euclidean_remainder_u64_both_mul_orders_and_splitmix() {
    let full = dom(0, TOP_HI);
    [false, true].into_iter().for_each(|c| {
        let (m, w) = build_euclid_rem((U64, U64, U64), full, dom(1, 100), c, false, Some(100));
        assert!(check_safety(&m, &w).is_ok());
    });
    assert_splitmix_sensitivity(0x1357_2468_abcd_0011, 0x1357_2468_abcd_0022, |rnd, comm| {
        let dm = 2 + i128::from(rnd % 900);
        let (m, w) = build_euclid_rem(
            (U64, U64, U64),
            full,
            dom(1, dm),
            comm,
            false,
            Some(dm as usize),
        );
        (dm, m, w, 0)
    });
}

#[test]
fn tcb_sub_dbm_and_euclid_negative_knockouts() {
    let (full, imax) = (dom(0, TOP_HI), i128::from(i64::MAX));
    let is_ovf = |r| matches!(r, Err(DangerSignal::FaultOverflow { .. }));
    let (m_ult, mut w_ult, br_t, diff) = build_gamma_cmp_sub(U64, Ult, full, full);
    w_ult
        .regions
        .get_mut(&br_t)
        .expect("br_t")
        .exit_state
        .values
        .insert(diff, full);
    assert!(is_ovf(check_safety(&m_ult, &w_ult)));

    let (m_nb, w_nb, _, _) = build_gamma_cmp_sub(I64, Ge, dom(0, imax), dom(-10, imax));
    assert!(is_ovf(check_safety(&m_nb, &w_nb)));
    let (m_d0, w_d0) = build_euclid_rem((U64, U64, U64), full, dom(0, 100), false, false, None);
    assert!(matches!(
        check_safety(&m_d0, &w_d0),
        Err(DangerSignal::FaultDiv0 { .. })
    ));
    let (m_nx, w_nx) = build_euclid_rem(
        (I64, I64, U64),
        dom(-5, 100),
        dom(1, 10),
        false,
        false,
        None,
    );
    let (m_mm, w_mm) = build_euclid_rem((U64, U64, U64), full, dom(1, 10), false, true, None);
    assert!(is_ovf(check_safety(&m_nx, &w_nx)) && is_ovf(check_safety(&m_mm, &w_mm)));
}

#[test]
fn ks1_u64_max_fail_closed_oob_div0_and_checked_mul_overflow() {
    let umax = i128::from(u64::MAX);
    let (mut f, r, idx) = fn1("u64_max_oob", U64, ex(umax));
    f.bufs.push(ro_buf(0, "buf", U64, Some(16)));
    let mem = f.push_node(r, MemToken, Op::MemInit);
    let ld = p_ld(&mut f, r, U64, mem, 0, idx);
    f.set_results(r, vec![ld]);
    let st = mk_st(&[(idx, ex(umax))]);
    let res = check_safety(
        &RvsdgModule::single(f),
        &single_safety("u64_max_oob", r, st.clone(), st),
    );
    assert!(matches!(res, Err(DangerSignal::FaultOob { idx_hi, .. }) if idx_hi == umax));

    let (mut f, r, n) = fn1("u64_max_div0", U64, ex(umax));
    let d = f.add_param("den", U64, ex(0));
    let q = f.push_node(r, U64, Op::Div(n, d));
    f.set_results(r, vec![q]);
    let st = mk_st(&[(n, ex(umax)), (d, ex(0))]);
    let res = check_safety(
        &RvsdgModule::single(f),
        &single_safety("u64_max_div0", r, st.clone(), st),
    );
    assert!(matches!(res, Err(DangerSignal::FaultDiv0 { .. })));

    let (mut f, r, a) = fn1("u64_max_mul_overflow", U64, ex(umax));
    let b = f.add_param("b", U64, ex(umax));
    let p = f.push_node(r, U64, Op::Mul(a, b));
    (
        f.nodes[p].checked_overflow = true,
        f.set_results(r, vec![p]),
    );
    let st = mk_st(&[(a, ex(umax)), (b, ex(umax))]);
    let res = check_safety(
        &RvsdgModule::single(f),
        &single_safety("u64_max_mul_overflow", r, st.clone(), st),
    );
    assert!(matches!(res, Err(DangerSignal::FaultOverflow { .. })));
}

#[test]
fn byte_cmp_ct_128_select_check_safety_under_2ms_release() {
    let mut f = Function::new("byte_cmp_ct_128");
    for (id, name) in [(0u8, "lhs"), (1u8, "rhs")] {
        f.bufs.push(buf_decl(
            id,
            name,
            BufAccess::ReadOnly,
            U8,
            1,
            Some(128),
            true,
            u16::from(id),
        ));
    }
    f.return_tys = vec![U8];
    let r = f.root_region;
    let mem = f.push_node(r, MemToken, Op::MemInit);
    let (c0, c1) = (
        f.push_node(r, U8, Op::ConstInt(0)),
        f.push_node(r, U8, Op::ConstInt(1)),
    );
    let mut acc = c0;
    for i in 0..128i64 {
        let idx = p_c(&mut f, r, i);
        let (la, lb) = (
            p_ld(&mut f, r, U8, mem, 0, idx),
            p_ld(&mut f, r, U8, mem, 1, idx),
        );
        let eq = p_cmp(&mut f, r, Eq, la, lb);
        let sel = p_sel(&mut f, r, U8, eq, c0, c1);
        acc = f.push_node(r, U8, Op::BitOr(acc, sel));
    }
    f.set_results(r, vec![acc]);
    let (wit, m) = (
        single_safety(
            "byte_cmp_ct_128",
            r,
            ReducedState::top(),
            mk_st(&[(acc, dom(0, 255))]),
        ),
        RvsdgModule::single(f),
    );
    assert!(check_safety(&m, &wit).is_ok());
    let t0 = Instant::now();
    assert!(check_safety(&m, &wit).is_ok());
    let us = t0.elapsed().as_micros();
    #[cfg(not(debug_assertions))]
    assert!(us < 2_000, "release check_safety {us} us >= 2000");
    #[cfg(debug_assertions)]
    let _ = us;
}

#[test]
fn knockout_a_lean_axioms_sha256_and_hygiene() {
    let lean = assert_lean_hygiene("ZeroAxioms.lean", false, &[]);
    assert_eq!(sha256_hex(&lean), ZERO_AXIOMS_SHA256);
    assert!(verify_zero_axioms_digest(&lean).is_ok());
    assert_eq!(
        axiom_lean_spec(BarrettUnsigned).0,
        "ZeroAxioms.barrett_unsigned_div_exact"
    );
    let mut bad = lean.clone();
    bad[0] ^= 0x01;
    let (ok_r, bad_r) = (
        verify_zero_axioms_digest(&lean),
        verify_zero_axioms_digest(&bad),
    );
    assert!(ok_r != bad_r && is_mal(&bad_r));
}

#[test]
fn knockout_b_safety_witness_bounds_and_theta_tamper() {
    let (m, safety, b_idx, b_len, _ld, loop_br, body) = make_sum_slice_theta_ir();
    let ok_res = check_safety(&m, &safety);
    assert!(ok_res.is_ok(), "valid Gamma+Theta: {ok_res:?}");

    let mut b_oob = safety.clone();
    let inv = b_oob.regions.get_mut(&body).unwrap();
    (
        inv.entry_state.dbm.forget(b_idx),
        inv.loop_invariant.as_mut().unwrap().dbm.forget(b_idx),
    );
    let oob = check_safety(&m, &b_oob);
    assert!(ok_res != oob && matches!(oob, Err(DangerSignal::FaultOob { .. })));

    let imax = i128::from(i64::MAX);
    let mut b_init = safety.clone();
    b_init
        .regions
        .get_mut(&body)
        .unwrap()
        .loop_invariant
        .as_mut()
        .unwrap()
        .meet_domain(b_idx, dom(1, imax - 1));
    let mut b_ent = safety.clone();
    b_ent
        .regions
        .get_mut(&body)
        .unwrap()
        .entry_state
        .meet_domain(b_len, dom(999, imax));
    let mut b_gm = safety;
    b_gm.regions.get_mut(&loop_br).unwrap().entry_state = ReducedState::bottom();
    [b_init, b_ent, b_gm]
        .iter()
        .for_each(|w| assert!(is_ref(&check_safety(&m, w))));
}

#[test]
fn knockout_6_leszek_hoisted_load_past_guard_rejected() {
    let (mut f, r, idx) = fn1("leszek_hoisted_load", I64, dom(0, 15));
    let bid = f.add_buf(ro_buf(0, "xs", I64, Some(16)));
    let (mem, len) = (
        f.push_node(r, MemToken, Op::MemInit),
        f.push_node(r, I64, Op::SliceLen(bid)),
    );
    let guard = f.push_node(r, I64, Op::BoundsCheck { idx, len });
    let load = p_ld(&mut f, r, I64, mem, bid, idx);
    (
        f.set_results(r, vec![load]),
        f.bind_proof_guard(r, load, guard),
    );

    let mut ent = mk_st(&[(idx, dom(0, 15)), (len, ex(16))]);
    (
        ent.memory.allocs.insert(bid, AllocState::initial(16, true)),
        ent.memory.alias_groups.insert(bid, 0),
    );
    let mut ext = ent.clone();
    ext.values.extend([
        (mem, ex(0)),
        (len, ex(16)),
        (guard, dom(0, 15)),
        (load, ValueDomain::top()),
    ]);
    let _ = (
        ext.dbm.add_lower(idx, 0),
        ext.dbm.add_constraint(idx, len, -1),
        ext.dbm.assign_offset(guard, idx, 0),
    );
    [idx, len, guard]
        .into_iter()
        .for_each(|n| ext.reduce_node(n));
    let wit = single_safety(&f.name, r, ent, ext);
    let ok_res = check_safety(&RvsdgModule::single(f.clone()), &wit);
    assert!(ok_res.is_ok());

    let mut h = f;
    let gp = h.regions[r]
        .nodes
        .iter()
        .position(|&id| id == guard)
        .unwrap();
    let lp = h.regions[r]
        .nodes
        .iter()
        .position(|&id| id == load)
        .unwrap();
    h.regions[r].nodes.swap(gp, lp);
    let h_res = check_safety(&RvsdgModule::single(h), &wit);
    assert!(
        ok_res != h_res
            && h_res
                == Err(DangerSignal::HoistedPastGuard {
                    node: load,
                    guard,
                    region: r
                })
    );
}

#[test]
fn knockout_12_host_effect_strip_mine_and_isle_basis_fail_closed() {
    let (mut f, r, num) = fn1("host_effect_safety", I64, dom(1, 10));
    f.add_buf(buf_decl(
        0,
        "mut_buf",
        BufAccess::MutNoAlias,
        I64,
        1,
        Some(4),
        false,
        0,
    ));
    let idx0 = f.add_param("idx0", I64, ex(0));
    let (mem0, val0) = (f.push_node(r, MemToken, Op::MemInit), p_c(&mut f, r, 7));
    let st0 = p_st(&mut f, r, mem0, 0, idx0, val0);
    let hc = f.push_node(
        r,
        I64,
        Op::HostEffect {
            mem: st0,
            op_tag: 42,
            args: vec![num],
        },
    );
    f.nodes[hc].domain_hint = Some(dom(1, 1));
    let div_h = f.push_node(r, I64, Op::Div(num, hc));
    f.set_results(r, vec![div_h]);

    let mut ent = mk_st(&[(num, dom(1, 10)), (idx0, ex(0))]);
    (
        ent.memory.allocs.insert(0, AllocState::initial(4, false)),
        ent.memory.alias_groups.insert(0, 0),
    );
    let wit = single_safety("host_effect_safety", r, ent, ReducedState::top());
    assert!(matches!(
        check_safety(&RvsdgModule::single(f.clone()), &wit),
        Err(DangerSignal::FaultDiv0 { .. })
    ));

    let mut fl = f;
    let hmem = p_he(&mut fl, r, 7, st0, vec![num]);
    let ld_a = p_ld(&mut fl, r, I64, hmem, 0, idx0);
    (
        fl.nodes[div_h].op = Op::ConstInt(0),
        fl.set_results(r, vec![ld_a]),
    );
    assert!(matches!(
        check_safety(&RvsdgModule::single(fl), &wit),
        Err(DangerSignal::FaultUninit { .. })
    ));

    let (mut rf, rr, rx) = fn1("rewrite_w5_knockout", I64, dom(0, 64));
    let rn = rf.add_param("n", I64, dom(1, 256));
    rf.add_buf(mut_buf(0, "buf", I64, Some(8)));
    let (rm0, rc0) = (rf.push_node(rr, MemToken, Op::MemInit), p_c(&mut rf, rr, 0));
    let rst = p_st(&mut rf, rr, rm0, 0, rc0, rx);
    let rhe = p_he(&mut rf, rr, 1, rst, vec![rx]);
    let (rld, r_pure) = (
        p_ld(&mut rf, rr, I64, rhe, 0, rc0),
        p_add(&mut rf, rr, rx, rc0),
    );
    let th_b = rf.new_region(rr, RegionKind::ThetaBody { theta_node: 0 });
    let (tb_iv, tb_1) = (rf.add_region_arg(th_b, I64, None), p_c(&mut rf, th_b, 1));
    let tb_nx = p_add(&mut rf, th_b, tb_iv, tb_1);
    let tb_c = p_cmp(&mut rf, th_b, Lt, tb_nx, rn);
    rf.set_results(th_b, vec![tb_c, tb_nx]);
    let r_th = p_th(&mut rf, rr, th_b, &[rc0], &[I64]);
    rf.set_results(rr, vec![rld]);

    let mut r_ent = mk_st(&[(rx, dom(0, 64)), (rn, dom(1, 256))]);
    r_ent.memory.allocs.insert(0, AllocState::initial(8, true));
    let t = ReducedState::top();
    let rw_wit = safety_wit(
        "rewrite_w5_knockout",
        [
            rinv(rr, r_ent, t.clone(), None),
            rinv(th_b, t.clone(), t.clone(), Some(t)),
        ],
        Vec::new(),
    );
    let rw_mod = RvsdgModule::single(rf);
    let sm8 = SideCondition::StripMineFactor {
        vec_lanes: 8,
        trip_node: rn,
    };
    let ok_s = check_rewrites(
        &rw_mod,
        &rw_mod,
        &rw_wit,
        &rw_trace(vec![rw_step(rr, r_th, r_th, StripMineLoop, vec![sm8])]),
    );
    assert_eq!(ok_s, Ok(1));

    let no_st = SideCondition::NoInterveningStore {
        mem_before: rst,
        mem_after: rhe,
        buf: 0,
    };
    let sm3 = SideCondition::StripMineFactor {
        vec_lanes: 3,
        trip_node: rn,
    };
    let slot0 = SideCondition::DisjointStackSlot {
        slot: 0,
        frame_bytes: 16,
    };
    let bads = [
        rw_step(rr, rld, rx, StoreForward, vec![no_st]),
        rw_step(rr, rst, r_pure, HostEffectBarrier, Vec::new()),
        rw_step(rr, r_th, r_th, StripMineLoop, vec![sm3]),
        rw_step(rr, r_pure, rst, IsleBasisRule, Vec::new()),
        rw_step(th_b, tb_nx, tb_nx, ColdPathSpill, vec![slot0]),
    ];
    bads.into_iter().for_each(|s| {
        let r = check_rewrites(&rw_mod, &rw_mod, &rw_wit, &rw_trace(vec![s]));
        assert!(r.is_err() && ok_s != r);
    });
}
