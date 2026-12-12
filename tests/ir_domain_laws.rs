#![forbid(unsafe_code)]

#[path = "common/rng.rs"]
mod rng;

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use rng::splitmix64;
use zero::ir::{
    CalleeSummary, CmpKind, CompiledPlanRank, DEFAULT_ZIPF_TRIP_DIST, DangerSignal,
    DeterministicCounterProfile, ElemTy, Function, IrVariantId, LoopSelectorId, MIR_DROP,
    MIR_OPAQUE_TOP_SCALAR, MIR_UNSAFE_OBLIGATION, MODULE_MULTI_VERSION_L1I_CAP_BYTES, NodeId, Op,
    PackedDbm, ProofTier, ReducedState, RvsdgModule, SccCallContext, SccGroup, SideCondition,
    SparseDbm, TOP_HI, TOP_LO, TrustBoundary, ValueDomain, ZIPF_TRIP_WEIGHT_SUM,
    allocate_l1i_mv_budgets, compute_bottom_up_scc_order, eval_dbm_cmp, eval_op_domain,
    extract_module_call_edges, fnv1a_u16, function_structural_hash, wrap_domain_to_ty,
};

#[test]
fn ks1_natural_domains_and_carrier_bounds() {
    assert_eq!(TOP_LO, i64::MIN as i128);
    assert_eq!(TOP_HI, u64::MAX as i128);
    assert_eq!(
        ElemTy::U64.natural_domain(),
        ValueDomain::range(0, u64::MAX as i128)
    );
    assert_eq!(
        ElemTy::I64.natural_domain(),
        ValueDomain::range(i64::MIN as i128, i64::MAX as i128)
    );
    assert_ne!(ElemTy::U64.natural_domain(), ElemTy::I64.natural_domain());
    assert_eq!(ElemTy::U64.cast_i128(-1), u64::MAX as i128);
    assert_eq!(ElemTy::I64.cast_i128(u64::MAX as i128), -1);
}

#[test]
fn ks1_mul_square_shl_overflow_safety() {
    let umax = ValueDomain::exact(u64::MAX as i128);
    assert_eq!(umax.eval_mul(umax), ValueDomain::top());
    assert_eq!(umax.eval_square(), ValueDomain::top());

    let range_u64 = ElemTy::U64.natural_domain();
    assert_eq!(range_u64.eval_square(), ValueDomain::top());
    assert_eq!(
        range_u64.eval_shl(ValueDomain::exact(63)),
        ValueDomain::congruent(0, (u64::MAX as i128) << 63, 1i128 << 63, 0)
    );
    assert_eq!(
        ValueDomain::range(0, 1i128 << 80).eval_shl(ValueDomain::exact(63)),
        ValueDomain::top()
    );

    let small = ValueDomain::range(0, 8);
    assert_eq!(small.eval_square(), ValueDomain::range(0, 64));
    assert_ne!(range_u64.eval_mul(range_u64), small.eval_square());
}

#[test]
fn ks1_mixed_sign_cmp_and_full_width_bitwise_or_xor() {
    let umax = ValueDomain::exact(u64::MAX as i128);
    let neg_one = ValueDomain::exact(-1);
    let ult_res = umax.eval_cmp(CmpKind::Ult, neg_one);
    assert_ne!(ult_res.is_const(), Some(1));
    assert_eq!(ult_res.is_const(), Some(0));

    let hi_u64 = ValueDomain::range(1i128 << 63, u64::MAX as i128);
    let neg_range = ValueDomain::range(-10, -1);
    let mixed = hi_u64.eval_cmp(CmpKind::Ult, neg_range);
    assert_eq!(mixed, ValueDomain::range(0, 1));
    assert_ne!(mixed.is_const(), Some(1));

    let full_u64 = ElemTy::U64.natural_domain();
    let or_res = full_u64.eval_bitor(full_u64);
    let xor_res = full_u64.eval_bitxor(full_u64);
    assert_eq!(or_res.hi, u64::MAX as i128);
    assert_eq!(xor_res.hi, u64::MAX as i128);
    assert_ne!(or_res.hi, i64::MAX as i128);
}

#[test]
fn ks1_shr_signed_and_ushr_unsigned_soundness() {
    let umax = ValueDomain::exact(u64::MAX as i128);
    assert_eq!(umax.eval_shr(ValueDomain::exact(1)), ValueDomain::exact(-1));

    let hi_u64 = ValueDomain::range(1i128 << 63, u64::MAX as i128);
    let hi_shr = hi_u64.eval_shr(ValueDomain::exact(1));
    assert!(hi_shr.contains(-1));
    assert!(hi_shr.contains((i64::MIN >> 1) as i128));
    assert_ne!(hi_shr.lo, 1i128 << 62);

    let ushr_zero = umax.eval_ushr(ValueDomain::exact(0));
    assert_eq!(ushr_zero, ValueDomain::exact(u64::MAX as i128));
    assert_ne!(ushr_zero, ValueDomain::exact(-1));
}

#[test]
fn ks1_wrap_domain_to_ty_and_unsigned_div_rem() {
    let wrapped = wrap_domain_to_ty(ValueDomain::range(1, 1i128 << 64), ElemTy::U64);
    assert!(wrapped.contains(0));
    assert!(wrapped.contains(1));
    assert!(wrapped.contains(u64::MAX as i128));
    assert_ne!(wrapped.lo, 1);

    let mut state = ReducedState::top();
    state.meet_domain(0, ValueDomain::exact(-4));
    state.meet_domain(1, ValueDomain::exact(2));
    let udiv = eval_op_domain(&Op::Div(0, 1), ElemTy::U64, &state, &[]);
    assert_eq!(udiv, ValueDomain::exact(((u64::MAX - 3) / 2) as i128));
    assert_ne!(udiv, ValueDomain::exact(-2));
}

#[test]
fn ks1_reduced_state_reduce_tracks_only_dbm_vars() {
    let mut state = ReducedState::top();
    state.meet_domain(1, ValueDomain::range(0, 100));
    state.meet_domain(2, ValueDomain::range(10, 200));
    state.values.insert(99, ValueDomain::range(5, 50));

    assert!(state.dbm.add_constraint(1, 2, -1));
    assert_eq!(state.dbm.tracked_vars().len(), 2);
    assert_eq!(state.values.len(), 3);

    state.reduce();
    assert!(!state.is_bottom());
    assert_eq!(state.dbm.tracked_vars().len(), 2);
    assert!(!state.dbm.tracked_vars().contains(&99));
    assert_ne!(state.dbm.tracked_vars().len(), state.values.len());
}

#[test]
fn ks1_proof_tier_and_trust_boundary_schema() {
    assert_eq!(ProofTier::BitExactQFBV.as_str(), "bit-exact-qfbv");
    assert_eq!(ProofTier::FloatApproxSafety.as_str(), "float-approx-safety");
    assert_eq!(ProofTier::MirBarrierSafety.as_str(), "mir-barrier-safety");

    let tb = TrustBoundary {
        tcb_def_init_checked: true,
        no_opcode_punning: true,
        packed_dbm_active: true,
        requires_caller_noalias: false,
        max_gprs_certified: 14,
        byte_tv_domain: "qf_bv-64".to_string(),
        lean_refinement_mode: "kernel-checked".to_string(),
        axioms_sha256: "0".repeat(64),
        tcb_spec_sha256: "1".repeat(64),
        proof_tier: ProofTier::BitExactQFBV,
        vex_opcode_checked: true,
        host_effect_count: 0,
        float_ops_present: false,
    };
    assert_eq!(tb.proof_tier, ProofTier::BitExactQFBV);
    assert!(tb.vex_opcode_checked);
    assert_eq!(tb.host_effect_count, 0);
    assert!(!tb.float_ops_present);

    let oob = DangerSignal::FaultOob {
        node: 7,
        buf: 0,
        idx_lo: 0,
        idx_hi: u64::MAX as i128,
        limit: 16,
    };
    assert!(oob.to_string().contains(&u64::MAX.to_string()));
    let sc = SideCondition::InRange {
        node: 7,
        lo: 0,
        hi: u64::MAX as i128,
    };
    assert_eq!(
        sc,
        SideCondition::InRange {
            node: 7,
            lo: 0,
            hi: u64::MAX as i128,
        }
    );
}

#[test]
fn ks1_rvsdg_refine_pred_state_guards_signed_cmp_over_u64() {
    let mut f = Function::new("u64_sub_cmp_guard");
    let root = f.root_region;
    let x = f.add_param("x", ElemTy::U64, ElemTy::U64.natural_domain());
    let y = f.add_param("y", ElemTy::U64, ElemTy::U64.natural_domain());
    let sub = f.push_node(root, ElemTy::U64, Op::Sub(x, y));
    let bound_val = 1i64 << 62;
    let c_bound = f.push_node(root, ElemTy::U64, Op::ConstInt(bound_val));
    let c_neg1 = f.push_node(root, ElemTy::I64, Op::ConstInt(-1));
    let signed_lt = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Lt, sub, c_bound));
    let unsigned_lt = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Ult, sub, c_bound));
    let mixed_eq = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Eq, sub, c_neg1));

    let hi_bound = (1i128 << 63) + 5;
    let mut base = ReducedState::top();
    base.meet_domain(x, ValueDomain::range(1i128 << 63, u64::MAX as i128));
    base.meet_domain(y, ValueDomain::range(0, 10));
    base.meet_domain(
        sub,
        ValueDomain::range((1i128 << 63) - 10, u64::MAX as i128),
    );
    base.meet_domain(c_bound, ValueDomain::exact(hi_bound));
    base.meet_domain(c_neg1, ValueDomain::exact(-1));

    let base_diff = base.dbm.diff_bound(x, y);
    assert_eq!(base_diff, Some(u64::MAX as i128));

    let mut signed_state = base.clone();
    f.refine_pred_state(&mut signed_state, signed_lt, true);
    assert!(!signed_state.is_bottom());
    assert_eq!(signed_state.dbm.diff_bound(x, y), base_diff);

    let mut unsigned_state = base.clone();
    f.refine_pred_state(&mut unsigned_state, unsigned_lt, true);
    assert!(!unsigned_state.is_bottom());
    assert_eq!(unsigned_state.dbm.diff_bound(x, y), Some(hi_bound - 1));
    assert_ne!(
        unsigned_state.dbm.diff_bound(x, y),
        signed_state.dbm.diff_bound(x, y)
    );

    let mut eq_state = base;
    f.refine_pred_state(&mut eq_state, mixed_eq, true);
    assert!(!eq_state.is_bottom());
    assert_eq!(eq_state.dbm.diff_bound(x, y), base_diff);
}

#[test]
fn eval_div_congruent_crossing_zero_sound() {
    let num = ValueDomain::exact(12);
    let div = ValueDomain::congruent(-6, 6, 4, 2);
    let res = num.eval_div(div);
    assert!(res.contains(-6));
    assert!(res.contains(6));
    assert_ne!(res.hi, 2);
    assert_ne!(res.lo, -2);
}

#[test]
fn eval_cmp_unsigned_out_of_carrier_sound() {
    let above_u64 = ValueDomain::range(1i128 << 64, (1i128 << 64) + 1);
    let small = ValueDomain::range(5, 10);
    let res_a = above_u64.eval_cmp(CmpKind::Ult, small);
    assert_eq!(res_a, ValueDomain::range(0, 1));
    assert_ne!(res_a.is_const(), Some(0));

    let below_i64 = ValueDomain::range(-(1i128 << 64), -(1i128 << 64) + 1);
    let res_b = small.eval_cmp(CmpKind::Ult, below_i64);
    assert_eq!(res_b, ValueDomain::range(0, 1));
    assert_ne!(res_b.is_const(), Some(1));
}

#[test]
fn refine_sub_cmp_dbm_u8_wrap_does_not_mark_bottom() {
    let mut f = Function::new("u8_sub_wrap_guard");
    let root = f.root_region;
    let x = f.add_param("x", ElemTy::U8, ElemTy::U8.natural_domain());
    let y = f.add_param("y", ElemTy::U8, ElemTy::U8.natural_domain());
    let sub = f.push_node(root, ElemTy::U8, Op::Sub(x, y));
    let c200 = f.push_node(root, ElemTy::U8, Op::ConstInt(200));
    let cmp_gt = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Gt, sub, c200));

    let mut st = ReducedState::top();
    st.meet_domain(x, ValueDomain::range(0, 10));
    st.meet_domain(y, ValueDomain::range(20, 30));
    st.meet_domain(sub, ElemTy::U8.natural_domain());
    st.meet_domain(c200, ValueDomain::exact(200));

    f.refine_pred_state(&mut st, cmp_gt, true);
    assert!(!st.is_bottom());
    assert_eq!(st.dbm.diff_bound(y, x), Some(30));
    assert_ne!(st.dbm.diff_bound(y, x), Some(-201));
}

#[test]
fn reduced_state_packed_dbm_scales_to_256_vars_sub_5ms() {
    let t0 = Instant::now();
    let mut state = ReducedState::top();
    for cluster in 0..64usize {
        let base = cluster * 4;
        let (v_base, v_idx, v_limit, v_end) = (base, base + 1, base + 2, base + 3);
        state.meet_domain(v_idx, ValueDomain::range(0, i128::from(i64::MAX / 2)));
        state.meet_domain(v_end, ValueDomain::range(1, 4096));
        assert!(state.dbm.add_diff(v_base, v_idx, 0));
        assert!(state.dbm.add_diff(v_idx, v_limit, -1));
        assert!(state.dbm.add_diff(v_limit, v_end, 0));
    }
    state.reduce();
    let elapsed = t0.elapsed();

    assert!(!state.is_bottom());
    assert_eq!(state.dbm.pack_count(), 64);
    assert_eq!(state.dbm.max_pack_size(), 4);
    assert_eq!(state.dbm.tracked_vars().len(), 256);
    for cluster in 0..64usize {
        let base = cluster * 4;
        assert!(state.dbm.discharge_oob(base + 1, 1, base + 3));
        assert!(!state.dbm.discharge_oob(base + 1, 2, base + 3));
    }
    assert!(
        elapsed < Duration::from_millis(5),
        "256-var ReducedState::reduce exceeded 5 ms: {elapsed:?}"
    );
}

#[test]
fn theta_widen_preserves_relational_oob_across_unary_to_binary_pack_promotion() {
    let (idx, len): (NodeId, NodeId) = (1, 2);
    let mut h0 = ReducedState::top();
    h0.meet_domain(idx, ValueDomain::exact(0));
    h0.meet_domain(len, ValueDomain::range(1, i128::from(i64::MAX)));
    assert_eq!(h0.dbm.pack_count(), 2);

    let mut h_next = ReducedState::top();
    h_next.meet_domain(idx, ValueDomain::range(0, 1));
    h_next.meet_domain(len, ValueDomain::range(1, i128::from(i64::MAX)));
    h_next.refine_cmp(CmpKind::Lt, idx, len, true);
    assert_eq!(h_next.dbm.pack_count(), 1);

    let mut widened = h0.widen(&h_next);
    widened.reduce();
    assert_eq!(widened.dbm.diff_bound(idx, len), Some(-1));
    assert!(widened.dbm.discharge_oob(idx, 1, len));
    assert_eq!(widened.domain(idx).hi, i128::from(i64::MAX) - 1);
    assert_eq!(
        eval_dbm_cmp(&widened.dbm, CmpKind::Lt, idx, len),
        Some(true)
    );
    assert_ne!(widened.domain(idx).hi, i128::from(i64::MAX));
}

#[test]
fn packed_dbm_matches_sparse_dbm_oracle_on_track_join_widen_narrow() {
    let (a, b, c): (NodeId, NodeId, NodeId) = (10, 20, 30);

    let mut sparse_a = SparseDbm::top();
    let mut packed_a = PackedDbm::top();
    assert!(sparse_a.track(a).is_some() && packed_a.track(a).is_some());
    assert!(sparse_a.add_lower(a, 0) && packed_a.add_lower(a, 0));
    assert!(sparse_a.add_constraint(a, b, 3) && packed_a.add_constraint(a, b, 3));
    assert!(sparse_a.add_constraint(b, c, 4) && packed_a.add_constraint(b, c, 4));
    assert_eq!(packed_a.diff_bound(a, c), sparse_a.diff_bound(a, c));
    assert_eq!(packed_a.tracked_vars(), sparse_a.tracked_vars());

    let mut sparse_b = SparseDbm::top();
    let mut packed_b = PackedDbm::top();
    assert!(sparse_b.add_lower(a, 0) && packed_b.add_lower(a, 0));
    assert!(sparse_b.add_constraint(a, b, 5) && packed_b.add_constraint(a, b, 5));
    assert!(sparse_b.add_constraint(b, c, 4) && packed_b.add_constraint(b, c, 4));

    let s_join = sparse_a.join(&sparse_b);
    let p_join = packed_a.join(&packed_b);
    assert_eq!(p_join.diff_bound(a, b), s_join.diff_bound(a, b));
    assert_eq!(p_join.diff_bound(a, c), s_join.diff_bound(a, c));

    let s_widen = sparse_a.widen(&s_join);
    let p_widen = packed_a.widen(&p_join);
    assert_eq!(p_widen.diff_bound(a, b), s_widen.diff_bound(a, b));
    assert_eq!(p_widen.diff_bound(b, c), s_widen.diff_bound(b, c));
    assert_ne!(p_widen.diff_bound(a, b), packed_a.diff_bound(a, b));

    let s_narrow = s_widen.narrow(&s_join);
    let p_narrow = p_widen.narrow(&p_join);
    assert_eq!(p_narrow.diff_bound(a, b), s_narrow.diff_bound(a, b));
    assert_eq!(p_narrow.diff_bound(b, c), s_narrow.diff_bound(b, c));
}

#[test]
fn packed_dbm_prune_vars_preserves_transitive_bounds_and_scales_1000_vars_sub_5ms() {
    let mut dbm = PackedDbm::top();
    let (v0, v1, v2, v3): (NodeId, NodeId, NodeId, NodeId) = (100, 101, 102, 103);
    assert!(dbm.add_diff(v0, v1, 2));
    assert!(dbm.add_diff(v1, v2, 3));
    assert!(dbm.add_diff(v3, v3, 0));
    assert!(dbm.add_lower(v3, 7));
    assert_eq!(dbm.pack_count(), 2);

    let keep: BTreeSet<NodeId> = [v0, v2].into_iter().collect();
    dbm.prune_vars(&keep);
    assert_eq!(dbm.pack_count(), 1);
    assert_eq!(dbm.diff_bound(v0, v2), Some(5));
    assert_eq!(dbm.tracked_vars(), vec![v0, v2]);
    assert!(dbm.diff_bound(v0, v1).is_none());

    let mut big = PackedDbm::top();
    let mut keep_big = BTreeSet::new();
    for cluster in 0..250usize {
        let base = (cluster * 4) as NodeId;
        assert!(big.add_diff(base, base + 1, 1));
        assert!(big.add_diff(base + 1, base + 2, 2));
        assert!(big.add_diff(base + 2, base + 3, 3));
        if cluster < 25 {
            keep_big.insert(base);
            keep_big.insert(base + 3);
        }
    }
    assert_eq!(big.tracked_vars().len(), 1000);
    assert_eq!(big.pack_count(), 250);

    let t0 = Instant::now();
    big.prune_vars(&keep_big);
    let elapsed = t0.elapsed();

    assert_eq!(big.pack_count(), 25);
    assert_eq!(big.tracked_vars().len(), 50);
    assert_eq!(big.diff_bound(0, 3), Some(6));
    assert!(
        elapsed < Duration::from_millis(5),
        "1000-var PackedDbm::prune_vars exceeded 5 ms: {elapsed:?}"
    );
}

#[test]
fn same_pack_queries_and_unary_entailed_add_diff_non_merge() {
    let (u, v, w): (NodeId, NodeId, NodeId) = (10, 11, 12);
    let mut dbm = PackedDbm::top();
    assert!(dbm.add_lower(u, 0) && dbm.add_upper(u, 10));
    assert!(dbm.add_lower(v, 3) && dbm.add_upper(v, 20));
    assert!(dbm.add_diff(v, w, 2));
    assert_eq!(dbm.pack_count(), 2);

    assert_eq!(dbm.same_pack_vars(v), vec![v, w]);
    assert_eq!(dbm.same_pack_vars(u), vec![u]);
    assert_eq!(dbm.same_pack_diff_bound(v, w), Some(2));
    assert_eq!(dbm.same_pack_diff_bound(u, v), None);
    assert_eq!(dbm.diff_bound(u, v), Some(7));
    assert_ne!(dbm.same_pack_diff_bound(u, v), dbm.diff_bound(u, v));

    assert!(dbm.add_diff(u, v, 7));
    assert!(dbm.add_diff(u, v, 10));
    assert_eq!(dbm.pack_count(), 2);
    assert_eq!(dbm.same_pack_diff_bound(u, v), None);

    let mut tight = dbm.clone();
    assert!(tight.add_diff(u, v, 6));
    assert_eq!(tight.pack_count(), 1);
    assert_eq!(tight.same_pack_diff_bound(u, v), Some(6));
    let mut tight_vars = tight.same_pack_vars(u).to_vec();
    tight_vars.sort_unstable();
    assert_eq!(tight_vars, vec![u, v, w]);
    assert_ne!(tight.pack_count(), dbm.pack_count());
    assert_ne!(
        tight.same_pack_diff_bound(u, v),
        dbm.same_pack_diff_bound(u, v)
    );
}

fn u64_pair_state(
    a: NodeId,
    b: NodeId,
    lo_a: i128,
    hi_a: i128,
    lo_b: i128,
    hi_b: i128,
) -> ReducedState {
    let mut state = ReducedState::top();
    state.meet_domain(a, ValueDomain::range(lo_a, hi_a));
    state.meet_domain(b, ValueDomain::range(lo_b, hi_b));
    state
}

#[test]
fn refine_cmp_ugt_uge_on_u64_records_exact_dbm_bounds() {
    let (a, b): (NodeId, NodeId) = (1, 2);
    let mut st_gt = u64_pair_state(a, b, 0, TOP_HI, 0, TOP_HI);
    st_gt.refine_cmp(CmpKind::Ugt, a, b, true);
    assert!(!st_gt.is_bottom());
    assert_eq!(st_gt.dbm.diff_bound(b, a), Some(-1));
    assert_eq!(st_gt.domain(a).lo, 1);
    assert_eq!(st_gt.domain(b).hi, TOP_HI - 1);
    assert_eq!(eval_dbm_cmp(&st_gt.dbm, CmpKind::Ugt, a, b), Some(true));
    assert_eq!(eval_dbm_cmp(&st_gt.dbm, CmpKind::Ult, b, a), Some(true));

    let mut st_ge = u64_pair_state(a, b, 0, TOP_HI, 0, TOP_HI);
    st_ge.refine_cmp(CmpKind::Uge, a, b, true);
    assert!(!st_ge.is_bottom());
    assert_eq!(st_ge.dbm.diff_bound(b, a), Some(0));
    assert_eq!(st_ge.domain(a), ValueDomain::range(0, TOP_HI));
    assert_eq!(st_ge.domain(b), ValueDomain::range(0, TOP_HI));
    assert_eq!(eval_dbm_cmp(&st_ge.dbm, CmpKind::Uge, a, b), Some(true));
    assert_eq!(eval_dbm_cmp(&st_ge.dbm, CmpKind::Ule, b, a), Some(true));

    let mut st_not_lt = u64_pair_state(a, b, 0, TOP_HI, 0, TOP_HI);
    st_not_lt.refine_cmp(CmpKind::Ult, a, b, false);
    assert_eq!(st_not_lt.dbm.diff_bound(b, a), Some(0));

    let mut st_not_le = u64_pair_state(a, b, 0, TOP_HI, 0, TOP_HI);
    st_not_le.refine_cmp(CmpKind::Ule, a, b, false);
    assert_eq!(st_not_le.dbm.diff_bound(b, a), Some(-1));

    let mut st_const_gt = u64_pair_state(a, b, 10, 10, i128::from(i64::MIN), i128::from(i64::MAX));
    st_const_gt.refine_cmp(CmpKind::Ugt, a, b, true);
    assert!(!st_const_gt.is_bottom());
    assert_eq!(st_const_gt.domain(b), ValueDomain::range(0, 9));
    assert_eq!(st_const_gt.dbm.diff_bound(b, a), Some(-1));
}

#[test]
fn refine_cmp_ugt_splitmix64_counterfactual_sensitivity() {
    let (a, b): (NodeId, NodeId) = (3, 4);
    let mut rng1 = 0x1122_3344_5566_7788u64;
    let mut rng2 = 0x99aa_bbcc_ddee_ff01u64;

    for _ in 0..16 {
        let hi_1 = i128::from(i64::MAX) + 1 + i128::from(splitmix64(&mut rng1) >> 1);
        let hi_2 = i128::from(i64::MAX) + 1 + i128::from(splitmix64(&mut rng2) >> 1);
        assert_ne!(hi_1, hi_2);

        let mut s1 = u64_pair_state(a, b, 0, hi_1, 0, hi_1);
        s1.refine_cmp(CmpKind::Ugt, a, b, true);
        let mut s2 = u64_pair_state(a, b, 0, hi_2, 0, hi_2);
        s2.refine_cmp(CmpKind::Ugt, a, b, true);

        assert_eq!(s1.dbm.diff_bound(b, a), Some(-1));
        assert_eq!(s2.dbm.diff_bound(b, a), Some(-1));

        let d1 = eval_op_domain(&Op::Sub(a, b), ElemTy::U64, &s1, &[]);
        let d2 = eval_op_domain(&Op::Sub(a, b), ElemTy::U64, &s2, &[]);
        assert_eq!((d1.lo, d2.lo), (1, 1));
        assert_eq!((d1.hi, d2.hi), (hi_1, hi_2));
        assert_ne!(d1, d2);
    }
}

#[test]
fn refine_cmp_ugt_negative_knockouts() {
    let (a, b): (NodeId, NodeId) = (1, 2);

    let mut st_false = u64_pair_state(a, b, 0, TOP_HI, 0, TOP_HI);
    st_false.refine_cmp(CmpKind::Ugt, a, b, false);
    assert!(!st_false.dbm.diff_bound(b, a).is_some_and(|c| c <= 0));
    assert_eq!(st_false.dbm.diff_bound(a, b), Some(0));

    let mut st_rev = u64_pair_state(a, b, 0, TOP_HI, 0, TOP_HI);
    st_rev.refine_cmp(CmpKind::Ugt, b, a, true);
    assert!(!st_rev.dbm.diff_bound(b, a).is_some_and(|c| c <= 0));
    assert_eq!(st_rev.dbm.diff_bound(a, b), Some(-1));

    let mut st_mixed = u64_pair_state(a, b, i128::from(i64::MIN), i128::from(i64::MAX), 0, TOP_HI);
    st_mixed.refine_cmp(CmpKind::Ugt, a, b, true);
    assert_eq!(st_mixed.dbm.same_pack_diff_bound(b, a), None);
    assert!(!st_mixed.dbm.diff_bound(b, a).is_some_and(|c| c <= 0));
}

#[test]
fn eval_missing_buf_data_fails_closed_fault_oob_zero_panics() {
    use zero::ir::{BufAccess, BufDecl, DangerSignal, Function};

    let make_buf_decl = || BufDecl {
        id: 0,
        name: "b0".to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty: ElemTy::I64,
        lanes: 1,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    };

    // 1. Op::SliceLen against empty buf_data
    let mut f_len = Function::new("oob_slice_len");
    f_len.add_buf(make_buf_decl());
    let len_node = f_len.push_node(f_len.root_region, ElemTy::I64, Op::SliceLen(0));
    f_len.regions[f_len.root_region].results.push(len_node);
    f_len.return_tys.push(ElemTy::I64);
    assert!(matches!(
        f_len.eval(&[], &mut []),
        Err(DangerSignal::FaultOob { buf: 0, .. })
    ));

    // 2. Op::Load against empty buf_data
    let mut f_load = Function::new("oob_load");
    f_load.add_buf(make_buf_decl());
    let mem0 = f_load.push_node(f_load.root_region, ElemTy::MemToken, Op::MemInit);
    let idx0 = f_load.push_node(f_load.root_region, ElemTy::I64, Op::ConstInt(0));
    let load0 = f_load.push_node(
        f_load.root_region,
        ElemTy::I64,
        Op::Load {
            buf: 0,
            idx: idx0,
            mem: mem0,
        },
    );
    f_load.regions[f_load.root_region].results.push(load0);
    f_load.return_tys.push(ElemTy::I64);
    assert!(matches!(
        f_load.eval(&[], &mut []),
        Err(DangerSignal::FaultOob { buf: 0, .. })
    ));

    // 3. Op::Store against empty buf_data
    let mut f_store = Function::new("oob_store");
    f_store.add_buf(make_buf_decl());
    let mem1 = f_store.push_node(f_store.root_region, ElemTy::MemToken, Op::MemInit);
    let idx1 = f_store.push_node(f_store.root_region, ElemTy::I64, Op::ConstInt(0));
    let val1 = f_store.push_node(f_store.root_region, ElemTy::I64, Op::ConstInt(42));
    let _store1 = f_store.push_node(
        f_store.root_region,
        ElemTy::MemToken,
        Op::Store {
            buf: 0,
            idx: idx1,
            val: val1,
            mem: mem1,
        },
    );
    f_store.regions[f_store.root_region].results.push(val1);
    f_store.return_tys.push(ElemTy::I64);
    assert!(matches!(
        f_store.eval(&[], &mut []),
        Err(DangerSignal::FaultOob { buf: 0, .. })
    ));
}

fn make_call_graph_fn(name: &str, callees: &[&str], extra_tags: &[u16]) -> Function {
    let mut f = Function::new(name);
    let r = f.root_region;
    let mut mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    for &callee in callees {
        mem = f.push_node(
            r,
            ElemTy::MemToken,
            Op::HostEffect {
                mem,
                op_tag: fnv1a_u16(callee),
                args: Vec::new(),
            },
        );
    }
    for &op_tag in extra_tags {
        mem = f.push_node(
            r,
            ElemTy::MemToken,
            Op::HostEffect {
                mem,
                op_tag,
                args: Vec::new(),
            },
        );
    }
    let zero = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    f.regions[r].results.push(zero);
    f.return_tys.push(ElemTy::I64);
    let _ = mem;
    f
}

#[test]
fn closed_loop_tarjan_scc_bottom_up_and_cycle_fail_closed() {
    let entry = make_call_graph_fn("entry", &["mid_b", "mid_a"], &[]);
    let mid_a = make_call_graph_fn("mid_a", &["leaf"], &[]);
    let leaf = make_call_graph_fn(
        "pkg::leaf",
        &[],
        &[MIR_OPAQUE_TOP_SCALAR, MIR_UNSAFE_OBLIGATION, MIR_DROP],
    );
    let mid_b = make_call_graph_fn("mid_b", &["leaf"], &[]);
    let acyclic = RvsdgModule {
        name: "acyclic".to_owned(),
        functions: vec![entry, mid_a, leaf, mid_b],
        entry: 0,
    };
    let order = compute_bottom_up_scc_order(&acyclic);
    assert_eq!(
        order,
        vec![
            SccGroup {
                func_ids: vec![2],
                is_recursive: false,
            },
            SccGroup {
                func_ids: vec![1],
                is_recursive: false,
            },
            SccGroup {
                func_ids: vec![3],
                is_recursive: false,
            },
            SccGroup {
                func_ids: vec![0],
                is_recursive: false,
            },
        ]
    );
    let edges = extract_module_call_edges(&acyclic);
    assert!(edges[2].is_empty());

    let cyc_top = make_call_graph_fn("top", &["cyc_b"], &[]);
    let cyc_a = make_call_graph_fn("cyc_a", &["cyc_b", "leaf"], &[]);
    let cyc_b = make_call_graph_fn("cyc_b", &["cyc_a"], &[]);
    let self_rec = make_call_graph_fn("self_rec", &["self_rec"], &[]);
    let cyc_leaf = make_call_graph_fn("leaf", &[], &[]);
    let cyclic = RvsdgModule {
        name: "cyclic".to_owned(),
        functions: vec![cyc_top, cyc_a, cyc_b, self_rec, cyc_leaf],
        entry: 0,
    };
    let cyc_order = compute_bottom_up_scc_order(&cyclic);
    let pos_of = |fid: usize| {
        cyc_order
            .iter()
            .position(|g| g.func_ids.contains(&fid))
            .expect("func present")
    };
    assert!(pos_of(4) < pos_of(1));
    assert!(pos_of(1) == pos_of(2));
    assert!(pos_of(2) < pos_of(0));
    assert!(cyc_order[pos_of(1)].is_recursive);
    assert_eq!(cyc_order[pos_of(1)].func_ids, vec![1, 2]);
    assert!(cyc_order[pos_of(3)].is_recursive);
    assert!(!cyc_order[pos_of(0)].is_recursive);
    assert!(!cyc_order[pos_of(4)].is_recursive);

    let summary = CalleeSummary::conservative_cycle();
    assert!(summary.is_conservative_cycle());
    assert_eq!(summary.clobbered_gprs, u16::MAX);
    assert_eq!(summary.clobbered_vecs, u16::MAX);
    assert_eq!(summary.encoded_bytes, 0);
    assert!(!summary.leaf_pure);
    assert!(summary.verified_preconds.is_empty());

    let mut broken = cyclic;
    broken.functions[2] = make_call_graph_fn("cyc_b", &[], &[]);
    let broken_order = compute_bottom_up_scc_order(&broken);
    assert_ne!(broken_order, cyc_order);
    assert!(!broken_order.iter().any(|g| g.func_ids.len() > 1));
}

#[test]
fn closed_loop_l1i_budget_permutation_invariance_and_weight_counterfactual() {
    assert_eq!(MODULE_MULTI_VERSION_L1I_CAP_BYTES, 8_192);
    let reqs = vec![
        (4usize, 500u32, 3_072usize),
        (1usize, 500u32, 3_072usize),
        (2usize, 900u32, 4_096usize),
        (3usize, 400u32, 2_048usize),
        (5usize, 300u32, 1_024usize),
        (6usize, 200u32, 256usize),
    ];
    let baseline = allocate_l1i_mv_budgets(&reqs, MODULE_MULTI_VERSION_L1I_CAP_BYTES);
    let total: usize = baseline.iter().map(|&(_, b)| b).sum();
    assert!(total <= MODULE_MULTI_VERSION_L1I_CAP_BYTES);
    assert_eq!(
        baseline,
        vec![(1, 3_072), (2, 4_096), (3, 0), (4, 0), (5, 1_024), (6, 0)]
    );

    let mut seed = 0x517C_C1B7_2722_0A95u64;
    for _ in 0..24 {
        let mut shuffled = reqs.clone();
        for i in (1..shuffled.len()).rev() {
            let j = (splitmix64(&mut seed) as usize) % (i + 1);
            shuffled.swap(i, j);
        }
        assert_eq!(
            allocate_l1i_mv_budgets(&shuffled, MODULE_MULTI_VERSION_L1I_CAP_BYTES),
            baseline
        );
    }

    let mut boosted = reqs;
    boosted[3].1 = 1_200;
    let after = allocate_l1i_mv_budgets(&boosted, MODULE_MULTI_VERSION_L1I_CAP_BYTES);
    assert_ne!(after, baseline);
    assert_eq!(after.iter().find(|&&(k, _)| k == 3), Some(&(3, 2_048)));
    assert!(after.iter().map(|&(_, b)| b).sum::<usize>() <= MODULE_MULTI_VERSION_L1I_CAP_BYTES);
}

#[test]
fn closed_loop_compiled_plan_rank_arrow_iia_and_pareto_laws() {
    let base = CompiledPlanRank {
        has_hot_spill: false,
        spills: 0,
        expected_mc_zipf: 120_000,
        worst_bucket_mc: 400,
        uop_window_crossings: 2,
        encoded_bytes: 256,
        peak_vecs: 4,
        peak_gprs: 6,
        canonical_op_digest: 10,
    };
    let slower = CompiledPlanRank {
        expected_mc_zipf: 140_000,
        ..base
    };
    assert!(base.pareto_dominates(&slower));
    assert!(!slower.pareto_dominates(&base));
    assert!(base < slower);

    let tie_other = CompiledPlanRank {
        canonical_op_digest: 99,
        ..base
    };
    assert!(!base.pareto_dominates(&tie_other));
    assert!(!tie_other.pareto_dominates(&base));
    assert!(base < tie_other);

    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..32 {
        let a = CompiledPlanRank {
            has_hot_spill: false,
            spills: (splitmix64(&mut seed) % 2) as usize,
            expected_mc_zipf: 50_000 + (splitmix64(&mut seed) % 50_000),
            worst_bucket_mc: 100 + (splitmix64(&mut seed) % 200),
            uop_window_crossings: (splitmix64(&mut seed) % 8) as u16,
            encoded_bytes: 128 + (splitmix64(&mut seed) % 256) as usize,
            peak_vecs: 2 + (splitmix64(&mut seed) % 6) as u8,
            peak_gprs: 3 + (splitmix64(&mut seed) % 6) as u8,
            canonical_op_digest: splitmix64(&mut seed),
        };
        let b = CompiledPlanRank {
            expected_mc_zipf: a.expected_mc_zipf + 1 + (splitmix64(&mut seed) % 10_000),
            canonical_op_digest: splitmix64(&mut seed),
            ..a
        };
        let d_dom = CompiledPlanRank {
            has_hot_spill: true,
            spills: b.spills + 1,
            expected_mc_zipf: b.expected_mc_zipf + 50_000,
            worst_bucket_mc: b.worst_bucket_mc + 100,
            uop_window_crossings: b.uop_window_crossings + 4,
            encoded_bytes: b.encoded_bytes + 64,
            peak_vecs: b.peak_vecs + 1,
            peak_gprs: b.peak_gprs + 1,
            canonical_op_digest: 0,
        };
        assert!(a.pareto_dominates(&d_dom));
        let pair_min = [a, b].into_iter().min().expect("non-empty");
        assert_eq!(pair_min, a);
        assert_eq!([a, b, d_dom].into_iter().min(), Some(pair_min));
        assert_eq!([d_dom, b, a].into_iter().min(), Some(pair_min));
    }

    assert_eq!(LoopSelectorId::ALL.len(), 7);
    assert_eq!(IrVariantId::ALL.len(), 5);
    assert_eq!(LoopSelectorId::ThetaSimdLoop.to_string(), "theta_simd_loop");
    assert_eq!(IrVariantId::BatchLifted.to_string(), "batch_lifted");
}

#[test]
fn closed_loop_counter_profile_and_context_validation_knockout() {
    assert_eq!(ZIPF_TRIP_WEIGHT_SUM, 1_000);
    let ctx = SccCallContext::default_zipf();
    assert_eq!(ctx.trip_dist, DEFAULT_ZIPF_TRIP_DIST);
    assert_eq!(ctx.remaining_l1i_mv_bytes, 8_192);
    assert!(ctx.validate().is_ok());

    let prof = DeterministicCounterProfile::default_zipf();
    assert!(prof.validate().is_ok());
    assert_eq!(prof.to_trip_dist(), DEFAULT_ZIPF_TRIP_DIST);

    let under = [(4, 250), (24, 250), (96, 200), (512, 175), (4096, 124)];
    let over = [(4, 250), (24, 250), (96, 200), (512, 175), (4096, 126)];
    let zero_trip = [(0, 250), (24, 250), (96, 200), (512, 175), (4096, 125)];
    let u16_wrap = [(4, 65535), (24, 1001), (96, 0), (512, 0), (4096, 0)];
    assert!(DeterministicCounterProfile::new(under, 10, 1).is_err());
    assert!(DeterministicCounterProfile::new(over, 10, 1).is_err());
    assert!(DeterministicCounterProfile::new(zero_trip, 10, 1).is_err());
    assert!(DeterministicCounterProfile::new(u16_wrap, 10, 1).is_err());

    let mut ctx_b = ctx.clone();
    ctx_b.caller_loop_depth = 1;
    assert_ne!(ctx.deterministic_hash(), ctx_b.deterministic_hash());

    let f1 = make_call_graph_fn("k", &["helper_a"], &[]);
    let f1_eq = make_call_graph_fn("k", &["helper_a"], &[]);
    let f2 = make_call_graph_fn("k", &["helper_b"], &[]);
    assert_eq!(
        function_structural_hash(&f1),
        function_structural_hash(&f1_eq)
    );
    assert_ne!(function_structural_hash(&f1), function_structural_hash(&f2));

    let flags = zero::ir::DANGER_OVERLAP
        | zero::ir::DANGER_SPILL
        | zero::ir::DANGER_CALLER_LOOP
        | zero::ir::DANGER_REGIME1_FAIL;
    assert_eq!(flags, 15);
    let receipt = zero::ir::CompiledPathReceipt {
        func_hash: function_structural_hash(&f1),
        ctx_hash: ctx.deterministic_hash(),
        winning_ir_variant: IrVariantId::Direct,
        winning_selector: Some(LoopSelectorId::MonoidAvx2),
        candidates_evaluated: 1,
        tcb_ok: true,
        hot_spills: 0,
        b_inner: 0,
        encoded_bytes: 128,
        est_mc: 12_000,
    };
    assert!(receipt.tcb_ok);
    assert_eq!(receipt.hot_spills, 0);
}

#[test]
fn v040_u64_cmp_eq_ne_carrier_soundness_and_counterfactual_laws() {
    let mut f = Function::new("u64_cmp_precision");
    let d_nz = f.add_param("d_nz", ElemTy::U64, ValueDomain::range(1, u64::MAX as i128));
    let d_top = f.add_param("d_top", ElemTy::U64, ElemTy::U64.natural_domain());
    let root = f.root_region;
    let z = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let umax_n = f.push_node(root, ElemTy::U64, Op::ConstInt(-1));
    let mix_n = f.add_param("mix", ElemTy::I64, ValueDomain::range(-5, 5));
    let hi_n = f.add_param("hi", ElemTy::U64, ValueDomain::range(10, 20));
    let neg_n = f.add_param("neg", ElemTy::I64, ValueDomain::range(-5, -1));
    let uhi_n = f.add_param(
        "uhi",
        ElemTy::U64,
        ValueDomain::range((u64::MAX - 4) as i128, u64::MAX as i128),
    );
    let high_half = f.add_param(
        "high_half",
        ElemTy::U64,
        ValueDomain::range(i64::MAX as i128 + 1, u64::MAX as i128),
    );

    let mut st = ReducedState::top();
    for (nid, dom) in [
        (d_nz, ValueDomain::range(1, u64::MAX as i128)),
        (d_top, ElemTy::U64.natural_domain()),
        (z, ValueDomain::exact(0)),
        (umax_n, ValueDomain::exact(u64::MAX as i128)),
        (mix_n, ValueDomain::range(-5, 5)),
        (hi_n, ValueDomain::range(10, 20)),
        (neg_n, ValueDomain::range(-5, -1)),
        (
            uhi_n,
            ValueDomain::range((u64::MAX - 4) as i128, u64::MAX as i128),
        ),
        (
            high_half,
            ValueDomain::range(i64::MAX as i128 + 1, u64::MAX as i128),
        ),
    ] {
        st.meet_domain(nid, dom);
    }

    let eval_c = |k: CmpKind, a: NodeId, b: NodeId, state: &ReducedState| {
        eval_op_domain(&Op::Cmp(k, a, b), ElemTy::Bool, state, &[])
    };

    // d in [1, u64::MAX] vs 0: exact Eq=false, Ne=true, Ugt/Uge=true, Ult/Ule=false.
    assert_eq!(eval_c(CmpKind::Eq, d_nz, z, &st), ValueDomain::exact(0));
    assert_eq!(eval_c(CmpKind::Eq, z, d_nz, &st), ValueDomain::exact(0));
    assert_eq!(eval_c(CmpKind::Ne, d_nz, z, &st), ValueDomain::exact(1));
    assert_eq!(eval_c(CmpKind::Ne, z, d_nz, &st), ValueDomain::exact(1));
    assert_eq!(eval_c(CmpKind::Ugt, d_nz, z, &st), ValueDomain::exact(1));
    assert_eq!(eval_c(CmpKind::Uge, d_nz, z, &st), ValueDomain::exact(1));
    assert_eq!(eval_c(CmpKind::Ult, d_nz, z, &st), ValueDomain::exact(0));
    assert_eq!(eval_c(CmpKind::Ule, d_nz, z, &st), ValueDomain::exact(0));
    // Signed Lt/Gt on [1, u64::MAX] vs 0 must stay [0, 1] because u64::MAX as i64 == -1 < 0.
    assert_eq!(eval_c(CmpKind::Lt, d_nz, z, &st), ValueDomain::range(0, 1));
    assert_eq!(eval_c(CmpKind::Gt, d_nz, z, &st), ValueDomain::range(0, 1));

    // Counterfactual: d in [0, u64::MAX] must remain unknown [0, 1] for Eq/Ne/Ugt/Ule,
    // and d == 0 must evaluate to exact true (1) for Eq and false (0) for Ne.
    assert_eq!(eval_c(CmpKind::Eq, d_top, z, &st), ValueDomain::range(0, 1));
    assert_eq!(eval_c(CmpKind::Ne, d_top, z, &st), ValueDomain::range(0, 1));
    assert_eq!(
        eval_c(CmpKind::Ugt, d_top, z, &st),
        ValueDomain::range(0, 1)
    );
    assert_eq!(
        eval_c(CmpKind::Ule, d_top, z, &st),
        ValueDomain::range(0, 1)
    );
    assert_ne!(
        eval_c(CmpKind::Eq, d_nz, z, &st),
        eval_c(CmpKind::Eq, d_top, z, &st)
    );
    assert_ne!(
        eval_c(CmpKind::Ne, d_nz, z, &st),
        eval_c(CmpKind::Ne, d_top, z, &st)
    );
    assert_eq!(eval_c(CmpKind::Eq, z, z, &st), ValueDomain::exact(1));
    assert_eq!(eval_c(CmpKind::Ne, z, z, &st), ValueDomain::exact(0));

    // Signed/unsigned cross-carrier soundness checks.
    assert_eq!(eval_c(CmpKind::Eq, mix_n, hi_n, &st), ValueDomain::exact(0));
    assert_eq!(eval_c(CmpKind::Ne, mix_n, hi_n, &st), ValueDomain::exact(1));
    let neg1 = f.push_node(root, ElemTy::I64, Op::ConstInt(-1));
    st.meet_domain(neg1, ValueDomain::exact(-1));
    assert_eq!(
        eval_c(CmpKind::Eq, neg1, umax_n, &st),
        ValueDomain::exact(1)
    );
    assert_eq!(
        eval_c(CmpKind::Eq, neg_n, uhi_n, &st),
        ValueDomain::range(0, 1)
    );
    assert_eq!(
        eval_c(CmpKind::Ugt, neg_n, hi_n, &st),
        ValueDomain::exact(1)
    );
    assert_eq!(
        eval_c(CmpKind::Ult, neg_n, hi_n, &st),
        ValueDomain::exact(0)
    );
    assert_eq!(eval_c(CmpKind::Eq, neg_n, hi_n, &st), ValueDomain::exact(0));
    assert_eq!(
        eval_c(CmpKind::Lt, high_half, z, &st),
        ValueDomain::exact(1)
    );
    assert_eq!(
        eval_c(CmpKind::Ge, high_half, z, &st),
        ValueDomain::exact(0)
    );
    assert_eq!(
        eval_c(CmpKind::Ugt, high_half, z, &st),
        ValueDomain::exact(1)
    );
    assert_eq!(
        eval_c(CmpKind::Eq, high_half, z, &st),
        ValueDomain::exact(0)
    );

    // Symmetric refine_cmp on `0 != d_top` and `d_nz == 0`.
    let mut st_sym = st.clone();
    st_sym.refine_cmp(CmpKind::Ne, z, d_top, true);
    assert_eq!(
        st_sym.domain(d_top),
        ValueDomain::range(1, u64::MAX as i128)
    );
    assert_ne!(st_sym.domain(d_top), st.domain(d_top));

    let mut st_unsat = st.clone();
    st_unsat.refine_cmp(CmpKind::Eq, d_nz, z, true);
    assert!(st_unsat.is_bottom());

    // SplitMix64 differential soundness across all 10 CmpKinds.
    let all_kinds = [
        CmpKind::Eq,
        CmpKind::Ne,
        CmpKind::Lt,
        CmpKind::Le,
        CmpKind::Gt,
        CmpKind::Ge,
        CmpKind::Ult,
        CmpKind::Ule,
        CmpKind::Ugt,
        CmpKind::Uge,
    ];
    let mut seed = 0xD1B5_4A32_D192_ED03u64;
    for case in 0..64 {
        let pick = |s: &mut u64, c: usize| -> (i128, i128) {
            let r = splitmix64(s);
            let a = match c % 4 {
                0 => (r % (u64::MAX - 1)) as i128 + 1,
                1 => r as i128,
                2 => (r as i64) as i128,
                _ => -((r % 10_000) as i128),
            };
            let span = (splitmix64(s) % 1_000_000) as i128;
            let hi = (a + span).min(TOP_HI);
            (a.max(TOP_LO), hi.max(a.max(TOP_LO)))
        };
        let (alo, ahi) = pick(&mut seed, case);
        let (blo, bhi) = if case % 3 == 0 {
            (0, 0)
        } else {
            pick(&mut seed, case + 1)
        };
        let mut s_case = ReducedState::top();
        s_case.meet_domain(d_nz, ValueDomain::range(alo, ahi));
        s_case.meet_domain(d_top, ValueDomain::range(blo, bhi));
        let x = if ahi > alo {
            alo + ((splitmix64(&mut seed) as i128) % (ahi - alo + 1))
        } else {
            alo
        };
        let y = if bhi > blo {
            blo + ((splitmix64(&mut seed) as i128) % (bhi - blo + 1))
        } else {
            blo
        };
        for &k in &all_kinds {
            let abs = eval_c(k, d_nz, d_top, &s_case);
            let conc = i128::from(k.eval(x as i64, y as i64));
            assert!(
                abs.contains(conc),
                "unsound {k:?} on [{alo},{ahi}] vs [{blo},{bhi}] sample ({x},{y}): got {abs:?}"
            );
        }
    }
}
