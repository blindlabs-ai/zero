//! `zero-ir`: Canonical single-carrier RVSDG, reduced-product abstract lattice,
//! and binary-structured proof witness types for the `zero` compiler and verifier.

#![forbid(unsafe_code)]

pub mod closed_loop;
pub mod host_effect;
pub mod lattice;
pub mod packed_dbm;
pub mod rvsdg;
pub mod util;
pub mod witness;

pub use closed_loop::*;
pub use host_effect::{
    AuditedHostManifest, EffectClass, LoweredHostOp, MIR_DROP, MIR_OPAQUE_CONST,
    MIR_OPAQUE_CONST_INDEX, MIR_OPAQUE_DEREF, MIR_OPAQUE_DISCRIMINANT, MIR_OPAQUE_DOWNCAST,
    MIR_OPAQUE_ENUM_FIELD, MIR_OPAQUE_FIELD, MIR_OPAQUE_INDEX, MIR_OPAQUE_MISSING_RET,
    MIR_OPAQUE_OPERAND, MIR_OPAQUE_OVERFLOW, MIR_OPAQUE_PTR_META, MIR_OPAQUE_TOP_ADT,
    MIR_OPAQUE_TOP_BORROWED, MIR_OPAQUE_TOP_OPTION, MIR_OPAQUE_TOP_RANGE_CUR,
    MIR_OPAQUE_TOP_RANGE_END, MIR_OPAQUE_TOP_SCALAR, MIR_SHAPE_FOLD, MIR_UNSAFE_OBLIGATION,
    UNLOWERED_PURE_SENTINEL_TAGS, all_ops_safe, classify_host_effect_tag, classify_rvsdg_op,
    count_native_pure, fnv1a_u16, is_unlowered_pure_tag, naive_purity_ratio_90, tcb_credit,
};
pub use lattice::{
    AllocState, ArchProfile, CmpKind, Congruence, DBM_INF, Domain, Interval, MAX_DBM_VARS, NodeId,
    ReducedState, RegionId, ShadowEpoch, SparseDbm, TOP_HI, TOP_LO, ValueDomain, barrett_params,
    eval_dbm_cmp, eval_op_domain, eval_op_domain_with_nodes, wrap_domain_to_ty,
};
pub use packed_dbm::{AliasZone, AliasZoneMap, CommuteVerdict, PackedDbm, can_commute_ops};
pub use rvsdg::{
    AffineEffectGraph, BufAccess, BufDecl, CalleeEffectSummary, EffectAccess, EffectTokenKind,
    ElemTy, Function, HostEffectReplayTable, HostOracle, MemSliceToken, Node, Op, OptHint,
    ParamDecl, RecordedHostEffect, RecordingOracle, Region, RegionKind, RvsdgModule, ShadowMemDiff,
    ZeroStubOracle, effects_commute, node_slice_token, reduce_host_writes,
};
pub use util::{sequentialize_move_pairs, sequentialize_parallel_moves, sha256_bytes, sha256_hex};
pub use witness::{
    AluKind, AxiomId, BinaryFormat, BinaryLayout, BlockLoweringWitness, DangerSignal, EquivWitness,
    MachineInstr, MachineOp, MachineOperand, ObligationKind, ParallelMove, PhysReg, ProofHint,
    ProofTier, RegClass, RegMap, RegMove, RegionInvariant, RewriteRule, RewriteStep, RewriteTrace,
    SafetyObligation, SafetyWitness, SideCondition, TrustBoundary,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crt_meet_sharpens_interval_and_rejects_infeasible() {
        let a = ValueDomain::congruent(0, 100, 4, 2);
        let b = ValueDomain::congruent(0, 100, 6, 4);
        let met = a.try_meet(b).expect("compatible congruences must meet");
        assert_eq!(met.modulus, 12);
        assert_eq!(met.rem, 10);
        assert_eq!(met.lo, 10);
        assert_eq!(met.hi, 94);
        assert_ne!(met.lo, a.lo);
        assert_ne!(met.hi, a.hi);

        let incompat = ValueDomain::congruent(0, 100, 6, 1);
        assert_eq!(a.try_meet(incompat), None);
        assert_ne!(a.try_meet(b), a.try_meet(incompat));
    }

    #[test]
    fn dbm_discharges_relational_bounds_beyond_intervals() {
        let idx: NodeId = 1;
        let len: NodeId = 2;

        let mut non_rel = ReducedState::top();
        non_rel.meet_domain(idx, ValueDomain::range(0, i128::from(i64::MAX / 2)));
        non_rel.meet_domain(len, ValueDomain::range(1, i128::from(i64::MAX / 2)));
        let non_rel_discharged = non_rel.dbm.discharge_oob(idx, 1, len);
        assert!(!non_rel_discharged);

        let mut rel = non_rel.clone();
        rel.refine_cmp(CmpKind::Lt, idx, len, true);
        let rel_discharged = rel.dbm.discharge_oob(idx, 1, len);
        assert!(rel_discharged);
        assert_ne!(rel_discharged, non_rel_discharged);
    }

    #[test]
    fn dbm_triangle_transitivity_and_widening() {
        let (a, b, c): (NodeId, NodeId, NodeId) = (10, 11, 12);
        let mut dbm = SparseDbm::top();
        assert!(dbm.add_constraint(a, b, 3));
        assert!(dbm.add_constraint(b, c, 4));
        assert_eq!(dbm.diff_bound(a, c), Some(7));

        let mut next = SparseDbm::top();
        assert!(next.add_constraint(a, b, 5));
        assert!(next.add_constraint(b, c, 4));
        let wider = dbm.join(&next);
        assert_eq!(wider.diff_bound(a, b), Some(5));

        let widened = dbm.widen(&wider);
        assert_eq!(widened.diff_bound(a, b), None);
        assert_eq!(widened.diff_bound(b, c), Some(4));
        assert_ne!(widened.diff_bound(a, b), dbm.diff_bound(a, b));

        let narrowed = widened.narrow(&wider);
        assert_eq!(narrowed.diff_bound(a, b), Some(5));
        assert_ne!(narrowed.diff_bound(a, b), widened.diff_bound(a, b));

        let mut conflict = dbm.clone();
        assert!(!conflict.add_constraint(c, a, -8));
        assert!(conflict.is_bottom());
    }

    #[test]
    fn shadow_epoch_catches_uaf_double_free_and_uninit() {
        let mut epoch = ShadowEpoch::default();
        let g1 = epoch.alloc(0, 8);
        assert_eq!(g1, 1);
        assert!(!epoch.allocs[&0].is_range_init(0, 0));

        epoch.allocs.get_mut(&0).expect("buf 0").mark_init(0);
        assert!(epoch.allocs[&0].is_range_init(0, 0));
        assert!(!epoch.allocs[&0].is_range_init(0, 1));

        let g2 = epoch.free(0).expect("first free must succeed");
        assert_eq!(g2, 2);
        assert!(!epoch.allocs[&0].alive);
        assert!(epoch.free(0).is_err());
        assert_ne!(g1, g2);
    }

    #[test]
    fn eval_arithmetic_and_signed_unsigned_domain_edges() {
        let a = ValueDomain::range(-16, -4);
        let b = ValueDomain::range(-4, -2);
        let q = a.eval_div(b);
        assert_eq!(q.lo, 1);
        assert_eq!(q.hi, 8);

        let neg = ValueDomain::range(-100, -1);
        let masked = neg.eval_bitand(ValueDomain::exact(255));
        assert_eq!(masked.lo, 0);
        assert_eq!(masked.hi, 255);

        let (m, s) = barrett_params(10, 65_535).expect("barrett params for /10");
        for x in [0i64, 9, 10, 99, 1000, 65_535] {
            let approx = ((i128::from(x) * i128::from(m)) >> u32::from(s)) as i64;
            assert_eq!(approx, x / 10);
        }
    }

    #[test]
    fn rvsdg_theta_loop_sum_and_gamma_branch_eval() {
        let mut f = Function::new("sum_slice_theta");
        let buf_id = f.add_buf(BufDecl {
            id: 0,
            name: "xs".to_owned(),
            access: BufAccess::ReadOnly,
            elem_ty: ElemTy::I64,
            lanes: 0,
            static_len: None,
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: 0,
        });
        f.return_tys = vec![ElemTy::I64];

        let root = f.root_region;
        let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
        let len = f.push_node(root, ElemTy::I64, Op::SliceLen(buf_id));
        let zero = f.push_node(root, ElemTy::I64, Op::ConstInt(0));
        let one = f.push_node(root, ElemTy::I64, Op::ConstInt(1));
        let has_elems = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Lt, zero, len));

        let empty_br = f.new_region(
            root,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 0,
            },
        );
        let empty_zero = f.push_node(empty_br, ElemTy::I64, Op::ConstInt(0));
        f.set_results(empty_br, vec![empty_zero]);

        let loop_br = f.new_region(
            root,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 1,
            },
        );
        let l_mem = f.add_region_arg(loop_br, ElemTy::MemToken, None);
        let l_zero = f.add_region_arg(loop_br, ElemTy::I64, None);
        let l_one = f.add_region_arg(loop_br, ElemTy::I64, None);
        let l_len = f.add_region_arg(loop_br, ElemTy::I64, None);

        let body = f.new_region(loop_br, RegionKind::ThetaBody { theta_node: 0 });
        let b_idx = f.add_region_arg(body, ElemTy::I64, None);
        let b_acc = f.add_region_arg(body, ElemTy::I64, None);
        let b_len = f.add_region_arg(body, ElemTy::I64, None);
        let b_one = f.add_region_arg(body, ElemTy::I64, None);
        let b_mem = f.add_region_arg(body, ElemTy::MemToken, None);

        let loaded = f.push_node(
            body,
            ElemTy::I64,
            Op::Load {
                mem: b_mem,
                buf: buf_id,
                idx: b_idx,
            },
        );
        let next_acc = f.push_node(body, ElemTy::I64, Op::Add(b_acc, loaded));
        let next_idx = f.push_node(body, ElemTy::I64, Op::Add(b_idx, b_one));
        let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_idx, b_len));
        f.set_results(body, vec![cont, next_idx, next_acc, b_len, b_one, b_mem]);

        let theta = f.push_node(
            loop_br,
            ElemTy::I64,
            Op::Theta {
                inputs: vec![l_zero, l_zero, l_len, l_one, l_mem],
                body,
                output_tys: vec![
                    ElemTy::I64,
                    ElemTy::I64,
                    ElemTy::I64,
                    ElemTy::I64,
                    ElemTy::MemToken,
                ],
            },
        );
        let sum_out = f.push_node(
            loop_br,
            ElemTy::I64,
            Op::Project {
                owner: theta,
                index: 1,
            },
        );
        f.set_results(loop_br, vec![sum_out]);

        let gamma = f.push_node(
            root,
            ElemTy::I64,
            Op::Gamma {
                pred: has_elems,
                inputs: vec![mem0, zero, one, len],
                branches: vec![empty_br, loop_br],
                output_tys: vec![ElemTy::I64],
            },
        );
        let empty_in_m = f.add_region_arg(empty_br, ElemTy::MemToken, None);
        let empty_in_z = f.add_region_arg(empty_br, ElemTy::I64, None);
        let empty_in_o = f.add_region_arg(empty_br, ElemTy::I64, None);
        let empty_in_l = f.add_region_arg(empty_br, ElemTy::I64, None);
        let _ = (empty_in_m, empty_in_z, empty_in_o, empty_in_l);

        let final_sum = f.push_node(
            root,
            ElemTy::I64,
            Op::Project {
                owner: gamma,
                index: 0,
            },
        );
        f.set_results(root, vec![final_sum]);

        let mut bufs_nonempty = vec![vec![3, 5, 7, 11]];
        let out_nonempty = f
            .eval(&[], &mut bufs_nonempty)
            .expect("valid non-empty sum");
        assert_eq!(out_nonempty, vec![26]);

        let mut bufs_empty = vec![vec![]];
        let out_empty = f.eval(&[], &mut bufs_empty).expect("valid empty sum");
        assert_eq!(out_empty, vec![0]);
        assert_ne!(out_nonempty, out_empty);
    }

    #[test]
    fn reduced_state_subsumes_independent_of_dbm_slot_order() {
        let mut s1 = ReducedState::top();
        s1.meet_domain(1, ValueDomain::range(0, 10));
        s1.meet_domain(2, ValueDomain::range(1, 20));
        assert!(s1.dbm.add_constraint(1, 2, -1));

        let mut s2 = ReducedState::top();
        s2.meet_domain(2, ValueDomain::range(1, 25));
        s2.meet_domain(1, ValueDomain::range(0, 15));
        assert!(s2.dbm.add_constraint(1, 2, -1));

        assert_ne!(s1.dbm.tracked_vars(), s2.dbm.tracked_vars());
        assert!(s1.subsumes(&s2));
        assert!(!s2.subsumes(&s1));
    }

    #[test]
    fn util_sha256_and_binary_readers_match_fips_vectors() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_ne!(sha256_hex(b"abc"), sha256_hex(b"abd"));
        assert_eq!(
            util::read_u32_le(&[0x78, 0x56, 0x34, 0x12], 0),
            Ok(0x1234_5678)
        );
        assert!(util::read_u32_le(&[0x78, 0x56], 0).is_err());

        let (r0, r1, r2, scratch) = (
            PhysReg::gpr(0),
            PhysReg::gpr(1),
            PhysReg::gpr(2),
            PhysReg::gpr(11),
        );
        let sched = sequentialize_move_pairs(&[(r0, r1), (r1, r2), (r2, r0)], scratch);
        let mut regs = [100i64, 200, 300, 0];
        let slot = |r: PhysReg| match r.index {
            0 => 0usize,
            1 => 1,
            2 => 2,
            _ => 3,
        };
        for mv in &sched {
            regs[slot(mv.dst)] = regs[slot(mv.src)];
        }
        assert_eq!(regs[..3], [200, 300, 100]);
        assert_ne!(sched.len(), 3);

        assert!(!ArchProfile::X86_64Avx2.is_callee_saved(PhysReg::gpr(7)));
        assert!(ArchProfile::X86_64Avx2.is_callee_saved(PhysReg::gpr(8)));
        assert!(ArchProfile::X86_64Avx2.is_callee_saved(PhysReg::gpr(13)));
        assert!(!ArchProfile::X86_64Avx2.is_callee_saved(PhysReg::vec(0)));
        assert!(ArchProfile::Aarch64Neon.is_callee_saved(PhysReg::vec(8)));
    }

    #[test]
    fn widened_theta_reduce_closes_dbm_and_prevents_i64_max_overflow() {
        let (idx, len): (NodeId, NodeId) = (1, 2);
        let mut h0 = ReducedState::top();
        h0.meet_domain(idx, ValueDomain::exact(0));
        h0.meet_domain(len, ValueDomain::range(1, i128::from(i64::MAX)));
        h0.refine_cmp(CmpKind::Lt, idx, len, true);

        let mut h_next = ReducedState::top();
        h_next.meet_domain(idx, ValueDomain::range(0, 1));
        h_next.meet_domain(len, ValueDomain::range(1, i128::from(i64::MAX)));
        h_next.refine_cmp(CmpKind::Lt, idx, len, true);

        let mut body_st = h0.widen(&h_next);
        body_st.reduce();

        let d_idx = body_st.domain(idx);
        assert_eq!(d_idx.lo, 0);
        assert_eq!(d_idx.hi, i128::from(i64::MAX) - 1);
        let d_inc = d_idx.eval_add(ValueDomain::exact(1));
        assert_eq!(d_inc.lo, 1);
        assert_eq!(d_inc.hi, i128::from(i64::MAX));
        assert_ne!(d_idx.hi, i128::from(i64::MAX));
    }

    #[test]
    fn wrap_domain_to_ty_preserves_wraparound_values() {
        // 0u32.wrapping_sub(need) with need in [0, 1] produces [-1, 0], which
        // crosses the U32 wrap boundary and MUST yield [0, u32::MAX], NOT [0, 0].
        let raw_sub = ValueDomain::exact(0).eval_sub(ValueDomain::range(0, 1));
        assert_eq!(raw_sub, ValueDomain::range(-1, 0));
        let wrapped = wrap_domain_to_ty(raw_sub, ElemTy::U32);
        assert_eq!(wrapped, ValueDomain::range(0, i128::from(u32::MAX)));
        assert_ne!(wrapped, ValueDomain::exact(0));

        // Same-bucket negative interval [-3, -1] on U32 stays tight at [u32::MAX - 2, u32::MAX].
        let neg_wrapped = wrap_domain_to_ty(ValueDomain::range(-3, -1), ElemTy::U32);
        assert_eq!(
            neg_wrapped,
            ValueDomain::range(i128::from(u32::MAX) - 2, i128::from(u32::MAX))
        );

        // eval_op_domain over Op::Sub in ElemTy::U32 must use wrap_domain_to_ty.
        let mut st = ReducedState::top();
        st.meet_domain(0, ValueDomain::exact(0));
        st.meet_domain(1, ValueDomain::range(0, 1));
        let sub_dom = eval_op_domain(&Op::Sub(0, 1), ElemTy::U32, &st, &[]);
        assert_eq!(sub_dom, ValueDomain::range(0, i128::from(u32::MAX)));

        // Signed wrap boundary [127, 128] on I8 must expand to [-128, 127].
        assert_eq!(
            wrap_domain_to_ty(ValueDomain::range(127, 128), ElemTy::I8),
            ValueDomain::range(-128, 127)
        );
    }

    #[test]
    fn guard_dominates_catches_hoisted_ops_and_enforces_ancestor_order() {
        let mut func = Function::new("guard_dom_test");
        let idx = func.add_param("idx", ElemTy::I64, ValueDomain::range(0, 16));
        let buf = func.add_buf(BufDecl {
            id: 0,
            name: "a".to_owned(),
            access: BufAccess::ReadOnly,
            elem_ty: ElemTy::I64,
            lanes: 1,
            static_len: Some(16),
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: 0,
        });
        let root = func.root_region;
        let mem = func.push_node(root, ElemTy::MemToken, Op::MemInit);
        let len = func.push_node(root, ElemTy::I64, Op::SliceLen(buf));
        let guard = func.push_node(root, ElemTy::I64, Op::BoundsCheck { idx, len });
        let load = func.push_node(
            root,
            ElemTy::I64,
            Op::Load {
                mem,
                buf,
                idx: guard,
            },
        );
        func.bind_proof_guard(root, load, guard);
        assert!(func.guard_dominates(root, guard, load));

        // Ancestor guard before Gamma dominates child-region load.
        let cond = func.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Lt, idx, len));
        let br0 = func.new_region(root, RegionKind::Root);
        let br1 = func.new_region(root, RegionKind::Root);
        let br0_guard = func.push_node(br0, ElemTy::I64, Op::BoundsCheck { idx, len });
        func.set_results(br0, vec![br0_guard]);
        let br1_load = func.push_node(
            br1,
            ElemTy::I64,
            Op::Load {
                mem,
                buf,
                idx: guard,
            },
        );
        func.set_results(br1, vec![br1_load]);
        let _gamma = func.push_node(
            root,
            ElemTy::I64,
            Op::Gamma {
                pred: cond,
                inputs: vec![],
                branches: vec![br0, br1],
                output_tys: vec![ElemTy::I64],
            },
        );
        let post_guard = func.push_node(root, ElemTy::I64, Op::BoundsCheck { idx, len });

        // Pre-Gamma guard dominates br1_load; sibling br0_guard and post-Gamma guard do NOT.
        assert!(func.guard_dominates(br1, guard, br1_load));
        assert!(!func.guard_dominates(br1, br0_guard, br1_load));
        assert!(!func.guard_dominates(br1, post_guard, br1_load));

        // Hoisting load above guard inside root must be rejected.
        let lpos = func.regions[root]
            .nodes
            .iter()
            .position(|&id| id == load)
            .expect("load present");
        let gpos = func.regions[root]
            .nodes
            .iter()
            .position(|&id| id == guard)
            .expect("guard present");
        func.regions[root].nodes.swap(lpos, gpos);
        assert!(!func.guard_dominates(root, guard, load));
    }

    #[test]
    fn host_effect_contract_validates_mem_token_and_blocks_reordering() {
        let mut func = Function::new("host_effect_contract");
        let x = func.add_param("x", ElemTy::I64, ValueDomain::range(0, 100));
        let buf = func.add_buf(BufDecl {
            id: 0,
            name: "b".to_owned(),
            access: BufAccess::MutNoAlias,
            elem_ty: ElemTy::I64,
            lanes: 1,
            static_len: Some(4),
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: 1,
        });
        let root = func.root_region;
        let mem0 = func.push_node(root, ElemTy::MemToken, Op::MemInit);
        let idx0 = func.push_node(root, ElemTy::I64, Op::ConstInt(0));
        let fx = func.push_node(
            root,
            ElemTy::U32,
            Op::HostEffect {
                mem: mem0,
                op_tag: 7,
                args: vec![x],
            },
        );
        let load = func.push_node(
            root,
            ElemTy::I64,
            Op::Load {
                mem: mem0,
                buf,
                idx: idx0,
            },
        );
        func.return_tys = vec![ElemTy::U32, ElemTy::I64];
        func.set_results(root, vec![fx, load]);
        assert!(func.validate().is_ok());
        assert!(!func.nodes[fx].op.is_pure());

        let mut ops = Vec::new();
        func.nodes[fx].op.operands(&mut ops);
        assert_eq!(ops, vec![mem0, x]);

        let st = ReducedState::top();
        assert_eq!(
            eval_op_domain(&func.nodes[fx].op, ElemTy::U32, &st, &func.bufs),
            ElemTy::U32.natural_domain()
        );
        let mut bufs = vec![vec![42, 0, 0, 0]];
        assert_eq!(func.eval(&[9], &mut bufs).expect("eval"), vec![0, 42]);

        let alias_map = AliasZoneMap::from_function(&func);
        assert_ne!(
            alias_map.can_commute_ops(&func, root, fx, load),
            CommuteVerdict::Commutes
        );

        // Counterfactual: non-MemToken mem operand must fail validation.
        let mut bad = func.clone();
        bad.nodes[fx].op = Op::HostEffect {
            mem: x,
            op_tag: 7,
            args: vec![x],
        };
        assert!(bad.validate().is_err());

        // Witness defaults and new variants stay well-formed.
        let rm = RegMap::default();
        assert!(rm.stack_slots.is_empty());
        assert_eq!(rm.frame_bytes, 0);
        assert_eq!(rm.hot_spills, 0);
        let _axioms = [
            AxiomId::HostEffectBarrier,
            AxiomId::StripMineLoop,
            AxiomId::ColdPathSpill,
            AxiomId::IsleBasisRule,
            AxiomId::DisjointSliceCommute,
        ];
        let _conds = [
            SideCondition::StripMineFactor {
                vec_lanes: 8,
                trip_node: x,
            },
            SideCondition::DisjointStackSlot {
                slot: 0,
                frame_bytes: 16,
            },
            SideCondition::DisjointAliasSlices {
                earlier: x,
                later: fx,
                earlier_token: MemSliceToken::mut_no_alias(1),
                later_token: MemSliceToken::read_only(2),
            },
        ];
        let _op = MachineOperand::StackSlot(0);
        let _mops = [
            MachineOp::SpillStore {
                slot: 0,
                src: PhysReg::gpr(0),
                elem_ty: ElemTy::I64,
            },
            MachineOp::SpillLoad {
                dst: PhysReg::gpr(1),
                slot: 0,
                elem_ty: ElemTy::I64,
            },
            MachineOp::HostBarrier {
                op_tag: 7,
                args: vec![PhysReg::gpr(0)],
                dst: Some(PhysReg::gpr(0)),
            },
            MachineOp::SimdFma {
                dst: PhysReg::gpr(2),
                a: PhysReg::gpr(0),
                b: PhysReg::gpr(1),
                c: PhysReg::gpr(2),
                elem_ty: ElemTy::F32,
                lanes: 4,
            },
            MachineOp::StackArgLoad {
                dst: PhysReg::gpr(3),
                arg_index: 0,
            },
        ];
        assert_ne!(AxiomId::MulSmallConstShiftAdd, AxiomId::IsleBasisRule);
    }

    #[test]
    fn barrett_div_and_f32_eval_match_exact_semantics() {
        let mut func = Function::new("barrett_and_f32");
        let p_i64 = func.add_param("x", ElemTy::I64, ValueDomain::top());
        let p_fa = func.add_param("fa", ElemTy::F32, ValueDomain::top());
        let p_fb = func.add_param("fb", ElemTy::F32, ValueDomain::top());
        let p_fc = func.add_param("fc", ElemTy::F32, ValueDomain::top());
        let root = func.root_region;

        let b_s32_small = func.push_node(
            root,
            ElemTy::I64,
            Op::BarrettDiv {
                val: p_i64,
                divisor: 7,
                mul_const: 149_797,
                shift: 20,
                signed: true,
            },
        );
        let mul7_32 = (1u128 << 34).div_ceil(7) as i64;
        let b_s32 = func.push_node(
            root,
            ElemTy::I64,
            Op::BarrettDiv {
                val: p_i64,
                divisor: 7,
                mul_const: mul7_32,
                shift: 34,
                signed: true,
            },
        );
        let mul3 = ((1u128 << 65).div_ceil(3) as u64) as i64;
        let b_s64 = func.push_node(
            root,
            ElemTy::I64,
            Op::BarrettDiv {
                val: p_i64,
                divisor: 3,
                mul_const: mul3,
                shift: 65,
                signed: true,
            },
        );
        let b_u64 = func.push_node(
            root,
            ElemTy::I64,
            Op::BarrettDiv {
                val: p_i64,
                divisor: 3,
                mul_const: mul3,
                shift: 65,
                signed: false,
            },
        );
        let f_add = func.push_node(root, ElemTy::F32, Op::Add(p_fa, p_fb));
        let f_sub = func.push_node(root, ElemTy::F32, Op::Sub(p_fa, p_fb));
        let f_mul = func.push_node(root, ElemTy::F32, Op::Mul(p_fa, p_fb));
        let f_fma = func.push_node(root, ElemTy::F32, Op::Fma(p_fa, p_fb, p_fc));

        func.return_tys = vec![
            ElemTy::I64,
            ElemTy::I64,
            ElemTy::I64,
            ElemTy::F32,
            ElemTy::F32,
            ElemTy::F32,
            ElemTy::F32,
            ElemTy::I64,
        ];
        func.set_results(
            root,
            vec![b_s32, b_s64, b_u64, f_add, f_sub, f_mul, f_fma, b_s32_small],
        );

        let fa = 1.5_f32;
        let fb = -2.25_f32;
        let fc = 0.75_f32;
        let mut bufs = Vec::new();

        // Signed -1 / 7 == 0 != -1 (truncation toward zero).
        let out_neg1 = func
            .eval(
                &[
                    -1,
                    i64::from(fa.to_bits()),
                    i64::from(fb.to_bits()),
                    i64::from(fc.to_bits()),
                ],
                &mut bufs,
            )
            .expect("eval -1");
        assert_eq!(out_neg1[0], 0);
        assert_ne!(out_neg1[0], -1);
        assert_eq!(out_neg1[7], 0);
        assert_ne!(out_neg1[7], -1);
        assert_eq!(out_neg1[3], i64::from((fa + fb).to_bits()));
        assert_eq!(out_neg1[4], i64::from((fa - fb).to_bits()));
        assert_eq!(out_neg1[5], i64::from((fa * fb).to_bits()));
        assert_eq!(out_neg1[6], i64::from(fa.mul_add(fb, fc).to_bits()));

        // Signed i32::MIN / 7.
        let out_i32_min = func
            .eval(&[i64::from(i32::MIN), 0, 0, 0], &mut bufs)
            .expect("eval i32::MIN");
        assert_eq!(out_i32_min[0], i64::from(i32::MIN) / 7);

        // Signed i64::MIN / 3 and unsigned u64 >= 2^63 / 3.
        let out_i64_min = func
            .eval(&[i64::MIN, 0, 0, 0], &mut bufs)
            .expect("eval i64::MIN");
        assert_eq!(out_i64_min[1], i64::MIN / 3);
        assert_eq!(out_i64_min[2] as u64, (i64::MIN as u64) / 3);

        let big_u64 = (1u64 << 63) + 17;
        let out_big = func
            .eval(&[big_u64 as i64, 0, 0, 0], &mut bufs)
            .expect("eval big_u64");
        assert_eq!(out_big[2] as u64, big_u64 / 3);
    }
}
