#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use zero::ir::rvsdg::{node_mem_input, set_node_mem_input};
use zero::ir::{
    AffineEffectGraph, AliasZoneMap, AxiomId, BufAccess, BufDecl, CommuteVerdict, EffectAccess,
    ElemTy, Function, MemSliceToken, Op, RewriteStep, RewriteTrace, RvsdgModule, SideCondition,
    ValueDomain, effects_commute, node_slice_token,
};
use zero::opt::{
    analyze_function, extract_callee_effect_summary, make_pure_read, remove_write_effect_disjoint,
    split_alias_mem_chains,
};
use zero::tcb::{check_rewrites, verify_zero_axioms_digest};

fn mk_buf(id: u8, name: &str, access: BufAccess, alias_group: u16, len: usize) -> BufDecl {
    BufDecl {
        id,
        name: name.to_owned(),
        access,
        elem_ty: ElemTy::I64,
        lanes: 1,
        static_len: Some(len),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group,
    }
}

fn build_disjoint_store_load_fn(
    group_a: u16,
    group_b: u16,
) -> (Function, usize, usize, usize, usize) {
    let mut f = Function::new("disjoint_slice_kernel");
    f.return_tys = vec![ElemTy::I64];
    let b0 = f.add_buf(mk_buf(0, "buf_a", BufAccess::MutNoAlias, group_a, 8));
    let b1 = f.add_buf(mk_buf(1, "buf_b", BufAccess::MutNoAlias, group_b, 8));
    let r = f.root_region;

    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let idx0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let v42 = f.push_node(r, ElemTy::I64, Op::ConstInt(42));
    let v99 = f.push_node(r, ElemTy::I64, Op::ConstInt(99));

    let st_a = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Store {
            mem: mem0,
            buf: b0,
            idx: idx0,
            val: v42,
        },
    );
    let st_b = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Store {
            mem: st_a,
            buf: b1,
            idx: idx0,
            val: v99,
        },
    );
    let ld_b = f.push_node(
        r,
        ElemTy::I64,
        Op::Load {
            mem: st_b,
            buf: b1,
            idx: idx0,
        },
    );
    let ld_a = f.push_node(
        r,
        ElemTy::I64,
        Op::Load {
            mem: st_b,
            buf: b0,
            idx: idx0,
        },
    );
    let sum = f.push_node(r, ElemTy::I64, Op::Add(ld_a, ld_b));
    f.set_results(r, vec![sum]);
    (f, mem0, st_a, st_b, ld_b)
}

#[test]
fn gate_g_eff_mem_slice_token_algebra_and_lean_digest() {
    let ro1 = MemSliceToken::read_only(1);
    let ro1_dup = MemSliceToken::read_only(1);
    let ro2 = MemSliceToken::read_only(2);
    let mut1 = MemSliceToken::mut_no_alias(1);
    let mut2 = MemSliceToken::mut_no_alias(2);
    let host = MemSliceToken::host_io();

    assert!(effects_commute(ro1, ro1_dup));
    assert!(effects_commute(ro1, ro2));
    assert!(effects_commute(mut1, mut2));
    assert!(effects_commute(mut1, ro2));
    assert!(effects_commute(ro2, mut1));

    assert!(!effects_commute(mut1, mut1));
    assert!(!effects_commute(mut1, ro1));
    assert!(!effects_commute(ro1, mut1));
    assert!(!effects_commute(host, ro1));
    assert!(!effects_commute(ro1, host));
    assert!(!effects_commute(host, mut2));
    assert!(!effects_commute(mut2, host));
    assert!(!effects_commute(host, host));

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let lean_bytes =
        fs::read(root.join("lean").join("ZeroAxioms.lean")).expect("read ZeroAxioms.lean");
    assert_eq!(verify_zero_axioms_digest(&lean_bytes), Ok(()));
}

#[test]
fn gate_g_eff_good_disjoint_slices_commute_and_pass_tcb() {
    let (in_func, mem0, st_a, st_b, ld_b) = build_disjoint_store_load_fn(1, 2);
    let zones = AliasZoneMap::from_function(&in_func);
    assert_eq!(
        zones.can_commute_slice_tokens(&in_func, in_func.root_region, st_a, st_b),
        CommuteVerdict::Commutes
    );

    let graph = AffineEffectGraph::from_function(&in_func);
    assert_eq!(graph.slice_chain(1).len(), 2);
    assert_eq!(graph.slice_chain(2).len(), 2);
    assert!(graph.can_commute_in_region(&in_func, in_func.root_region, st_a, st_b));

    let mut relaxed_func = in_func.clone();
    let trace = split_alias_mem_chains(&mut relaxed_func, &zones).expect("relax disjoint chains");
    assert!(!trace.steps.is_empty());
    assert_eq!(node_mem_input(&relaxed_func.nodes[st_b].op), Some(mem0));

    let fix = analyze_function(&in_func).expect("analyze input");
    let in_mod = RvsdgModule::single(in_func.clone());
    let opt_mod = RvsdgModule::single(relaxed_func.clone());
    assert_eq!(
        check_rewrites(&in_mod, &opt_mod, &fix.witness, &trace),
        Ok(trace.steps.len())
    );

    let mut reordered_func = in_func.clone();
    let reorder_step =
        remove_write_effect_disjoint(&mut reordered_func, in_func.root_region, st_a, st_b, &zones)
            .expect("reorder disjoint MutNoAlias stores");
    assert_eq!(reorder_step.axiom, AxiomId::DisjointSliceCommute);
    let reorder_mod = RvsdgModule::single(reordered_func.clone());
    assert_eq!(
        check_rewrites(
            &in_mod,
            &reorder_mod,
            &fix.witness,
            &RewriteTrace {
                steps: vec![reorder_step],
            },
        ),
        Ok(1)
    );

    let mut bufs_serial = vec![vec![0i64; 8], vec![0i64; 8]];
    let mut bufs_relaxed = vec![vec![0i64; 8], vec![0i64; 8]];
    let mut bufs_reordered = vec![vec![0i64; 8], vec![0i64; 8]];
    let serial_out = in_func.eval(&[], &mut bufs_serial).expect("eval serial");
    let relaxed_out = relaxed_func
        .eval(&[], &mut bufs_relaxed)
        .expect("eval relaxed");
    let reordered_out = reordered_func
        .eval(&[], &mut bufs_reordered)
        .expect("eval reordered");
    assert_eq!(serial_out, vec![141]);
    assert_eq!(relaxed_out, serial_out);
    assert_eq!(reordered_out, serial_out);
    assert_eq!(bufs_relaxed, bufs_serial);
    assert_eq!(bufs_reordered, bufs_serial);
    assert!(node_slice_token(&in_func, ld_b).is_some());
}

#[test]
fn gate_g_eff_sin_overlapping_alias_group_and_eval_divergence() {
    // SIN 1A: Same-buffer store-then-load in alias_group == 1.
    let mut f = Function::new("overlapping_store_load");
    f.return_tys = vec![ElemTy::I64];
    let b0 = f.add_buf(mk_buf(0, "shared", BufAccess::MutNoAlias, 1, 8));
    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let idx0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let v42 = f.push_node(r, ElemTy::I64, Op::ConstInt(42));
    let st = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Store {
            mem: mem0,
            buf: b0,
            idx: idx0,
            val: v42,
        },
    );
    let ld = f.push_node(
        r,
        ElemTy::I64,
        Op::Load {
            mem: st,
            buf: b0,
            idx: idx0,
        },
    );
    f.set_results(r, vec![ld]);

    let zones = AliasZoneMap::from_function(&f);
    assert_eq!(
        zones.can_commute_slice_tokens(&f, r, st, ld),
        CommuteVerdict::BlockedByAliasGroup(1)
    );
    assert!(remove_write_effect_disjoint(&mut f.clone(), r, st, ld, &zones).is_err());

    let fix = analyze_function(&f).expect("analyze overlapping");
    let in_mod = RvsdgModule::single(f.clone());
    let forged_step = RewriteStep {
        region: r,
        before_node: ld,
        after_node: ld,
        axiom: AxiomId::DisjointSliceCommute,
        side_conditions: vec![SideCondition::DisjointAliasSlices {
            earlier: st,
            later: ld,
            earlier_token: MemSliceToken::mut_no_alias(1),
            later_token: MemSliceToken::read_only(1),
        }],
    };
    assert!(
        check_rewrites(
            &in_mod,
            &in_mod,
            &fix.witness,
            &RewriteTrace {
                steps: vec![forged_step],
            },
        )
        .is_err()
    );

    // Force an unsound store-then-load relaxation and assert Function::eval diverges.
    let mut unsound = f.clone();
    set_node_mem_input(&mut unsound.nodes[ld].op, mem0);
    let pos_st = unsound.regions[r]
        .nodes
        .iter()
        .position(|&id| id == st)
        .expect("st");
    let pos_ld = unsound.regions[r]
        .nodes
        .iter()
        .position(|&id| id == ld)
        .expect("ld");
    let moved_ld = unsound.regions[r].nodes.remove(pos_ld);
    unsound.regions[r].nodes.insert(pos_st, moved_ld);

    let mut serial_bufs = vec![vec![0i64; 8]];
    let mut relaxed_bufs = vec![vec![0i64; 8]];
    let serial_eval = f.eval(&[], &mut serial_bufs).expect("serial eval");
    let relaxed_eval = unsound
        .eval(&[], &mut relaxed_bufs)
        .expect("unsound relaxed eval");
    assert_eq!(serial_eval, vec![42]);
    assert_eq!(relaxed_eval, vec![0]);
    assert_ne!(relaxed_eval, serial_eval);

    // SIN 1B: Two distinct buffers sharing alias_group == 1 must ALSO be rejected.
    let (overlap_two_buf, mem0_two, st_a, st_b, _) = build_disjoint_store_load_fn(1, 1);
    let zones_overlap = AliasZoneMap::from_function(&overlap_two_buf);
    assert_eq!(
        zones_overlap.can_commute_slice_tokens(
            &overlap_two_buf,
            overlap_two_buf.root_region,
            st_a,
            st_b
        ),
        CommuteVerdict::BlockedByAliasGroup(1)
    );
    assert!(
        remove_write_effect_disjoint(
            &mut overlap_two_buf.clone(),
            overlap_two_buf.root_region,
            st_a,
            st_b,
            &zones_overlap,
        )
        .is_err()
    );
    assert!(matches!(
        analyze_function(&overlap_two_buf),
        Err(zero::ir::DangerSignal::FaultAlias {
            buf_a: 0,
            buf_b: 1,
            alias_group: 1,
            ..
        })
    ));
    let (disjoint_two_buf, _, _, _, _) = build_disjoint_store_load_fn(1, 2);
    let fix_disjoint = analyze_function(&disjoint_two_buf).expect("analyze disjoint");
    let two_mod = RvsdgModule::single(overlap_two_buf.clone());
    let mut after_two = overlap_two_buf.clone();
    set_node_mem_input(&mut after_two.nodes[st_b].op, mem0_two);
    let after_two_mod = RvsdgModule::single(after_two);
    let forged_two = RewriteStep {
        region: overlap_two_buf.root_region,
        before_node: st_b,
        after_node: st_b,
        axiom: AxiomId::DisjointSliceCommute,
        side_conditions: vec![SideCondition::DisjointAliasSlices {
            earlier: st_a,
            later: st_b,
            earlier_token: MemSliceToken::mut_no_alias(1),
            later_token: MemSliceToken::mut_no_alias(1),
        }],
    };
    assert!(
        check_rewrites(
            &two_mod,
            &after_two_mod,
            &fix_disjoint.witness,
            &RewriteTrace {
                steps: vec![forged_two],
            },
        )
        .is_err()
    );
}

#[test]
fn gate_g_eff_sin_host_io_barrier_rejected() {
    let mut f = Function::new("host_io_barrier_kernel");
    f.return_tys = vec![ElemTy::I64];
    let b0 = f.add_buf(mk_buf(0, "buf_a", BufAccess::MutNoAlias, 1, 8));
    let b1 = f.add_buf(mk_buf(1, "buf_b", BufAccess::MutNoAlias, 2, 8));
    let r = f.root_region;

    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let idx0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let v7 = f.push_node(r, ElemTy::I64, Op::ConstInt(7));
    let st_a = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Store {
            mem: mem0,
            buf: b0,
            idx: idx0,
            val: v7,
        },
    );
    let he = f.push_node(
        r,
        ElemTy::MemToken,
        Op::HostEffect {
            mem: st_a,
            op_tag: 0x0101,
            args: vec![idx0],
        },
    );
    let ld_b = f.push_node(
        r,
        ElemTy::I64,
        Op::Load {
            mem: he,
            buf: b1,
            idx: idx0,
        },
    );
    f.set_results(r, vec![ld_b]);

    assert_eq!(node_slice_token(&f, he), Some(MemSliceToken::host_io()));
    let zones = AliasZoneMap::from_function(&f);
    let mut relaxed = f.clone();
    let trace = split_alias_mem_chains(&mut relaxed, &zones).expect("relax stops at HostEffect");
    assert!(trace.steps.is_empty());
    assert_eq!(node_mem_input(&relaxed.nodes[ld_b].op), Some(he));

    assert!(remove_write_effect_disjoint(&mut f.clone(), r, st_a, ld_b, &zones).is_err());
    assert!(remove_write_effect_disjoint(&mut f.clone(), r, he, ld_b, &zones).is_err());

    let fix = analyze_function(&f).expect("analyze host barrier");
    let m = RvsdgModule::single(f);
    for (earlier, e_tok) in [
        (st_a, MemSliceToken::mut_no_alias(1)),
        (he, MemSliceToken::host_io()),
    ] {
        let forged = RewriteStep {
            region: r,
            before_node: ld_b,
            after_node: ld_b,
            axiom: AxiomId::DisjointSliceCommute,
            side_conditions: vec![SideCondition::DisjointAliasSlices {
                earlier,
                later: ld_b,
                earlier_token: e_tok,
                later_token: MemSliceToken::read_only(2),
            }],
        };
        assert!(
            check_rewrites(
                &m,
                &m,
                &fix.witness,
                &RewriteTrace {
                    steps: vec![forged],
                },
            )
            .is_err()
        );
    }

    let summary_host = extract_callee_effect_summary(&m.functions[0]);
    assert!(summary_host.touches_host_io);
    let (disjoint_fn, _, _, _, _) = build_disjoint_store_load_fn(3, 4);
    let summary_disjoint = extract_callee_effect_summary(&disjoint_fn);
    assert!(!summary_disjoint.touches_host_io);
    assert!(!summary_host.disjoint_with(&summary_disjoint));

    let mut ro_fn = Function::new("pure_read_relax");
    ro_fn.return_tys = vec![ElemTy::I64];
    let rb0 = ro_fn.add_buf(mk_buf(0, "mut_a", BufAccess::MutNoAlias, 1, 8));
    let rb1 = ro_fn.add_buf(mk_buf(1, "ro_b", BufAccess::ReadOnly, 2, 8));
    let rr = ro_fn.root_region;
    let ro_mem0 = ro_fn.push_node(rr, ElemTy::MemToken, Op::MemInit);
    let ro_idx0 = ro_fn.push_node(rr, ElemTy::I64, Op::ConstInt(0));
    let ro_v7 = ro_fn.push_node(rr, ElemTy::I64, Op::ConstInt(7));
    let ro_st_a = ro_fn.push_node(
        rr,
        ElemTy::MemToken,
        Op::Store {
            mem: ro_mem0,
            buf: rb0,
            idx: ro_idx0,
            val: ro_v7,
        },
    );
    let ro_ld = ro_fn.push_node(
        rr,
        ElemTy::I64,
        Op::Load {
            mem: ro_st_a,
            buf: rb1,
            idx: ro_idx0,
        },
    );
    ro_fn.set_results(rr, vec![ro_ld]);
    let ro_zones = AliasZoneMap::from_function(&ro_fn);
    let ro_in_mod = RvsdgModule::single(ro_fn.clone());
    let ro_fix = analyze_function(&ro_fn).expect("analyze ro_fn");
    let step = make_pure_read(&mut ro_fn, ro_ld, &ro_zones).expect("relax pure ReadOnly load");
    assert_eq!(node_mem_input(&ro_fn.nodes[ro_ld].op), Some(ro_mem0));
    assert_eq!(step.side_conditions.len(), 1);
    assert_eq!(
        step.side_conditions[0],
        SideCondition::DisjointAliasSlices {
            earlier: ro_st_a,
            later: ro_ld,
            earlier_token: MemSliceToken::mut_no_alias(1),
            later_token: MemSliceToken::read_only(2),
        }
    );
    let ro_opt_mod = RvsdgModule::single(ro_fn);
    assert_eq!(
        check_rewrites(
            &ro_in_mod,
            &ro_opt_mod,
            &ro_fix.witness,
            &RewriteTrace { steps: vec![step] },
        ),
        Ok(1)
    );
    assert_eq!(EffectAccess::HostIo, MemSliceToken::host_io().access);
}

#[test]
fn gate_g_eff_sin_partial_chain_skip_and_operand_tamper_rejected() {
    // SIN 3A: Partial-witness chain skip across same-group hazard s0:
    // mem0 -> s0 (Store buf0, g=1) -> s1 (Store buf1, g=2) -> l1 (Load buf0, g=1, mem=s1).
    // Adversarial opt_func rewires l1.mem = mem0 while witnessing ONLY [s1].
    let mut f = Function::new("partial_chain_skip");
    f.return_tys = vec![ElemTy::I64];
    let b0 = f.add_buf(mk_buf(0, "buf_a", BufAccess::MutNoAlias, 1, 8));
    let b1 = f.add_buf(mk_buf(1, "buf_b", BufAccess::MutNoAlias, 2, 8));
    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let idx0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let idx1 = f.push_node(r, ElemTy::I64, Op::ConstInt(1));
    let v42 = f.push_node(r, ElemTy::I64, Op::ConstInt(42));
    let v99 = f.push_node(r, ElemTy::I64, Op::ConstInt(99));
    let s0 = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Store {
            mem: mem0,
            buf: b0,
            idx: idx0,
            val: v42,
        },
    );
    let s1 = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Store {
            mem: s0,
            buf: b1,
            idx: idx0,
            val: v99,
        },
    );
    let l1 = f.push_node(
        r,
        ElemTy::I64,
        Op::Load {
            mem: s1,
            buf: b0,
            idx: idx0,
        },
    );
    f.set_results(r, vec![l1]);

    let fix = analyze_function(&f).expect("analyze partial_chain_skip");
    let in_mod = RvsdgModule::single(f.clone());

    let mut bad_skip = f.clone();
    assert!(set_node_mem_input(&mut bad_skip.nodes[l1].op, mem0));
    let bad_skip_mod = RvsdgModule::single(bad_skip);
    let partial_step = RewriteStep {
        region: r,
        before_node: l1,
        after_node: l1,
        axiom: AxiomId::DisjointSliceCommute,
        side_conditions: vec![SideCondition::DisjointAliasSlices {
            earlier: s1,
            later: l1,
            earlier_token: MemSliceToken::mut_no_alias(2),
            later_token: MemSliceToken::read_only(1),
        }],
    };
    assert!(
        check_rewrites(
            &in_mod,
            &bad_skip_mod,
            &fix.witness,
            &RewriteTrace {
                steps: vec![partial_step],
            },
        )
        .is_err()
    );

    // SIN 3B: Non-mem operand tamper (valid target_mem = s0, mutated idx0 -> idx1).
    let mut bad_idx = f.clone();
    bad_idx.nodes[l1].op = Op::Load {
        mem: s0,
        buf: b0,
        idx: idx1,
    };
    let bad_idx_mod = RvsdgModule::single(bad_idx);
    let valid_step = RewriteStep {
        region: r,
        before_node: l1,
        after_node: l1,
        axiom: AxiomId::DisjointSliceCommute,
        side_conditions: vec![SideCondition::DisjointAliasSlices {
            earlier: s1,
            later: l1,
            earlier_token: MemSliceToken::mut_no_alias(2),
            later_token: MemSliceToken::read_only(1),
        }],
    };
    // Control: matching idx0 with target_mem=s0 passes, while mutated idx1 fails.
    let mut good_s0 = f;
    assert!(set_node_mem_input(&mut good_s0.nodes[l1].op, s0));
    let good_res = check_rewrites(
        &in_mod,
        &RvsdgModule::single(good_s0),
        &fix.witness,
        &RewriteTrace {
            steps: vec![valid_step.clone()],
        },
    );
    let tamper_res = check_rewrites(
        &in_mod,
        &bad_idx_mod,
        &fix.witness,
        &RewriteTrace {
            steps: vec![valid_step],
        },
    );
    assert_eq!(good_res, Ok(1));
    assert!(tamper_res.is_err());
    assert_ne!(good_res.is_ok(), tamper_res.is_ok());
}
