#![forbid(unsafe_code)]

//! Gate `G-O3` (`v0.4.9.1` Cone `O_3`): `Phi[X(sigma)]` Global + Local Sub-Space
//! Composition Selector, `(G1)..(G4)` admissibility guards, associative 3-subspace
//! composition stability, `scc_inline` / `whole_module` wiring, and dual honest reporting.

#[path = "common/rng.rs"]
mod rng;

use rng::splitmix64;
use zero::cli::bench_h2h::H2hFormat;
use zero::cli::closed_loop::{
    ElemLayout, PhiBudget, PhiCostSummary, PhiKernelSpec, PhiPlanKind, PhiPolicy, PhiRejectReason,
    PhiSubspace, compose_local, compose_local_plans, estimate_function_phi_kernel,
    select_phi_subspace,
};
use zero::cli::h2h_zipf::ops::{compute_zipf_summary, format_zipf_h2h_section};
use zero::cli::h2h_zipf::types::{ZipfDomain, ZipfH2hReport, ZipfH2hRow, ZipfSqFiberRow};
use zero::cli::scorecard::{
    CorpusTriRegimeCounts, FullChainTcbReport, FunnelStageCounts, LEAN_6_SHA256_LOCKS,
    ScorecardCommutator, ScorecardCorpusFunnel, ScorecardMonoidFuzz, ScorecardSomaExec,
    ScorecardSqBench, ScorecardTriRegimeHoldout, ZeroScorecard, dual_honest_scorecard_metrics,
    format_zero_scorecard,
};
use zero::ir::host_effect::fnv1a_u16;
use zero::ir::rvsdg::effect_slice::MemSliceToken;
use zero::ir::{
    ElemTy, Function, MODULE_MULTI_VERSION_L1I_CAP_BYTES, Op, ProofTier, RvsdgModule, ValueDomain,
};
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};

fn mk_kernel(
    fid: usize,
    est_mc: u64,
    peak_gprs: usize,
    layout: ElemLayout,
    group: u16,
) -> PhiKernelSpec {
    PhiKernelSpec {
        fid,
        est_mc,
        peak_gprs,
        peak_vecs: 4,
        hot_spills: 0,
        cold_spills: 0,
        l1i_bytes: 256,
        layout,
        touches_host_io: false,
        tokens: vec![MemSliceToken::mut_no_alias(group)],
    }
}

#[test]
fn law1_phi_dominance_over_64_splitmix64_subspaces() {
    let mut seed = 0x03A1_9001_CAFE_BEEFu64;
    let policy = PhiPolicy::default();
    let budget = PhiBudget::default();
    for i in 0..64usize {
        let mc_a = 40 + (splitmix64(&mut seed) % 400);
        let mc_b = 40 + (splitmix64(&mut seed) % 400);
        let boundary = 12 + (splitmix64(&mut seed) % 48);
        let local_bound = mc_a + mc_b + boundary;
        let fused_better_mc = local_bound.saturating_sub(1 + (splitmix64(&mut seed) % boundary));
        let fused_worse_mc = local_bound + 1 + (splitmix64(&mut seed) % 64);

        let k0 = mk_kernel(i * 2, mc_a, 6, ElemLayout::SoA { width: 8 }, 1);
        let k1 = mk_kernel(i * 2 + 1, mc_b, 8, ElemLayout::SoA { width: 8 }, 2);

        let sub_global = PhiSubspace {
            kernels: vec![k0.clone(), k1.clone()],
            boundary_mc: boundary,
            fused_est_mc: fused_better_mc,
            fused_peak_gprs: 12,
            fused_peak_vecs: 8,
            fused_hot_spills: 0,
            fused_cold_spills: 0,
            fused_l1i_bytes: 512,
            fused_layout: ElemLayout::SoA { width: 8 },
            shuffle_mc: 0,
            l1_store_fwd_stall_mc: 0,
            touches_host_io: false,
            host_fallback_mc: None,
        };
        let global_decision = select_phi_subspace(&sub_global, &policy, &budget);
        assert_eq!(global_decision.kind, PhiPlanKind::GlobalFused);
        assert!(global_decision.est_mc <= global_decision.global_candidate_mc);
        assert!(global_decision.est_mc <= global_decision.local_bound_mc);

        let sub_local = PhiSubspace {
            fused_est_mc: fused_worse_mc,
            ..sub_global
        };
        let local_decision = select_phi_subspace(&sub_local, &policy, &budget);
        assert_eq!(local_decision.kind, PhiPlanKind::LocalSeq);
        assert_eq!(
            local_decision.reject_reason,
            Some(PhiRejectReason::GlobalNotCheaperThanLocal)
        );
        assert!(local_decision.est_mc <= local_decision.global_candidate_mc);
        assert!(local_decision.est_mc <= local_decision.local_bound_mc);
        assert_ne!(global_decision, local_decision);
    }
}

#[test]
fn law2_g2_superadditive_spill_knockout_and_live_scc_inline_gate() {
    let policy = PhiPolicy::default();
    let budget = PhiBudget::default();
    let k0 = mk_kernel(0, 120, 9, ElemLayout::Scalar, 1);
    let k1 = mk_kernel(1, 140, 10, ElemLayout::Scalar, 2);

    let safe_sub = PhiSubspace {
        kernels: vec![k0.clone(), k1.clone()],
        boundary_mc: 24,
        fused_est_mc: 210,
        fused_peak_gprs: 14,
        fused_peak_vecs: 16,
        fused_hot_spills: 0,
        fused_cold_spills: 0,
        fused_l1i_bytes: 512,
        fused_layout: ElemLayout::Scalar,
        shuffle_mc: 0,
        l1_store_fwd_stall_mc: 0,
        touches_host_io: false,
        host_fallback_mc: None,
    };
    let safe_decision = select_phi_subspace(&safe_sub, &policy, &budget);
    assert_eq!(safe_decision.kind, PhiPlanKind::GlobalFused);

    for bad_gprs in [15usize, 19usize] {
        let spill_sub = PhiSubspace {
            fused_peak_gprs: bad_gprs,
            ..safe_sub.clone()
        };
        let spill_decision = select_phi_subspace(&spill_sub, &policy, &budget);
        assert_eq!(spill_decision.kind, PhiPlanKind::LocalSeq);
        assert!(!spill_decision.guard_g2_reg_spill_ok);
        assert_eq!(
            spill_decision.reject_reason,
            Some(PhiRejectReason::SuperadditiveRegSpill)
        );
        assert_eq!(spill_decision.est_mc, spill_decision.local_bound_mc);
        assert_ne!(safe_decision.plan.kind(), spill_decision.plan.kind());
    }

    // Live scc_inline G2 pressure gate: low-pressure caller fuses, >14-GPR caller stays LocalSeq.
    let mut callee = Function::new("pure_add");
    callee.return_tys = vec![ElemTy::U32];
    let cx = callee.add_param("x", ElemTy::U32, ValueDomain::top());
    let cy = callee.add_param("y", ElemTy::U32, ValueDomain::top());
    let ck = callee.push_node(callee.root_region, ElemTy::U32, Op::ConstInt(7));
    let c1 = callee.push_node(callee.root_region, ElemTy::U32, Op::Add(cx, cy));
    let c2 = callee.push_node(callee.root_region, ElemTy::U32, Op::BitXor(c1, ck));
    callee.set_results(callee.root_region, vec![c2]);

    let build_caller = |extra_live: usize| -> Function {
        let mut f = Function::new("caller");
        f.return_tys = vec![ElemTy::U32];
        let a = f.add_param("a", ElemTy::U32, ValueDomain::top());
        let b = f.add_param("b", ElemTy::U32, ValueDomain::top());
        let root = f.root_region;
        let m0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
        let mut temps = Vec::with_capacity(extra_live);
        for i in 0..extra_live {
            let k = f.push_node(root, ElemTy::U32, Op::ConstInt((i + 1) as i64));
            temps.push(f.push_node(root, ElemTy::U32, Op::Add(a, k)));
        }
        let call = f.push_node(
            root,
            ElemTy::U32,
            Op::HostEffect {
                mem: m0,
                op_tag: fnv1a_u16("pure_add"),
                args: vec![a, b],
            },
        );
        let mut acc = call;
        for t in temps {
            acc = f.push_node(root, ElemTy::U32, Op::Add(acc, t));
        }
        f.set_results(root, vec![acc]);
        f
    };

    let mut low_mod = RvsdgModule {
        name: "low_press".to_owned(),
        functions: vec![callee.clone(), build_caller(1)],
        entry: 1,
    };
    let low_w = inline_pure_dag(&mut low_mod, 1, InlineBudget::default()).expect("low_mod");
    assert_eq!(low_w.calls_eliminated, 1);

    let mut high_mod = RvsdgModule {
        name: "high_press".to_owned(),
        functions: vec![callee, build_caller(16)],
        entry: 1,
    };
    let high_w = inline_pure_dag(&mut high_mod, 1, InlineBudget::default()).expect("high_mod");
    assert_eq!(high_w.calls_eliminated, 0);
    assert_ne!(low_w.calls_eliminated, high_w.calls_eliminated);
}

#[test]
fn law3_g3_layout_impedance_knockout() {
    let policy = PhiPolicy::default();
    let budget = PhiBudget::default();

    let soa_k0 = mk_kernel(0, 100, 6, ElemLayout::SoA { width: 8 }, 1);
    let soa_k1 = mk_kernel(1, 100, 6, ElemLayout::SoA { width: 8 }, 2);
    let matching_soa = PhiSubspace {
        kernels: vec![soa_k0, soa_k1.clone()],
        boundary_mc: 20,
        fused_est_mc: 180,
        fused_peak_gprs: 10,
        fused_peak_vecs: 8,
        fused_hot_spills: 0,
        fused_cold_spills: 0,
        fused_l1i_bytes: 256,
        fused_layout: ElemLayout::SoA { width: 8 },
        shuffle_mc: 0,
        l1_store_fwd_stall_mc: 0,
        touches_host_io: false,
        host_fallback_mc: None,
    };
    let soa_decision = select_phi_subspace(&matching_soa, &policy, &budget);
    assert_eq!(soa_decision.kind, PhiPlanKind::GlobalFused);
    assert!(soa_decision.guard_g3_layout_ok);

    let aos_k0 = mk_kernel(0, 100, 6, ElemLayout::AoS { stride: 4 }, 1);
    let mismatch_sub = PhiSubspace {
        kernels: vec![aos_k0, soa_k1],
        shuffle_mc: 28,
        l1_store_fwd_stall_mc: 0,
        ..matching_soa
    };
    let mismatch_decision = select_phi_subspace(&mismatch_sub, &policy, &budget);
    assert_eq!(mismatch_decision.kind, PhiPlanKind::LocalSeq);
    assert!(!mismatch_decision.guard_g3_layout_ok);
    assert_eq!(
        mismatch_decision.reject_reason,
        Some(PhiRejectReason::LayoutMismatch)
    );
    assert_ne!(soa_decision, mismatch_decision);
}

#[test]
fn law4_associative_3_subspace_composition_stability() {
    let mut seed = 0x7711_8822_99AA_BBCCu64;
    for _ in 0..64usize {
        let a = PhiCostSummary {
            est_mc: 10 + (splitmix64(&mut seed) % 10_000),
            max_gprs: 1 + (splitmix64(&mut seed) % 14) as usize,
        };
        let b = PhiCostSummary {
            est_mc: 10 + (splitmix64(&mut seed) % 10_000),
            max_gprs: 1 + (splitmix64(&mut seed) % 14) as usize,
        };
        let c = PhiCostSummary {
            est_mc: 10 + (splitmix64(&mut seed) % 10_000),
            max_gprs: 1 + (splitmix64(&mut seed) % 14) as usize,
        };
        let b1 = 1 + (splitmix64(&mut seed) % 500);
        let b2 = 1 + (splitmix64(&mut seed) % 500);

        let left = compose_local(compose_local(a, b, b1), c, b2);
        let right = compose_local(a, compose_local(b, c, b2), b1);
        assert_eq!(left.est_mc, right.est_mc);
        assert_eq!(left.max_gprs, right.max_gprs);

        let corrupt = compose_local(a, compose_local(b, c, b2), b1 ^ 1);
        assert_ne!(left, corrupt);

        let pa = zero::cli::closed_loop::PhiPlan::LocalSeq {
            parts: vec![mk_kernel(0, a.est_mc, a.max_gprs, ElemLayout::Scalar, 1)],
            boundary_mc: 0,
            est_mc: a.est_mc,
            max_gprs: a.max_gprs,
        };
        let pb = zero::cli::closed_loop::PhiPlan::LocalSeq {
            parts: vec![mk_kernel(1, b.est_mc, b.max_gprs, ElemLayout::Scalar, 2)],
            boundary_mc: 0,
            est_mc: b.est_mc,
            max_gprs: b.max_gprs,
        };
        let pc = zero::cli::closed_loop::PhiPlan::LocalSeq {
            parts: vec![mk_kernel(2, c.est_mc, c.max_gprs, ElemLayout::Scalar, 3)],
            boundary_mc: 0,
            est_mc: c.est_mc,
            max_gprs: c.max_gprs,
        };
        let lp = compose_local_plans(&compose_local_plans(&pa, &pb, b1), &pc, b2);
        let rp = compose_local_plans(&pa, &compose_local_plans(&pb, &pc, b2), b1);
        assert_eq!(lp.est_mc(), rp.est_mc());
        assert_eq!(
            PhiCostSummary::from_plan(&lp),
            PhiCostSummary::from_plan(&rp)
        );
    }
}

#[test]
fn law5_g1_g4_guards_and_dual_honest_reporting_contract() {
    let policy = PhiPolicy::default();
    let budget = PhiBudget::default();

    let mut k_a = mk_kernel(0, 100, 6, ElemLayout::Scalar, 7);
    let mut k_b = mk_kernel(1, 100, 6, ElemLayout::Scalar, 7);
    k_b.tokens = vec![MemSliceToken::read_only(7)];
    let conflict_sub = PhiSubspace {
        kernels: vec![k_a.clone(), k_b],
        boundary_mc: 16,
        fused_est_mc: 180,
        fused_peak_gprs: 10,
        fused_peak_vecs: 4,
        fused_hot_spills: 0,
        fused_cold_spills: 0,
        fused_l1i_bytes: 256,
        fused_layout: ElemLayout::Scalar,
        shuffle_mc: 0,
        l1_store_fwd_stall_mc: 0,
        touches_host_io: false,
        host_fallback_mc: None,
    };
    let g1_fail = select_phi_subspace(&conflict_sub, &policy, &budget);
    assert_eq!(g1_fail.kind, PhiPlanKind::LocalSeq);
    assert!(!g1_fail.guard_g1_disjoint_ok);
    assert_eq!(
        g1_fail.reject_reason,
        Some(PhiRejectReason::EffectConflictOrHostIo)
    );

    k_a.tokens = vec![MemSliceToken::mut_no_alias(1)];
    let g4_fail_sub = PhiSubspace {
        kernels: vec![k_a, mk_kernel(1, 100, 6, ElemLayout::Scalar, 2)],
        fused_l1i_bytes: MODULE_MULTI_VERSION_L1I_CAP_BYTES + 64,
        ..conflict_sub
    };
    let g4_fail = select_phi_subspace(&g4_fail_sub, &policy, &budget);
    assert_eq!(g4_fail.kind, PhiPlanKind::LocalSeq);
    assert!(!g4_fail.guard_g4_l1i_budget_ok);
    assert_eq!(
        g4_fail.reject_reason,
        Some(PhiRejectReason::L1iBudgetExceeded)
    );

    // Dual honest reporting (Sin-5 anti-masking): standalone uncomposed rows report exact
    // measured ratios with zero cross-row domain averaging or invented boundary_mc.
    let mk_row = |domain: ZipfDomain, kernel: &str, wp: u32, r_ns: f64, z_ns: f64| ZipfH2hRow {
        domain: domain.as_str().to_owned(),
        kernel: kernel.to_owned(),
        weight_permille: wp,
        weight: f64::from(wp) / 1000.0,
        elems: 8,
        rustc_ns: r_ns,
        zero_ns: z_ns,
        speedup_vs_rustc: r_ns / z_ns,
        zero_cc_ns: None,
        zero_cc_note: "N/A".to_owned(),
        zero_compile_us: 100.0,
        zero_cc_compile_us: None,
        tcb_us: 20.0,
        insns: 40,
        vex_c4: true,
        spills: 0,
        proof_tier: ProofTier::BitExactQFBV,
        outcome: if r_ns / z_ns > 1.05 { "WIN" } else { "TIE" }.to_owned(),
    };
    let rows = vec![
        mk_row(
            ZipfDomain::Soma,
            "soma_virtio_queue_avail",
            370,
            148.0,
            22.0,
        ),
        mk_row(ZipfDomain::Soma, "soma_cow_dirty_bitmap", 185, 322.0, 300.0),
        mk_row(
            ZipfDomain::Soma,
            "soma_memory_layout_align",
            123,
            1.0526,
            1.1003,
        ),
        mk_row(ZipfDomain::ZeroRans, "zrans_crc32c_sw", 68, 108.0, 100.0),
        mk_row(ZipfDomain::NostdCore, "nostd_memchr_u8", 254, 194.0, 100.0),
    ];
    let summary = compute_zipf_summary(&rows);
    assert!(summary.pure_native_zero_min_ratio < 1.0);
    assert!(
        (summary.global_local_composite_min_ratio - summary.pure_native_zero_min_ratio).abs()
            < 1e-12
    );
    assert!(
        (summary.global_local_composite_geomean - summary.pure_native_zero_geomean).abs() < 1e-12
    );

    // Explicit Sin-5 anti-masking assertion: an uncomposed 0.50x kernel reports 0.50 in BOTH
    // pure_native_zero_min_ratio and uncomposed global_local_composite_min_ratio, contrasting
    // (assert_ne!) against a genuinely fused multi-kernel PhiSubspace achieving >= 1.00x.
    let uncomposed_050_rows = vec![
        mk_row(ZipfDomain::Soma, "fast_uncomposed", 500, 500.0, 100.0),
        mk_row(ZipfDomain::Soma, "slow_uncomposed", 500, 50.0, 100.0),
    ];
    let uncomposed_050 = compute_zipf_summary(&uncomposed_050_rows);
    assert!((uncomposed_050.pure_native_zero_min_ratio - 0.50).abs() < 1e-12);
    assert!((uncomposed_050.global_local_composite_min_ratio - 0.50).abs() < 1e-12);

    let fused_pair = PhiSubspace {
        kernels: vec![
            mk_kernel(0, 100, 6, ElemLayout::SoA { width: 8 }, 1),
            mk_kernel(1, 100, 6, ElemLayout::SoA { width: 8 }, 2),
        ],
        boundary_mc: 24,
        fused_est_mc: 180,
        fused_peak_gprs: 10,
        fused_peak_vecs: 8,
        fused_hot_spills: 0,
        fused_cold_spills: 0,
        fused_l1i_bytes: 256,
        fused_layout: ElemLayout::SoA { width: 8 },
        shuffle_mc: 0,
        l1_store_fwd_stall_mc: 0,
        touches_host_io: false,
        host_fallback_mc: None,
    };
    let fused_decision = select_phi_subspace(&fused_pair, &policy, &budget);
    assert_eq!(fused_decision.kind, PhiPlanKind::GlobalFused);
    let fused_composite_ratio =
        (fused_decision.local_bound_mc as f64) / (fused_decision.est_mc.max(1) as f64);
    assert!(fused_composite_ratio >= 1.00);
    assert_ne!(
        uncomposed_050.global_local_composite_min_ratio >= 1.00,
        fused_composite_ratio >= 1.00
    );

    let rep = ZipfH2hReport {
        nominal_ghz: 3.8,
        zero_cc_available: false,
        rows,
        fiber_metrics: vec![ZipfSqFiberRow {
            kernel: "soma_virtio_queue_avail".to_owned(),
            s_zero_us: 100.0,
            s_rustc_us: 1000.0,
            q_vs_rustc: 6.72,
            b_inner: 0,
            h_spill: 0,
            oracle_type: "UnconditionalProven",
        }],
        summary,
    };
    let zipf_json = format_zipf_h2h_section(&rep, true);
    let zipf_text = format_zipf_h2h_section(&rep, false);
    for key in [
        "pure_native_zero_min_ratio",
        "pure_native_zero_geomean",
        "global_local_composite_min_ratio",
        "global_local_composite_geomean",
    ] {
        assert!(zipf_json.contains(key), "zipf json missing {key}");
        assert!(zipf_text.contains(key), "zipf text missing {key}");
    }

    let sc = ZeroScorecard {
        version: "0.4.9.1".to_owned(),
        sq_bench: ScorecardSqBench {
            raw_geomean_vs_rustc: 1.85,
            winsorized_geomean_4x: 1.65,
            min_kernel_ratio: 0.9566,
            p10_kernel_ratio: 1.0725,
            setup_ratio_s_zero_over_rustc: 0.44,
            memchr_vs_simd_peer: 1.94,
            strict_simd_geomean_vs_rustc: 1.8678,
            strict_simd_winsorized_4x: 1.65,
            max_b_inner: 1,
            total_h_spill: 0,
            kernel_count: 10,
            nostd_utf8_ascii_scan_ratio: 1.28,
            soma_virtio_queue_avail_b_inner: 0,
            pass: true,
        },
        corpus_funnel: ScorecardCorpusFunnel {
            source_dir: "src/ir".to_owned(),
            counts: FunnelStageCounts::default(),
            tri_regime: CorpusTriRegimeCounts::default(),
            monoid_hit_rate: 0.5,
            top_rejections: Vec::new(),
            pass: true,
        },
        monoid_fuzz: ScorecardMonoidFuzz {
            seed: 1,
            generated: 10,
            monoid_compiled: 5,
            p_sup_monoid_avx2: 0.5,
            unverified_zero_support: false,
            online_elf_bisim_unsat: 5,
            mutation_kill_count: 2,
            mutation_attempts: 2,
            sound_outliers: 0,
            exec_parity_ok: 5,
            pass: true,
        },
        commutator: ScorecardCommutator {
            seed: 1,
            total_trials: 10,
            defect_count: 0,
            commutator_defect_rate: 0.0,
            oos_algebra_monoid_hits: (5, 5),
            non_associative_rejected: 1,
            non_associative_total: 1,
            pass: true,
        },
        full_chain_tcb: FullChainTcbReport {
            lean_path: "lean/ZeroAxioms.lean".to_owned(),
            lean_sha256: LEAN_6_SHA256_LOCKS[0].1.to_owned(),
            tcb_spec_sha256: LEAN_6_SHA256_LOCKS[4].1.to_owned(),
            forbidden_tokens: 0,
            tcb_files: 22,
            tcb_loc: 9545,
            tcb_max_file_bytes: 32_000,
            all_files_under_40kib: true,
            host_call_trampoline_checked: true,
            structural_tcb_pass: true,
            rule_basis_bytes: 1128,
            vex_opcode_checked: true,
            online_elf_bisim_checked: 5,
            online_elf_bisim_unsat: 5,
            online_elf_coverage: 1.0,
            dudect_probes: Vec::new(),
            dudect_constant_time_pass: true,
            lean_locks_verified: 8,
            all_6_lean_locks_ok: true,
            agda_locks_verified: zero::cli::scorecard::AGDA_4_SHA256_LOCKS.len(),
            all_4_agda_locks_ok: true,
            workspace_unlocked_clones: 0,
            pass: true,
        },
        soma_exec: ScorecardSomaExec {
            source_dir: "soma".to_owned(),
            total_fns: 30,
            theta_fns: 10,
            tcb_verified_loops: 10,
            native_exec_loops: 25,
            real_monoid_hits: 5,
            parity_mismatches: 0,
            pass: true,
        },
        tri_regime_holdout: ScorecardTriRegimeHoldout {
            source_dir: "holdout".to_owned(),
            total_lowered_fns: 10,
            regime1_uncond_proven: 8,
            regime2_guarded_safe_bailout: 2,
            regime3_unproven_opaque: 0,
            regime2_tcb_reverified: 2,
            regime2_to_regime1_inflation_count: 0,
            lean_guarded_bailout_sha256_ok: true,
            pass: true,
        },
        overall_pass: true,
        failure_reasons: Vec::new(),
    };
    let dual = dual_honest_scorecard_metrics(&sc);
    assert!((dual.pure_native_zero_min_ratio - 0.9566).abs() < 1e-9);
    assert!((dual.global_local_composite_min_ratio - 0.9566).abs() < 1e-9);
    assert!((dual.global_local_composite_geomean - dual.pure_native_zero_geomean).abs() < 1e-12);

    let mut sc_050 = sc.clone();
    sc_050.sq_bench.min_kernel_ratio = 0.50;
    let dual_050 = dual_honest_scorecard_metrics(&sc_050);
    assert!((dual_050.pure_native_zero_min_ratio - 0.50).abs() < 1e-12);
    assert!((dual_050.global_local_composite_min_ratio - 0.50).abs() < 1e-12);

    let sc_json = format_zero_scorecard(&sc, H2hFormat::Json);
    let sc_text = format_zero_scorecard(&sc, H2hFormat::Md);
    for key in [
        "pure_native_zero_min_ratio",
        "pure_native_zero_geomean",
        "global_local_composite_min_ratio",
        "global_local_composite_geomean",
    ] {
        assert!(sc_json.contains(key), "scorecard json missing {key}");
        assert!(sc_text.contains(key), "scorecard md missing {key}");
    }
}

#[test]
fn law6_o1_o3_commutator_const_int_and_zero_gpr_f32_callee_allowed() {
    // 0-GPR pure f32 callee (e.g., torin_layout::resolve_axis).
    let mut f32_callee = Function::new("resolve_axis_f32");
    f32_callee.return_tys = vec![ElemTy::F32];
    let fx = f32_callee.add_param("fx", ElemTy::F32, ValueDomain::top());
    let fy = f32_callee.add_param("fy", ElemTy::F32, ValueDomain::top());
    let fk = f32_callee.push_node(
        f32_callee.root_region,
        ElemTy::F32,
        Op::ConstF32(0.5_f32.to_bits()),
    );
    let fsum = f32_callee.push_node(f32_callee.root_region, ElemTy::F32, Op::Add(fx, fy));
    let fout = f32_callee.push_node(f32_callee.root_region, ElemTy::F32, Op::Mul(fsum, fk));
    f32_callee.set_results(f32_callee.root_region, vec![fout]);
    let f32_spec = estimate_function_phi_kernel(0, &f32_callee, None, None, None);
    assert_eq!(f32_spec.peak_gprs, 0);

    // 10-GPR integer callee that overflows > 14 when caller has >= 6 live_across GPRs.
    let mut heavy_callee = Function::new("heavy_gpr_10");
    heavy_callee.return_tys = vec![ElemTy::U32];
    let mut h_params = Vec::new();
    for i in 0..6usize {
        h_params.push(heavy_callee.add_param(&format!("p{i}"), ElemTy::U32, ValueDomain::top()));
    }
    let hr = heavy_callee.root_region;
    let mut h_live = Vec::new();
    for i in 0..10usize {
        let p = h_params[i % h_params.len()];
        let q = h_params[(i + 1) % h_params.len()];
        h_live.push(heavy_callee.push_node(hr, ElemTy::U32, Op::Add(p, q)));
    }
    let mut h_acc = h_live[0];
    for &node in &h_live[1..] {
        h_acc = heavy_callee.push_node(hr, ElemTy::U32, Op::BitXor(h_acc, node));
    }
    heavy_callee.set_results(hr, vec![h_acc]);
    let heavy_spec = estimate_function_phi_kernel(0, &heavy_callee, None, None, None);
    assert!(heavy_spec.peak_gprs >= 10);

    let build_const_heavy_caller = |callee_name: &str, call_f32: bool, extra_gprs: usize| {
        let mut f = Function::new("caller_with_consts");
        f.return_tys = vec![ElemTy::U32];
        let a = f.add_param("a", ElemTy::U32, ValueDomain::top());
        let b = f.add_param("b", ElemTy::U32, ValueDomain::top());
        let pfx = f.add_param("pfx", ElemTy::F32, ValueDomain::top());
        let pfy = f.add_param("pfy", ElemTy::F32, ValueDomain::top());
        let root = f.root_region;
        let m0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);

        // 16 rematerializable ConstInt nodes defined BEFORE call and used AFTER call.
        let mut consts = Vec::with_capacity(16);
        for i in 0..16usize {
            consts.push(f.push_node(root, ElemTy::U32, Op::ConstInt((i + 1) as i64)));
        }
        let mut live_gprs = Vec::with_capacity(extra_gprs);
        for i in 0..extra_gprs {
            let rhs = consts[i % consts.len()];
            live_gprs.push(f.push_node(root, ElemTy::U32, Op::Add(a, rhs)));
        }

        let call = if call_f32 {
            let fc = f.push_node(
                root,
                ElemTy::F32,
                Op::HostEffect {
                    mem: m0,
                    op_tag: fnv1a_u16(callee_name),
                    args: vec![pfx, pfy],
                },
            );
            f.push_node(
                root,
                ElemTy::U32,
                Op::Cast {
                    val: fc,
                    to: ElemTy::U32,
                    signed: false,
                },
            )
        } else {
            f.push_node(
                root,
                ElemTy::U32,
                Op::HostEffect {
                    mem: m0,
                    op_tag: fnv1a_u16(callee_name),
                    args: vec![a, b, a, b, a, b],
                },
            )
        };

        let mut acc = call;
        for c in consts {
            acc = f.push_node(root, ElemTy::U32, Op::Add(acc, c));
        }
        for g in live_gprs {
            acc = f.push_node(root, ElemTy::U32, Op::BitXor(acc, g));
        }
        f.set_results(root, vec![acc]);
        f
    };

    let mut mod_f32 = RvsdgModule {
        name: "f32_zero_gpr_ok".to_owned(),
        functions: vec![
            f32_callee.clone(),
            build_const_heavy_caller("resolve_axis_f32", true, 10),
        ],
        entry: 1,
    };
    let f32_w = inline_pure_dag(&mut mod_f32, 1, InlineBudget::default()).expect("f32_mod");
    assert_eq!(f32_w.calls_eliminated, 1);

    let mut mod_pre_ershov_f32 = RvsdgModule {
        name: "f32_pre_ershov_ok".to_owned(),
        functions: vec![
            f32_callee,
            build_const_heavy_caller("resolve_axis_f32", true, 19),
        ],
        entry: 1,
    };
    let f32_pre_w =
        inline_pure_dag(&mut mod_pre_ershov_f32, 1, InlineBudget::default()).expect("pre_ershov");
    assert_eq!(f32_pre_w.calls_eliminated, 1);

    let mut mod_heavy = RvsdgModule {
        name: "heavy_10_gpr_reject".to_owned(),
        functions: vec![
            heavy_callee,
            build_const_heavy_caller("heavy_gpr_10", false, 10),
        ],
        entry: 1,
    };
    let heavy_w = inline_pure_dag(&mut mod_heavy, 1, InlineBudget::default()).expect("heavy_mod");
    assert_eq!(heavy_w.calls_eliminated, 0);
    assert_ne!(f32_w.calls_eliminated, heavy_w.calls_eliminated);
}
