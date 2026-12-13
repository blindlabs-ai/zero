//! Wave `v0.3.1` ZeroScorecard executable laws:
//! - Law 1: SplitMix64 (`S1 != S2`) Tri-Regime counterfactuals + unmodified TCB re-verification.
//! - Law 2: Tri-Regime Regime II -> I inflation & TCB reverification / Lean lock knockouts.
//! - Law 3: All 6/6 Init-only Lean 4.36.0 SHA-256 locks + 1-byte tamper fail-closed knockout.
//! - Law 4: All `v0.3.0.2` / `v0.3.0.3` / `v0.3.1` gate boundary fail-closed knockouts.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use zero::asm::select_function;
use zero::asm::target::TargetCpu;
use zero::cli::bench_h2h::H2hFormat;
use zero::cli::closed_loop::{
    audit_crate_dir_closed_loop, compile_function_with_context, compile_module_scc_closed_loop,
    has_crypto_name_token, is_crypto_or_ct_candidate, remap_secret_mask_for_batch_lift,
};
use zero::cli::h2h_zipf::ops::kernels_nostd::NOSTD_UTF8_ASCII_SCAN_SRC;
use zero::cli::scorecard::{
    CorpusTriRegimeCounts, DUDECT_T_THRESHOLD, FullChainTcbReport, FunnelStageCounts,
    LEAN_6_SHA256_LOCKS, ScorecardCommutator, ScorecardCorpusFunnel, ScorecardMonoidFuzz,
    ScorecardSomaExec, ScorecardSqBench, ScorecardTriRegimeHoldout, ZeroScorecard,
    classify_tri_regime_functions, dudect_trimmed_welch_t, evaluate_zero_scorecard_gates,
    format_zero_scorecard, function_has_guarded_bailout_tag, verify_function_tcb_unmodified,
    verify_workspace_lean_digests,
};
use zero::cli::soma_exec::{
    LoopParityOutcome, build_host_oracle_for_fn, check_exec_signature,
    execute_and_check_loop_parity,
};
use zero::fe::{parse_rust_fn_permissive, parse_rust_kernel};
use zero::ir::host_effect::fnv1a_u16;
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, ElemTy, Function, IrVariantId, LoopSelectorId,
    MODULE_MULTI_VERSION_L1I_CAP_BYTES, Op, RegionKind, RvsdgModule, SccCallContext, ValueDomain,
};
use zero::opt::{
    LEAN_GUARDED_BAILOUT_SHA256, VerificationRegime, batch_lift_0d_to_1d, prove_and_optimize,
    synthesize_guarded_bailout,
};

#[path = "common/workspace.rs"]
mod workspace;

fn workspace_root() -> PathBuf {
    workspace::workspace_root().to_path_buf()
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn build_regime1_masked_shift_fn() -> Function {
    parse_rust_kernel("pub fn r1_masked_shift(x: u64, s: u64) -> u64 { x << (s & 63) }")
        .expect("parse r1")
}

fn build_regime2_div_fn() -> Function {
    parse_rust_kernel("pub fn r2_div(a: u64, d: u64) -> u64 { a / d }").expect("parse r2")
}

fn build_regime3_opaque_loop_fn() -> Function {
    parse_rust_kernel(
        "pub fn r3_opaque_loop(n: u64, seed: u64) -> u64 {
            let mut acc: u64 = seed;
            let mut i: u64 = 0;
            while i < n {
                acc = (100u64 / (acc & 3)).wrapping_add(i);
                i = i.wrapping_add(1);
            }
            acc
        }",
    )
    .expect("parse r3")
}

fn passing_v031_scorecard_fixture() -> ZeroScorecard {
    let mut sc = ZeroScorecard {
        version: "0.3.1".to_owned(),
        sq_bench: ScorecardSqBench {
            raw_geomean_vs_rustc: 1.50,
            winsorized_geomean_4x: 1.25,
            min_kernel_ratio: 0.92,
            p10_kernel_ratio: 0.95,
            setup_ratio_s_zero_over_rustc: 0.10,
            memchr_vs_simd_peer: 1.15,
            strict_simd_geomean_vs_rustc: 1.20,
            strict_simd_winsorized_4x: 1.18,
            max_b_inner: 1,
            total_h_spill: 0,
            kernel_count: 10,
            nostd_utf8_ascii_scan_ratio: 1.08,
            soma_virtio_queue_avail_b_inner: 0,
            pass: true,
        },
        corpus_funnel: ScorecardCorpusFunnel {
            source_dir: "fixture".to_owned(),
            counts: FunnelStageCounts {
                n_total: 100,
                n_fe: 80,
                n_tcb: 60,
                n_exec: 50,
                n_loops: 30,
                n_monoid_hit: 10,
                n_fe_loops: 35,
            },
            tri_regime: CorpusTriRegimeCounts::default(),
            monoid_hit_rate: 10.0 / 30.0,
            top_rejections: Vec::new(),
            pass: true,
        },
        monoid_fuzz: ScorecardMonoidFuzz {
            seed: 0x7222_4BE3_C8CD_FA73,
            generated: 64,
            monoid_compiled: 20,
            p_sup_monoid_avx2: 0.3125,
            unverified_zero_support: false,
            online_elf_bisim_unsat: 20,
            mutation_kill_count: 8,
            mutation_attempts: 8,
            sound_outliers: 0,
            exec_parity_ok: 20,
            pass: true,
        },
        commutator: ScorecardCommutator {
            seed: 0x3CA0_01FF_83B3_C3F1,
            total_trials: 40,
            defect_count: 0,
            commutator_defect_rate: 0.0,
            oos_algebra_monoid_hits: (5, 5),
            non_associative_rejected: 4,
            non_associative_total: 4,
            pass: true,
        },
        full_chain_tcb: FullChainTcbReport {
            lean_path: "lean/ZeroAxioms.lean".to_owned(),
            lean_sha256: LEAN_6_SHA256_LOCKS[0].1.to_owned(),
            tcb_spec_sha256: LEAN_6_SHA256_LOCKS[4].1.to_owned(),
            forbidden_tokens: 0,
            tcb_files: 12,
            tcb_loc: 4200,
            tcb_max_file_bytes: 28_000,
            all_files_under_40kib: true,
            host_call_trampoline_checked: true,
            structural_tcb_pass: true,
            rule_basis_bytes: 16_000,
            vex_opcode_checked: true,
            online_elf_bisim_checked: 6,
            online_elf_bisim_unsat: 6,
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
            source_dir: "soma_fixture".to_owned(),
            total_fns: 120,
            theta_fns: 40,
            tcb_verified_loops: 30,
            native_exec_loops: 28,
            real_monoid_hits: 10,
            parity_mismatches: 0,
            pass: true,
        },
        tri_regime_holdout: ScorecardTriRegimeHoldout {
            source_dir: "holdout_fixture".to_owned(),
            total_lowered_fns: 50,
            regime1_uncond_proven: 20,
            regime2_guarded_safe_bailout: 25,
            regime3_unproven_opaque: 5,
            regime2_tcb_reverified: 25,
            regime2_to_regime1_inflation_count: 0,
            lean_guarded_bailout_sha256_ok: true,
            pass: true,
        },
        overall_pass: false,
        failure_reasons: Vec::new(),
    };
    evaluate_zero_scorecard_gates(&mut sc);
    sc
}

#[test]
fn law1_tri_regime_splitmix64_counterfactual_and_tcb_reverification() {
    let f_r1 = build_regime1_masked_shift_fn();
    let f_r2 = build_regime2_div_fn();
    let f_r3 = build_regime3_opaque_loop_fn();

    assert!(verify_function_tcb_unmodified(&f_r1));
    assert!(!verify_function_tcb_unmodified(&f_r2));

    let rep2 = synthesize_guarded_bailout(&f_r2);
    assert_eq!(rep2.regime, VerificationRegime::GuardedSafeBailout);
    let guarded_r2 = rep2.guarded_fn.as_ref().expect("guarded fn for r2");
    assert!(function_has_guarded_bailout_tag(guarded_r2));
    assert!(verify_function_tcb_unmodified(guarded_r2));

    let mut s1 = 0x1111_2222_3333_4444u64;
    let mut s2 = 0x9999_AAAA_BBBB_CCCCu64;
    let a1 = (splitmix64(&mut s1) % 10_000 + 100) as i64;
    let d1 = (splitmix64(&mut s1) % 97 + 2) as i64;
    let a2 = (splitmix64(&mut s2) % 10_000 + 100) as i64;
    let d2 = (splitmix64(&mut s2) % 97 + 2) as i64;
    let out1 = f_r2.eval(&[a1, d1], &mut []).expect("eval s1");
    let out2 = f_r2.eval(&[a2, d2], &mut []).expect("eval s2");
    assert_ne!(out1, out2, "SplitMix64 S1 != S2 counterfactual outputs");

    let tri =
        classify_tri_regime_functions(&[f_r1, f_r2, f_r3], "unit_tri_regime".to_owned(), true);
    assert_eq!(tri.total_lowered_fns, 3);
    assert_eq!(tri.regime1_uncond_proven, 1);
    assert_eq!(tri.regime2_guarded_safe_bailout, 1);
    assert_eq!(tri.regime3_unproven_opaque, 1);
    assert_eq!(tri.regime2_tcb_reverified, 1);
    assert_eq!(tri.regime2_to_regime1_inflation_count, 0);
    assert!(tri.pass);

    // Passing a pre-guarded 0xBA11 function as raw input must trigger inflation detection.
    let inflated = classify_tri_regime_functions(
        std::slice::from_ref(guarded_r2),
        "inflated".to_owned(),
        true,
    );
    assert_eq!(inflated.regime2_to_regime1_inflation_count, 1);
    assert!(!inflated.pass);
}

#[test]
fn law2_tri_regime_inflation_and_tcb_negative_knockouts() {
    let base = passing_v031_scorecard_fixture();
    assert!(
        base.overall_pass,
        "base fixture must pass: {:?}",
        base.failure_reasons
    );

    let mut inflated = base.clone();
    inflated
        .tri_regime_holdout
        .regime2_to_regime1_inflation_count = 1;
    evaluate_zero_scorecard_gates(&mut inflated);
    assert!(!inflated.overall_pass);
    assert!(
        inflated
            .failure_reasons
            .iter()
            .any(|r| r == "tri_regime_regime2_to_regime1_inflation")
    );

    let mut unverified_r2 = base.clone();
    unverified_r2.tri_regime_holdout.regime2_tcb_reverified -= 1;
    evaluate_zero_scorecard_gates(&mut unverified_r2);
    assert!(!unverified_r2.overall_pass);

    let mut bad_lean = base.clone();
    bad_lean.tri_regime_holdout.lean_guarded_bailout_sha256_ok = false;
    evaluate_zero_scorecard_gates(&mut bad_lean);
    assert!(!bad_lean.overall_pass);
}

#[test]
fn law3_all_6_lean_sha256_locks_and_tamper_knockout() {
    let root = workspace_root();
    let count = verify_workspace_lean_digests(&root).expect("8/8 lean locks must pass");
    assert_eq!(count, 8);
    assert_eq!(LEAN_6_SHA256_LOCKS[1].1, LEAN_GUARDED_BAILOUT_SHA256);

    let tmp_root =
        std::env::temp_dir().join(format!("zero_v031_lean_tamper_{}", std::process::id()));
    let tmp_lean = tmp_root.join("lean");
    fs::create_dir_all(&tmp_lean).expect("mkdir tmp lean");
    for (file_name, _) in LEAN_6_SHA256_LOCKS {
        let src = root.join("lean").join(file_name);
        let dst = tmp_lean.join(file_name);
        fs::copy(&src, &dst).expect("copy lean file");
    }
    assert_eq!(
        verify_workspace_lean_digests(&tmp_root).expect("clean copy"),
        8
    );

    let tampered = tmp_lean.join("ZeroGuardedBailoutSpec.lean");
    let mut bytes = fs::read(&tampered).expect("read spec");
    bytes.push(b' ');
    fs::write(&tampered, &bytes).expect("write tampered");
    assert!(
        verify_workspace_lean_digests(&tmp_root).is_err(),
        "1-byte tamper must fail closed"
    );
    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn law4_v0302_v0303_v031_gate_boundary_knockouts() {
    let base = passing_v031_scorecard_fixture();
    assert!(base.overall_pass);
    let json = format_zero_scorecard(&base, H2hFormat::Json);
    assert!(json.contains("\"overall_pass\":true"));
    assert!(json.contains("\"soma_exec\":"));
    assert!(json.contains("\"tri_regime_holdout\":"));
    assert!(json.contains("\"lean_locks_verified\":8"));

    let mut cases: Vec<(&str, ZeroScorecard)> = Vec::new();
    let mut c = base.clone();
    c.sq_bench.min_kernel_ratio = 0.849;
    cases.push(("min_kernel_ratio < 0.85", c));

    let mut c = base.clone();
    c.sq_bench.nostd_utf8_ascii_scan_ratio = 0.99;
    cases.push(("nostd_utf8_ascii_scan_ratio < 1.00", c));

    let mut c = base.clone();
    c.sq_bench.soma_virtio_queue_avail_b_inner = 1;
    cases.push(("soma_virtio_queue_avail_b_inner > 0", c));

    let mut c = base.clone();
    c.sq_bench.total_h_spill = 1;
    cases.push(("total_h_spill > 0", c));

    let mut c = base.clone();
    c.commutator.oos_algebra_monoid_hits = (4, 5);
    cases.push(("oos_algebra_monoid_hits < 5", c));

    let mut c = base.clone();
    c.soma_exec.native_exec_loops = 24;
    cases.push(("native_exec_loops < 25", c));

    let mut c = base.clone();
    c.soma_exec.real_monoid_hits = 4;
    cases.push(("real_monoid_hits < 5", c));

    let mut c = base.clone();
    c.soma_exec.parity_mismatches = 1;
    cases.push(("parity_mismatches > 0", c));

    let mut c = base.clone();
    c.full_chain_tcb.dudect_constant_time_pass = false;
    cases.push(("dudect_constant_time_pass == false", c));

    let mut c = base.clone();
    c.full_chain_tcb.forbidden_tokens = 1;
    cases.push(("forbidden_tokens > 0", c));

    let mut c = base.clone();
    c.full_chain_tcb.workspace_unlocked_clones = 1;
    cases.push(("workspace_unlocked_clones > 0", c));

    for (label, mut sc) in cases {
        evaluate_zero_scorecard_gates(&mut sc);
        assert!(
            !sc.overall_pass,
            "gate boundary fault `{label}` must flip overall_pass to false"
        );
    }
}

fn build_hot_strip_kernel(name: &str, seed_add: u64) -> Function {
    let src = format!(
        "pub fn {name}(xs: &[i64; 4], k: i64) -> i64 {{
            xs[0].wrapping_add(xs[2]).wrapping_add(k).wrapping_add({seed_add}i64)
        }}"
    );
    parse_rust_kernel(&src).expect("parse hot 0d tile kernel")
}

fn build_caller_theta_over(name: &str, targets: &[&str]) -> Function {
    let mut f = Function::new(name);
    f.return_tys = vec![ElemTy::U64];
    let root = f.root_region;
    let _p_n = f.add_param("n", ElemTy::U64, ValueDomain::range(1, 32));
    let _mem0 = f.add_param("mem", ElemTy::MemToken, ValueDomain::top());
    let arg_n = f.regions[root].arguments[0];
    let arg_mem = f.regions[root].arguments[1];
    let zero = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let one = f.push_node(root, ElemTy::U64, Op::ConstInt(1));

    let body = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let b_i = f.add_region_arg(body, ElemTy::U64, None);
    let b_n = f.add_region_arg(body, ElemTy::U64, None);
    let b_one = f.add_region_arg(body, ElemTy::U64, None);
    let mut b_mem = f.add_region_arg(body, ElemTy::MemToken, None);
    for callee in targets {
        b_mem = f.push_node(
            body,
            ElemTy::MemToken,
            Op::HostEffect {
                mem: b_mem,
                op_tag: fnv1a_u16(callee),
                args: vec![b_i],
            },
        );
    }
    let next_i = f.push_node(body, ElemTy::U64, Op::Add(b_i, b_one));
    let cond = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, b_n));
    f.set_results(body, vec![cond, next_i, b_n, b_one, b_mem]);

    let theta = f.push_node(
        root,
        ElemTy::U64,
        Op::Theta {
            inputs: vec![zero, arg_n, one, arg_mem],
            body,
            output_tys: vec![ElemTy::U64, ElemTy::U64, ElemTy::U64, ElemTy::MemToken],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: theta };
    let out_i = f.push_node(
        root,
        ElemTy::U64,
        Op::Project {
            owner: theta,
            index: 0,
        },
    );
    f.set_results(root, vec![out_i]);
    f
}

fn build_cap_call_fn(name: &str, callee: &str) -> Function {
    let mut f = Function::new(name);
    f.return_tys = vec![ElemTy::U64];
    let root = f.root_region;
    f.add_param("x", ElemTy::U64, ValueDomain::top());
    f.add_param("mem", ElemTy::MemToken, ValueDomain::top());
    let arg_x = f.regions[root].arguments[0];
    let arg_mem = f.regions[root].arguments[1];
    let _eff = f.push_node(
        root,
        ElemTy::MemToken,
        Op::HostEffect {
            mem: arg_mem,
            op_tag: fnv1a_u16(callee),
            args: vec![arg_x],
        },
    );
    f.set_results(root, vec![arg_x]);
    f
}

#[test]
fn law5_killswitch2_16_hot_kernels_l1i_cap_and_recursive_scc() {
    const HOT_KERNELS: usize = 56;
    let mut funcs: Vec<Function> = (0..HOT_KERNELS)
        .map(|i| build_hot_strip_kernel(&format!("hot_k_{i:02}"), (i as u64) + 1))
        .collect();
    let names: Vec<String> = funcs.iter().map(|f| f.name.clone()).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    funcs.push(build_caller_theta_over("hot_driver", &refs));

    let m = RvsdgModule {
        name: "ks2_16_hot".to_owned(),
        functions: funcs,
        entry: HOT_KERNELS,
    };
    let large_prof = zero::ir::DeterministicCounterProfile::new(
        [(4096, 1000), (4096, 0), (4096, 0), (4096, 0), (4096, 0)],
        10_000,
        10,
    )
    .expect("valid profile");

    let mut unconstrained_sum = 0usize;
    let mut max_ctx = SccCallContext::default_zipf();
    max_ctx.trip_dist = large_prof.to_trip_dist();
    max_ctx.caller_loop_depth = 1;
    max_ctx.remaining_l1i_mv_bytes = MODULE_MULTI_VERSION_L1I_CAP_BYTES;
    for f in &m.functions[..HOT_KERNELS] {
        let (_, _, _, delta) =
            compile_function_with_context(f, &max_ctx, TargetCpu::Zen2).expect("compile hot k");
        unconstrained_sum += delta;
    }
    assert!(
        unconstrained_sum > MODULE_MULTI_VERSION_L1I_CAP_BYTES,
        "{HOT_KERNELS} hot kernels unconstrained MV demand ({unconstrained_sum} B) must exceed 8192 B"
    );

    let rep = compile_module_scc_closed_loop(&m, Some(&large_prof), TargetCpu::Zen2)
        .expect("closed-loop module compile");
    assert!(rep.l1i_cap_respected);
    assert!(rep.total_multi_version_bytes <= MODULE_MULTI_VERSION_L1I_CAP_BYTES);
    assert_eq!(rep.receipts.len(), HOT_KERNELS + 1);
    assert!(rep.receipts.iter().all(|r| r.tcb_ok));
    assert!(
        rep.receipts[..HOT_KERNELS]
            .iter()
            .any(|r| r.winning_ir_variant == IrVariantId::Direct),
        "exceeding 8192 B must force lower-priority kernels back to Direct"
    );
    assert!(
        rep.receipts[..HOT_KERNELS]
            .iter()
            .any(|r| r.winning_ir_variant == IrVariantId::BatchLifted),
        "within 8192 B higher-priority hot kernels must keep BatchLifted"
    );

    let rec_mod = RvsdgModule {
        name: "ks2_rec_scc".to_owned(),
        functions: vec![
            build_cap_call_fn("rec_a", "rec_b"),
            build_cap_call_fn("rec_b", "rec_a"),
        ],
        entry: 0,
    };
    let rec_rep =
        compile_module_scc_closed_loop(&rec_mod, None, TargetCpu::Zen2).expect("rec compile");
    assert_eq!(rec_rep.callee_summaries.len(), 2);
    assert!(
        rec_rep
            .callee_summaries
            .iter()
            .all(|s| s.is_conservative_cycle())
    );
    assert!(rec_rep.receipts.iter().all(|r| !r.tcb_ok));
}

#[test]
fn law6_killswitch2_sk_declaration_order_permutation_invariance() {
    let base_funcs = vec![
        build_hot_strip_kernel("tie_alpha", 7),
        build_hot_strip_kernel("tie_beta", 7),
        build_hot_strip_kernel("leaf_gamma", 13),
        build_caller_theta_over("driver_main", &["tie_alpha", "tie_beta", "leaf_gamma"]),
    ];
    let base_mod = RvsdgModule {
        name: "ks2_sk_base".to_owned(),
        functions: base_funcs.clone(),
        entry: 3,
    };
    let base_rep =
        compile_module_scc_closed_loop(&base_mod, None, TargetCpu::Zen2).expect("base compile");
    let base_by_name: BTreeMap<String, _> = base_mod
        .functions
        .iter()
        .zip(
            base_rep
                .receipts
                .iter()
                .zip(base_rep.callee_summaries.iter()),
        )
        .map(|(f, (r, s))| (f.name.clone(), (*r, s.clone())))
        .collect();

    let mut rng = 0xD1B5_4A32_D192_ED03u64;
    for trial in 0..4 {
        let mut perm = base_funcs.clone();
        for i in (1..perm.len()).rev() {
            let j = (splitmix64(&mut rng) as usize) % (i + 1);
            perm.swap(i, j);
        }
        let perm_mod = RvsdgModule {
            name: format!("ks2_sk_perm_{trial}"),
            functions: perm,
            entry: 0,
        };
        let perm_rep =
            compile_module_scc_closed_loop(&perm_mod, None, TargetCpu::Zen2).expect("perm compile");
        assert_eq!(
            perm_rep.total_multi_version_bytes,
            base_rep.total_multi_version_bytes
        );
        assert_eq!(perm_rep.selector_win_counts, base_rep.selector_win_counts);
        assert_eq!(perm_rep.selector_unique_wins, base_rep.selector_unique_wins);
        assert_eq!(perm_rep.apoptosis_eligible, base_rep.apoptosis_eligible);
        let perm_by_name: BTreeMap<String, _> = perm_mod
            .functions
            .iter()
            .zip(
                perm_rep
                    .receipts
                    .iter()
                    .zip(perm_rep.callee_summaries.iter()),
            )
            .map(|(f, (r, s))| (f.name.clone(), (*r, s.clone())))
            .collect();
        assert_eq!(perm_by_name, base_by_name);
    }
}

#[test]
fn law7_killswitch2_context_sensitivity_counterfactual() {
    let k0d = build_hot_strip_kernel("tile_0d_ctx", 7);
    let ctx_depth0 = SccCallContext::default_zipf();
    let mut ctx_depth1 = SccCallContext::default_zipf();
    ctx_depth1.caller_loop_depth = 1;

    let (p0, r0, _, d0) =
        compile_function_with_context(&k0d, &ctx_depth0, TargetCpu::Zen2).expect("depth0");
    let (p1, r1, _, d1) =
        compile_function_with_context(&k0d, &ctx_depth1, TargetCpu::Zen2).expect("depth1");
    assert!(r0.tcb_ok && r1.tcb_ok);
    assert_eq!(p0.ir_variant, IrVariantId::Direct);
    assert_eq!(p1.ir_variant, IrVariantId::BatchLifted);
    assert_eq!(d0, 0);
    assert!(d1 > 0);
    assert_ne!(p0.code_bytes, p1.code_bytes);

    let div_fn = build_regime2_div_fn();
    let ctx_top = SccCallContext::default_zipf();
    let mut ctx_nz = SccCallContext::default_zipf();
    ctx_nz.verified_arg_domains = vec![ValueDomain::top(), ValueDomain::range(1, 50)];

    let (pg, rg, _, _) =
        compile_function_with_context(&div_fn, &ctx_top, TargetCpu::Zen2).expect("div top");
    let (pd, rd, _, _) =
        compile_function_with_context(&div_fn, &ctx_nz, TargetCpu::Zen2).expect("div nz");
    assert!(rg.tcb_ok && rd.tcb_ok);
    assert_eq!(pg.ir_variant, IrVariantId::GuardedBailout);
    assert_eq!(pd.ir_variant, IrVariantId::Direct);
    assert_ne!(
        (pg.ir_variant, &pg.code_bytes),
        (pd.ir_variant, &pd.code_bytes)
    );
}

#[test]
fn law8_4sin_batch_lift_ct_taint_auto_audit_and_live_dudect() {
    // Sin B: remap_secret_mask_for_batch_lift preserves taint across 0D->1D pure-scalar & buffered lifts.
    let leak_0d = parse_rust_kernel(
        "/// @domain k: 1..=100
        pub fn ct_div_0d(a: u64, k: u64) -> u64 {
            a.wrapping_add(100u64 / k)
        }",
    )
    .expect("parse leak_0d");
    let lifted_scalar = batch_lift_0d_to_1d(&leak_0d).expect("lift scalar 0d");
    assert_eq!(
        remap_secret_mask_for_batch_lift(&leak_0d, &lifted_scalar, 0b10),
        0b10
    );

    let mut buf_0d = Function::new("buf_0d_secret_div");
    buf_0d.add_buf(BufDecl {
        id: 0,
        name: "arr".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::U64,
        lanes: 0,
        static_len: Some(4),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    buf_0d.add_param("k", ElemTy::U64, ValueDomain::range(1, 100));
    buf_0d.return_tys = vec![ElemTy::U64];
    let root = buf_0d.root_region;
    let c100 = buf_0d.push_node(root, ElemTy::U64, Op::ConstInt(100));
    let k_arg = buf_0d.regions[root].arguments[0];
    let div = buf_0d.push_node(root, ElemTy::U64, Op::Div(c100, k_arg));
    buf_0d.set_results(root, vec![div]);
    let lifted_buf = batch_lift_0d_to_1d(&buf_0d).expect("lift buf 0d");
    let remapped = remap_secret_mask_for_batch_lift(&buf_0d, &lifted_buf, 0b10);
    assert_eq!(remapped, 0b100);
    assert_ne!(remapped, 0b10);

    let ctx_public = SccCallContext::default_zipf();
    assert!(compile_function_with_context(&lifted_buf, &ctx_public, TargetCpu::Zen2).is_ok());

    let mut ctx_unremapped = ctx_public.clone();
    ctx_unremapped.secret_param_mask = 0b10;
    assert!(
        compile_function_with_context(&lifted_buf, &ctx_unremapped, TargetCpu::Zen2).is_ok(),
        "unremapped mask hits out_0 instead of scalar param k (the exact Sin B bug)"
    );

    let mut ctx_remapped = ctx_public.clone();
    ctx_remapped.secret_param_mask = remapped;
    assert!(
        compile_function_with_context(&lifted_buf, &ctx_remapped, TargetCpu::Zen2).is_err(),
        "remapped secret_param_mask on BatchLifted must veto secret Op::Div"
    );

    let mut ctx_secret = ctx_public;
    ctx_secret.caller_loop_depth = 1;
    ctx_secret.secret_param_mask = 0b10;
    assert!(
        compile_function_with_context(&leak_0d, &ctx_secret, TargetCpu::Zen2).is_err(),
        "secret-branching 0D kernel must be vetoed on both Direct and BatchLifted"
    );

    let ct_ok_0d =
        parse_rust_kernel("pub fn ct_xor_0d(a: u64, k: u64) -> u64 { a ^ k }").expect("parse xor");
    let (ct_ok_path, _, _, _) =
        compile_function_with_context(&ct_ok_0d, &ctx_secret, TargetCpu::Zen2).expect("ct xor ok");
    assert!(ct_ok_path.ct_taint_ok);

    // Sin C: AutoAuditCrypto audits unannotated CT/crypto functions without false rejections.
    let utf8_fn = parse_rust_kernel(NOSTD_UTF8_ASCII_SCAN_SRC).expect("parse utf8");
    let ct_eq_fn = parse_rust_kernel(
        "pub fn constant_time_eq_u64(a: u64, b: u64) -> u64 {
            let d = a ^ b;
            d
        }",
    )
    .expect("parse ct_eq");
    let audit_mod = RvsdgModule {
        name: "auto_audit_crypto".to_owned(),
        functions: vec![utf8_fn.clone(), ct_eq_fn],
        entry: 0,
    };
    let audit_rep =
        compile_module_scc_closed_loop(&audit_mod, None, TargetCpu::Zen2).expect("auto audit");
    assert!(audit_rep.ct_auto_audited >= 2);
    assert!(audit_rep.ct_auto_audit_pass >= 2);
    assert!(audit_rep.ct_auto_audit_findings.is_empty());

    // Live Dudect timing check on closed-loop compiled nostd_utf8_ascii_scan with secret_param_mask = 1.
    let mut utf8_ctx = SccCallContext::default_zipf();
    utf8_ctx.secret_param_mask = 1;
    let (utf8_path, utf8_rec, _, _) =
        compile_function_with_context(&utf8_fn, &utf8_ctx, TargetCpu::Zen2).expect("utf8 ct");
    assert!(utf8_path.tcb_ok && utf8_path.ct_taint_ok && utf8_rec.tcb_ok);

    let work_dir = std::env::temp_dir().join(format!("zero_v031_dudect_{}", std::process::id()));
    fs::create_dir_all(&work_dir).expect("mkdir dudect");
    let obj_path = work_dir.join("utf8.o");
    let c_path = work_dir.join("probe.c");
    let exe_path = work_dir.join("probe");
    fs::write(&obj_path, &utf8_path.elf_bytes).expect("write elf");
    let c_src = r#"
#define _POSIX_C_SOURCE 199309L
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
extern uint8_t zero_nostd_utf8_ascii_scan(const uint8_t *bytes, uint64_t len, uint64_t n);
static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
static volatile uint64_t g_sink = 0;
__attribute__((noinline)) static uint64_t measure_scan(uint8_t *buf, uint8_t fill) {
    memset(buf, fill, 1024);
    g_sink ^= zero_nostd_utf8_ascii_scan(buf, 1024, 1024);
    uint64_t t0 = now_ns();
    for (int it = 0; it < 2000; it++) g_sink ^= zero_nostd_utf8_ascii_scan(buf, 1024, 1024);
    return now_ns() - t0;
}
int main(void) {
    static _Alignas(64) uint8_t raw[64 + 1024];
    uint8_t *buf = raw + 64;
    *(uint64_t *)(raw + 56) = 1024ULL;
    uint64_t da[128], db[128];
    static volatile uint8_t fills[2] = { 0x00, 0x7F };
    memset(buf, 0x00, 1024);
    if (zero_nostd_utf8_ascii_scan(buf, 1024, 1024) != 1) return 2;
    memset(buf, 0x7F, 1024);
    if (zero_nostd_utf8_ascii_scan(buf, 1024, 1024) != 1) return 2;
    for (int w = 0; w < 1024; w++) g_sink ^= zero_nostd_utf8_ascii_scan(buf, 1024, 1024);
    for (int r = 0; r < 128; r++) {
        uint8_t f0 = fills[0], f1 = fills[1];
        if ((r & 1) == 0) { da[r] = measure_scan(buf, f0); db[r] = measure_scan(buf, f1); }
        else { db[r] = measure_scan(buf, f1); da[r] = measure_scan(buf, f0); }
    }
    for (int r = 0; r < 128; r++) printf("%llu %llu\n", (unsigned long long)da[r], (unsigned long long)db[r]);
    return 0;
}
"#;
    fs::write(&c_path, c_src).expect("write c");
    let cc = Command::new("cc")
        .args(["-O3", "-march=native"])
        .arg(&c_path)
        .arg(&obj_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .expect("spawn cc");
    assert!(
        cc.status.success(),
        "cc failed: {}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let out = Command::new(&exe_path).output().expect("run dudect");
    assert!(out.status.success(), "dudect probe failed");
    let mut ca = Vec::with_capacity(128);
    let mut cb = Vec::with_capacity(128);
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let mut it = line.split_whitespace();
        if let (Some(a), Some(b)) = (it.next(), it.next()) {
            ca.push(a.parse::<f64>().expect("da"));
            cb.push(b.parse::<f64>().expect("db"));
        }
    }
    let t_abs = dudect_trimmed_welch_t(&ca, &cb);
    let _ = fs::remove_dir_all(&work_dir);
    assert!(
        t_abs < DUDECT_T_THRESHOLD,
        "nostd_utf8_ascii_scan dudect |t|={t_abs:.3} exceeded {DUDECT_T_THRESHOLD}"
    );
}

#[test]
fn law9_stage2_auto_audit_token_segment_and_apoptosis_counterfactual() {
    for (s, exp) in [
        ("machine_shape", false),
        ("shape_fields", false),
        ("shared_ram", false),
        ("create_shards", false),
        ("write_empty_handshake", false),
        ("amd_cache_sharing", false),
        ("leases", false),
        ("valid_sha256", true),
        ("sha256_compress", true),
        ("chacha20_quarter_round", true),
        ("poly1305_mac", true),
        ("constant_time_eq_u64", true),
        ("ct_eq_bytes", true),
        ("aes_gcm_seal", true),
        ("blake2b_hash", true),
    ] {
        assert_eq!(has_crypto_name_token(s), exp, "{s}");
    }
    let mk_scalar = |n: &str| {
        parse_rust_kernel(&format!(
            "pub fn {n}(x: u64) -> u64 {{ x.wrapping_add(1) }}"
        ))
        .unwrap()
    };
    let mk_ct = |n: &str| {
        parse_rust_kernel(&format!(
            "pub fn {n}(a: u64, b: u64) -> u64 {{ (a ^ b) | (a >> 3) }}"
        ))
        .unwrap()
    };
    assert!(!is_crypto_or_ct_candidate(&mk_scalar("valid_sha256")));
    assert!(is_crypto_or_ct_candidate(&mk_ct("zfn_alpha")));
    assert_ne!(
        is_crypto_or_ct_candidate(&mk_scalar("valid_sha256")),
        is_crypto_or_ct_candidate(&mk_ct("zfn_alpha"))
    );
    let m = RvsdgModule {
        name: "stage2_ct_seg".to_owned(),
        functions: vec![
            mk_scalar("machine_shape"),
            mk_scalar("shared_ram"),
            mk_scalar("valid_sha256"),
            mk_ct("zfn_alpha"),
            mk_ct("zfn_beta"),
        ],
        entry: 0,
    };
    let r = compile_module_scc_closed_loop(&m, None, TargetCpu::Zen2).expect("ct seg compile");
    assert_eq!((r.ct_auto_audited, r.ct_auto_audit_pass), (2, 2));
    assert!(r.ct_auto_audit_findings.is_empty());

    // Apoptosis semantics counterfactual: overlapping winner ThetaSimdLoop (W_win=1) vs zero-win VecAlgebraAvx2 (W_win=0).
    let cyc = zero::cli::bench_multiblock::build_strip_mined_slice_acc_ir(
        "cyclic_slice_acc_1d",
        ElemTy::I64,
    );
    let cyc_only = RvsdgModule {
        name: "ap_cyc_only".to_owned(),
        functions: vec![cyc.clone()],
        entry: 0,
    };
    let rep_only =
        compile_module_scc_closed_loop(&cyc_only, None, TargetCpu::Zen2).expect("ap cyc");
    assert_eq!(
        rep_only
            .selector_win_counts
            .get(&LoopSelectorId::ThetaSimdLoop)
            .copied(),
        Some(1)
    );
    assert!(
        !rep_only
            .apoptosis_eligible
            .contains(&LoopSelectorId::ThetaSimdLoop)
    );
    assert_eq!(
        rep_only.apoptosis_eligible,
        vec![LoopSelectorId::VecAlgebraAvx2]
    );

    // Counterfactual: when a scalar-only module has total_simd_wins == 0, apoptosis_eligible is empty.
    let scalar_only = RvsdgModule {
        name: "ap_scalar_only".to_owned(),
        functions: vec![mk_scalar("plain_inc")],
        entry: 0,
    };
    let rep_scalar =
        compile_module_scc_closed_loop(&scalar_only, None, TargetCpu::Zen2).expect("ap scalar");
    assert!(rep_scalar.apoptosis_eligible.is_empty());
    assert_ne!(rep_only.apoptosis_eligible, rep_scalar.apoptosis_eligible);
}

#[test]
fn law10_h11_exec_ptr_value_escape_and_repro_parity() {
    let acc_src = r#"
const ACC_NB: usize = 8;
const STRIPE_LEN: usize = 64;
const SECRET_CONSUME_RATE: usize = 8;

const fn accumulate_512(mut acc: [u64; ACC_NB], _input: &[u8], _input_offset: usize, _secret: &[u8], _secret_offset: usize) -> [u64; ACC_NB] {
    acc
}

#[inline(always)]
const fn accumulate_loop(mut acc: [u64; ACC_NB], input: &[u8], input_offset: usize, secret: &[u8], secret_offset: usize, nb_stripes: usize) -> [u64; ACC_NB] {
    let mut idx = 0;
    while idx < nb_stripes {
        acc = accumulate_512(acc, input, input_offset + idx * STRIPE_LEN, secret, secret_offset + idx * SECRET_CONSUME_RATE);
        idx += 1;
    }
    acc
}
"#;
    let acc_fn = parse_rust_fn_permissive(acc_src).expect("parse accumulate_loop");
    assert_eq!(acc_fn.return_tys, vec![ElemTy::Ptr]);
    let acc_opt = prove_and_optimize(&acc_fn, ArchProfile::X86_64Avx2).expect("opt acc");
    let acc_lf = select_function(
        &acc_opt.optimized.func,
        Some(&acc_opt.post_fixpoint.witness),
        Some(&acc_opt.reg_map),
        ArchProfile::X86_64Avx2,
    )
    .expect("select acc");
    assert_eq!(
        check_exec_signature(&acc_opt.optimized.func, &acc_lf),
        Err("exec_unsupported_ret_ty")
    );
    let mut acc_oracle = build_host_oracle_for_fn(&acc_opt.optimized.func).expect("acc oracle");
    let acc_stubs = acc_oracle.to_exec_stubs();
    let acc_outcome = execute_and_check_loop_parity(
        "h11_acc_repro",
        &acc_fn,
        &acc_opt,
        &acc_lf,
        &mut acc_oracle,
        &acc_stubs,
        0xB11D_0011,
    );
    assert!(matches!(
        acc_outcome,
        LoopParityOutcome::Skipped {
            reason: "exec_unsupported_ret_ty"
        }
    ));

    // Clean counterfactual: scalar-returning loop with legitimate Op::Load buffer reads passes and produces S1 != S2.
    let clean_fn = parse_rust_kernel(
        "pub fn sum_u64_slice(xs: &[u64]) -> u64 { let mut s: u64 = 0; let mut i: usize = 0; while i < xs.len() { s = s.wrapping_add(xs[i]); i += 1; } s }",
    )
    .expect("parse clean");
    let clean_opt = prove_and_optimize(&clean_fn, ArchProfile::X86_64Avx2).expect("opt clean");
    let clean_lf = select_function(
        &clean_opt.optimized.func,
        Some(&clean_opt.post_fixpoint.witness),
        Some(&clean_opt.reg_map),
        ArchProfile::X86_64Avx2,
    )
    .expect("select clean");
    assert_eq!(
        check_exec_signature(&clean_opt.optimized.func, &clean_lf),
        Ok(())
    );
    let mut clean_oracle =
        build_host_oracle_for_fn(&clean_opt.optimized.func).expect("clean oracle");
    let clean_stubs = clean_oracle.to_exec_stubs();
    let clean_outcome = execute_and_check_loop_parity(
        "h11_clean_slice",
        &clean_fn,
        &clean_opt,
        &clean_lf,
        &mut clean_oracle,
        &clean_stubs,
        0xB11D_0012,
    );
    match clean_outcome {
        LoopParityOutcome::Matched {
            s1_out,
            s2_out,
            counterfactual_diff,
            ..
        } => {
            assert!(counterfactual_diff);
            assert_ne!(s1_out, s2_out);
        }
        other => panic!("expected Matched for clean scalar loop, got {other:?}"),
    }

    // Synthetic Op::Cast(Op::BufPtr(0) -> ElemTy::I64) and scalar Add(BufPtr(0), 1) escapes must fail closed.
    let mk_ptr_escape = |name: &str, use_cast: bool| {
        let mut f = parse_rust_kernel(&format!("pub fn {name}(xs: &[u64]) -> i64 {{ 0 }}"))
            .expect("parse escape template");
        let r = f.root_region;
        let bp = f.push_node(r, ElemTy::Ptr, Op::BufPtr(0));
        let esc = if use_cast {
            f.push_node(
                r,
                ElemTy::I64,
                Op::Cast {
                    val: bp,
                    to: ElemTy::I64,
                    signed: true,
                },
            )
        } else {
            let c1 = f.push_node(r, ElemTy::I64, Op::ConstInt(1));
            f.push_node(r, ElemTy::I64, Op::Add(bp, c1))
        };
        f.set_results(r, vec![esc]);
        f
    };
    let cast_escape_fn = mk_ptr_escape("crafted_ptr_cast_escape", true);
    assert_eq!(
        check_exec_signature(&cast_escape_fn, &clean_lf),
        Err("exec_ptr_value_escape")
    );
    let add_escape_fn = mk_ptr_escape("crafted_ptr_add_escape", false);
    assert_eq!(
        check_exec_signature(&add_escape_fn, &clean_lf),
        Err("exec_ptr_value_escape")
    );
}

fn mk_crate(dir: &std::path::Path, name: &str, files: &[(&str, &str)]) {
    fs::create_dir_all(dir.join("src")).unwrap();
    let cfg = format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n");
    fs::write(dir.join("Cargo.toml"), cfg).unwrap();
    for (rel, body) in files {
        fs::write(dir.join(rel), body).unwrap();
    }
}

#[test]
fn law11_h14_path_invariant_ct_token_and_rename_invariance() {
    let fp = "error::<impl at /tmp/holdout14/ed25519-compact-2.6.1/src/error.rs:3:10: 3:15>::fmt";
    let ct = "<Point as subtle::ConstantTimeEq>::ct_eq";
    assert!(!has_crypto_name_token(fp));
    assert!(has_crypto_name_token(ct));
    assert!(has_crypto_name_token("edwards25519::GePrecomp::select"));
    assert_ne!(has_crypto_name_token(fp), has_crypto_name_token(ct));

    let base = std::env::temp_dir().join("zero_v040_h14_law11");
    let _ = fs::remove_dir_all(&base);
    let src = "pub mod error { pub struct E(pub u64); impl E { pub fn fmt(&self, x: u64) -> u64 { self.0 + x } } }\n\
               pub mod edwards25519 { pub struct Pt(pub u64); impl Pt { pub fn select(&self, x: u64) -> u64 { self.0 ^ x } } }\n";
    let (d1, d2) = (base.join("ed25519_dir"), base.join("opaque_dir"));
    mk_crate(&d1, "ed25519_dir", &[("src/lib.rs", src)]);
    mk_crate(&d2, "opaque_dir", &[("src/lib.rs", src)]);
    let r1 = audit_crate_dir_closed_loop(&d1, TargetCpu::Zen2).unwrap();
    let r2 = audit_crate_dir_closed_loop(&d2, TargetCpu::Zen2).unwrap();
    let _ = fs::remove_dir_all(&base);
    assert_eq!(r1.ct_auto_audited, 1);
    assert_eq!(r1.ct_auto_audited, r2.ct_auto_audited);
    assert_eq!(r1.ct_auto_audit_pass, r2.ct_auto_audit_pass);
}

#[test]
fn law12_h14_two_crate_mir_additivity_and_zero_hijack() {
    let base = std::env::temp_dir().join("zero_v040_h14_law12");
    let _ = fs::remove_dir_all(&base);
    let (ca, cb) = (base.join("crate_a"), base.join("crate_b"));
    mk_crate(
        &ca,
        "crate_a",
        &[
            (
                "src/lib.rs",
                "#[cfg(feature = \"extra\")] mod extra;\n\
                 pub mod edwards25519 { pub struct Pt(pub u64); impl Pt { pub fn select(&self, x: u64) -> u64 { self.0 ^ x } } }\n\
                 pub fn helper(x: u64) -> u64 { x.wrapping_add(3) }\n",
            ),
            (
                "src/extra.rs",
                "pub struct Ex(pub u64); impl Ex { pub fn select(&self, x: u64) -> u64 { self.0 + x } }\n",
            ),
        ],
    );
    mk_crate(
        &cb,
        "crate_b",
        &[(
            "src/lib.rs",
            "use missing_dep_xyz::Ghost;\n\
             pub struct Ot(pub u64); impl Ot { pub fn select(&self, x: u64) -> u64 { Ghost::map(self.0 + x) } }\n",
        )],
    );
    let ra = audit_crate_dir_closed_loop(&ca, TargetCpu::Zen2).unwrap();
    let rb = audit_crate_dir_closed_loop(&cb, TargetCpu::Zen2).unwrap();
    let rab = audit_crate_dir_closed_loop(&base, TargetCpu::Zen2).unwrap();
    let _ = fs::remove_dir_all(&base);
    assert_eq!(ra.ct_auto_audited, 1);
    assert_eq!(rb.ct_auto_audited, 0);
    assert_ne!(ra.ct_auto_audited, rb.ct_auto_audited);
    assert_eq!(rab.ct_auto_audited, ra.ct_auto_audited + rb.ct_auto_audited);
    assert_eq!(rab.fe_lowered_fns, ra.fe_lowered_fns + rb.fe_lowered_fns);
}
