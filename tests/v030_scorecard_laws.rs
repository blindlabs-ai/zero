//! Wave `v0.3.0` Anti-Goodhart ZeroScorecard executable laws:
//! - Law 1: Winsorized geometric mean (`cap = 4.0`) + `min_kernel_ratio` counterfactual sensitivity.
//! - Law 2: `p_sup < 0.05` -> `UNVERIFIED_ZERO_SUPPORT` fail-closed gate.
//! - Law 3: Dudect Welch `|t|` synthetic 2x skew (`|t| > 4.5`) vs balanced (`|t| < 4.5`),
//!   live `check-tcb --full-chain` structural + online ELF `QF_BV` bisim + branchless vs early-exit separation.
//! - Law 4: Monotonic real-Rust corpus funnel (`N_total >= N_fe >= N_tcb >= N_exec >= N_loops >= N_monoid_hit`)
//!   with explicit Zipfian rejection histogram + SOMA `total_loop_fns` denominator.
//! - Law 5: Strict SIMD peer `--h2h-zipf --strict-simd`, CLI flag dispatch, and unified `--scorecard`.

#![forbid(unsafe_code)]

use std::path::PathBuf;

use zero::cli::bench_h2h::H2hFormat;
use zero::cli::h2h_soma::{FALLBACK_HERMETIC_DIR, execute_soma_replay};
use zero::cli::h2h_zipf::execute_zipf_h2h_bench_with_mode;
use zero::cli::scorecard::{
    DEFAULT_WINSOR_CAP, DUDECT_T_THRESHOLD, MIN_MONOID_SUPPORT_P_SUP, MonoidFuzzEvalInput,
    ScorecardCliAction, UNVERIFIED_ZERO_SUPPORT_BANNER, compute_corpus_funnel,
    dudect_trimmed_welch_t, evaluate_monoid_fuzz_support, execute_zero_scorecard,
    format_corpus_funnel, format_full_chain_tcb, format_monoid_fuzz_report, format_zero_scorecard,
    min_and_p10_ratio, monoid_support_banner, raw_geomean, run_check_tcb_full_chain,
    try_parse_scorecard_cli, weighted_geomean_capped, winsorized_geomean,
};

#[path = "common/workspace.rs"]
mod workspace;

fn workspace_root() -> PathBuf {
    workspace::workspace_root().to_path_buf()
}

#[test]
fn law1_winsorized_geomean_and_min_ratio_counterfactual() {
    let skewed = [100.0, 0.8];
    let capped = [4.0, 0.8];
    let w_skewed = winsorized_geomean(&skewed, DEFAULT_WINSOR_CAP);
    let w_capped = winsorized_geomean(&capped, DEFAULT_WINSOR_CAP);
    let r_skewed = raw_geomean(&skewed);

    assert!(
        (w_skewed - w_capped).abs() < 1e-12,
        "100.0x outlier must cap at 4.0x: w_skewed={w_skewed}, w_capped={w_capped}"
    );
    assert_ne!(
        w_skewed, r_skewed,
        "winsorized geomean must differ from raw geomean on 100.0x outlier"
    );
    assert!(
        r_skewed > 8.0 && w_skewed < 2.0,
        "raw={r_skewed} inflated while winsorized={w_skewed} bounded"
    );

    let wg_skewed = weighted_geomean_capped(&[(0.5, 100.0), (0.5, 0.8)], Some(4.0));
    let wg_capped = weighted_geomean_capped(&[(0.5, 4.0), (0.5, 0.8)], Some(4.0));
    assert!((wg_skewed - wg_capped).abs() < 1e-12);

    let (min_r, p10_r) = min_and_p10_ratio(&[100.0, 0.8, 1.2, 2.0]);
    assert!(
        (min_r - 0.8).abs() < 1e-12,
        "min_kernel_ratio must preserve downside 0.8x floor, got {min_r}"
    );
    assert!(p10_r >= min_r);
}

#[test]
fn law2_monoid_fuzz_unverified_zero_support_fail_closed() {
    assert!((MIN_MONOID_SUPPORT_P_SUP - 0.05).abs() < 1e-12);
    let low_sup = evaluate_monoid_fuzz_support(&MonoidFuzzEvalInput {
        seed: 0x5EED_0001,
        generated: 100,
        monoid_compiled: 2,
        p_sup_monoid_avx2: 0.02,
        online_elf_bisim_unsat: 2,
        mutation_kill_count: 2,
        mutation_attempts: 2,
        sound_outliers: 0,
        exec_parity_ok: 2,
    });
    assert!(low_sup.unverified_zero_support);
    assert!(!low_sup.pass);
    assert_eq!(
        monoid_support_banner(&low_sup),
        UNVERIFIED_ZERO_SUPPORT_BANNER
    );
    let json = format_monoid_fuzz_report(&low_sup, H2hFormat::Json);
    assert!(json.contains(UNVERIFIED_ZERO_SUPPORT_BANNER));

    let zero_kills = evaluate_monoid_fuzz_support(&MonoidFuzzEvalInput {
        seed: 0x5EED_0002,
        generated: 40,
        monoid_compiled: 10,
        p_sup_monoid_avx2: 0.25,
        online_elf_bisim_unsat: 10,
        mutation_kill_count: 0,
        mutation_attempts: 4,
        sound_outliers: 0,
        exec_parity_ok: 10,
    });
    assert!(zero_kills.unverified_zero_support);
    assert!(!zero_kills.pass);

    let ok = evaluate_monoid_fuzz_support(&MonoidFuzzEvalInput {
        seed: 0x5EED_0003,
        generated: 40,
        monoid_compiled: 10,
        p_sup_monoid_avx2: 0.25,
        online_elf_bisim_unsat: 10,
        mutation_kill_count: 4,
        mutation_attempts: 4,
        sound_outliers: 0,
        exec_parity_ok: 10,
    });
    assert!(!ok.unverified_zero_support);
    assert!(ok.pass);
    assert_eq!(monoid_support_banner(&ok), "VERIFIED_MONOID_SUPPORT");
}

#[test]
fn law3_dudect_synthetic_skew_and_live_full_chain_tcb() {
    let mut base_a = Vec::with_capacity(128);
    let mut skew_b = Vec::with_capacity(128);
    let mut bal_b = Vec::with_capacity(128);
    for i in 0..128usize {
        let jitter = ((i % 5) as f64) - 2.0;
        base_a.push(100.0 + jitter);
        bal_b.push(100.0 + jitter);
        skew_b.push(200.0 + jitter * 1.5);
    }
    let t_skew = dudect_trimmed_welch_t(&base_a, &skew_b);
    let t_bal = dudect_trimmed_welch_t(&base_a, &bal_b);
    assert!(
        t_skew > DUDECT_T_THRESHOLD,
        "2x synthetic timing skew must trip Dudect |t| > 4.5, got {t_skew}"
    );
    assert!(
        t_bal < DUDECT_T_THRESHOLD,
        "balanced timing streams must stay below Dudect |t| < 4.5, got {t_bal}"
    );

    let root = workspace_root();
    let rep = run_check_tcb_full_chain(&root).expect("check-tcb --full-chain");
    assert!(rep.structural_tcb_pass, "structural TCB failed: {rep:?}");
    assert_eq!(rep.forbidden_tokens, 0);
    assert!(
        rep.all_files_under_40kib,
        "zero-tcb file exceeded 40KiB: {}",
        rep.tcb_max_file_bytes
    );
    assert!(rep.tcb_max_file_bytes < zero::cli::TCB_MAX_FILE_BYTES);
    assert!(rep.vex_opcode_checked);
    assert!(rep.host_call_trampoline_checked);
    assert!(zero::cli::scorecard::verify_host_call_trampoline_gate());
    assert!(rep.tcb_loc > 0 && rep.tcb_files > 0);
    assert!(rep.online_elf_bisim_checked >= 5);
    assert_eq!(rep.online_elf_bisim_unsat, rep.online_elf_bisim_checked);
    assert!(rep.dudect_constant_time_pass, "Dudect CT failed: {rep:?}");
    assert!(rep.pass);

    let safe_src = "#![forbid(unsafe_code)]\npub fn unsafe_obligation() {}\n// unsafe todo!\n";
    assert!(zero::cli::find_forbidden_rust_tokens(safe_src, "ok.rs").is_empty());
    for bad_src in [
        "pub unsafe fn f() {}",
        "#[allow(dead_code)] pub fn f() {}",
        "pub fn f(x: i32) -> i32 { x.clamp(0, 1) }",
        "pub fn f() { todo!() }",
        "pub fn f() { unimplemented!() }",
    ] {
        assert!(
            !zero::cli::find_forbidden_rust_tokens(bad_src, "bad.rs").is_empty(),
            "clean-code scanner must reject `{bad_src}`"
        );
    }

    let md = format_full_chain_tcb(&rep, H2hFormat::Md);
    assert!(md.contains("structural=true"));
    assert!(md.contains("host_call_trampoline_checked=true"));
    assert!(md.contains("dudect_ct=true"));

    let ct_probes: Vec<_> = rep
        .dudect_probes
        .iter()
        .filter(|p| p.expect_constant_time)
        .collect();
    assert_eq!(ct_probes.len(), 3);
    for p in ct_probes {
        assert!(
            p.constant_time_pass && p.welch_t_abs < DUDECT_T_THRESHOLD,
            "branchless probe {} leaked timing |t|={}",
            p.probe_name,
            p.welch_t_abs
        );
        assert_eq!(p.b_inner, 0, "probe {} had B_inner > 0", p.probe_name);
        assert_eq!(p.h_spill, 0, "probe {} had H_spill > 0", p.probe_name);
    }

    let memchr_probe = rep
        .dudect_probes
        .iter()
        .find(|p| p.probe_name == "memchr_early_vs_late_match")
        .expect("memchr probe");
    assert!(!memchr_probe.expect_constant_time);
    assert!(
        memchr_probe.b_inner > 0,
        "early-exit memchr must keep B_inner > 0"
    );

    let text = format_full_chain_tcb(&rep, H2hFormat::Text);
    assert!(text.contains("FULL_CHAIN_TCB"));
}

#[test]
fn law4_monotonic_corpus_funnel_and_soma_denominator() {
    let root = workspace_root();
    let funnel = compute_corpus_funnel(&root.join("src/ir")).expect("corpus funnel on src/ir");
    assert!(
        funnel.counts.is_monotonic(),
        "funnel not monotonic: {:?}",
        funnel.counts
    );
    assert!(funnel.counts.n_total > 0);
    assert!(
        !funnel.top_rejections.is_empty(),
        "expected non-empty rejection taxonomy"
    );
    let json = format_corpus_funnel(&funnel, H2hFormat::Json);
    assert!(json.contains("\"monotonic\":true"));
    assert!(json.contains("\"unlowered_pure_nodes\":"));
    assert!(json.contains("\"capability_call_nodes\":"));
    assert!(json.contains("\"unsafe_obligation_nodes\":"));
    assert!(json.contains("\"n_pure_theta_body_loops\":"));
    assert!(json.contains("\"n_impure_theta_body_loops\":"));
    assert_eq!(
        funnel.tri_regime.n_pure_theta_body_loops + funnel.tri_regime.n_impure_theta_body_loops,
        funnel.counts.n_fe_loops
    );
    assert!(funnel.counts.n_loops <= funnel.tri_regime.n_pure_theta_body_loops);
    let md = format_corpus_funnel(&funnel, H2hFormat::Md);
    assert!(md.contains("n_pure_theta_body_loops"));
    assert!(md.contains("n_impure_theta_body_loops"));

    let hermetic_dir = root.join(FALLBACK_HERMETIC_DIR);
    let soma = execute_soma_replay(Some(&hermetic_dir), None).expect("soma replay");
    assert!(soma.total_fns_scanned >= soma.replayed_count);
    assert!(soma.total_loop_fns >= soma.monoid_hits);
    assert!(soma.monoid_hit_rate <= 1.0);
}

#[test]
fn law5_strict_simd_zipf_and_unified_scorecard_e2e() {
    let raw_args = vec!["zero".into(), "--h2h-zipf".into()];
    assert_eq!(try_parse_scorecard_cli(&raw_args).expect("parse"), None);
    let tcb_args = vec!["zero".into(), "check-tcb".into()];
    assert_eq!(try_parse_scorecard_cli(&tcb_args).expect("parse"), None);

    let strict_args = vec![
        "zero".into(),
        "--h2h-zipf".into(),
        "--strict-simd".into(),
        "--format".into(),
        "json".into(),
    ];
    assert!(matches!(
        try_parse_scorecard_cli(&strict_args).expect("parse"),
        Some(ScorecardCliAction::H2hZipfStrictSimd {
            strict_simd: true,
            format: H2hFormat::Json,
            ..
        })
    ));

    let strict_zipf = execute_zipf_h2h_bench_with_mode(None, true).expect("strict-simd zipf");
    assert!(strict_zipf.summary.strict_simd);
    assert_eq!(strict_zipf.rows.len(), 10);
    assert_eq!(strict_zipf.summary.total_h_spill, 0);
    assert!(strict_zipf.summary.winsorized_geomean_vs_rustc <= 4.0 + 1e-9);
    assert!(strict_zipf.summary.min_kernel_ratio > 0.0);
    assert!(strict_zipf.summary.memchr_vs_simd_peer > 0.0);

    let root = workspace_root();
    let sc = execute_zero_scorecard(
        &root,
        Some(&root.join("src/ir")),
        None,
        0x5EED_0030_5AFE_0001,
        40,
        4_000,
    )
    .expect("execute_zero_scorecard");
    assert!(sc.sq_bench.pass, "sq_bench failed: {:?}", sc.sq_bench);
    assert!(
        sc.corpus_funnel.pass,
        "corpus_funnel failed: {:?}",
        sc.corpus_funnel
    );
    assert!(sc.commutator.pass, "commutator failed: {:?}", sc.commutator);
    assert_eq!(sc.commutator.defect_count, 0);
    assert!(
        sc.full_chain_tcb.pass,
        "full_chain_tcb failed: {:?}",
        sc.full_chain_tcb
    );
    assert!(
        sc.monoid_fuzz.pass,
        "monoid_fuzz failed: {:?}",
        sc.monoid_fuzz
    );
    assert!(!sc.monoid_fuzz.unverified_zero_support);
    assert!(
        sc.overall_pass,
        "scorecard failed: {:?}",
        sc.failure_reasons
    );

    let sc_json = format_zero_scorecard(&sc, H2hFormat::Json);
    assert!(sc_json.contains("\"overall_pass\":true"));
    let sc_md = format_zero_scorecard(&sc, H2hFormat::Md);
    assert!(sc_md.contains("Zero Anti-Goodhart Scorecard"));
}
