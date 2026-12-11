#![forbid(unsafe_code)]

use zero::cli::bench_stability::{
    DEFAULT_ALLAN_REL_MAX, EpochStability, StabilityError, classify_paired_ratio_stability,
    hadamard_median_rel_dev_f64, paired_ratios_f64, parse_objdump_symbol_uops,
    summarize_objdump_uops,
};

#[test]
fn law1_common_mode_turbo_step_cancellation_counterfactual() {
    // Identical +20% mid-run Zen 2 turbo step in both base and cand (exact 1.25x speedup).
    let base = [
        100.0_f64, 100.1, 99.9, 100.0, 120.0, 120.1, 119.9, 120.0, 120.1,
    ];
    let cand = [
        80.0_f64, 80.08, 79.92, 80.0, 96.0, 96.08, 95.92, 96.0, 96.08,
    ];

    let rep = classify_paired_ratio_stability(&base, &cand, DEFAULT_ALLAN_REL_MAX)
        .expect("common-mode paired stability");
    assert_eq!(rep.raw_stability, EpochStability::NoisyTurboDrift);
    assert!(
        rep.allan_rel_dev > DEFAULT_ALLAN_REL_MAX,
        "expected raw allan_rel_dev > {}, got {}",
        DEFAULT_ALLAN_REL_MAX,
        rep.allan_rel_dev
    );
    assert!(
        rep.ratio_allan_rel_dev.abs() < 1e-12,
        "expected common-mode cancellation ratio_allan_rel_dev == 0.0, got {}",
        rep.ratio_allan_rel_dev
    );
    assert!(rep.ratio_robust_rel_dev.abs() < 1e-12);
    assert_eq!(rep.stability, EpochStability::Stable);
    assert_ne!(rep.raw_stability, rep.stability);
}

#[test]
fn law2_single_preemption_spike_immunity_vs_sustained_drift_knockout() {
    let base = [
        100.0_f64, 100.2, 99.9, 100.1, 100.0, 100.2, 99.8, 100.1, 100.0,
    ];
    // 1 isolated +35% preemption spike in round 4 of 9:
    let spike_cand = [
        100.0_f64, 100.1, 100.0, 100.0, 135.0, 100.1, 99.9, 100.0, 100.1,
    ];
    // Sustained +18% mid-run divergence in cand while base stays flat:
    let drift_cand = [
        100.0_f64, 100.1, 100.0, 100.0, 118.0, 118.2, 117.9, 118.1, 118.0,
    ];

    let spike_rep = classify_paired_ratio_stability(&base, &spike_cand, DEFAULT_ALLAN_REL_MAX)
        .expect("spike stability");
    assert!(
        spike_rep.ratio_allan_rel_dev > DEFAULT_ALLAN_REL_MAX,
        "naive ratio Allan should inflate on single preemption spike: {}",
        spike_rep.ratio_allan_rel_dev
    );
    assert!(
        spike_rep.ratio_robust_rel_dev <= DEFAULT_ALLAN_REL_MAX,
        "robust Hadamard should ignore 1-in-9 spike: {}",
        spike_rep.ratio_robust_rel_dev
    );
    assert_eq!(spike_rep.raw_stability, EpochStability::NoisyTurboDrift);
    assert_eq!(spike_rep.stability, EpochStability::Stable);
    assert_ne!(spike_rep.raw_stability, spike_rep.stability);

    let drift_rep = classify_paired_ratio_stability(&base, &drift_cand, DEFAULT_ALLAN_REL_MAX)
        .expect("drift stability");
    assert_eq!(drift_rep.stability, EpochStability::NoisyTurboDrift);
    assert_ne!(spike_rep.stability, drift_rep.stability);

    // Exact analytic second-difference check and alternating-drift knockout.
    let tri = hadamard_median_rel_dev_f64(&[10.0, 12.0, 10.0]).expect("3-sample hadamard");
    assert!((tri - (4.0 / (6.0_f64.sqrt() * 10.0))).abs() < 1e-12);
    let alt_ratios = [0.95_f64, 1.05, 0.95, 1.05, 0.95, 1.05, 0.95, 1.05, 0.95];
    let alt_dev = hadamard_median_rel_dev_f64(&alt_ratios).expect("alt hadamard");
    assert!(alt_dev > DEFAULT_ALLAN_REL_MAX);
}

#[test]
fn law3_fail_closed_boundary_rejection() {
    assert_eq!(paired_ratios_f64(&[], &[]), Err(StabilityError::EmptyInput));
    assert_eq!(
        paired_ratios_f64(&[1.0, 2.0], &[1.0]),
        Err(StabilityError::LengthMismatch(2, 1))
    );
    assert!(paired_ratios_f64(&[f64::NAN, 1.0], &[1.0, 1.0]).is_err());
    assert!(paired_ratios_f64(&[1.0, f64::INFINITY], &[1.0, 1.0]).is_err());
    assert!(paired_ratios_f64(&[1.0, 1.0], &[1.0, 0.0]).is_err());
    assert!(paired_ratios_f64(&[1.0, 1.0], &[1.0, -2.0]).is_err());

    assert_eq!(
        hadamard_median_rel_dev_f64(&[]),
        Err(StabilityError::EmptyInput)
    );
    assert_eq!(
        hadamard_median_rel_dev_f64(&[42.0]),
        Err(StabilityError::InsufficientSamples(1))
    );
    assert_eq!(
        hadamard_median_rel_dev_f64(&[42.0, 43.0]),
        Err(StabilityError::InsufficientSamples(2))
    );
    assert!(hadamard_median_rel_dev_f64(&[1.0, 1.0, f64::NAN]).is_err());
    assert!(hadamard_median_rel_dev_f64(&[1.0, 1.0, f64::NEG_INFINITY]).is_err());
    assert!(hadamard_median_rel_dev_f64(&[1.0, 1.0, -0.5]).is_err());

    assert!(classify_paired_ratio_stability(&[1.0, 1.0, 1.0], &[1.0, 1.0, 1.0], 0.0).is_err());
    assert!(classify_paired_ratio_stability(&[1.0, 1.0, 1.0], &[1.0, 1.0, 1.0], f64::NAN).is_err());
    assert!(classify_paired_ratio_stability(&[1.0, 2.0], &[1.0], 0.025).is_err());
    let one = classify_paired_ratio_stability(&[10.0], &[5.0], DEFAULT_ALLAN_REL_MAX)
        .expect("single sample");
    assert_eq!(one.stability, EpochStability::InsufficientSamples);
    let two = classify_paired_ratio_stability(&[10.0, 10.0], &[5.0, 5.0], DEFAULT_ALLAN_REL_MAX)
        .expect("two samples insufficient for Hadamard second-diff");
    assert_eq!(two.stability, EpochStability::InsufficientSamples);
}

#[test]
fn law4_static_uops_deterministic_and_got_push_regression_knockout() {
    let clean_asm = "\
0000000000001000 <__zero_wrap_dot_f32>:
    1000:\tc5 f8 77             \tvzeroupper
    1003:\tc5 fc 28 07          \tvmovaps ymm0,YMMWORD PTR [rdi]
    1007:\tc5 fc 59 06          \tvmulps ymm0,ymm0,YMMWORD PTR [rsi]
    100b:\tc3                   \tret
    100c:\tcc                   \tint3
";
    let regressed_asm = "\
0000000000001000 <__zero_wrap_dot_f32>:
    1000:\t53                   \tpush   rbx
    1001:\tc5 f8 77             \tvzeroupper
    1004:\tff 25 00 00 00 00    \tjmp    QWORD PTR [rip+0x0] # 200a <_GLOBAL_OFFSET_TABLE_+0x8>
    100a:\t5b                   \tpop    rbx
    100b:\tc3                   \tret
";
    let clean_a = parse_objdump_symbol_uops(clean_asm, "__zero_wrap_").expect("clean parse 1");
    let clean_b = parse_objdump_symbol_uops(clean_asm, "__zero_wrap_").expect("clean parse 2");
    assert_eq!(clean_a, clean_b, "static uOps must have 0.0000 variance");
    assert_eq!(clean_a.len(), 1);
    assert_eq!(clean_a[0].insn_count, 4);
    assert_eq!(clean_a[0].push_count, 0);
    assert_eq!(clean_a[0].pop_count, 0);
    assert_eq!(clean_a[0].vzeroupper_count, 1);
    assert_eq!(clean_a[0].got_indirect_count, 0);
    assert_eq!(clean_a[0].byte_len, 12);

    let reg = summarize_objdump_uops(regressed_asm).expect("regressed parse");
    assert_eq!(reg.push_count, 1);
    assert_eq!(reg.pop_count, 1);
    assert_eq!(reg.got_indirect_count, 1);
    assert_ne!(clean_a[0].got_indirect_count, reg.got_indirect_count);
    assert_ne!(clean_a[0].push_count, reg.push_count);

    assert_eq!(
        parse_objdump_symbol_uops("", "__zero_wrap_"),
        Err(StabilityError::EmptyDisassembly)
    );
    assert_eq!(
        parse_objdump_symbol_uops(clean_asm, "__missing_sym__"),
        Err(StabilityError::SymbolNotFound("__missing_sym__".into()))
    );
}
