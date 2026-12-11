#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use zero::cli::bench_stability::{
    DEFAULT_ALLAN_REL_MAX, DEFAULT_IQR_REL_MAX, EpochStability, PeerSlot, allan_deviation_rel,
    allan_variance_f64, classify_epoch_stability, interleaved_ab_order, interleaved_k_way_order,
    parse_highest_physical_core, pick_isolated_bench_core, pick_isolated_bench_core_from_sysfs,
};

#[test]
fn law1_allan_variance_exact_analytic_and_fail_closed_validation() {
    let constant = [42.0_f64, 42.0, 42.0, 42.0, 42.0];
    let var_const = allan_variance_f64(&constant).expect("constant series");
    assert!((var_const - 0.0).abs() < 1e-12);
    let rel_const = allan_deviation_rel(&constant).expect("constant rel dev");
    assert!((rel_const - 0.0).abs() < 1e-12);

    // Alternating +/-1 around 100: diffs are +2, -2, +2, -2 -> sum_sq = 16, denom = 2*(5-1) = 8 -> 2.0
    let alt = [99.0_f64, 101.0, 99.0, 101.0, 99.0];
    let var_alt = allan_variance_f64(&alt).expect("alternating series");
    assert!(
        (var_alt - 2.0).abs() < 1e-12,
        "expected exact Allan variance 2.0, got {var_alt}"
    );
    let rel_alt = allan_deviation_rel(&alt).expect("alternating rel dev");
    let expected_rel_alt = 2.0_f64.sqrt() / 99.0;
    assert!((rel_alt - expected_rel_alt).abs() < 1e-12);

    // Single +18 step jump at M=5: diff = 18 -> 324 / 8 = 40.5
    let step = [100.0_f64, 100.0, 100.0, 118.0, 118.0];
    let var_step = allan_variance_f64(&step).expect("step series");
    assert!(
        (var_step - 40.5).abs() < 1e-12,
        "expected exact Allan variance 40.5, got {var_step}"
    );

    // Fail-closed rejection of insufficient samples and NaN / Inf / non-positive means.
    assert!(allan_variance_f64(&[]).is_err());
    assert!(allan_variance_f64(&[10.0]).is_err());
    assert!(allan_variance_f64(&[f64::NAN, 10.0]).is_err());
    assert!(allan_variance_f64(&[10.0, f64::INFINITY]).is_err());
    assert!(allan_variance_f64(&[10.0, f64::NEG_INFINITY]).is_err());
    assert!(allan_variance_f64(&[10.0, 0.0]).is_err());
    assert!(allan_variance_f64(&[10.0, -1.0]).is_err());

    assert!(classify_epoch_stability(&[f64::NAN, 10.0], 0.03, 0.05).is_err());
    assert!(classify_epoch_stability(&[10.0, 0.0], 0.03, 0.05).is_err());
    assert!(classify_epoch_stability(&[10.0, -5.0], 0.03, 0.05).is_err());

    let single = classify_epoch_stability(&[10.0], DEFAULT_ALLAN_REL_MAX, DEFAULT_IQR_REL_MAX)
        .expect("single sample classification");
    assert_eq!(single.stability, EpochStability::InsufficientSamples);
}

#[test]
fn law2_counterfactual_turbo_step_drift_knockout() {
    let stable_epochs = [
        100.0_f64, 100.2, 99.9, 100.1, 99.8, 100.0, 100.1, 99.9, 100.0,
    ];
    let drifted_epochs = [
        100.0_f64, 100.2, 99.9, 100.1, 118.0, 118.2, 117.9, 118.1, 118.0,
    ];

    let stable_rep =
        classify_epoch_stability(&stable_epochs, DEFAULT_ALLAN_REL_MAX, DEFAULT_IQR_REL_MAX)
            .expect("stable report");
    let drifted_rep =
        classify_epoch_stability(&drifted_epochs, DEFAULT_ALLAN_REL_MAX, DEFAULT_IQR_REL_MAX)
            .expect("drifted report");

    assert_eq!(stable_rep.stability, EpochStability::Stable);
    assert_eq!(drifted_rep.stability, EpochStability::NoisyTurboDrift);
    assert_ne!(stable_rep.stability, drifted_rep.stability);
    assert!(
        drifted_rep.allan_variance > stable_rep.allan_variance * 10.0,
        "expected >10x Allan variance amplification on +18% drift: stable={} drifted={}",
        stable_rep.allan_variance,
        drifted_rep.allan_variance
    );
    assert!(
        drifted_rep.allan_rel_dev > stable_rep.allan_rel_dev * 10.0,
        "expected >10x relative Allan deviation amplification: stable={} drifted={}",
        stable_rep.allan_rel_dev,
        drifted_rep.allan_rel_dev
    );
}

#[test]
fn law3_topology_highest_physical_core_selection_and_sysfs() {
    let entries_24t = [
        "0,12\n", "1,13\n", "2,14\n", "3,15\n", "4,16\n", "5,17\n", "6,18\n", "7,19\n", "8,20\n",
        "9,21\n", "10,22\n", "11,23\n", "0,12\n", "1,13\n", "2,14\n", "3,15\n", "4,16\n", "5,17\n",
        "6,18\n", "7,19\n", "8,20\n", "9,21\n", "10,22\n", "11,23\n",
    ];
    let choice = parse_highest_physical_core(&entries_24t).expect("24-thread SMT topology");
    assert_eq!(choice.core, 11);
    assert_ne!(choice.core, 0);
    assert_eq!(choice.smt_sibling, Some(23));
    assert_eq!(choice.physical_core_count, 12);

    // Range syntax and non-SMT single-thread groups.
    let range_choice = parse_highest_physical_core(&["0-1", "2-3", "4"]).expect("range topology");
    assert_eq!(range_choice.core, 4);
    assert_eq!(range_choice.smt_sibling, None);
    assert_eq!(range_choice.physical_core_count, 3);

    // Fail-closed when only Core 0 exists.
    assert!(parse_highest_physical_core(&["0,12"]).is_err());
    assert!(parse_highest_physical_core(&[]).is_err());

    // Synthetic sysfs directory check honoring `online = 0` exclusion.
    let tmp_dir = PathBuf::from(format!("/tmp/zero_w10d_sysfs_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    for (cpu_id, sib, online) in [
        (0, "0,4", None),
        (1, "1,5", Some("1\n")),
        (2, "2,6", Some("0\n")),
        (4, "0,4", Some("1\n")),
        (5, "1,5", Some("1\n")),
        (6, "2,6", Some("0\n")),
    ] {
        let topo = tmp_dir.join(format!("cpu{cpu_id}")).join("topology");
        fs::create_dir_all(&topo).expect("create sysfs test topo");
        fs::write(topo.join("thread_siblings_list"), sib).expect("write siblings");
        if let Some(on) = online {
            fs::write(tmp_dir.join(format!("cpu{cpu_id}")).join("online"), on)
                .expect("write online");
        }
    }
    let sys_choice =
        pick_isolated_bench_core_from_sysfs(&tmp_dir).expect("synthetic sysfs topology");
    let _ = fs::remove_dir_all(&tmp_dir);
    assert_eq!(sys_choice.core, 1);
    assert_eq!(sys_choice.smt_sibling, Some(5));

    // Live Linux sysfs check when running on a multi-core Linux host.
    if PathBuf::from("/sys/devices/system/cpu/cpu1/topology/thread_siblings_list").exists() {
        let live = pick_isolated_bench_core().expect("live Linux topology");
        assert_ne!(live.core, 0);
        assert!(live.physical_core_count >= 2);
    }
}

#[test]
fn law4_interleaved_abba_and_kway_balance_laws() {
    for rounds in 0..=8 {
        let sched = interleaved_ab_order(rounds);
        assert_eq!(sched.len(), rounds * 4);
        let count_a = sched.iter().filter(|&&s| s == PeerSlot::A).count();
        let count_b = sched.iter().filter(|&&s| s == PeerSlot::B).count();
        assert_eq!(count_a, rounds * 2);
        assert_eq!(count_b, rounds * 2);

        let mut a_before_b = 0usize;
        let mut b_before_a = 0usize;
        let mut pos_sum_a = 0usize;
        let mut pos_sum_b = 0usize;
        for (i, &si) in sched.iter().enumerate() {
            match si {
                PeerSlot::A => pos_sum_a += i,
                PeerSlot::B => pos_sum_b += i,
            }
            for &sj in &sched[(i + 1)..] {
                if si == PeerSlot::A && sj == PeerSlot::B {
                    a_before_b += 1;
                } else if si == PeerSlot::B && sj == PeerSlot::A {
                    b_before_a += 1;
                }
            }
        }
        assert_eq!(
            a_before_b, b_before_a,
            "ABBA precedence imbalance for rounds={rounds}"
        );
        assert_eq!(
            pos_sum_a, pos_sum_b,
            "ABBA positional drift imbalance for rounds={rounds}"
        );
    }

    // 3-way mirrored schedule balance check (Peer 0, 1, 2).
    let k3 = interleaved_k_way_order(3, 5);
    assert_eq!(k3.len(), 30);
    for p1 in 0..3 {
        for p2 in (p1 + 1)..3 {
            let mut p1_before_p2 = 0usize;
            let mut p2_before_p1 = 0usize;
            for (i, &si) in k3.iter().enumerate() {
                for &sj in &k3[(i + 1)..] {
                    if si == p1 && sj == p2 {
                        p1_before_p2 += 1;
                    } else if si == p2 && sj == p1 {
                        p2_before_p1 += 1;
                    }
                }
            }
            assert_eq!(p1_before_p2, p2_before_p1);
        }
    }
}
