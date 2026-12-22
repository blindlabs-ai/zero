//! Gate `G-HARV`: Dual SHA-256 Anti-Goodhart Exclusion Membrane, Symmetric `call reg`
//! Harvester, Side-by-Side `J_legacy` vs `J_cal` Replay Bench, and 4 Mandatory `assert_ne!`
//! Negative Knockouts.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use zero::cli::bench_h2h::H2hFormat;
use zero::cli::harvest_bench::{
    DEFAULT_EXCLUSIONS_TXT_PATH, DEFAULT_HOLDOUT_SHA256_PATH, ExclusionMembrane, FailureClass,
    HarvestBenchConfig, HarvestCliAction, Stratum, build_harvest_report,
    compile_and_run_symmetric_harness, format_harvest_report, harvest_module_consts,
    harvest_stratified_kernels, has_unresolved_harvest_refs, normalize_crate_stem,
    parse_orig_sig_types, run_harvest_self_check, try_parse_harvest_cli,
};
use zero::cli::replay_bench::{
    ReplayCliAction, calibrate_legacy_vs_cal, format_replay_report, run_replay_self_check,
    try_parse_replay_cli,
};
use zero::ir::util::sha256_hex;

static GATE_TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

struct GateTmpDir(PathBuf);

impl GateTmpDir {
    fn new(tag: &str) -> Self {
        let id = GATE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("zero_gharv_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&p).expect("create gate tmp dir");
        Self(p)
    }
}

impl Drop for GateTmpDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn g_harv_knockout_a_synthetic_h50_raw_and_newline_hashes() {
    let tmp = GateTmpDir::new("h50");
    let h50 = tmp.0.join("holdout_names.sha256");
    let e987 = tmp.0.join("exclusions.txt");

    let raw_hash = sha256_hex(b"secret_raw_crate");
    let nl_hash = sha256_hex(b"secret_nl_crate\n");
    let hyphen_nl_hash = sha256_hex(b"secret-hy-crate\n");
    fs::write(&h50, format!("{raw_hash}\n{nl_hash}\n{hyphen_nl_hash}\n")).expect("write h50");
    fs::write(&e987, "some_other_excluded\n").expect("write e987");

    let membrane = ExclusionMembrane::load(&h50, &e987).expect("load synthetic membrane");
    let allowed = membrane.check_crate_allowed("clean_dev_crate_xyz");
    let blocked_raw = membrane.check_crate_allowed("secret_raw_crate");
    let blocked_nl = membrane.check_crate_allowed("secret_nl_crate");
    let blocked_raw_canonical = membrane.check_crate_allowed("Secret-Raw-Crate-1.2.3");
    let blocked_nl_canonical = membrane.check_crate_allowed("secret_hy_crate-0.4.0.crate");

    assert!(allowed.is_ok(), "clean crate should pass: {allowed:?}");
    assert_ne!(allowed.is_ok(), blocked_raw.is_ok());
    assert_ne!(allowed.is_ok(), blocked_nl.is_ok());
    assert_ne!(allowed.is_ok(), blocked_raw_canonical.is_ok());
    assert_ne!(allowed.is_ok(), blocked_nl_canonical.is_ok());
}

#[test]
fn g_harv_knockout_b_e987_names_and_single_crate_dir_blocked() {
    let tmp = GateTmpDir::new("e987");
    let e987_path = PathBuf::from(DEFAULT_EXCLUSIONS_TXT_PATH);
    let h50_path = PathBuf::from(DEFAULT_HOLDOUT_SHA256_PATH);

    let (h50, e987) = if h50_path.is_file() && e987_path.is_file() {
        (h50_path, e987_path)
    } else {
        let sh50 = tmp.0.join("h50.sha256");
        let se987 = tmp.0.join("e987.txt");
        fs::write(&sh50, format!("{}\n", sha256_hex(b"dummy_h50\n"))).expect("write h50");
        fs::write(&se987, "borsh\nzbus\nzune_core\n").expect("write e987");
        (sh50, se987)
    };

    let membrane = ExclusionMembrane::load(&h50, &e987).expect("load membrane");
    let allowed = membrane.check_crate_allowed("clean_dev_crate_999");
    let blocked_borsh = membrane.check_crate_allowed("borsh");
    let blocked_zbus = membrane.check_crate_allowed("ZBUS-6.6.0.crate");
    let blocked_canonical = membrane.check_crate_allowed("zune-core-0.4.12");

    assert!(allowed.is_ok());
    assert_ne!(allowed.is_ok(), blocked_borsh.is_ok());
    assert_ne!(allowed.is_ok(), blocked_zbus.is_ok());
    assert_ne!(allowed.is_ok(), blocked_canonical.is_ok());

    let borsh_crate = tmp.0.join("borsh_pkg");
    fs::create_dir_all(borsh_crate.join("src")).expect("mkdir");
    fs::write(
        borsh_crate.join("Cargo.toml"),
        "[package]\nname = \"borsh\"\nversion = \"1.0.0\"\n",
    )
    .expect("write Cargo.toml");
    fs::write(
        borsh_crate.join("src/lib.rs"),
        "pub fn id_u64(x: u64) -> u64 { x + 1 }\n",
    )
    .expect("write lib.rs");

    let mut cfg = HarvestBenchConfig::with_corpus(borsh_crate);
    cfg.holdout_sha256_path = h50;
    cfg.exclusions_txt_path = e987;
    let dir_blocked = harvest_stratified_kernels(&cfg);
    assert_ne!(allowed.is_ok(), dir_blocked.is_ok());
}

#[test]
fn g_harv_knockout_c_missing_or_empty_exclusion_files_fail_closed() {
    let tmp = GateTmpDir::new("missing");
    let valid_h50 = tmp.0.join("valid.sha256");
    let valid_e987 = tmp.0.join("valid.txt");
    let empty_file = tmp.0.join("empty.txt");
    let missing_file = tmp.0.join("does_not_exist.txt");

    fs::write(&valid_h50, format!("{}\n", sha256_hex(b"holdout_x\n"))).expect("write h50");
    fs::write(&valid_e987, "borsh\n").expect("write e987");
    fs::write(&empty_file, "   \n\n").expect("write empty");

    let ok_membrane = ExclusionMembrane::load(&valid_h50, &valid_e987);
    let missing_h50 = ExclusionMembrane::load(&missing_file, &valid_e987);
    let missing_e987 = ExclusionMembrane::load(&valid_h50, &missing_file);
    let empty_h50 = ExclusionMembrane::load(&empty_file, &valid_e987);
    let empty_e987 = ExclusionMembrane::load(&valid_h50, &empty_file);

    assert!(ok_membrane.is_ok());
    assert_ne!(ok_membrane.is_ok(), missing_h50.is_ok());
    assert_ne!(ok_membrane.is_ok(), missing_e987.is_ok());
    assert_ne!(ok_membrane.is_ok(), empty_h50.is_ok());
    assert_ne!(ok_membrane.is_ok(), empty_e987.is_ok());
}

#[test]
fn g_harv_knockout_d_self_check_1bit_mutation_aborts_both_harnesses() {
    let clean_harvest = run_harvest_self_check(0x5EED_0047_0001, false);
    let mutated_harvest = run_harvest_self_check(0x5EED_0047_0001, true);
    assert!(
        clean_harvest.is_ok(),
        "clean harvest self-check failed: {clean_harvest:?}"
    );
    assert_ne!(clean_harvest.is_ok(), mutated_harvest.is_ok());

    let clean_replay = run_replay_self_check(0x5EED_0047_0001, false);
    let mutated_replay = run_replay_self_check(0x5EED_0047_0001, true);
    assert!(
        clean_replay.is_ok(),
        "clean replay self-check failed: {clean_replay:?}"
    );
    assert_ne!(clean_replay.is_ok(), mutated_replay.is_ok());
}

#[test]
fn g_harv_good_stratified_harvest_symmetric_call_reg_and_replay_side_by_side() {
    let tmp = GateTmpDir::new("good");
    let h50 = tmp.0.join("h50.sha256");
    let e987 = tmp.0.join("e987.txt");
    fs::write(&h50, format!("{}\n", sha256_hex(b"blocked_crate\n"))).expect("write h50");
    fs::write(&e987, "borsh\nzbus\n").expect("write e987");

    let crate_dir = tmp.0.join("clean_math_crate");
    fs::create_dir_all(crate_dir.join("src")).expect("mkdir src");
    fs::write(
        crate_dir.join("Cargo.toml"),
        "[package]\nname = \"clean_math_crate\"\nversion = \"0.1.0\"\n",
    )
    .expect("write Cargo.toml");
    fs::write(
        crate_dir.join("src/lib.rs"),
        r#"
pub fn tiny_rot(x: u64, y: u64) -> u64 {
    let t = x ^ y.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (t << 11) | (t >> 53)
}

pub fn tiny_rot_dup(x: u64, y: u64) -> u64 {
    let t = x ^ y.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (t << 11) | (t >> 53)
}

pub fn branch_clamp_mix(a: i64, b: i64, c: i64) -> i64 {
    let x = if a > b { a - b } else { b - a };
    let y = if x > c { x ^ c } else { x + c };
    let z = if (y & 1) == 0 { y.wrapping_mul(3) } else { y.wrapping_mul(5) };
    let w = if z < 0 { -z } else { z };
    let u = if (w & 4) != 0 { w ^ 0x55AA } else { w + 0x33CC };
    let v = if u > 1000 { u - 1000 } else { u + 17 };
    (v ^ a).wrapping_add(b)
}

pub fn loop_sum_u32(xs: &[u32]) -> u32 {
    let mut acc: u32 = 0;
    let mut i: usize = 0;
    while i < xs.len() {
        acc = acc.wrapping_add(xs[i].wrapping_mul(3).wrapping_add(1));
        i += 1;
    }
    acc
}
"#,
    )
    .expect("write lib.rs");

    assert_eq!(normalize_crate_stem("crc32fast-1.5.6.crate"), "crc32fast");

    let mut cfg = HarvestBenchConfig::with_corpus(crate_dir);
    cfg.holdout_sha256_path = h50;
    cfg.exclusions_txt_path = e987;
    cfg.min_s = 1;
    cfg.min_m = 0;
    cfg.min_l = 1;
    cfg.min_total = 2;

    let sel = harvest_stratified_kernels(&cfg).expect("harvest synthetic dev crate");
    assert!(sel.count_s >= 1, "expected >=1 SmallScalar kernel");
    assert!(sel.count_l >= 1, "expected >=1 LoopSimd kernel");
    assert!(sel.duplicates_deduped == 0 || sel.kernels.iter().all(|k| !k.id.is_empty()));

    let run_dir = tmp.0.join("run");
    let (overhead_ns, metrics) =
        compile_and_run_symmetric_harness(&sel.kernels, cfg.seed, &run_dir, false)
            .expect("symmetric call_reg harness");
    assert!(overhead_ns.is_finite());
    assert_eq!(metrics.len(), sel.kernels.len());
    for m in &metrics {
        assert_eq!(m.alloc_bytes, 0);
        assert_eq!(m.parity_failures, 0);
        assert!(m.zero_ns > 0.0 && m.rustc_ns > 0.0);
    }

    let c_driver = fs::read_to_string(run_dir.join("harvest_call_reg_driver.c")).expect("read C");
    assert!(c_driver.contains("volatile fn_"));
    assert!(c_driver.contains("CLOCK_MONOTONIC_RAW"));
    assert!(c_driver.contains("__wrap_malloc"));

    let mut rep = build_harvest_report(&cfg, &sel, overhead_ns, &metrics, true);
    assert_eq!(rep.total_alloc_bytes, 0);
    assert_eq!(rep.total_parity_failures, 0);
    assert!(rep.rows.iter().all(|r| {
        matches!(
            r.failure_class,
            FailureClass::Pass
                | FailureClass::RustcIsaFloor
                | FailureClass::ZeroAbiPrologueOverhead
                | FailureClass::ZeroGlobalWaterfillMiss
                | FailureClass::ZeroLocalRegAllocSpill
                | FailureClass::ZeroSimdVectorizeMiss
                | FailureClass::FrontendLoweringGap
        )
    }));
    rep.min_s_speedup = 1.05;
    let json = format_harvest_report(&rep, H2hFormat::Json);
    assert!(json.contains("\"taxonomy\""));
    assert!(json.contains("\"rows\""));

    let samples = vec![
        ("k1".to_owned(), 0.5, 12.0, 10.0),
        ("k2".to_owned(), 0.5, 20.0, 4.0),
    ];
    let replay_rep = calibrate_legacy_vs_cal(0x42, false, &samples, 0.5, true);
    assert!(replay_rep.no_masking_invariant);
    assert!(replay_rep.j_legacy_raw_geomean > replay_rep.j_cal_winsorized_geomean);
    let md = format_replay_report(&replay_rep, H2hFormat::Md);
    assert!(md.contains("J_legacy") && md.contains("J_cal"));
    let rjson = format_replay_report(&replay_rep, H2hFormat::Json);
    assert!(rjson.contains("\"j_legacy\":") && rjson.contains("\"j_cal\":"));

    let h_args: Vec<String> = [
        "zero",
        "--harvest-bench",
        "--self-check",
        "--seed",
        "0x1234",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    assert!(matches!(
        try_parse_harvest_cli(&h_args).expect("parse harvest"),
        Some(HarvestCliAction::SelfCheckOnly {
            seed: 0x1234,
            mutate_1bit: false
        })
    ));

    let r_args: Vec<String> = [
        "zero",
        "--replay-bench",
        "--strict-simd",
        "--format",
        "json",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    assert!(matches!(
        try_parse_replay_cli(&r_args).expect("parse replay"),
        Some(ReplayCliAction::Run(c)) if c.strict_simd && c.format == H2hFormat::Json
    ));

    assert_eq!(Stratum::MediumBranch.as_str(), "medium_branch");
}

#[test]
fn g_harv_knockout_e_sig_parse_pub_crate_inline_and_fixed_array() {
    let plain = "pub fn pad_to_64(len: usize) -> usize { (len + 63) & !63 }";
    let attr_pub_crate = r#"
/// Pads length (e.g., block size) to 64 bytes.
#[cfg(target_feature = "avx2")]
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn pad_to_64(len: usize) -> usize {
    (len + 63) & !63
}
"#;
    let simd_arr = r#"
/// Prune block (NEON/AVX2 helper).
#[inline(always)]
#[allow(unused)]
pub(crate) fn simd_prune_block_f32(rd_values: &[f32; 8], max_dist: f32) -> u8 {
    let mut mask = 0u8;
    let mut i = 0usize;
    while i < 8 {
        if rd_values[i] <= max_dist {
            mask |= 1u8 << i;
        }
        i += 1;
    }
    mask
}
"#;
    let (plain_tys, plain_ret) = parse_orig_sig_types(plain);
    let (attr_tys, attr_ret) = parse_orig_sig_types(attr_pub_crate);
    assert_eq!(plain_tys, vec!["usize".to_owned()]);
    assert_eq!(plain_ret, "usize");
    assert_eq!(attr_tys, plain_tys);
    assert_eq!(attr_ret, plain_ret);
    assert_ne!(attr_tys, Vec::<String>::new());

    let (arr_tys, arr_ret) = parse_orig_sig_types(simd_arr);
    assert_eq!(arr_tys, vec!["&[f32; 8]".to_owned(), "f32".to_owned()]);
    assert_eq!(arr_ret, "u8");
    assert_ne!(arr_tys[0], "&[f32]");

    let tmp = GateTmpDir::new("sig_pub_crate");
    let h50 = tmp.0.join("h50.sha256");
    let e997 = tmp.0.join("e997.txt");
    fs::write(&h50, format!("{}\n", sha256_hex(b"dummy_h50\n"))).expect("write h50");
    fs::write(&e997, "borsh\n").expect("write e997");
    let crate_dir = tmp.0.join("sig_crate");
    fs::create_dir_all(crate_dir.join("src")).expect("mkdir src");
    fs::write(
        crate_dir.join("Cargo.toml"),
        "[package]\nname = \"sig_crate\"\nversion = \"0.1.0\"\n",
    )
    .expect("write Cargo.toml");
    fs::write(
        crate_dir.join("src/lib.rs"),
        r#"
/// Pads length (e.g., header size) to 64 bytes.
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn pad_to_64(len: usize) -> usize {
    (len + 63) & !63
}

/// Prunes 8 lanes against threshold.
#[inline(always)]
pub(super) fn simd_prune_block_f32(rd_values: &[f32; 8], max_dist: f32) -> u8 {
    let mut mask = 0u8;
    let mut i = 0usize;
    while i < 8 {
        if rd_values[i] <= max_dist {
            mask |= 1u8 << i;
        }
        i += 1;
    }
    mask
}
"#,
    )
    .expect("write lib.rs");

    let mut cfg = HarvestBenchConfig::with_corpus(crate_dir);
    cfg.holdout_sha256_path = h50;
    cfg.exclusions_txt_path = e997;
    cfg.min_s = 1;
    cfg.min_m = 0;
    cfg.min_l = 1;
    cfg.min_total = 2;
    let sel = harvest_stratified_kernels(&cfg).expect("harvest pub(crate) + fixed array");
    assert_eq!(sel.kernels.len(), 2);
    let (_, metrics) =
        compile_and_run_symmetric_harness(&sel.kernels, cfg.seed, &tmp.0.join("run"), false)
            .expect("compile & run pub(crate) + &[f32; 8]");
    assert_eq!(metrics.len(), 2);
}

#[test]
fn g_harv_knockout_f_external_path_and_free_helper_rejected() {
    let clean = r#"
/// Allowed `foo::bar` mention in doc comment only.
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn clean_core_u64(x: u64, y: u64) -> u64 {
    let a = core::cmp::min(x, y);
    u64::from(a as u32) ^ (x.wrapping_mul(3))
}
"#;
    let ext_mod = "pub fn bad_ext(x: u64) -> u64 { foo::bar(x) }";
    let ext_trait = "pub fn bad_trait(x: u8) -> bool { T::is_type(x) }";
    let free_helper = "pub fn bad_helper(x: u64) -> u64 { repeat_byte(x as u8) }";
    let cfg_gated = "#[cfg(any(test, not(target_feature = \"bmi2\")))]\nconst fn repeat_byte(b: u8) -> u64 { b as u64 * 0x0101_0101_0101_0101 }";
    let utf8_ident = "pub fn bad_utf8(x: u64) -> u64 { x + \u{1e25}al!(2) }";

    let clean_bad = has_unresolved_harvest_refs(clean, "clean_core_u64");
    assert!(
        !clean_bad,
        "clean core:: / primitive u64:: path should pass"
    );
    assert_ne!(clean_bad, has_unresolved_harvest_refs(ext_mod, "bad_ext"));
    assert_ne!(
        clean_bad,
        has_unresolved_harvest_refs(ext_trait, "bad_trait")
    );
    assert_ne!(
        clean_bad,
        has_unresolved_harvest_refs(free_helper, "bad_helper")
    );
    assert_ne!(
        clean_bad,
        has_unresolved_harvest_refs(cfg_gated, "repeat_byte")
    );
    assert_ne!(
        clean_bad,
        has_unresolved_harvest_refs(utf8_ident, "bad_utf8")
    );
}

#[test]
fn g_harv_knockout_g_cfg_test_const_skipped_and_deduped() {
    let src = r#"
pub const KEEP_MASK: u64 = 0x5555_5555_5555_5555;
pub const KEEP_MASK: u64 = 0x5555_5555_5555_5555;

pub fn use_mask(x: u64) -> u64 {
    x ^ KEEP_MASK
}

#[cfg(test)]
mod tests {
    #[test]
    fn t1() {
        const NUM_BYTE: usize = 10;
        let _ = NUM_BYTE;
    }
    #[test]
    fn t2() {
        const NUM_BYTE: usize = 10;
        let _ = NUM_BYTE;
    }
}
"#;
    let ls: Vec<&str> = src.lines().collect();
    let consts = harvest_module_consts(src, &ls, &[]);
    assert!(consts.contains("KEEP_MASK"));
    assert_eq!(consts.matches("KEEP_MASK").count(), 1);
    assert_ne!(consts.contains("KEEP_MASK"), consts.contains("NUM_BYTE"));
}

#[test]
fn g_harv_knockout_h_exclusions_cli_flag_and_fail_closed() {
    let args_default: Vec<String> = ["zero", "--harvest-bench", "/tmp/corpus"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let args_override: Vec<String> = [
        "zero",
        "--harvest-bench",
        "/tmp/corpus",
        "--exclusions",
        "/tmp/custom_holdout28.txt",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    let cfg_def = match try_parse_harvest_cli(&args_default).expect("parse default") {
        Some(HarvestCliAction::Run(c)) => c,
        other => panic!("unexpected default action: {other:?}"),
    };
    let cfg_ovr = match try_parse_harvest_cli(&args_override).expect("parse --exclusions") {
        Some(HarvestCliAction::Run(c)) => c,
        other => panic!("unexpected override action: {other:?}"),
    };

    assert_ne!(cfg_def.exclusions_txt_path, cfg_ovr.exclusions_txt_path);
    assert_eq!(
        cfg_ovr.exclusions_txt_path,
        PathBuf::from("/tmp/custom_holdout28.txt")
    );

    let tmp = GateTmpDir::new("cli_excl_missing");
    let h50 = tmp.0.join("h50.sha256");
    fs::write(&h50, format!("{}\n", sha256_hex(b"dummy_h50\n"))).expect("write h50");
    let mut cfg_missing = cfg_ovr;
    cfg_missing.corpus_dir = tmp.0.clone();
    cfg_missing.holdout_sha256_path = h50;
    cfg_missing.exclusions_txt_path = tmp.0.join("does_not_exist.txt");
    let err = harvest_stratified_kernels(&cfg_missing);
    assert_ne!(err.is_ok(), true);
}

#[test]
fn g_harv_knockout_i_transcendental_exclusion_and_std_cmp_l_admission() {
    let f32_sin_fn = "pub fn bad_sin(x: f32) -> f32 { f32::sin(x) }";
    let method_acos_fn = "pub fn bad_acos(x: f32) -> f32 { x.acos() }";
    let safe_sqrt_fn = "pub fn ok_sqrt(x: f32) -> f32 { x.sqrt() }";
    let safe_std_cmp_loop = r#"
pub fn sum_clamped(xs: &[u64], cap: u64) -> u64 {
    let mut acc = 0u64;
    for &x in xs.iter() {
        acc = acc.wrapping_add(std::cmp::min(x, cap));
    }
    acc
}
"#;
    assert_ne!(
        has_unresolved_harvest_refs(f32_sin_fn, "bad_sin"),
        has_unresolved_harvest_refs(safe_sqrt_fn, "ok_sqrt")
    );
    assert_ne!(
        has_unresolved_harvest_refs(method_acos_fn, "bad_acos"),
        has_unresolved_harvest_refs(safe_sqrt_fn, "ok_sqrt")
    );
    assert!(!has_unresolved_harvest_refs(
        safe_std_cmp_loop,
        "sum_clamped"
    ));

    let tmp = GateTmpDir::new("std_cmp_l");
    let h50 = tmp.0.join("h50.sha256");
    let e997 = tmp.0.join("e997.txt");
    fs::write(&h50, format!("{}\n", sha256_hex(b"dummy_h50\n"))).expect("write h50");
    fs::write(&e997, "borsh\n").expect("write e997");
    let crate_dir = tmp.0.join("l_crate");
    fs::create_dir_all(crate_dir.join("src")).expect("mkdir src");
    fs::write(
        crate_dir.join("Cargo.toml"),
        "[package]\nname = \"l_crate\"\nversion = \"0.1.0\"\n",
    )
    .expect("write Cargo.toml");
    fs::write(
        crate_dir.join("src/lib.rs"),
        format!("{safe_std_cmp_loop}\n{f32_sin_fn}\n"),
    )
    .expect("write lib.rs");

    let mut cfg = HarvestBenchConfig::with_corpus(crate_dir);
    cfg.holdout_sha256_path = h50;
    cfg.exclusions_txt_path = e997;
    cfg.min_s = 0;
    cfg.min_m = 0;
    cfg.min_l = 1;
    cfg.min_total = 1;
    let sel = harvest_stratified_kernels(&cfg).expect("harvest std::cmp::min LoopSimd");
    assert_eq!(sel.count_l, 1);
    assert_eq!(sel.kernels[0].fn_name, "sum_clamped");
}

#[test]
fn g_harv_knockout_j_watchdog_2s_and_sub64_abi_classification() {
    use zero::cli::harvest_bench::{
        ExecutedKernelMetrics, classify_executed_kernel, compile_and_run_symmetric_harness_campaign,
    };

    let tmp = GateTmpDir::new("watchdog_sub64");
    let h50 = tmp.0.join("h50.sha256");
    let e997 = tmp.0.join("e997.txt");
    fs::write(&h50, format!("{}\n", sha256_hex(b"dummy_h50\n"))).expect("write h50");
    fs::write(&e997, "borsh\n").expect("write e997");
    let crate_dir = tmp.0.join("wd_crate");
    fs::create_dir_all(crate_dir.join("src")).expect("mkdir src");
    fs::write(
        crate_dir.join("Cargo.toml"),
        "[package]\nname = \"wd_crate\"\nversion = \"0.1.0\"\n",
    )
    .expect("write Cargo.toml");
    fs::write(
        crate_dir.join("src/lib.rs"),
        r#"
pub fn hang_on_max(n: u64) -> u64 {
    let mut k = 1u64;
    while k <= n {
        k = k.wrapping_mul(10);
    }
    k
}

pub fn fast_mix(x: u64) -> u64 {
    x ^ (x >> 3)
}

pub fn const_zero(_x: u64) -> u64 {
    0
}

pub fn sub64_leap(year: i16) -> bool {
    let d = if year % 25 != 0 { 4 } else { 16 };
    (year % d) == 0
}
"#,
    )
    .expect("write lib.rs");

    let mut cfg = HarvestBenchConfig::with_corpus(crate_dir);
    cfg.holdout_sha256_path = h50;
    cfg.exclusions_txt_path = e997;
    cfg.min_s = 1;
    cfg.min_m = 0;
    cfg.min_l = 0;
    cfg.min_total = 1;
    let sel = harvest_stratified_kernels(&cfg).expect("harvest watchdog + sub64 test");
    let (_, metrics) = compile_and_run_symmetric_harness_campaign(
        &sel.kernels,
        cfg.seed,
        &tmp.0.join("run"),
        false,
    )
    .expect("campaign watchdog must isolate hang without aborting");
    let rep = build_harvest_report(&cfg, &sel, 0.0, &metrics, true);
    let hang_row = rep
        .rows
        .iter()
        .find(|r| r.fn_name == "hang_on_max")
        .expect("hang row");
    let fast_row = rep
        .rows
        .iter()
        .find(|r| r.fn_name == "fast_mix")
        .expect("fast row");
    let const_row = rep
        .rows
        .iter()
        .find(|r| r.fn_name == "const_zero")
        .expect("const row");
    let sub64_row = rep
        .rows
        .iter()
        .find(|r| r.fn_name == "sub64_leap")
        .expect("sub64 row");

    assert_eq!(hang_row.failure_class, FailureClass::PreconditionTimeout);
    assert_eq!(const_row.failure_class, FailureClass::ConstantOutput);
    assert_ne!(fast_row.failure_class, FailureClass::PreconditionTimeout);
    assert_ne!(fast_row.failure_class, FailureClass::ConstantOutput);
    assert_ne!(
        sub64_row.failure_class,
        FailureClass::Pass,
        "sub64 signed ABI mismatch must never be masked"
    );

    let k_sub = sel
        .kernels
        .iter()
        .find(|k| k.fn_name == "sub64_leap")
        .unwrap();
    let m_fail = ExecutedKernelMetrics {
        id: k_sub.id.clone(),
        zero_ns: 1.0,
        rustc_ns: 1.0,
        alloc_bytes: 0,
        parity_failures: 5,
        zero_insns: 10,
        rustc_insns: 10,
        rustc_has_ymm: false,
        timed_out: false,
        constant_output: false,
        first_err: "v=0".to_owned(),
    };
    assert_eq!(
        classify_executed_kernel(k_sub, &m_fail, 1.0),
        FailureClass::Sub64SignedAbiMismatch
    );
}
