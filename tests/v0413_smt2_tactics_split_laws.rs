#![forbid(unsafe_code)]

//! Wave `v0.4.13` `P2` -- `smt2_tactics` and `cutpoint` modular tissue split laws.
//!
//! Pure refactoring invariants: file-size caps, bit-exact `SmtBuilder` normalizer
//! parity (via the public `normalize_term` / `render_body` surface), and
//! bit-exact `check_sat_tactic_cmd` parity (the self-contained `tactic_cmd.rs`
//! is compiled directly into this test crate through `#[path]`).

use std::fs;
use std::path::{Path, PathBuf};

use zero::tv::SmtBuilder;

#[path = "../src/tv/smt2_tactics/tactic_cmd.rs"]
mod tactic_cmd;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn size_of(rel: &str) -> usize {
    let path = root().join(rel);
    fs::read(&path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
        .len()
}

fn read(rel: &str) -> String {
    fs::read_to_string(root().join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"))
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read_dir") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

fn fnv1a(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for b in s.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[test]
fn smt2_tactics_is_a_folder_of_small_files() {
    assert!(!root().join("src/tv/smt2_tactics.rs").exists());
    for f in ["mod", "normalize", "simplify_bv", "tactic_cmd"] {
        let rel = format!("src/tv/smt2_tactics/{f}.rs");
        let n = size_of(&rel);
        assert!(n > 0 && n < 25_000, "{rel} is {n} B");
    }
    let m = read("src/tv/smt2_tactics/mod.rs");
    for export in [
        "pub(crate) enum DefinePlan",
        "pub(crate) struct SmtNormalizer",
        "pub(crate) use tactic_cmd::check_sat_tactic_cmd",
    ] {
        assert!(m.contains(export), "mod.rs lost export: {export}");
    }
    let n = read("src/tv/smt2_tactics/normalize.rs");
    for export in [
        "pub(crate) fn simplify_not",
        "pub(crate) fn parse_extract_parts",
        "pub(crate) fn parse_extend_parts",
        "pub(crate) fn parse_extend_op",
        "pub(crate) fn normalize_assertion",
    ] {
        assert!(n.contains(export), "normalize.rs lost export: {export}");
    }
}

#[test]
fn cutpoint_mod_has_headroom_and_dispatch_owns_helpers() {
    let m = size_of("src/tv/x86_decode/cutpoint/mod.rs");
    let d = size_of("src/tv/x86_decode/cutpoint/dispatch.rs");
    assert!(m < 28_000, "cutpoint/mod.rs is {m} B");
    assert!(d > 0 && d < 18_000, "cutpoint/dispatch.rs is {d} B");
    let dispatch = read("src/tv/x86_decode/cutpoint/dispatch.rs");
    let module = read("src/tv/x86_decode/cutpoint/mod.rs");
    for f in [
        "representative_cell_order",
        "work_steal_cells",
        "verdict_from_hits",
        "try_eval_envs_counterexample",
        "run_sat_probe_wave",
        "finish_unresolved",
        "discharge_active_cells",
    ] {
        assert!(
            dispatch.contains(&format!("fn {f}(")) || dispatch.contains(&format!("fn {f}<")),
            "dispatch.rs lacks {f}"
        );
        assert!(
            !module.contains(&format!("fn {f}(")) && !module.contains(&format!("fn {f}<")),
            "mod.rs still has {f}"
        );
    }
    // The in-crate bijection law stays pinned next to the call sites.
    assert!(module.contains("fn representative_cell_order_front_wave_and_bijection"));
}

#[test]
fn src_tree_stays_under_cliff_and_hygiene() {
    let mut files = Vec::new();
    rust_files(&root().join("src"), &mut files);
    assert!(files.len() > 50);
    for p in files {
        let bytes = fs::read(&p).expect("read");
        assert!(bytes.len() < 40_000, "{} is {} B", p.display(), bytes.len());
        let text = String::from_utf8(bytes).expect("utf8");
        assert!(text.is_ascii(), "{} not 7-bit ASCII", p.display());
        // `src/cli/mod.rs` embeds these patterns as the hygiene scanner's own string literals.
        if p.ends_with("src/cli/mod.rs") {
            continue;
        }
        for banned in ["#[allow(", "#[expect(", ".clamp("] {
            assert!(!text.contains(banned), "{} has {banned}", p.display());
        }
    }
}

const TACTIC_BODIES: [(&str, Option<u32>, bool); 8] = [
    ("(set-logic ALL)", Some(400), false),
    ("(set-logic QF_BVFP)", Some(100), false),
    ("(set-logic QF_FP)", None, false),
    (
        "(set-logic QF_ABV)(bvlshr bvor bvxor bvadd bvshl)",
        Some(1_000),
        false,
    ),
    ("(set-logic QF_ABV)", Some(300), false),
    ("(set-logic QF_BV)", Some(500), false),
    ("(set-logic QF_BV)", Some(500), true),
    ("(set-logic QF_BV)", Some(50), false),
];

#[test]
fn check_sat_tactic_cmd_is_bit_exact_and_discriminating() {
    let cmds: Vec<String> = TACTIC_BODIES
        .iter()
        .map(|&(b, ms, simd)| tactic_cmd::check_sat_tactic_cmd(b, ms, simd))
        .collect();
    let digest: Vec<u64> = cmds.iter().map(|c| fnv1a(c)).collect();
    assert_eq!(digest, EXPECTED_TACTIC_DIGESTS.to_vec());
    // Counterfactual sensitivity: distinct inputs yield distinct commands.
    assert_ne!(cmds[5], cmds[6], "simd_bv must change the QF_BV pipeline");
    assert_ne!(
        cmds[5], cmds[7],
        "timeout floor must change the QF_BV pipeline"
    );
    assert_ne!(cmds[4], cmds[5], "logic must change the command");
    assert_eq!(cmds[7], "(check-sat)\n");
}

fn build_scenario() -> (Vec<String>, String) {
    let mut b = SmtBuilder::new();
    let x = b.declare_bv("x", 64);
    let y = b.declare_bv("y", 64);
    let w = b.declare_bv("w", 32);
    let m = b.declare_array("mem");
    let c1 = "#x0000000000000001";
    let c2 = "#x0000000000000002";
    let c3 = "#x0000000000000003";
    let terms: Vec<(String, Option<u16>)> = vec![
        (format!("(bvadd (bvadd {x} {c1}) {c2})"), Some(64)),
        (format!("(bvadd (bvadd {x} {c1}) {c3})"), Some(64)),
        (format!("(bvand {x} {x})"), Some(64)),
        (format!("(bvadd {x} #x0000000000000000)"), Some(64)),
        (format!("(bvmul {x} (bvadd {y} {c3}))"), Some(64)),
        (format!("((_ extract 7 0) (concat {y} {x}))"), Some(8)),
        (
            format!("((_ extract 31 0) ((_ zero_extend 32) {w}))"),
            Some(32),
        ),
        (format!("((_ zero_extend 8) ((_ zero_extend 8) {w}))"), None),
        (
            format!("(bvlshr (bvshl {x} #x0000000000000004) #x0000000000000004)"),
            Some(64),
        ),
        (format!("(not (not (= {x} {y})))"), None),
        (format!("(ite (= {x} {y}) {x} {x})"), Some(64)),
        (format!("(select (store {m} {c1} {y}) {c1})"), Some(64)),
        (format!("(select (store {m} {c1} {y}) {c2})"), Some(64)),
        (
            format!("(bvudiv ((_ zero_extend 32) {w}) ((_ zero_extend 32) {w}))"),
            Some(64),
        ),
        ("(bvadd".to_owned(), None),
    ];
    let normalized: Vec<String> = terms
        .iter()
        .map(|(t, bits)| b.normalize_term(t, *bits))
        .collect();
    let d1 = b.define_bv("d", 64, &format!("(bvadd (bvadd {x} {c1}) {c2})"));
    let d2 = b.define_bv("d", 64, &format!("(bvadd (bvadd {x} {c1}) {c2})"));
    assert_eq!(d1, d2, "hash-consing must reuse the identical definition");
    let d3 = b.define_bv("d", 64, &format!("(bvadd (bvadd {x} {c1}) {c3})"));
    assert_ne!(d1, d3, "distinct definitions must not alias");
    let a1 = b.define_array("a", &format!("(store {m} {c1} {y})"));
    b.assert(&format!("(= (select {a1} {c1}) {d1})"));
    b.assert(&format!("(= (select {a1} {c1}) {d1})"));
    (normalized, b.render_body(1_000))
}

#[test]
fn smt_builder_normalizer_is_bit_exact_and_discriminating() {
    let (normalized, body) = build_scenario();
    let digest: Vec<u64> = normalized.iter().map(|s| fnv1a(s)).collect();
    assert_eq!(
        digest,
        EXPECTED_NORMALIZED_DIGESTS.to_vec(),
        "{normalized:#?}"
    );
    assert_eq!(fnv1a(&body), EXPECTED_BODY_DIGEST, "{body}");
    // Counterfactual sensitivity: constant folding keeps both addends.
    assert_ne!(normalized[0], normalized[1]);
    assert_ne!(normalized[11], normalized[12]);
}

const EXPECTED_TACTIC_DIGESTS: [u64; 8] = [
    0x3bba_3746_2554_a12a,
    0xf4ed_e3b2_323b_ce93,
    0xf4ed_e3b2_323b_ce93,
    0xf192_d194_94e6_d1f0,
    0xec51_a12f_4266_8f82,
    0x0bc3_c7a6_bd87_ab3a,
    0xd5ba_d81c_982c_85a0,
    0xf4ed_e3b2_323b_ce93,
];
const EXPECTED_NORMALIZED_DIGESTS: [u64; 15] = [
    0xdad2_c7f3_124e_1412,
    0xed93_18fd_1779_0f39,
    0xbf73_7019_7fb9_16a8,
    0xbf73_7019_7fb9_16a8,
    0x66c1_6e35_d83e_7ad0,
    0xf8d4_e94e_e6cb_5ee1,
    0x5e12_3119_47f8_ee9b,
    0xe516_7850_b749_1d92,
    0x5c0b_2b1b_c719_ff44,
    0xdd67_5bb6_4198_576d,
    0xbf73_7019_7fb9_16a8,
    0xb4be_3819_7913_cc80,
    0xbe8a_f748_dad5_b480,
    0x77f8_dc4d_ced8_b252,
    0xf5d8_6215_d4a0_22ce,
];
const EXPECTED_BODY_DIGEST: u64 = 0xc1a4_8c26_8082_aaa4;
