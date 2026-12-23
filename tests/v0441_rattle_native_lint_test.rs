// Copyright 2026 BlindLabs
//! Lane 3 (`rattle-native-lint`) verification tests for `zero v0.4.41`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::audit::{
    CatalyzeOptions, LintOptions, PerfRule, Severity, catalyze_source, scan_crate_dir_with_opts,
    scan_rust_source_with_opts,
};
use zero::fe::parse_rust_module;
use zero::fe::rattle::{
    RATTLE_DIALECT_ATTR, RattleNdRule, compile_rattle_for_target, lint_rattle_nd_source,
    stage_rattle_source_in,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "zero_v0441_lane3_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn ref_select_spill_free_width(
    live_gprs: u64,
    per_lane_gprs: u64,
    live_vecs: u64,
    per_lane_vecs: u64,
    max_gprs: u64,
    max_vecs: u64,
) -> u64 {
    for w in [8u64, 4, 2] {
        let g = (live_gprs as u128) + (per_lane_gprs as u128) * (w as u128);
        let v = (live_vecs as u128) + (per_lane_vecs as u128) * (w as u128);
        if g <= max_gprs as u128 && v <= max_vecs as u128 {
            return w;
        }
    }
    1
}

fn ref_add_mod(a: u64, b: u64, q: u64) -> u64 {
    (((a as u128) + (b as u128)) % (q as u128)) as u64
}

fn ref_sub_mod(a: u64, b: u64, q: u64) -> u64 {
    if a >= b { a - b } else { a.wrapping_add(q).wrapping_sub(b) }
}

fn ref_shoup_mul_mod(a: u64, b: u64, q: u64) -> (u64, u64) {
    let b_shoup = (((b as u128) << 64) / (q as u128)) as u64;
    let expect = (((a as u128) * (b as u128)) % (q as u128)) as u64;
    (b_shoup, expect)
}

#[test]
fn rattle_nd_contract_compiles_evals_and_catalyzes_clean() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let rt_path = manifest_dir.join("rattle/nd_contract.rt");
    let src = fs::read_to_string(&rt_path).expect("read rattle/nd_contract.rt");
    assert!(src.is_ascii(), "nd_contract.rt must be 100% 7-bit ASCII");

    // 1. Native Rattle Nd lint + unified audit lint must report zero errors and zero findings.
    let nd_findings = lint_rattle_nd_source("rattle/nd_contract.rt", &src);
    assert!(
        nd_findings.is_empty(),
        "expected 0 Rattle Nd findings on nd_contract.rt, got {nd_findings:?}"
    );
    let lint_rep = scan_rust_source_with_opts("rattle/nd_contract.rt", &src, LintOptions::self_audit());
    assert_eq!(lint_rep.error_count(), 0, "unexpected safety errors: {:?}", lint_rep.findings);
    assert!(
        lint_rep.perf_findings.is_empty(),
        "unexpected perf findings on nd_contract.rt: {:?}",
        lint_rep.perf_findings
    );

    // 2. Stage and parse through zero's own Rattle frontend into validated RVSDG.
    let tmp = TempDir::new("nd_contract");
    let stage_dir = tmp.path().join("stage");
    let staged = stage_rattle_source_in(&rt_path, &stage_dir).expect("stage nd_contract.rt");
    assert!(staged.directive_stripped);
    assert_eq!(staged.orig_lines, staged.staged_lines);
    let staged_src = fs::read_to_string(&staged.staged_path).expect("read staged nd_contract.rs");
    let module = parse_rust_module(&staged_src).expect("parse nd_contract.rt into RVSDG");
    module.validate().expect("validate RVSDG");

    let find_fn = |name: &str| {
        module
            .functions
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("missing function `{name}` in nd_contract.rt"))
    };

    // 3. Single Axiom Law interpreter parity across boundary + SplitMix64 PRNG vectors.
    let mut rng = 0xD044_1003_A11E_0001u64;
    let f_sel = find_fn("select_spill_free_width");
    for (lg, pg, lv, pv, mg, mv) in [
        (14u64, 1, 16, 1, 14, 16),
        (12, 1, 0, 1, 14, 16),
        (10, 1, 8, 2, 14, 16),
        (6, 1, 0, 2, 14, 16),
        (15, 1, 0, 1, 14, 16),
        (0, 0, 0, 0, 14, 16),
    ] {
        let got = f_sel
            .eval(
                &[lg as i64, pg as i64, lv as i64, pv as i64, mg as i64, mv as i64],
                &mut [],
            )
            .expect("eval select_spill_free_width")[0] as u64;
        let exp = ref_select_spill_free_width(lg, pg, lv, pv, mg, mv);
        assert_eq!(got, exp, "select_spill_free_width mismatch");
    }

    let f_add = find_fn("add_mod_branchless");
    let f_sub = find_fn("sub_mod_branchless");
    let f_mulhi = find_fn("mulhi_u64");
    let f_shoup = find_fn("shoup_mul_mod_step");
    let f_eq4 = find_fn("eq_mask_u64x4");

    // Verify large prime near 2^64 (wraparound carry) for add/sub.
    let q_big = u64::MAX - 58;
    for (a, b) in [(q_big - 1, q_big - 1), (0, q_big - 1), (q_big - 5, 10), (1, 2)] {
        let g_add = f_add
            .eval(&[a as i64, b as i64, q_big as i64], &mut [])
            .expect("eval add_mod_branchless")[0] as u64;
        assert_eq!(g_add, ref_add_mod(a, b, q_big));
        let g_sub = f_sub
            .eval(&[a as i64, b as i64, q_big as i64], &mut [])
            .expect("eval sub_mod_branchless")[0] as u64;
        assert_eq!(g_sub, ref_sub_mod(a, b, q_big));
    }

    let primes = [17u64, 998_244_353, 1_000_000_007, 4_294_967_291, (1u64 << 61) - 1];
    for idx in 0..64u64 {
        let q = primes[(idx as usize) % primes.len()];
        let a = splitmix64(&mut rng) % q;
        let b = splitmix64(&mut rng) % q;
        let (b_shoup, exp_mul) = ref_shoup_mul_mod(a, b, q);

        let g_add = f_add
            .eval(&[a as i64, b as i64, q as i64], &mut [])
            .expect("eval add_mod")[0] as u64;
        assert_eq!(g_add, ref_add_mod(a, b, q));

        let g_sub = f_sub
            .eval(&[a as i64, b as i64, q as i64], &mut [])
            .expect("eval sub_mod")[0] as u64;
        assert_eq!(g_sub, ref_sub_mod(a, b, q));

        let x = splitmix64(&mut rng);
        let y = splitmix64(&mut rng);
        let exp_hi = (((x as u128) * (y as u128)) >> 64) as u64;
        let g_hi = f_mulhi
            .eval(&[x as i64, y as i64], &mut [])
            .expect("eval mulhi_u64")[0] as u64;
        assert_eq!(g_hi, exp_hi);

        let g_mul = f_shoup
            .eval(&[a as i64, b as i64, b_shoup as i64, q as i64], &mut [])
            .expect("eval shoup_mul_mod_step")[0] as u64;
        assert_eq!(g_mul, exp_mul);

        let k0 = splitmix64(&mut rng) & 3;
        let k1 = splitmix64(&mut rng) & 3;
        let k2 = splitmix64(&mut rng) & 3;
        let k3 = splitmix64(&mut rng) & 3;
        let target = splitmix64(&mut rng) & 3;
        let exp_mask = u64::from(k0 == target)
            | (u64::from(k1 == target) << 1)
            | (u64::from(k2 == target) << 2)
            | (u64::from(k3 == target) << 3);
        let g_mask = f_eq4
            .eval(
                &[k0 as i64, k1 as i64, k2 as i64, k3 as i64, target as i64],
                &mut [],
            )
            .expect("eval eq_mask_u64x4")[0] as u64;
        assert_eq!(g_mask, exp_mask);
    }

    // 4. Bare-metal #![no_std] cross-compilation check via zero's own Rattle compiler.
    let obj_out = tmp.path().join("nd_contract.o");
    let art = compile_rattle_for_target(&rt_path, "x86_64-unknown-none", Some(&obj_out), "2021")
        .expect("compile nd_contract.rt for x86_64-unknown-none");
    assert!(art.output_bytes > 0);
    assert!(fs::read(&obj_out).expect("read .o").starts_with(b"\x7fELF"));

    // 5. zero --catalyze contract check: m_obs == 1000, safety_errors == 0, perf == 0, spills == 0.
    let cat = catalyze_source("rattle/nd_contract.rt", &src, &CatalyzeOptions::default());
    assert_eq!(
        cat.m_obs_permille, 1000,
        "expected m_obs_permille == 1000, got {} (blockers: {:?})",
        cat.m_obs_permille, cat.blockers
    );
    assert_eq!(cat.safety_errors, 0, "unexpected safety errors: {:?}", cat.lint_findings);
    assert_eq!(
        cat.perf_findings_count, 0,
        "unexpected perf findings: {:?}",
        cat.perf_findings
    );
    assert_eq!(cat.spill_count, 0, "unexpected spills on nd_contract.rt");

    // 6. Verify CLI `zero-cli --catalyze` succeeds end-to-end on the .rt file.
    let bin = env!("CARGO_BIN_EXE_zero-cli");
    let cli_out = Command::new(bin)
        .arg("--catalyze")
        .arg(&rt_path)
        .args(["--format", "json"])
        .output()
        .expect("run zero-cli --catalyze on nd_contract.rt");
    assert!(
        cli_out.status.success(),
        "zero-cli --catalyze failed: stdout={} stderr={}",
        String::from_utf8_lossy(&cli_out.stdout),
        String::from_utf8_lossy(&cli_out.stderr)
    );
    let json = String::from_utf8_lossy(&cli_out.stdout);
    assert!(json.contains("\"m_obs_permille\":1000"), "unexpected json: {json}");
    assert!(json.contains("\"safety_errors\":0"), "unexpected json: {json}");
    assert!(json.contains("\"perf_findings_count\":0"), "unexpected json: {json}");
    assert!(json.contains("\"spill_count\":0"), "unexpected json: {json}");
}

#[test]
fn rattle_nd_lint_catches_spill_hazard_counterfactual() {
    let good_src = r#"
pub fn sha256_style_8_accums(xs: &[u32]) -> u32 {
    let mut a = 0u32;
    let mut b = 1u32;
    let mut c = 2u32;
    let mut d = 3u32;
    let mut e = 4u32;
    let mut f = 5u32;
    let mut g = 6u32;
    let mut h = 7u32;
    for w in xs.chunks_exact(8) {
        a = a.wrapping_add(w[0]);
        b = b.wrapping_add(w[1]);
        c = c.wrapping_add(w[2]);
        d = d.wrapping_add(w[3]);
        e = e.wrapping_add(w[4]);
        f = f.wrapping_add(w[5]);
        g = g.wrapping_add(w[6]);
        h = h.wrapping_add(w[7]);
    }
    a ^ b ^ c ^ d ^ e ^ f ^ g ^ h
}
"#;
    let bad_src = r#"
pub fn spill_bomb_10(xs: &[u64]) -> u64 {
    let mut a0 = 0u64;
    let mut a1 = 0u64;
    let mut a2 = 0u64;
    let mut a3 = 0u64;
    let mut a4 = 0u64;
    let mut a5 = 0u64;
    let mut a6 = 0u64;
    let mut a7 = 0u64;
    let mut a8 = 0u64;
    let mut a9 = 0u64;
    for c in xs.chunks_exact(10) {
        a0 = a0.wrapping_add(c[0]);
        a1 = a1.wrapping_add(c[1]);
        a2 = a2.wrapping_add(c[2]);
        a3 = a3.wrapping_add(c[3]);
        a4 = a4.wrapping_add(c[4]);
        a5 = a5.wrapping_add(c[5]);
        a6 = a6.wrapping_add(c[6]);
        a7 = a7.wrapping_add(c[7]);
        a8 = a8.wrapping_add(c[8]);
        a9 = a9.wrapping_add(c[9]);
    }
    a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7 ^ a8 ^ a9
}
"#;
    let good_nd = lint_rattle_nd_source("good.rs", good_src)
        .into_iter()
        .filter(|f| f.rule == RattleNdRule::SpillHazard)
        .count();
    let bad_nd = lint_rattle_nd_source("bad.rs", bad_src)
        .into_iter()
        .filter(|f| f.rule == RattleNdRule::SpillHazard)
        .count();
    assert_eq!(good_nd, 0);
    assert_ne!(bad_nd, good_nd);

    let rep = scan_rust_source_with_opts("bad.rs", bad_src, LintOptions::self_audit());
    assert!(
        rep.perf_findings
            .iter()
            .any(|f| f.rule == PerfRule::RattleNdSpillHazard),
        "expected RATTLE_ND_SPILL_HAZARD in audit::lint report: {:?}",
        rep.perf_findings
    );
}

#[test]
fn rattle_nd_lint_catches_branchy_mod_counterfactual() {
    let good_src = r#"
pub fn add_mod_cmov(xs: &[u64], q: u64) -> u64 {
    let mut acc = 0u64;
    for &x in xs {
        let s = acc.wrapping_add(x);
        acc = if s >= q { s.wrapping_sub(q) } else { s };
    }
    acc
}
"#;
    let bad_pct = r#"
pub fn add_mod_pct(xs: &[u64], q: u64) -> u64 {
    let mut acc = 0u64;
    for &x in xs {
        acc = acc.wrapping_add(x) % q;
    }
    acc
}
"#;
    let bad_if = r#"
pub fn add_mod_branch(xs: &[u64], q: u64) -> u64 {
    let mut acc = 0u64;
    for &x in xs {
        acc = acc.wrapping_add(x);
        if acc >= q {
            acc -= q;
        }
    }
    acc
}
"#;
    let good_count = lint_rattle_nd_source("good.rs", good_src)
        .into_iter()
        .filter(|f| f.rule == RattleNdRule::BranchyMod)
        .count();
    assert_eq!(good_count, 0);

    for (name, src) in [("bad_pct.rs", bad_pct), ("bad_if.rs", bad_if)] {
        let bad_count = lint_rattle_nd_source(name, src)
            .into_iter()
            .filter(|f| f.rule == RattleNdRule::BranchyMod)
            .count();
        assert_ne!(bad_count, good_count, "expected BranchyMod on {name}");
        let rep = scan_rust_source_with_opts(name, src, LintOptions::self_audit());
        assert!(
            rep.perf_findings
                .iter()
                .any(|f| f.rule == PerfRule::RattleNdBranchyMod),
            "expected RATTLE_ND_BRANCHY_MOD on {name}: {:?}",
            rep.perf_findings
        );
    }
}

#[test]
fn rattle_nd_lint_catches_nostd_effect_leak_counterfactual() {
    let good_rt = format!(
        "{RATTLE_DIALECT_ATTR}\n#![no_std]\npub fn pure_add(a: u64, b: u64) -> u64 {{ a.wrapping_add(b) }}\n"
    );
    let bad_rt_use = format!(
        "{RATTLE_DIALECT_ATTR}\n#![no_std]\nuse std::vec::Vec;\npub fn leak(x: u64) -> u64 {{ x }}\n"
    );
    let bad_nostd_body = "#![no_std]\npub fn leak_vec() -> usize { let v = std::vec::Vec::new(); v.len() }\n";
    let std_host_ok = "pub fn host_ok() -> usize { let v = std::vec::Vec::<u8>::new(); v.len() }\n";

    assert_eq!(
        lint_rattle_nd_source("good.rt", &good_rt)
            .iter()
            .filter(|f| f.rule == RattleNdRule::NostdEffectLeak)
            .count(),
        0
    );
    assert_eq!(
        lint_rattle_nd_source("host.rs", std_host_ok)
            .iter()
            .filter(|f| f.rule == RattleNdRule::NostdEffectLeak)
            .count(),
        0
    );
    for (name, src) in [("bad_use.rt", bad_rt_use.as_str()), ("bad_body.rs", bad_nostd_body)] {
        let count = lint_rattle_nd_source(name, src)
            .iter()
            .filter(|f| f.rule == RattleNdRule::NostdEffectLeak)
            .count();
        assert_ne!(count, 0, "expected NostdEffectLeak on {name}");
        let rep = scan_rust_source_with_opts(name, src, LintOptions::self_audit());
        assert!(
            rep.perf_findings
                .iter()
                .any(|f| f.rule == PerfRule::RattleNostdEffectLeak),
            "expected RATTLE_NOSTD_EFFECT_LEAK on {name}: {:?}",
            rep.perf_findings
        );
    }
}

#[test]
fn rattle_nd_lint_catches_noncanonical_chunks_index_counterfactual() {
    let good_src = r#"
pub fn dot4(xs: &[u64]) -> u64 {
    let mut s = 0u64;
    for c in xs.chunks_exact(4) {
        s = s.wrapping_add(c[0]).wrapping_add(c[1]).wrapping_add(c[2]).wrapping_add(c[3]);
    }
    s
}
"#;
    let bad_dyn = r#"
pub fn bad_dyn_idx(xs: &[u64], k: usize) -> u64 {
    let mut s = 0u64;
    for c in xs.chunks_exact(4) {
        s = s.wrapping_add(c[k]);
    }
    s
}
"#;
    let bad_parent = r#"
pub fn bad_parent_idx(xs: &[u64]) -> u64 {
    let mut s = 0u64;
    for c in xs.chunks_exact(4) {
        s = s.wrapping_add(c[0]).wrapping_add(xs[0]);
    }
    s
}
"#;
    assert_eq!(
        lint_rattle_nd_source("good.rs", good_src)
            .iter()
            .filter(|f| f.rule == RattleNdRule::NoncanonicalIndex)
            .count(),
        0
    );
    for (name, src) in [("bad_dyn.rs", bad_dyn), ("bad_parent.rs", bad_parent)] {
        let count = lint_rattle_nd_source(name, src)
            .iter()
            .filter(|f| f.rule == RattleNdRule::NoncanonicalIndex)
            .count();
        assert_ne!(count, 0, "expected NoncanonicalIndex on {name}");
    }
}

#[test]
fn rattle_nd_lint_zero_false_positives_on_zero_src() {
    let src_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
    let rep = scan_crate_dir_with_opts(&src_dir, &[], LintOptions::self_audit())
        .expect("scan firmware/zero/src");
    let errs: Vec<_> = rep
        .findings
        .iter()
        .filter(|f| f.severity == Severity::Error)
        .collect();
    assert!(errs.is_empty(), "unexpected safety errors on src: {errs:?}");
    assert!(
        rep.perf_findings.is_empty(),
        "unexpected perf / Rattle Nd false positives on src: {:?}",
        rep.perf_findings
    );
}
