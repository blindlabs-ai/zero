#![forbid(unsafe_code)]

//! Gate G-OV (`v0.4.7` Cone R1): Alive2 AddOv/SubOv/MulOv value-vs-trap split,
//! exact-width IntegerOverflow/ShiftBounds obligations across 8..=128 bits,
//! 0-retry offline MIR fast-fail, and exact shift-width SAFETY-LINT laws.

#[path = "common/rng.rs"]
mod rng;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use rng::splitmix64;
use zero::audit::{
    BlockerKind, CatalyzeOptions, LintKind, LintOptions, Severity, catalyze_source,
    scan_rust_source_with_opts,
};
use zero::fe::{compile_crate_via_rustc_mir, compile_source_via_rustc_mir, parse_mir_module};
use zero::ir::{
    ArchProfile, DangerSignal, Function, ObligationKind, Op, ReducedState, RegionInvariant,
    SafetyWitness,
};
use zero::opt::prove_and_optimize;
use zero::tcb::check_safety;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempCrateGuard(PathBuf);

impl TempCrateGuard {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("zero_v047_r1_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src")).expect("create temp crate dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempCrateGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn top_witness(f: &Function) -> SafetyWitness {
    let mut regions = BTreeMap::new();
    for reg in &f.regions {
        regions.insert(
            reg.id,
            RegionInvariant {
                region: reg.id,
                entry_state: ReducedState::top(),
                exit_state: ReducedState::top(),
                loop_invariant: None,
            },
        );
    }
    SafetyWitness {
        function_name: f.name.clone(),
        regions,
        obligations: Vec::new(),
    }
}

fn eval_add_ov_mir(trap: bool) -> (Result<Vec<i64>, DangerSignal>, Result<(), DangerSignal>) {
    let mir_wrap = "fn add_ov_wrap(_1: i64, _2: i64) -> (i64, bool) {
        let mut _0: (i64, bool);
        bb0: {
            _0 = AddWithOverflow(copy _1, copy _2);
            return;
        }
    }";
    let mir_trap = "fn add_ov_trap(_1: i64, _2: i64) -> i64 {
        let mut _0: i64;
        let mut _3: (i64, bool);
        bb0: {
            _3 = AddWithOverflow(copy _1, copy _2);
            assert(!move (_3.1: bool), \"attempt to compute `i64 + i64`, which would overflow\") -> [success: bb1, unwind continue];
        }
        bb1: {
            _0 = copy (_3.0: i64);
            return;
        }
    }";
    let module = parse_mir_module(if trap { mir_trap } else { mir_wrap }).expect("parse MIR");
    module.validate().expect("validate MIR");
    let func = &module.functions[0];
    if !trap {
        assert!(
            func.nodes.iter().all(|n| !n.checked_overflow),
            "AddWithOverflow value node must have checked_overflow = false"
        );
    }
    let eval_res = func.eval(&[i64::MAX, 1], &mut []);
    let safety_res = check_safety(&module, &top_witness(func)).map(|_| ());
    (eval_res, safety_res)
}

#[test]
fn law_g_ov_add_sub_mul_wrapping_vs_trap_split() {
    let (wrap_eval, wrap_safety) = eval_add_ov_mir(false);
    let (trap_eval, trap_safety) = eval_add_ov_mir(true);

    assert_eq!(wrap_eval, Ok(vec![i64::MIN, 1]));
    assert!(wrap_safety.is_ok(), "wrapping AddOv must pass TCB safety");
    assert!(
        matches!(trap_eval, Err(DangerSignal::TcbRefinementFailure { .. })),
        "trapping AddOv must fail eval on SafetyAssert: {trap_eval:?}"
    );
    assert!(
        matches!(trap_safety, Err(DangerSignal::FaultOverflow { .. })),
        "trapping AddOv must fail TCB safety with FaultOverflow: {trap_safety:?}"
    );
    assert_ne!(wrap_eval.is_ok(), trap_eval.is_ok());
    assert_ne!(wrap_safety.is_ok(), trap_safety.is_ok());

    let sub_mul_wrap = "
    fn sub_ov_wrap(_1: u8, _2: u8) -> (u8, bool) {
        let mut _0: (u8, bool);
        bb0: {
            _0 = SubWithOverflow(copy _1, copy _2);
            return;
        }
    }
    fn mul_ov_wrap(_1: i16, _2: i16) -> (i16, bool) {
        let mut _0: (i16, bool);
        bb0: {
            _0 = MulWithOverflow(copy _1, copy _2);
            return;
        }
    }";
    let sm_mod = parse_mir_module(sub_mul_wrap).expect("parse sub/mul wrap MIR");
    sm_mod.validate().expect("validate sub/mul wrap MIR");
    for f in &sm_mod.functions {
        assert!(f.nodes.iter().all(|n| !n.checked_overflow));
        assert!(check_safety(&sm_mod, &top_witness(f)).is_ok());
    }
    assert_eq!(sm_mod.functions[0].eval(&[0, 1], &mut []), Ok(vec![255, 1]));
    assert_eq!(
        sm_mod.functions[1].eval(&[1000, 100], &mut []),
        Ok(vec![i64::from(1000i16.wrapping_mul(100)), 1])
    );

    let rust_src = r#"
        pub fn rust_checked_add_i64(a: i64, b: i64) -> i64 {
            a.checked_add(b).unwrap_or(0)
        }
        pub fn rust_wrapping_add_u8(a: u8, b: u8) -> u8 {
            a.wrapping_add(b)
        }
        pub fn rust_overflowing_mul_u32(a: u32, b: u32) -> u32 {
            let (v, ov) = a.overflowing_mul(b);
            if ov { 0 } else { v }
        }
        pub fn rust_trapping_add_u8(a: u8, b: u8) -> u8 {
            a + b
        }
    "#;
    let rust_mod = compile_source_via_rustc_mir("g_ov_rust", rust_src).expect("compile rustc MIR");
    rust_mod.validate().expect("validate rustc MIR");
    let find = |suf: &str| {
        rust_mod
            .functions
            .iter()
            .find(|f| f.name.ends_with(suf))
            .expect(suf)
    };
    let f_chk = find("rust_checked_add_i64");
    let f_wrap = find("rust_wrapping_add_u8");
    let f_mul = find("rust_overflowing_mul_u32");
    let f_trap = find("rust_trapping_add_u8");

    assert_eq!(f_chk.eval(&[i64::MAX, 1], &mut []), Ok(vec![0]));
    assert_eq!(f_wrap.eval(&[u8::MAX as i64, 1], &mut []), Ok(vec![0]));
    assert!(prove_and_optimize(f_chk, ArchProfile::X86_64Avx2).is_ok());
    assert!(prove_and_optimize(f_wrap, ArchProfile::X86_64Avx2).is_ok());
    assert!(prove_and_optimize(f_mul, ArchProfile::X86_64Avx2).is_ok());
    assert_ne!(
        prove_and_optimize(f_wrap, ArchProfile::X86_64Avx2).is_ok(),
        prove_and_optimize(f_trap, ArchProfile::X86_64Avx2).is_ok()
    );

    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..16 {
        let x = (splitmix64(&mut seed) & 0xFF) as u8;
        let y = (splitmix64(&mut seed) & 0xFF) as u8;
        assert_eq!(
            f_wrap.eval(&[i64::from(x), i64::from(y)], &mut []),
            Ok(vec![i64::from(x.wrapping_add(y))])
        );
    }
}

#[test]
fn law_g_ov_exact_width_integer_overflow_and_shift_bounds() {
    let ov_mir = r#"
    fn ov_u8(_1: u8, _2: u8) -> u8 {
        let mut _0: u8;
        let mut _3: (u8, bool);
        bb0: {
            _3 = AddWithOverflow(copy _1, copy _2);
            assert(!move (_3.1: bool), "attempt to add with overflow") -> [success: bb1, unwind continue];
        }
        bb1: {
            _0 = copy (_3.0: u8);
            return;
        }
    }
    fn ov_i16(_1: i16, _2: i16) -> i16 {
        let mut _0: i16;
        let mut _3: (i16, bool);
        bb0: {
            _3 = SubWithOverflow(copy _1, copy _2);
            assert(!move (_3.1: bool), "attempt to subtract with overflow") -> [success: bb1, unwind continue];
        }
        bb1: {
            _0 = copy (_3.0: i16);
            return;
        }
    }
    fn ov_u32(_1: u32, _2: u32) -> u32 {
        let mut _0: u32;
        let mut _3: (u32, bool);
        bb0: {
            _3 = MulWithOverflow(copy _1, copy _2);
            assert(!move (_3.1: bool), "attempt to multiply with overflow") -> [success: bb1, unwind continue];
        }
        bb1: {
            _0 = copy (_3.0: u32);
            return;
        }
    }
    fn ov_i64(_1: i64, _2: i64) -> i64 {
        let mut _0: i64;
        let mut _3: (i64, bool);
        bb0: {
            _3 = AddWithOverflow(copy _1, copy _2);
            assert(!move (_3.1: bool), "attempt to compute `i64 + i64`, which would overflow") -> [success: bb1, unwind continue];
        }
        bb1: {
            _0 = copy (_3.0: i64);
            return;
        }
    }
    fn ov_u128(_1: u64, _2: u64) -> u64 {
        let mut _0: u64;
        let mut _3: (u64, bool);
        bb0: {
            _3 = AddWithOverflow(copy _1, copy _2);
            assert(!move (_3.1: bool), "attempt to compute `u128 + u128`, which would overflow") -> [success: bb1, unwind continue];
        }
        bb1: {
            _0 = copy (_3.0: u64);
            return;
        }
    }
    fn ov_i128(_1: i64, _2: i64) -> i64 {
        let mut _0: i64;
        let mut _3: (i64, bool);
        bb0: {
            _3 = SubWithOverflow(copy _1, copy _2);
            assert(!move (_3.1: bool), "attempt to compute `i128 - i128`, which would overflow") -> [success: bb1, unwind continue];
        }
        bb1: {
            _0 = copy (_3.0: i64);
            return;
        }
    }
    "#;
    let ov_mod = parse_mir_module(ov_mir).expect("parse exact-width ov MIR");
    ov_mod.validate().expect("validate exact-width ov MIR");
    let expected = [
        ("ov_u8", false, 8u8),
        ("ov_i16", true, 16u8),
        ("ov_u32", false, 32u8),
        ("ov_i64", true, 64u8),
        ("ov_u128", false, 128u8),
        ("ov_i128", true, 128u8),
    ];
    for (idx, &(name, exp_signed, exp_bits)) in expected.iter().enumerate() {
        let func = &ov_mod.functions[idx];
        assert_eq!(func.name, name);
        let obs: Vec<(bool, u8)> = func
            .nodes
            .iter()
            .filter_map(|n| match n.op {
                Op::SafetyAssert {
                    kind: ObligationKind::IntegerOverflow { signed, bits },
                    ..
                } => Some((signed, bits)),
                _ => None,
            })
            .collect();
        assert_eq!(obs, vec![(exp_signed, exp_bits)], "fn {name}");
        if exp_bits != 64 {
            assert_ne!(obs[0].1, 64, "fn {name} must not hardcode bits=64");
        }
    }

    let sh_mir = r#"
    fn sh_u8_not_bool(_1: u8, _2: u32) -> u8 {
        let mut _0: u8;
        let mut _3: bool;
        bb0: {
            _3 = Ge(copy _2, const 8_u32);
            assert(!move _3, "attempt to shift left with overflow") -> [success: bb1, unwind continue];
        }
        bb1: {
            _0 = Shl(copy _1, copy _2);
            return;
        }
    }
    fn sh_u128(_1: u64, _2: u32) -> u64 {
        let mut _0: u64;
        let mut _3: bool;
        bb0: {
            _3 = Lt(copy _2, const 128_u32);
            assert(move _3, "attempt to shift right with overflow") -> [success: bb1, unwind continue];
        }
        bb1: {
            _0 = Shr(copy _1, copy _2);
            return;
        }
    }
    "#;
    let sh_mod = parse_mir_module(sh_mir).expect("parse shift bounds MIR");
    sh_mod.validate().expect("validate shift bounds MIR");
    let sh_u8_w = sh_mod.functions[0]
        .nodes
        .iter()
        .find_map(|n| match n.op {
            Op::SafetyAssert {
                kind: ObligationKind::ShiftBounds { width },
                ..
            } => Some(width),
            _ => None,
        })
        .expect("u8 ShiftBounds");
    assert_eq!(sh_u8_w, 8);
    assert_ne!(sh_u8_w, 32);

    let sh_u128_w = sh_mod.functions[1]
        .nodes
        .iter()
        .find_map(|n| match n.op {
            Op::SafetyAssert {
                kind: ObligationKind::ShiftBounds { width },
                ..
            } => Some(width),
            _ => None,
        })
        .expect("u128 ShiftBounds");
    assert_eq!(sh_u128_w, 128);
    assert_ne!(sh_u128_w, 32);

    let u8_shift_mod = compile_source_via_rustc_mir(
        "u8_shl",
        "pub fn u8_shl(x: u8, s: u32) -> u8 { x << (s & 15) }",
    )
    .expect("compile u8_shl");
    let f_u8_shl = &u8_shift_mod.functions[0];
    let has_w8 = f_u8_shl.nodes.iter().any(|n| {
        matches!(
            n.op,
            Op::SafetyAssert {
                kind: ObligationKind::ShiftBounds { width: 8 },
                ..
            }
        )
    });
    assert!(has_w8);
    assert!(matches!(
        check_safety(&u8_shift_mod, &top_witness(f_u8_shl)),
        Err(DangerSignal::FaultShift { width: 8, .. })
    ));
}

#[test]
fn law_g_ov_offline_mir_zero_retry_fast_fail() {
    let missing_reg = TempCrateGuard::new("missing_reg");
    fs::write(
        missing_reg.path().join("Cargo.toml"),
        "[package]\nname = \"g_ov_missing_reg\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\nnonexistent_v047_r1_pkg = \"9.9.9\"\n",
    )
    .expect("write Cargo.toml");
    fs::write(
        missing_reg.path().join("src/lib.rs"),
        "pub fn f(x: u64) -> u64 { x }\n",
    )
    .expect("write src/lib.rs");

    let t0 = Instant::now();
    let err_reg = compile_crate_via_rustc_mir(missing_reg.path())
        .expect_err("missing registry dep must fail fast");
    let dt_reg = t0.elapsed();
    assert!(
        err_reg.message.starts_with("offline_missing_dep:"),
        "expected offline_missing_dep prefix, got: {}",
        err_reg.message
    );
    assert!(
        dt_reg.as_millis() < 100,
        "offline missing dep took {:?}, expected < 100 ms",
        dt_reg
    );

    let cfg_crate = TempCrateGuard::new("cfg_no_vendor");
    fs::create_dir_all(cfg_crate.path().join(".cargo")).expect("create .cargo");
    fs::write(
        cfg_crate.path().join(".cargo/config.toml"),
        "[build]\njobs = 1\n",
    )
    .expect("write .cargo/config.toml");
    fs::write(
        cfg_crate.path().join("Cargo.toml"),
        "[package]\nname = \"g_ov_cfg_no_vendor\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\nmissing_path_dep = { path = \"../no_such_dep_v047\" }\n",
    )
    .expect("write Cargo.toml");
    fs::write(
        cfg_crate.path().join("src/lib.rs"),
        "pub fn f(x: u64) -> u64 { x }\n",
    )
    .expect("write src/lib.rs");

    let t1 = Instant::now();
    let err_cfg = compile_crate_via_rustc_mir(cfg_crate.path())
        .expect_err("crate with non-vendor config and missing path dep must fail fast");
    let dt_cfg = t1.elapsed();
    assert!(
        err_cfg.message.starts_with("offline_missing_dep:"),
        "expected offline_missing_dep prefix, got: {}",
        err_cfg.message
    );
    assert!(
        dt_cfg.as_millis() < 100,
        "non-vendor config missing dep took {:?}, expected < 100 ms",
        dt_cfg
    );
}

#[test]
fn law_g_ov_exact_shift_width_lint_and_shift_prover() {
    let shift_lines = |src: &str| -> Vec<usize> {
        scan_rust_source_with_opts("g_ov_lint.rs", src, LintOptions::default())
            .findings
            .into_iter()
            .filter(|f| f.severity == Severity::Error && f.kind == LintKind::ShiftOverflow)
            .map(|f| f.line)
            .collect()
    };

    let good_src = r#"
pub fn valid_wide_shifts(a: i64, b: u128, c: i128, amt: u32, nz: core::num::NonZero<u128>) -> u64 {
    let s1 = a >> 63;
    let s2 = b >> 64;
    let s3 = c >> 127;
    let s4 = (a as u64) >> (amt & (64 - 1));
    let s5 = b >> (amt & (u128::BITS - 1));
    let s6 = nz.get() >> 64;
    (s1 as u64) ^ (s2 as u64) ^ (s3 as u64) ^ s4 ^ (s5 as u64) ^ (s6 as u64)
}
"#;
    assert_eq!(shift_lines(good_src), Vec::<usize>::new());

    let bad_u8 = "pub fn bad_u8(x: u8) -> u8 {\n    x << 8\n}\n";
    let bad_i64 = "pub fn bad_i64(x: i64) -> i64 {\n    x >> 64\n}\n";
    let bad_u128 = "pub fn bad_u128(x: u128) -> u128 {\n    x >> 128\n}\n";
    let bad_neg = "pub fn bad_neg(x: i64) -> i64 {\n    x >> -1\n}\n";
    let bad_neg_p = "pub fn bad_neg_p(x: u8) -> u8 {\n    x << (-1)\n}\n";

    for (lbl, src) in [
        ("u8 << 8", bad_u8),
        ("i64 >> 64", bad_i64),
        ("u128 >> 128", bad_u128),
        ("i64 >> -1", bad_neg),
        ("u8 << (-1)", bad_neg_p),
    ] {
        let lines = shift_lines(src);
        assert_ne!(lines.len(), 0, "{lbl} must trigger ShiftOverflow");
    }

    let safe_async = r#"
pub async fn masked_shift_async(x: u64, y: u128, amt: u32) -> u64 {
    yield_now().await;
    let a = x >> (amt & (64 - 1));
    let b = y >> (amt & (u128::BITS - 1));
    a ^ (b as u64)
}
"#;
    let rep_good = catalyze_source("safe_mask.rs", safe_async, &CatalyzeOptions::default());
    assert!(
        rep_good.blockers.iter().all(|b| !matches!(
            b.kind,
            BlockerKind::UnguardedShift | BlockerKind::SafetyLint
        )),
        "masked (w - 1) shifts must pass shift_prover: {:?}",
        rep_good.blockers
    );

    let bad_async = r#"
pub async fn overwide_mask_u8(x: u8, amt: u32) -> u8 {
    yield_now().await;
    x << (amt & (64 - 1))
}
"#;
    let rep_bad = catalyze_source("bad_mask.rs", bad_async, &CatalyzeOptions::default());
    assert_ne!(
        rep_good.censored_fns, rep_bad.censored_fns,
        "u8 << (amt & (64 - 1)) must be rejected"
    );
    assert!(
        rep_bad
            .blockers
            .iter()
            .any(|b| b.kind == BlockerKind::UnguardedShift)
    );
}
