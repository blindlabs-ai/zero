//! Lane 1 (`fe-catalyze-lift`) verification and counterfactual soundness suite.
//! Verifies pure IEEE-754 bitmask predicates, `from_bits`/`to_bits` bitcast roundtrips,
//! `rotate_left`/`rotate_right`/`unsigned_abs`, `chunks_exact_mut.zip`,
//! `parse_rust_fn_permissive_with_consts`, fail-closed OOB rejection on adversarial mutants,
//! and oracle corpus lift.

use std::collections::BTreeMap;

use zero::audit::catalyze::{CatalyzeOptions, catalyze_source};
use zero::fe::kernel_fe::{parse_rust_fn_permissive, parse_rust_fn_permissive_with_consts};
use zero::ir::{ArchProfile, DangerSignal, ElemTy, Op};
use zero::opt::prove_and_optimize;

fn eval_f64_to_bool(src: &str, x: f64) -> bool {
    let f = parse_rust_fn_permissive(src).expect("parse float pred");
    let out = f.eval(&[x.to_bits() as i64], &mut []).expect("eval");
    out.first().is_some_and(|v| *v != 0)
}

fn eval_f32_to_bool(src: &str, x: f32) -> bool {
    let f = parse_rust_fn_permissive(src).expect("parse f32 pred");
    let out = f.eval(&[i64::from(x.to_bits())], &mut []).expect("eval");
    out.first().is_some_and(|v| *v != 0)
}

#[test]
fn pure_ieee754_predicates_and_bitcasts_are_exact_and_host_effect_free() {
    let nan_src = "pub fn p_nan(x: f64) -> bool { x.is_nan() }";
    let fin_src = "pub fn p_fin(x: f64) -> bool { x.is_finite() }";
    let inf_src = "pub fn p_inf(x: f64) -> bool { x.is_infinite() }";
    let rt_src = "pub fn rt_f64(x: f64) -> f64 { f64::from_bits(x.to_bits()) }";
    let nan32_src = "pub fn p_nan32(x: f32) -> bool { x.is_nan() }";
    let fin32_src = "pub fn p_fin32(x: f32) -> bool { x.is_finite() }";
    let inf32_src = "pub fn p_inf32(x: f32) -> bool { x.is_infinite() }";

    for src in [
        nan_src, fin_src, inf_src, rt_src, nan32_src, fin32_src, inf32_src,
    ] {
        let f = parse_rust_fn_permissive(src).expect("parse pure float fn");
        let hfx = f
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Op::HostEffect { .. }))
            .count();
        assert_eq!(hfx, 0, "expected 0 HostEffect nodes in `{src}`");
        prove_and_optimize(&f, ArchProfile::X86_64Avx2).expect("prove pure float fn");
    }

    assert!(eval_f64_to_bool(nan_src, f64::NAN));
    assert!(!eval_f64_to_bool(nan_src, 1.0_f64));
    assert_ne!(
        eval_f64_to_bool(nan_src, f64::NAN),
        eval_f64_to_bool(nan_src, 1.0_f64)
    );
    // Signaling NaN bit pattern.
    let snan = f64::from_bits(0x7ff0_0000_0000_0001);
    assert!(eval_f64_to_bool(nan_src, snan));

    assert!(!eval_f64_to_bool(fin_src, f64::INFINITY));
    assert!(!eval_f64_to_bool(fin_src, f64::NEG_INFINITY));
    assert!(!eval_f64_to_bool(fin_src, f64::NAN));
    assert!(eval_f64_to_bool(fin_src, 1.0_f64));
    assert!(eval_f64_to_bool(fin_src, -0.0_f64));
    assert_ne!(
        eval_f64_to_bool(fin_src, f64::INFINITY),
        eval_f64_to_bool(fin_src, 1.0_f64)
    );

    assert!(eval_f64_to_bool(inf_src, f64::NEG_INFINITY));
    assert!(eval_f64_to_bool(inf_src, f64::INFINITY));
    assert!(!eval_f64_to_bool(inf_src, f64::NAN));
    assert!(!eval_f64_to_bool(inf_src, 1.0_f64));
    assert_ne!(
        eval_f64_to_bool(inf_src, f64::NEG_INFINITY),
        eval_f64_to_bool(inf_src, 1.0_f64)
    );

    assert!(eval_f32_to_bool(nan32_src, f32::NAN));
    assert!(!eval_f32_to_bool(nan32_src, 2.5_f32));
    assert!(!eval_f32_to_bool(fin32_src, f32::INFINITY));
    assert!(eval_f32_to_bool(fin32_src, 2.5_f32));
    assert!(eval_f32_to_bool(inf32_src, f32::NEG_INFINITY));
    assert!(!eval_f32_to_bool(inf32_src, 2.5_f32));

    let rt_fn = parse_rust_fn_permissive(rt_src).expect("parse rt_f64");
    let samples = [
        0.0_f64,
        -0.0_f64,
        1.0,
        -42.125,
        f64::MIN_POSITIVE,
        5e-324,
        f64::INFINITY,
    ];
    for x in samples {
        let out = rt_fn
            .eval(&[x.to_bits() as i64], &mut [])
            .expect("eval rt_f64");
        assert_eq!(
            out[0] as u64,
            x.to_bits(),
            "bit-exact roundtrip failed for {x}"
        );
    }
    let out_a = rt_fn.eval(&[1.0_f64.to_bits() as i64], &mut []).unwrap();
    let out_b = rt_fn.eval(&[2.0_f64.to_bits() as i64], &mut []).unwrap();
    assert_ne!(out_a, out_b);
}

#[test]
fn pure_int_rotates_unsigned_abs_and_zipped_chunks_are_host_effect_free() {
    let rot_src = "pub fn rot(x: u32, r: u32) -> u32 { x.rotate_left(r) ^ x.rotate_right(r) }";
    let f = parse_rust_fn_permissive(rot_src).expect("parse rot");
    assert_eq!(
        f.nodes
            .iter()
            .filter(|n| matches!(n.op, Op::HostEffect { .. }))
            .count(),
        0
    );
    let x = 0x1234_5678_u32;
    let r = 7_u32;
    let out = f
        .eval(&[i64::from(x), i64::from(r)], &mut [])
        .expect("eval rot");
    let expect = x.rotate_left(r) ^ x.rotate_right(r);
    assert_eq!(out[0], i64::from(expect));

    let uabs_src = "pub fn uabs(x: i64) -> u64 { x.unsigned_abs() }";
    let fu = parse_rust_fn_permissive(uabs_src).expect("parse uabs");
    assert_eq!(
        fu.nodes
            .iter()
            .filter(|n| matches!(n.op, Op::HostEffect { .. }))
            .count(),
        0
    );
    assert_eq!(fu.eval(&[-17], &mut []).unwrap()[0], 17);
    assert_ne!(
        fu.eval(&[-17], &mut []).unwrap(),
        fu.eval(&[0], &mut []).unwrap()
    );

    let zip_src = "pub fn zip_copy(dst: &mut [u64], src: &[u64]) { for (d, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) { d[0] = s[0]; d[7] = s[7]; } }";
    let fz = parse_rust_fn_permissive(zip_src).expect("parse zip_copy");
    assert_eq!(
        fz.nodes
            .iter()
            .filter(|n| matches!(n.op, Op::HostEffect { .. }))
            .count(),
        0,
        "zipped chunks_exact must not emit HostEffect"
    );
    assert!(prove_and_optimize(&fz, ArchProfile::X86_64Avx2).is_ok());
}

#[test]
fn with_consts_resolves_fixed_array_len_counterfactually() {
    let src = "pub fn first_elem(a: &[u64; N]) -> u64 { a[0] }";
    let no_consts = parse_rust_fn_permissive(src).expect("parse without consts");
    let mut consts = BTreeMap::new();
    consts.insert("N".to_owned(), (16_i64, ElemTy::U64));
    let with_consts =
        parse_rust_fn_permissive_with_consts(src, &consts).expect("parse with consts");

    assert_eq!(no_consts.bufs[0].static_len, None);
    assert_eq!(with_consts.bufs[0].static_len, Some(16));
    assert_ne!(no_consts.bufs[0].static_len, with_consts.bufs[0].static_len);

    assert!(
        prove_and_optimize(&with_consts, ArchProfile::X86_64Avx2).is_ok(),
        "a[0] on &[u64; 16] must prove safe"
    );
    assert!(
        matches!(
            prove_and_optimize(&no_consts, ArchProfile::X86_64Avx2),
            Err(DangerSignal::FaultOob { .. })
        ),
        "a[0] without N const must fail closed"
    );
}

#[test]
fn intentional_oob_mutants_still_fail_closed() {
    let mut consts = BTreeMap::new();
    consts.insert("N".to_owned(), (16_i64, ElemTy::U64));

    let arr_oob = parse_rust_fn_permissive_with_consts(
        "pub fn bad_arr(a: &[u64; N]) -> u64 { a[N] }",
        &consts,
    )
    .expect("parse bad_arr");
    assert!(
        matches!(
            prove_and_optimize(&arr_oob, ArchProfile::X86_64Avx2),
            Err(DangerSignal::FaultOob { .. })
        ),
        "arr[N] MUST still fail closed with FaultOob"
    );

    let slice_oob = parse_rust_fn_permissive(
        "pub fn bad_slice(buf: &[f32]) -> f32 { if buf.is_empty() { return 0.0; } buf[buf.len()] }",
    )
    .expect("parse bad_slice");
    assert!(
        matches!(
            prove_and_optimize(&slice_oob, ArchProfile::X86_64Avx2),
            Err(DangerSignal::FaultOob { .. })
        ),
        "buf[buf.len()] MUST still fail closed with FaultOob"
    );

    let chunk_oob = parse_rust_fn_permissive(
        "pub fn bad_chunk(buf: &[u64]) -> u64 { let mut s = 0u64; for c in buf.chunks_exact(8) { s = s.wrapping_add(c[8]); } s }",
    )
    .expect("parse bad_chunk");
    assert!(
        matches!(
            prove_and_optimize(&chunk_oob, ArchProfile::X86_64Avx2),
            Err(DangerSignal::FaultOob { .. })
        ),
        "chunk[8] inside chunks_exact(8) MUST still fail closed with FaultOob"
    );
}

#[test]
fn nostd_multi_kernel_corpus_strictly_improves_over_baseline() {
    let opts = CatalyzeOptions::default();
    let corpus = r#"
        pub fn sqrt_guarded_f64(x: f64) -> f64 {
            if x.is_nan() || x <= 0.0 {
                return 0.0;
            }
            x.sqrt()
        }
        pub fn argmax_slice_f32(xs: &[f32]) -> usize {
            if xs.is_empty() {
                return 0;
            }
            let mut best_i = 0usize;
            let mut best_v = xs[0];
            let mut i = 1usize;
            while i < xs.len() {
                if !xs[i].is_nan() && xs[i] > best_v {
                    best_v = xs[i];
                    best_i = i;
                }
                i += 1;
            }
            best_i
        }
        pub fn relu_inplace_f32(xs: &mut [f32]) {
            let mut i = 0usize;
            while i < xs.len() {
                let v = xs[i];
                if v.is_nan() || v < 0.0 {
                    xs[i] = 0.0;
                }
                i += 1;
            }
        }
        pub fn chunks_zip_sum_u64(a: &[u64], b: &[u64]) -> u64 {
            let mut acc = 0u64;
            for (ca, cb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
                acc = acc.wrapping_add(ca[0] ^ cb[0]);
                acc = acc.wrapping_add(ca[1] ^ cb[1]);
                acc = acc.wrapping_add(ca[2] ^ cb[2]);
                acc = acc.wrapping_add(ca[3] ^ cb[3]);
            }
            acc
        }
    "#;
    let rep = catalyze_source("nostd_corpus.rs", corpus, &opts);
    assert_eq!(rep.proven_fns, 4, "all 4 pure #![no_std] kernels must prove");
    assert_eq!(rep.censored_fns, 0, "0 kernels censored");
    assert_eq!(rep.m_obs_permille, 1000, "full 1000/1000 observable proof");
    assert_ne!(rep.m_obs_permille, 0);
}
