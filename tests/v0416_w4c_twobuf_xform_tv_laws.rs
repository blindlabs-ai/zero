#![forbid(unsafe_code)]

//! Wave `v0.4.16` Lane `O_W4C` laws:
//! - Law 1: Exhaustive 256-byte bit-exact verification of AVX2 case-fold algebra
//!   (`AsciiLower`, `AsciiUpper`) and `TwoBufByteTransform::apply_u8`.
//! - Law 2: Semantic `TwoBufByteTransform` classification, Z3 byte-level TV
//!   (`O2_main + O1 + O2_tail + O3_exit`), short-string zero-YMM-before-branch
//!   guard, and SplitMix64 counterfactual `ET_EXEC` parity across
//!   `len in {0, 1, 7, 15, 16, 31, 32, 33, 63, 64, 65, 257}` and `len_a != len_b`.
//! - Law 3: Negative knockout refusing non-casefold transforms (`b ^ 0x01`).
//! - Law 4: Negative knockout refusing non-bound guarded-load `Gamma`
//!   (`if (i & 1) == 0 { b[i] } else { 0u8 }`) even when both loads pass bounds checks.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{ExecSpec, SelectedClass, compile_x86_64_exec};
use zero::cli::offload_tier::compile_and_classify_native_elf;
use zero::cli::{CertifiedArtifact, verify_x86_bundle_bytes};
use zero::fe::mir_bridge::compile_source_via_rustc_mir;
use zero::ir::{Function, RvsdgModule, ZeroStubOracle};
use zero::monoid::types::TwoBufByteTransform;
use zero::opt::monoid_vec::{BytePredKind, classify_twobuf_byte_scan_raw};
use zero::tcb::verify_all;
use zero::tv::{SmtBuilder, TvVerdict, Z3ProofScope};

const ICMP_LOWER_SRC: &str = r#"
pub fn icmp_lower(lower: &str, varcase: &str) -> bool {
    lower.bytes().zip(varcase.bytes()).all(|(l, v)| l == v.to_ascii_lowercase())
}
"#;

const ICMP_UPPER_SRC: &str = r#"
pub fn icmp_upper(upper: &[u8], varcase: &[u8]) -> bool {
    upper.iter().zip(varcase.iter()).all(|(&u, &v)| u == v.to_ascii_uppercase())
}
"#;

const ICMP_BOTH_LOWER_SRC: &str = r#"
pub fn icmp_both_lower(a: &[u8], b: &[u8]) -> bool {
    a.iter().zip(b.iter()).all(|(&x, &y)| x.to_ascii_lowercase() == y.to_ascii_lowercase())
}
"#;

const NEG_XOR1_SRC: &str = r#"
pub fn icmp_xor1(a: &[u8], b: &[u8]) -> bool {
    a.iter().zip(b.iter()).all(|(&x, &y)| x == (y ^ 0x01))
}
"#;

const NEG_GUARDED_PARITY_SRC: &str = r#"
pub fn icmp_guarded_parity(a: &[u8], b: &[u8]) -> bool {
    let mut i = 0usize;
    while i < a.len() && i < b.len() {
        let vb = if (i & 1) == 0 { b[i] } else { 0u8 };
        if a[i] != vb.to_ascii_lowercase() {
            return false;
        }
        i += 1;
    }
    true
}
"#;

fn compile_verify_xform(
    tag: &str,
    src: &str,
    exp_a: TwoBufByteTransform,
    exp_b: TwoBufByteTransform,
) -> (Function, zero::cli::CertifiedFunctionBundle) {
    let rmod = compile_source_via_rustc_mir(tag, src).expect("compile_source_via_rustc_mir");
    let func = rmod.functions[rmod.entry].clone();
    func.validate().expect("raw MIR IR valid");

    let (mut bundle, _elf, _assess) =
        compile_and_classify_native_elf(&func).expect("compile_and_classify_native_elf");
    bundle
        .opt
        .optimized
        .func
        .validate()
        .expect("optimized IR valid");
    assert_eq!(bundle.opt.reg_map.stack_slots.len(), 0, "{tag}: 0 spills");
    assert_eq!(bundle.lowered.reg_map.hot_spills, 0, "{tag}: 0 hot_spills");

    let tb = classify_twobuf_byte_scan_raw(&bundle.opt.optimized.func, None)
        .unwrap_or_else(|| panic!("{tag}: expected Some"));
    assert!(
        matches!(
            tb.pred,
            BytePredKind::TwoBufMismatch {
                buf_a,
                buf_b,
                xform_a,
                xform_b,
                ..
            } if ((buf_a == 0 && buf_b == 1 && xform_a == exp_a && xform_b == exp_b)
                || (buf_a == 1 && buf_b == 0 && xform_a == exp_b && xform_b == exp_a))
        ),
        "{tag}: unexpected pred {:?}",
        tb.pred
    );

    // Short-string roofline guard: no vector ops in pre-loop block before `len < 32` check.
    let pre_blk = &bundle.lowered.blocks[0];
    assert!(
        !pre_blk
            .instrs
            .iter()
            .any(|ins| matches!(ins.class, SelectedClass::VecU8x32)),
        "{tag}: vector op hoisted into entry block before len < 32 branch"
    );

    let CertifiedArtifact::X86Object(obj) = &bundle.artifact else {
        panic!("{tag}: expected X86Object");
    };
    let has_vex = obj.code_bytes.iter().any(|&b| b == 0xC4 || b == 0xC5);
    assert!(has_vex, "{tag}: expected AVX2 VEX encoding");
    verify_all(
        &RvsdgModule::single(func.clone()),
        &RvsdgModule::single(bundle.opt.optimized.func.clone()),
        &bundle.opt.pre_fixpoint.witness,
        &bundle.opt.trace,
        &obj.witness,
    )
    .unwrap_or_else(|e| panic!("{tag}: tcb::verify_all failed: {e:?}"));

    let rep = verify_x86_bundle_bytes(&mut bundle, 60_000)
        .unwrap_or_else(|e| panic!("{tag}: verify_x86_bundle_bytes failed: {e}"));
    assert!(
        matches!(rep.verdict, TvVerdict::ProvenEquivalent),
        "{tag}: expected Z3 ProvenEquivalent, got {:?}",
        rep.verdict
    );
    assert_eq!(
        rep.proof_scope,
        Z3ProofScope::UniversalQFBV,
        "{tag}: expected UniversalQFBV, got {:?} (z3_ms={})",
        rep.proof_scope,
        rep.z3_ms
    );
    if matches!(tag, "icmp_lower" | "icmp_upper") {
        assert!(
            rep.z3_ms < 4_000,
            "{tag}: expected z3_ms < 4_000, got {} ms",
            rep.z3_ms
        );
    }
    (func, bundle)
}

#[test]
fn law1_exhaustive_256_byte_avx2_case_fold_algebra() {
    for b in 0u8..=255u8 {
        let mask_lo = if (b.wrapping_add(0x3F) as i8) < -102i8 {
            0xFFu8
        } else {
            0x00u8
        };
        let avx_lower = b | (mask_lo & 0x20);
        assert_eq!(avx_lower, b.to_ascii_lowercase(), "AsciiLower b={b:#04x}");
        assert_eq!(
            TwoBufByteTransform::AsciiLower.apply_u8(b),
            b.to_ascii_lowercase()
        );

        let mask_hi = if (b.wrapping_add(0x1F) as i8) < -102i8 {
            0xFFu8
        } else {
            0x00u8
        };
        let avx_upper = b ^ (mask_hi & 0x20);
        assert_eq!(avx_upper, b.to_ascii_uppercase(), "AsciiUpper b={b:#04x}");
        assert_eq!(
            TwoBufByteTransform::AsciiUpper.apply_u8(b),
            b.to_ascii_uppercase()
        );
        assert_eq!(TwoBufByteTransform::Identity.apply_u8(b), b);
    }
}

#[test]
fn law2_twobuf_case_fold_z3_tv_and_splitmix64_parity() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut oracle = ZeroStubOracle;
    let lens = [0usize, 1, 7, 15, 16, 31, 32, 33, 63, 64, 65, 257];

    for (tag, src, xa, xb) in [
        (
            "icmp_lower",
            ICMP_LOWER_SRC,
            TwoBufByteTransform::Identity,
            TwoBufByteTransform::AsciiLower,
        ),
        (
            "icmp_upper",
            ICMP_UPPER_SRC,
            TwoBufByteTransform::Identity,
            TwoBufByteTransform::AsciiUpper,
        ),
        (
            "icmp_both_lower",
            ICMP_BOTH_LOWER_SRC,
            TwoBufByteTransform::AsciiLower,
            TwoBufByteTransform::AsciiLower,
        ),
    ] {
        let (raw_fn, bundle) = compile_verify_xform(tag, src, xa, xb);
        let mut pairs: Vec<(usize, usize, bool)> = Vec::new();
        for &n in &lens {
            pairs.push((n, n, true));
            if n > 0 {
                pairs.push((n, n, false));
            }
        }
        pairs.extend([
            (7, 33, true),
            (33, 7, true),
            (65, 31, false),
            (15, 257, true),
        ]);

        let mut any_true = false;
        let mut any_false = false;
        for (la, lb, should_match) in pairs {
            let min_len = la.min(lb);
            let mut a = Vec::with_capacity(la);
            let mut b = Vec::with_capacity(lb);
            for i in 0..la.max(lb) {
                let base = (splitmix64(&mut seed) & 0xFF) as u8;
                let flipped = if (splitmix64(&mut seed) & 1) == 0 {
                    base.to_ascii_uppercase()
                } else {
                    base.to_ascii_lowercase()
                };
                if i < la {
                    let va = match xa {
                        TwoBufByteTransform::Identity => xb.apply_u8(flipped),
                        TwoBufByteTransform::AsciiLower | TwoBufByteTransform::AsciiUpper => {
                            flipped
                        }
                    };
                    a.push(va);
                }
                if i < lb {
                    let vb = if i < min_len { flipped } else { base };
                    b.push(vb);
                }
            }
            if min_len > 0 && !should_match {
                let mut pos = (splitmix64(&mut seed) as usize) % min_len;
                if pos >= min_len {
                    pos = min_len - 1;
                }
                b[pos] ^= 0x01;
            }

            let mut h_bufs = vec![
                a.iter().map(|&x| i64::from(x)).collect::<Vec<i64>>(),
                b.iter().map(|&x| i64::from(x)).collect::<Vec<i64>>(),
            ];
            let expected = raw_fn
                .eval_with_host(&[], &mut h_bufs, &mut oracle)
                .expect("eval 2buf xform")[0]
                & 1;
            if expected == 1 {
                any_true = true;
            } else {
                any_false = true;
            }

            if la > 0 && lb > 0 {
                let spec = ExecSpec {
                    buf_inputs: vec![a, b],
                    scalar_args: vec![],
                    primary_out_buf: None,
                    ..ExecSpec::default()
                };
                let exe = compile_x86_64_exec(&bundle.lowered, &spec).expect("exec 2buf xform");
                let got_bytes =
                    run_live_elf_exec(&format!("{tag}_{la}_{lb}_{should_match}"), &exe.elf_bytes);
                let got = i64::from_le_bytes(got_bytes[..8].try_into().unwrap()) & 1;
                assert_eq!(got, expected, "{tag} ({la},{lb}) ET_EXEC mismatch");
            }
        }
        assert!(any_true && any_false, "{tag}: degenerate outputs");

        // Counterfactual non-degeneracy: case-folded ASCII match differs from raw identity.
        const LOWER_SAMPLE: &[u8] = b"utf-8-iso-8859-1-abcdefghijklmnopqrstuvwxyz0123";
        const UPPER_SAMPLE: &[u8] = b"UTF-8-ISO-8859-1-ABCDEFGHIJKLMNOPQRSTUVWXYZ0123";
        let lower_buf: Vec<u8> =
            if xb == TwoBufByteTransform::AsciiUpper && xa != TwoBufByteTransform::AsciiUpper {
                UPPER_SAMPLE.to_vec()
            } else {
                LOWER_SAMPLE.to_vec()
            };
        let upper_buf: Vec<u8> = if xb == TwoBufByteTransform::AsciiUpper {
            LOWER_SAMPLE.to_vec()
        } else {
            UPPER_SAMPLE.to_vec()
        };
        assert_ne!(lower_buf, upper_buf);
        let spec_eq = ExecSpec {
            buf_inputs: vec![lower_buf.clone(), upper_buf],
            scalar_args: vec![],
            primary_out_buf: None,
            ..ExecSpec::default()
        };
        let exe_eq = compile_x86_64_exec(&bundle.lowered, &spec_eq).expect("exec case eq");
        let got_eq = i64::from_le_bytes(
            run_live_elf_exec(&format!("{tag}_cf_eq"), &exe_eq.elf_bytes)[..8]
                .try_into()
                .unwrap(),
        ) & 1;
        assert_eq!(got_eq, 1, "{tag}: case-fold match must return true");

        let mut bad = lower_buf.clone();
        bad[35] ^= 0x02;
        let spec_ne = ExecSpec {
            buf_inputs: vec![lower_buf, bad],
            scalar_args: vec![],
            primary_out_buf: None,
            ..ExecSpec::default()
        };
        let exe_ne = compile_x86_64_exec(&bundle.lowered, &spec_ne).expect("exec case ne");
        let got_ne = i64::from_le_bytes(
            run_live_elf_exec(&format!("{tag}_cf_ne"), &exe_ne.elf_bytes)[..8]
                .try_into()
                .unwrap(),
        ) & 1;
        assert_eq!(got_ne, 0, "{tag}: case-fold mismatch must return false");
    }
}

#[test]
fn law3_negative_knockout_refuses_non_casefold_transform() {
    let rmod = compile_source_via_rustc_mir("neg_xor1", NEG_XOR1_SRC)
        .expect("compile_source_via_rustc_mir");
    let func = rmod.functions[rmod.entry].clone();
    assert!(
        classify_twobuf_byte_scan_raw(&func, None).is_none(),
        "non-casefold transform (b ^ 0x01) must strictly fail closed"
    );
    if let Ok((bundle, _, _)) = compile_and_classify_native_elf(&func) {
        assert!(
            classify_twobuf_byte_scan_raw(&bundle.opt.optimized.func, None).is_none(),
            "optimized non-casefold transform must not classify as TwoBufMismatch"
        );
    }
}

#[test]
fn law4_negative_knockout_refuses_non_bound_guarded_load_gamma() {
    let rmod = compile_source_via_rustc_mir("neg_guarded_parity", NEG_GUARDED_PARITY_SRC)
        .expect("compile_source_via_rustc_mir");
    let func = rmod.functions[rmod.entry].clone();
    func.validate().expect("raw MIR IR valid");
    assert!(
        classify_twobuf_byte_scan_raw(&func, None).is_none(),
        "non-bound guarded-load Gamma ((i & 1) == 0) must strictly fail closed"
    );
    if let Ok((bundle, _, _)) = compile_and_classify_native_elf(&func) {
        assert!(
            classify_twobuf_byte_scan_raw(&bundle.opt.optimized.func, None).is_none(),
            "optimized non-bound guarded-load Gamma must not classify as TwoBufMismatch"
        );
    }
}

#[test]
fn law5_bv_unsigned_stride_closure_and_negative_knockouts() {
    // Positive: no-wrap stride S=32 + unsigned-min upper bound simplifies K < 32 (and bvsle lits),
    // while strictly preserving K == 32 verbatim.
    let mut b = SmtBuilder::new();
    let base = b.declare_bv("base", 64);
    let l0 = b.declare_bv("l0", 64);
    let l1 = b.declare_bv("l1", 64);
    let step_end = format!("(bvadd #x0000000000000020 {base})");
    let min_u = format!("(ite (bvule {l0} {l1}) {l0} {l1})");
    b.assert(&format!("(bvult {base} {step_end})"));
    b.assert(&format!("(bvule {step_end} {min_u})"));

    assert_eq!(
        b.normalize_term(
            &format!("(bvult (bvadd #x000000000000001f {base}) {l1})"),
            None
        ),
        "true"
    );
    assert_eq!(
        b.normalize_term(&format!("(bvult {base} {l0})"), None),
        "true"
    );
    let step_31 = b.define_bv("s31", 64, &format!("(bvadd #x000000000000001f {base})"));
    assert_eq!(
        b.normalize_term(&format!("(bvult {step_31} {l1})"), None),
        "true"
    );
    let at_stride = format!("(bvult (bvadd #x0000000000000020 {base}) {l1})");
    assert_eq!(b.normalize_term(&at_stride, None), at_stride);
    assert_eq!(
        b.normalize_term("(bvsle #x0000000000000001 #x0000000000000000)", None),
        "false"
    );
    assert_eq!(
        b.normalize_term("(bvsle #xffffffffffffffff #x0000000000000000)", None),
        "true"
    );

    // Negative knockout 1: wrapping stride (no `(bvult base (bvadd #x20 base))` assertion).
    let mut b_wrap = SmtBuilder::new();
    let w_base = b_wrap.declare_bv("base", 64);
    let w_l0 = b_wrap.declare_bv("l0", 64);
    b_wrap.assert(&format!(
        "(bvule (bvadd #x0000000000000020 {w_base}) {w_l0})"
    ));
    let q_wrap = format!("(bvult (bvadd #x0000000000000001 {w_base}) {w_l0})");
    assert_eq!(b_wrap.normalize_term(&q_wrap, None), q_wrap);

    // Negative knockout 2: unsigned MAX `(ite (bvule l0 l1) l1 l0)` instead of MIN.
    let mut b_max = SmtBuilder::new();
    let m_base = b_max.declare_bv("base", 64);
    let m_l0 = b_max.declare_bv("l0", 64);
    let m_l1 = b_max.declare_bv("l1", 64);
    let m_step = format!("(bvadd #x0000000000000020 {m_base})");
    let max_u = format!("(ite (bvule {m_l0} {m_l1}) {m_l1} {m_l0})");
    b_max.assert(&format!("(bvult {m_base} {m_step})"));
    b_max.assert(&format!("(bvule {m_step} {max_u})"));
    let q_max = format!("(bvult (bvadd #x0000000000000001 {m_base}) {m_l0})");
    assert_eq!(b_max.normalize_term(&q_max, None), q_max);
}
