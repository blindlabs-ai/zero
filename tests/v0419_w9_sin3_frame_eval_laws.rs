#![forbid(unsafe_code)]

use zero::cli::CertifiedArtifact;
use zero::cli::offload_tier::compile_and_classify_native_elf;
use zero::cli::verify_x86_bundle_bytes;
use zero::fe::mir_bridge::compile_source_via_rustc_mir;
use zero::tv::TvVerdict;
use zero::tv::inductive_loop::{Z3Pool, verify_theta_inductive_o1};

const TWOBUF_PREFIX_WHILE_SRC: &str = r#"
pub fn twobuf_prefix_while(a: &[u8], b: &[u8]) -> usize {
    let mut i = 0usize;
    while i < a.len() && i < b.len() {
        if a[i] != b[i] {
            break;
        }
        i += 1;
    }
    i
}
"#;

const TWOBUF_EQ_EARLY_SRC: &str = r#"
pub fn twobuf_eq_early(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0usize;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}
"#;

const TWOBUF_GAMMA2_CONT_SRC: &str = r#"
pub fn twobuf_gamma2_cont(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    let mut ans = n;
    let mut cont = true;
    while i < n && cont {
        if a[i] != b[i] {
            ans = i;
            cont = false;
        }
        i += 1;
    }
    ans
}
"#;

const SUB_SQ_SRC: &str = r#"
pub fn sub_sq_u8_i32(a: &[u8], b: &[u8]) -> i32 {
    if a.len() != b.len() {
        return 0;
    }
    let mut acc = 0i32;
    let mut i = 0usize;
    while i < a.len() {
        let d = (a[i] as i32).wrapping_sub(b[i] as i32);
        acc = acc.wrapping_add(d.wrapping_mul(d));
        i += 1;
    }
    acc
}
"#;

const XOR_POPCNT_SRC: &str = r#"
pub fn xor_popcnt_u64(a: &[u64], b: &[u64]) -> u64 {
    if a.len() != b.len() {
        return 0;
    }
    let mut acc = 0u64;
    let mut i = 0usize;
    while i < a.len() {
        acc = acc.wrapping_add((a[i] ^ b[i]).count_ones() as u64);
        i += 1;
    }
    acc
}
"#;

#[test]
fn law1_twobuf_prefix_while_inductive_o1_and_1byte_mutant_kill() {
    let rmod = compile_source_via_rustc_mir("twobuf_prefix_while", TWOBUF_PREFIX_WHILE_SRC)
        .expect("mir twobuf_prefix_while");
    let func = rmod.functions[rmod.entry].clone();
    let (mut bundle, _elf, _assess) =
        compile_and_classify_native_elf(&func).expect("compile_and_classify_native_elf");
    let CertifiedArtifact::X86Object(obj) = &bundle.artifact else {
        panic!("expected X86Object");
    };

    let pool = Z3Pool::new(None, 15_000).expect("z3 pool");
    let ind = verify_theta_inductive_o1(
        &bundle.opt.optimized.func,
        &obj.witness,
        &obj.code_bytes,
        &pool,
    )
    .expect("verify_theta_inductive_o1");
    assert_eq!(
        ind.verdict,
        TvVerdict::ProvenEquivalent,
        "twobuf_prefix_while must prove ProvenEquivalent via O(1) inductive TV"
    );

    let mut killed = false;
    let code_len = obj.witness.layout.code_len;
    for pos in (0..code_len).rev() {
        for mask in [0x01u8, 0x04u8] {
            let mut mutated = obj.code_bytes.clone();
            mutated[pos] ^= mask;
            let mut_pool = Z3Pool::new(None, 5_000).expect("mut z3 pool");
            if let Ok(rep) = verify_theta_inductive_o1(
                &bundle.opt.optimized.func,
                &obj.witness,
                &mutated,
                &mut_pool,
            ) && let TvVerdict::Counterexample(model) = rep.verdict
            {
                assert!(!model.is_empty(), "counterexample model must be non-empty");
                killed = true;
                break;
            }
        }
        if killed {
            break;
        }
    }
    assert!(
        killed,
        "1-byte .text mutation on twobuf_prefix_while must return TvVerdict::Counterexample"
    );

    let byte_rep = verify_x86_bundle_bytes(&mut bundle, 30_000).expect("verify_x86_bundle_bytes");
    assert_eq!(byte_rep.verdict, TvVerdict::ProvenEquivalent);
}

#[test]
fn law2_twobuf_eq_early_and_gamma2_cont_proven_equivalent() {
    for (tag, src) in [
        ("twobuf_eq_early", TWOBUF_EQ_EARLY_SRC),
        ("twobuf_gamma2_cont", TWOBUF_GAMMA2_CONT_SRC),
    ] {
        let rmod = compile_source_via_rustc_mir(tag, src).expect("mir");
        let func = rmod.functions[rmod.entry].clone();
        let (mut bundle, _elf, _assess) =
            compile_and_classify_native_elf(&func).expect("compile_and_classify_native_elf");
        assert!(matches!(bundle.artifact, CertifiedArtifact::X86Object(_)));
        let rep = verify_x86_bundle_bytes(&mut bundle, 60_000).expect("verify_x86_bundle_bytes");
        assert_eq!(
            rep.verdict,
            TvVerdict::ProvenEquivalent,
            "{tag}: expected ProvenEquivalent"
        );
    }
}

#[test]
fn law3_sub_sq_and_xor_popcnt_non_regression() {
    for (tag, src) in [
        ("sub_sq_u8_i32", SUB_SQ_SRC),
        ("xor_popcnt_u64", XOR_POPCNT_SRC),
    ] {
        let rmod = compile_source_via_rustc_mir(tag, src).expect("mir");
        let func = rmod.functions[rmod.entry].clone();
        let (mut bundle, _elf, _assess) =
            compile_and_classify_native_elf(&func).expect("compile_and_classify_native_elf");
        assert!(matches!(bundle.artifact, CertifiedArtifact::X86Object(_)));
        let rep = verify_x86_bundle_bytes(&mut bundle, 30_000).expect("verify_x86_bundle_bytes");
        assert_eq!(
            rep.verdict,
            TvVerdict::ProvenEquivalent,
            "{tag}: expected ProvenEquivalent"
        );
    }
}
