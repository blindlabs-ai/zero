//! Wave `v0.4.0` Gate-4 Pure-IR Structural CT Rename-Invariance Laws:
//! - Law 1: Exact `forall sigma, IsCtCandidate(sigma(f)) == IsCtCandidate(f)` invariance across
//!   Buffer XOR/ARX, Buffer Limb Shift-Mask / Byte-Accumulate, and Scalar CT primitives, plus
//!   negative knockouts (`NOSTD_MEMCHR_U8_SRC`, dummy `wrapping_add`, `HostEffect`-only wrappers).
//! - Law 2: Full closed-loop crate audit invariance (`audit_crate_dir_closed_loop`) under hostile
//!   renaming of crate dir, file names, module names, and every `fn` name.
//! - Law 3: `no_std` byte-kernel counterfactual (`NOSTD_MEMCHR_U8_SRC == false` vs
//!   `NOSTD_UTF8_ASCII_SCAN_SRC == true` and `NOSTD_HEX_ENCODE_SRC == true`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;

use zero::asm::target::TargetCpu;
use zero::cli::closed_loop::{
    audit_crate_dir_closed_loop, compile_module_scc_closed_loop, is_crypto_or_ct_candidate,
};
use zero::cli::h2h_zipf::ops::kernels_nostd::{
    NOSTD_HEX_ENCODE_SRC, NOSTD_MEMCHR_U8_SRC, NOSTD_UTF8_ASCII_SCAN_SRC,
};
use zero::fe::{parse_rust_fn_permissive, parse_rust_kernel};
use zero::ir::RvsdgModule;

fn mk_crate(dir: &Path, name: &str, files: &[(&str, &str)]) {
    fs::create_dir_all(dir.join("src")).expect("mkdir src");
    let cfg = format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n");
    fs::write(dir.join("Cargo.toml"), cfg).expect("write Cargo.toml");
    for (rel, body) in files {
        let p = dir.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("mkdir parent");
        }
        fs::write(p, body).expect("write src");
    }
}

fn assert_rename_invariant(src_a: &str, src_b: &str, expected: bool, label: &str) {
    let fa = parse_rust_fn_permissive(src_a).expect(label);
    let fb = parse_rust_fn_permissive(src_b).expect(label);
    let ca = is_crypto_or_ct_candidate(&fa);
    let cb = is_crypto_or_ct_candidate(&fb);
    assert_eq!(ca, cb, "{label}: rename broke invariance");
    assert_eq!(ca, expected, "{label}: unexpected classification");
}

#[test]
fn law1_pure_ir_ct_rename_invariance_and_counterfactuals() {
    // Clause 1: Buffer XOR/ARX/Limb-Mix (u64 limbs).
    assert_rename_invariant(
        "pub fn chacha_arx_mix(state: &mut [u64], n: usize) {
            let mut i = 0usize;
            while i < n && i < state.len() {
                let x = state[i];
                state[i] = (x ^ 0x9e37_79b9u64) >> 7;
                i += 1usize;
            }
        }",
        "pub fn zfn_m01(buf: &mut [u64], k: usize) {
            let mut idx = 0usize;
            while idx < k && idx < buf.len() {
                let v = buf[idx];
                buf[idx] = (v ^ 0x9e37_79b9u64) >> 7;
                idx += 1usize;
            }
        }",
        true,
        "clause1_buf_xor_shift",
    );

    // Clause 2: Buffer Pure Limb Shift-Mask (ed448-style u64 limb carry propagation, zero XOR).
    assert_rename_invariant(
        "pub fn ed448_limb_carry(limbs: &mut [u64], n: usize) {
            let mut i = 0usize;
            let mut carry = 0u64;
            while i < n && i < limbs.len() {
                let t = limbs[i] + carry;
                carry = t >> 56;
                limbs[i] = t & 0x00ff_ffff_ffff_ffffu64;
                i += 1usize;
            }
        }",
        "pub fn zfn_m02(arr: &mut [u64], m: usize) {
            let mut j = 0usize;
            let mut acc = 0u64;
            while j < m && j < arr.len() {
                let v = arr[j] + acc;
                acc = v >> 56;
                arr[j] = v & 0x00ff_ffff_ffff_ffffu64;
                j += 1usize;
            }
        }",
        true,
        "clause2_limb_shift_mask",
    );

    // Clause 3a: Scalar-Only Pure Bitwise CT Primitive (branchless shift + mask).
    assert_rename_invariant(
        "pub fn ct_select_u64(choice: u64, a: u64, b: u64) -> u64 {
            let mask = ((((choice & 1u64) as i64) << 63) >> 63) as u64;
            (a & mask) | (b & !mask)
        }",
        "pub fn zfn_m03(p: u64, q: u64, r: u64) -> u64 {
            let m = ((((p & 1u64) as i64) << 63) >> 63) as u64;
            (q & m) | (r & !m)
        }",
        true,
        "clause3_scalar_shift_mask",
    );

    // Clause 3b: Scalar-Only Pure Bitwise CT Primitive (Op::Select + bitmask).
    assert_rename_invariant(
        "pub fn ct_mask_select(choice: u64, a: u64, b: u64) -> u64 {
            if (choice & 1u64) != 0u64 {
                return a & 0xffffu64;
            }
            b & 0xffffu64
        }",
        "pub fn zfn_m04(p: u64, q: u64, r: u64) -> u64 {
            if (p & 1u64) != 0u64 {
                return q & 0xffffu64;
            }
            r & 0xffffu64
        }",
        true,
        "clause3_scalar_select_mask",
    );

    // Negative knockouts: crypto-named non-CT arithmetic & HostEffect-only wrapper MUST be false.
    assert_rename_invariant(
        "pub fn valid_sha256(x: u64) -> u64 { x.wrapping_add(1) }",
        "pub fn zfn_n01(x: u64) -> u64 { x.wrapping_add(1) }",
        false,
        "neg_dummy_valid_sha256",
    );
    assert_rename_invariant(
        "pub fn ct_eq(x: u64) -> u64 { x.wrapping_add(1) }",
        "pub fn zfn_n02(x: u64) -> u64 { x.wrapping_add(1) }",
        false,
        "neg_dummy_ct_eq",
    );
    assert_rename_invariant(
        "pub fn ct_eq(a: u64, b: u64) -> u64 { subtle::ConstantTimeEq::ct_eq(a, b) }",
        "pub fn zfn_n03(a: u64, b: u64) -> u64 { subtle::ConstantTimeEq::ct_eq(a, b) }",
        false,
        "neg_host_effect_only_ct_eq",
    );

    let memchr_orig = parse_rust_kernel(NOSTD_MEMCHR_U8_SRC).expect("memchr");
    let memchr_renamed =
        parse_rust_kernel(&NOSTD_MEMCHR_U8_SRC.replace("nostd_memchr_u8", "ct_eq"))
            .expect("memchr renamed");
    assert!(!is_crypto_or_ct_candidate(&memchr_orig));
    assert_eq!(
        is_crypto_or_ct_candidate(&memchr_orig),
        is_crypto_or_ct_candidate(&memchr_renamed)
    );

    let real_ct =
        parse_rust_fn_permissive("pub fn zfn_real_ct(a: u64, b: u64) -> u64 { a ^ b }").unwrap();
    let fake_ct =
        parse_rust_fn_permissive("pub fn ct_eq(a: u64, b: u64) -> u64 { subtle::ct_eq(a, b) }")
            .unwrap();
    assert_ne!(
        is_crypto_or_ct_candidate(&real_ct),
        is_crypto_or_ct_candidate(&fake_ct),
        "real CT body vs HostEffect-only ct_eq wrapper must diverge"
    );
    assert_ne!(
        is_crypto_or_ct_candidate(&real_ct),
        is_crypto_or_ct_candidate(&memchr_orig),
        "real CT body vs memchr must diverge"
    );
}

#[test]
fn law2_closed_loop_hostile_rename_invariance_on_crate() {
    let base = std::env::temp_dir().join(format!("zero_v040_ct_rename_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let orig_dir = base.join("ed448_crypto_orig");
    let ren_dir = base.join("zpkg_opaque_renamed");

    let orig_lib = "\
        pub mod scalar_ct;\n\
        pub mod curve_arith;\n\
        pub fn helper_plain(x: u64) -> u64 { x.wrapping_add(5) }\n\
        pub fn ct_eq_wrapper(a: u64, b: u64) -> u64 { subtle::ConstantTimeEq::ct_eq(a, b) }\n";
    let orig_scalar = "\
        pub fn ed448_scalar_xor_mix(buf: &mut [u64], n: usize) {
            let mut i = 0usize;
            while i < n && i < buf.len() {
                buf[i] = (buf[i] ^ 0x55aa_55aa_55aa_55aau64) >> 5;
                i += 1usize;
            }
        }
        pub fn ed448_limb_reduce(limbs: &mut [u64], n: usize) {
            let mut i = 0usize;
            let mut c = 0u64;
            while i < n && i < limbs.len() {
                let v = limbs[i] + c;
                c = v >> 56;
                limbs[i] = v & 0x00ff_ffff_ffff_ffffu64;
                i += 1usize;
            }
        }\n";
    let orig_curve = "\
        pub fn ct_conditional_xor(a: u64, b: u64) -> u64 { a ^ b }\n";

    let ren_lib = "\
        pub mod zmod_a;\n\
        pub mod zmod_b;\n\
        pub fn zfn_plain(x: u64) -> u64 { x.wrapping_add(5) }\n\
        pub fn zfn_wrap(a: u64, b: u64) -> u64 { subtle::ConstantTimeEq::ct_eq(a, b) }\n";
    let ren_a = orig_scalar
        .replace("ed448_scalar_xor_mix", "zfn_k1")
        .replace("ed448_limb_reduce", "zfn_k2");
    let ren_b = orig_curve.replace("ct_conditional_xor", "zfn_k3");

    mk_crate(
        &orig_dir,
        "ed448_crypto_orig",
        &[
            ("src/lib.rs", orig_lib),
            ("src/scalar_ct.rs", orig_scalar),
            ("src/curve_arith.rs", orig_curve),
        ],
    );
    mk_crate(
        &ren_dir,
        "zpkg_opaque_renamed",
        &[
            ("src/lib.rs", ren_lib),
            ("src/zmod_a.rs", &ren_a),
            ("src/zmod_b.rs", &ren_b),
        ],
    );

    let r_orig = audit_crate_dir_closed_loop(&orig_dir, TargetCpu::Zen2).expect("orig audit");
    let r_ren = audit_crate_dir_closed_loop(&ren_dir, TargetCpu::Zen2).expect("renamed audit");
    let _ = fs::remove_dir_all(&base);

    assert!(r_orig.ct_auto_audited >= 3, "expected >=3 CT fns");
    assert_eq!(
        r_orig.ct_auto_audited, r_ren.ct_auto_audited,
        "hostile rename must preserve ct_auto_audited"
    );
    assert_eq!(r_orig.ct_auto_audit_pass, r_orig.ct_auto_audited);
    assert_eq!(r_ren.ct_auto_audit_pass, r_ren.ct_auto_audited);
    assert!(r_orig.ct_auto_audit_findings.is_empty());
    assert!(r_ren.ct_auto_audit_findings.is_empty());
}

#[test]
fn law3_nostd_memchr_vs_utf8_and_hex_encode_counterfactual() {
    let memchr = parse_rust_kernel(NOSTD_MEMCHR_U8_SRC).expect("memchr");
    let utf8 = parse_rust_kernel(NOSTD_UTF8_ASCII_SCAN_SRC).expect("utf8");
    let hex = parse_rust_kernel(NOSTD_HEX_ENCODE_SRC).expect("hex");
    assert!(!is_crypto_or_ct_candidate(&memchr));
    assert!(is_crypto_or_ct_candidate(&utf8));
    assert!(is_crypto_or_ct_candidate(&hex));
    assert_ne!(
        is_crypto_or_ct_candidate(&memchr),
        is_crypto_or_ct_candidate(&utf8)
    );

    let m = RvsdgModule {
        name: "nostd_ct_counterfactual".to_owned(),
        functions: vec![memchr, utf8, hex],
        entry: 0,
    };
    let rep = compile_module_scc_closed_loop(&m, None, TargetCpu::Zen2).expect("compile");
    assert_eq!(rep.ct_auto_audited, 2);
    assert_eq!(rep.ct_auto_audit_pass, 2);
    assert!(rep.ct_auto_audit_findings.is_empty());
}
