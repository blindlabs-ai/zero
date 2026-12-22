//! Integration tests for `v0.4.3` Ben L. Titzer Narrow-Waist `zero audit`
//! and `zero emit-archive` static archive co-compilation.

#![forbid(unsafe_code)]

#[path = "common/rng.rs"]
mod rng;

use rng::splitmix64;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use zero::cli::archive::{
    EmitArchiveConfig, emit_archive_bundle, verify_archive_against_manifest, verify_unix_ar_archive,
};
use zero::cli::offload_tier::{OffloadTier, audit_crate_offload};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "zero_v043_archive_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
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

const KERNEL_BUNDLE_SRC: &str = r#"
/// @zero
pub fn bls12_381_unpack_compressed_g1(bytes: &[u8; 48], out: &mut [u8; 48]) -> u8 {
    for k in 0..48usize {
        out[k] = bytes[k];
    }
    out[0] = out[0] & 31u8;
    (bytes[0] >> 5u8) & 7u8
}

/// @zero
pub fn dryoc_clamp_hash(hash: &mut [u8; 64], scalar: &mut [u8; 32]) {
    for k in 0..32usize {
        scalar[k] = hash[k];
    }
    for k in 0..64usize {
        hash[k] = 0u8;
    }
    scalar[0] = scalar[0] & 248u8;
    scalar[31] = (scalar[31] & 127u8) | 64u8;
}

/// @zero
/// @domain w: 0..=255, n: 0..=255, nw: 0..=255
pub fn zcc_paeth_pred8(w: &[i32; 8], n: &[i32; 8], nw: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        let d_n = n[k] - nw[k];
        let pa = d_n.max(-d_n);
        let d_w = w[k] - nw[k];
        let pb = d_w.max(-d_w);
        let d_c = d_w + d_n;
        let pc = d_c.max(-d_c);
        let m_ab = (pa - pb - 1) >> 31;
        let m_ac = (pa - pc - 1) >> 31;
        let m_bc = (pb - pc - 1) >> 31;
        let sel_w = m_ab & m_ac;
        let n_or_nw = nw[k] ^ ((n[k] ^ nw[k]) & m_bc);
        out[k] = n_or_nw ^ ((w[k] ^ n_or_nw) & sel_w);
    }
}

pub fn unannotated_host_fn(x: u64) -> u64 {
    println!("unannotated helper skipped when @zero is active: {x}");
    x
}
"#;

const RUSTC_DRIVER_TEMPLATE: &str = r#"
#[allow(dead_code)]
mod zero_wrapped {
    include!("zero_kernels.rs");
}

fn ref_bls12(bytes: &[u8; 48], out: &mut [u8; 48]) -> u8 {
    for k in 0..48usize {
        out[k] = bytes[k];
    }
    out[0] &= 31u8;
    (bytes[0] >> 5u8) & 7u8
}

fn ref_dryoc(hash: &mut [u8; 64], scalar: &mut [u8; 32]) {
    for k in 0..32usize {
        scalar[k] = hash[k];
    }
    for k in 0..64usize {
        hash[k] = 0u8;
    }
    scalar[0] &= 248u8;
    scalar[31] = (scalar[31] & 127u8) | 64u8;
}

fn ref_paeth(w: &[i32; 8], n: &[i32; 8], nw: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        let d_n = n[k] - nw[k];
        let pa = d_n.abs();
        let d_w = w[k] - nw[k];
        let pb = d_w.abs();
        let d_c = d_w + d_n;
        let pc = d_c.abs();
        let m_ab = (pa - pb - 1) >> 31;
        let m_ac = (pa - pc - 1) >> 31;
        let m_bc = (pb - pc - 1) >> 31;
        let sel_w = m_ab & m_ac;
        let n_or_nw = nw[k] ^ ((n[k] ^ nw[k]) & m_bc);
        out[k] = n_or_nw ^ ((w[k] ^ n_or_nw) & sel_w);
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn fill_bytes<const N: usize>(seed: &mut u64) -> [u8; N] {
    let mut buf = [0u8; N];
    for b in &mut buf {
        *b = (splitmix64(seed) & 0xFF) as u8;
    }
    buf
}

fn fill_i32_u8(seed: &mut u64) -> [i32; 8] {
    let mut buf = [0i32; 8];
    for v in &mut buf {
        *v = (splitmix64(seed) & 0xFF) as i32;
    }
    buf
}

fn main() {
    let mut s1 = 0x1234_5678_9ABC_DEF0u64;
    let mut s2 = 0xFEDC_BA98_7654_3210u64;

    let b1: [u8; 48] = fill_bytes(&mut s1);
    let b2: [u8; 48] = fill_bytes(&mut s2);
    let (mut zo1, mut ro1) = ([0u8; 48], [0u8; 48]);
    let (mut zo2, mut ro2) = ([0u8; 48], [0u8; 48]);
    let zf1 = zero_wrapped::bls12_381_unpack_compressed_g1(&b1, &mut zo1);
    let rf1 = ref_bls12(&b1, &mut ro1);
    let zf2 = zero_wrapped::bls12_381_unpack_compressed_g1(&b2, &mut zo2);
    let rf2 = ref_bls12(&b2, &mut ro2);
    assert_eq!((zf1, zo1), (rf1, ro1));
    assert_eq!((zf2, zo2), (rf2, ro2));
    assert_ne!(zo1, zo2);

    let h1: [u8; 64] = fill_bytes(&mut s1);
    let h2: [u8; 64] = fill_bytes(&mut s2);
    let (mut zh1, mut rh1) = (h1, h1);
    let (mut zh2, mut rh2) = (h2, h2);
    let (mut zs1, mut rs1) = ([0u8; 32], [0u8; 32]);
    let (mut zs2, mut rs2) = ([0u8; 32], [0u8; 32]);
    zero_wrapped::dryoc_clamp_hash(&mut zh1, &mut zs1);
    ref_dryoc(&mut rh1, &mut rs1);
    zero_wrapped::dryoc_clamp_hash(&mut zh2, &mut zs2);
    ref_dryoc(&mut rh2, &mut rs2);
    assert_eq!((zh1, zs1), (rh1, rs1));
    assert_eq!((zh2, zs2), (rh2, rs2));
    assert_ne!(zs1, zs2);

    let (w1, n1, nw1) = (fill_i32_u8(&mut s1), fill_i32_u8(&mut s1), fill_i32_u8(&mut s1));
    let (w2, n2, nw2) = (fill_i32_u8(&mut s2), fill_i32_u8(&mut s2), fill_i32_u8(&mut s2));
    let (mut zp1, mut rp1) = ([0i32; 8], [0i32; 8]);
    let (mut zp2, mut rp2) = ([0i32; 8], [0i32; 8]);
    zero_wrapped::zcc_paeth_pred8(&w1, &n1, &nw1, &mut zp1);
    ref_paeth(&w1, &n1, &nw1, &mut rp1);
    zero_wrapped::zcc_paeth_pred8(&w2, &n2, &nw2, &mut zp2);
    ref_paeth(&w2, &n2, &nw2, &mut rp2);
    assert_eq!(zp1, rp1);
    assert_eq!(zp2, rp2);
    assert_ne!(zp1, zp2);

    println!("PARITY_OK");
}
"#;

#[test]
fn law1_emit_archive_links_and_executes_with_real_rustc_parity() {
    let tmp = TempDir::new("law1");
    let src_path = tmp.path().join("kernels.rs");
    let out_dir = tmp.path().join("out");
    fs::write(&src_path, KERNEL_BUNDLE_SRC).expect("write kernels.rs");

    let cfg = EmitArchiveConfig {
        src: src_path,
        out_dir: out_dir.clone(),
        lib_name: "zero_kernels".to_owned(),
        verify_tv: true,
        cargo_directives: false,
        fn_filter: Vec::new(),
    };
    let res = emit_archive_bundle(&cfg).expect("emit_archive_bundle must succeed");
    assert_eq!(res.kernels.len(), 3);
    for k in &res.kernels {
        assert_eq!(k.byte_tv_domain, "z3_qf_bv_emitted_bytes_unsat");
    }

    let ar_bytes = fs::read(&res.archive_path).expect("read libzero_kernels.a");
    assert!(ar_bytes.starts_with(b"!<arch>\n"));
    let manifest_json = fs::read_to_string(&res.manifest_path).expect("read manifest");
    let verified = verify_archive_against_manifest(&ar_bytes, &manifest_json)
        .expect("archive and manifest verification must pass");
    assert_eq!(verified.members.len(), 3);

    let driver_rs = out_dir.join("driver.rs");
    let bin_avx2 = out_dir.join("driver_avx2");
    let bin_fallback = out_dir.join("driver_fallback");
    fs::write(&driver_rs, RUSTC_DRIVER_TEMPLATE).expect("write driver.rs");

    let rustc_out = Command::new("rustc")
        .arg("-O")
        .arg("-C")
        .arg("target-cpu=native")
        .arg("-L")
        .arg(format!("native={}", out_dir.display()))
        .arg("-l")
        .arg("static=zero_kernels")
        .arg(&driver_rs)
        .arg("-o")
        .arg(&bin_avx2)
        .output()
        .expect("invoke rustc with static archive");
    assert!(
        rustc_out.status.success(),
        "rustc link failed:\nstderr={}",
        String::from_utf8_lossy(&rustc_out.stderr)
    );
    assert!(
        rustc_out.stderr.is_empty(),
        "expected 0 linker/compiler warnings, got:\n{}",
        String::from_utf8_lossy(&rustc_out.stderr)
    );

    let exec_avx2 = Command::new(&bin_avx2)
        .output()
        .expect("run linked avx2 binary");
    assert!(
        exec_avx2.status.success(),
        "avx2 binary failed: {}",
        String::from_utf8_lossy(&exec_avx2.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&exec_avx2.stdout).trim(),
        "PARITY_OK"
    );

    let fb_compile = Command::new("rustc")
        .arg("-O")
        .arg(&driver_rs)
        .arg("-o")
        .arg(&bin_fallback)
        .output()
        .expect("compile fallback binary");
    assert!(
        fb_compile.status.success(),
        "fallback compile failed: {}",
        String::from_utf8_lossy(&fb_compile.stderr)
    );
    let exec_fb = Command::new(&bin_fallback)
        .output()
        .expect("run fallback binary");
    assert!(exec_fb.status.success());
    assert_eq!(String::from_utf8_lossy(&exec_fb.stdout).trim(), "PARITY_OK");
}

#[test]
fn law2_emit_archive_fail_closed_and_tamper_knockout() {
    let tmp = TempDir::new("law2");
    let src_path = tmp.path().join("kernels.rs");
    let out_dir = tmp.path().join("out");
    fs::write(&src_path, KERNEL_BUNDLE_SRC).expect("write kernels.rs");

    let cfg = EmitArchiveConfig {
        src: src_path,
        out_dir: out_dir.clone(),
        lib_name: "zero_kernels".to_owned(),
        verify_tv: false,
        cargo_directives: false,
        fn_filter: Vec::new(),
    };
    let res = emit_archive_bundle(&cfg).expect("emit_archive_bundle");
    let ar_bytes = fs::read(&res.archive_path).expect("read archive");
    let manifest_json = fs::read_to_string(&res.manifest_path).expect("read manifest");

    let summary = verify_unix_ar_archive(&ar_bytes).expect("valid ar archive");
    let first_obj_off = summary.members[0].header_offset + 60;

    // Flip 1 byte in embedded ELF64 magic/header -> structural ar/ELF check fails closed.
    let mut bad_hdr = ar_bytes.clone();
    bad_hdr[first_obj_off + 1] ^= 0x01;
    assert!(
        verify_unix_ar_archive(&bad_hdr).is_err(),
        "1-byte ELF header flip must fail verify_unix_ar_archive"
    );

    // Flip 1 byte inside embedded `.text` payload (offset +0x40) -> manifest check fails closed.
    let mut bad_text = ar_bytes;
    bad_text[first_obj_off + 0x41] ^= 0x01;
    assert!(
        verify_archive_against_manifest(&bad_text, &manifest_json).is_err(),
        "1-byte .text payload flip must fail verify_archive_against_manifest"
    );

    // Impure / unsupported Rust function must fail closed with zero emitted stubs.
    let impure_src = tmp.path().join("impure.rs");
    let impure_out = tmp.path().join("impure_out");
    fs::write(
        &impure_src,
        "/// @zero\npub fn bad_impure(x: u64) -> u64 { println!(\"{x}\"); x }\n",
    )
    .expect("write impure.rs");
    let impure_cfg = EmitArchiveConfig {
        src: impure_src,
        out_dir: impure_out.clone(),
        lib_name: "bad_stub".to_owned(),
        verify_tv: true,
        cargo_directives: false,
        fn_filter: Vec::new(),
    };
    assert!(
        emit_archive_bundle(&impure_cfg).is_err(),
        "impure kernel must fail closed"
    );
    assert!(
        !impure_out.join("libbad_stub.a").exists() && !impure_out.join("bad_stub.rs").exists(),
        "fail-closed emission must not write partial archive or wrapper stubs"
    );
}

#[test]
fn law3_zero_audit_cli_summary_and_json() {
    let tmp = TempDir::new("law3");
    let crate_dir = tmp.path().join("sample_crate");
    fs::create_dir_all(&crate_dir).expect("create sample crate dir");
    fs::write(
        crate_dir.join("lib.rs"),
        r#"
pub fn zcc_paeth_pred8(w: &[i32; 8], n: &[i32; 8], nw: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        let d_n = n[k] - nw[k];
        let pa = d_n.max(-d_n);
        let d_w = w[k] - nw[k];
        let pb = d_w.max(-d_w);
        let d_c = d_w + d_n;
        let pc = d_c.max(-d_c);
        let m_ab = (pa - pb - 1) >> 31;
        let m_ac = (pa - pc - 1) >> 31;
        let m_bc = (pb - pc - 1) >> 31;
        let sel_w = m_ab & m_ac;
        let n_or_nw = nw[k] ^ ((n[k] ^ nw[k]) & m_bc);
        out[k] = n_or_nw ^ ((w[k] ^ n_or_nw) & sel_w);
    }
}

pub fn flagged_div_by_zero(x: u64) -> u64 {
    if x == 0 {
        x / 0
    } else {
        flagged_div_by_zero(x - 1)
    }
}
"#,
    )
    .expect("write lib.rs");

    let zero_cli = env!("CARGO_BIN_EXE_zero-cli");
    let text_out = Command::new(zero_cli)
        .arg("audit")
        .arg(&crate_dir)
        .output()
        .expect("run zero audit text");
    assert!(
        text_out.status.success(),
        "zero audit failed: {}",
        String::from_utf8_lossy(&text_out.stderr)
    );
    let text = String::from_utf8_lossy(&text_out.stdout);
    assert!(
        text.contains("zero audit:"),
        "missing summary header: {text}"
    );
    assert!(text.contains("files=1 "), "expected files=1 in: {text}");
    assert!(
        text.contains("eligible_avx2_kernels=1 "),
        "expected eligible_avx2_kernels=1 in: {text}"
    );
    assert!(
        text.contains("discharged=1 "),
        "expected discharged=1 in: {text}"
    );
    assert!(text.contains("flagged=1 "), "expected flagged=1 in: {text}");

    let json_run1 = Command::new(zero_cli)
        .arg("audit")
        .arg(&crate_dir)
        .arg("--json")
        .output()
        .expect("run zero audit json 1");
    let json_run2 = Command::new(zero_cli)
        .arg("audit")
        .arg(&crate_dir)
        .arg("--json")
        .output()
        .expect("run zero audit json 2");
    assert!(json_run1.status.success() && json_run2.status.success());

    let j1 = String::from_utf8_lossy(&json_run1.stdout);
    let j2 = String::from_utf8_lossy(&json_run2.stdout);
    assert!(j1.trim_start().starts_with('{') && j1.trim_end().ends_with('}'));
    for needle in [
        "\"files\":1,",
        "\"total_fns\":2,",
        "\"eligible_avx2_kernels\":1,",
        "\"safety_discharged\":1,",
        "\"safety_flagged\":1,",
        "\"ct_alerts\":0,",
    ] {
        assert!(j1.contains(needle), "missing {needle} in run 1: {j1}");
        assert!(j2.contains(needle), "missing {needle} in run 2: {j2}");
    }

    // Verify `zero emit-archive --cargo-directives` via CLI binary as well.
    let cli_src = tmp.path().join("cli_kernels.rs");
    let cli_out = tmp.path().join("cli_out");
    fs::write(&cli_src, KERNEL_BUNDLE_SRC).expect("write cli_kernels.rs");
    let mut s = 42u64;
    let _ = splitmix64(&mut s);
    let emit_cmd = Command::new(zero_cli)
        .arg("emit-archive")
        .arg("--src")
        .arg(&cli_src)
        .arg("--out")
        .arg(&cli_out)
        .arg("--lib-name")
        .arg("cli_test_kernels")
        .arg("--tv")
        .arg("--cargo-directives")
        .output()
        .expect("run zero emit-archive");
    assert!(
        emit_cmd.status.success(),
        "zero emit-archive failed: {}",
        String::from_utf8_lossy(&emit_cmd.stderr)
    );
    let emit_stdout = String::from_utf8_lossy(&emit_cmd.stdout);
    assert!(emit_stdout.contains("cargo:rustc-link-search=native="));
    assert!(emit_stdout.contains("cargo:rustc-link-lib=static=cli_test_kernels"));
    assert!(cli_out.join("libcli_test_kernels.a").exists());
    assert!(cli_out.join("cli_test_kernels.rs").exists());
    assert!(cli_out.join("cli_test_kernels_manifest.json").exists());
}

const LAW4_MIXED_CRATE_SRC: &str = r#"
pub fn tiny_leaf_get(x: u64, y: u64) -> u64 {
    (x + y) ^ 3u64
}

pub fn zcc_paeth_pred8(w: &[i32; 8], n: &[i32; 8], nw: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        let d_n = n[k] - nw[k];
        let pa = d_n.max(-d_n);
        let d_w = w[k] - nw[k];
        let pb = d_w.max(-d_w);
        let d_c = d_w + d_n;
        let pc = d_c.max(-d_c);
        let m_ab = (pa - pb - 1) >> 31;
        let m_ac = (pa - pc - 1) >> 31;
        let m_bc = (pb - pc - 1) >> 31;
        let sel_w = m_ab & m_ac;
        let n_or_nw = nw[k] ^ ((n[k] ^ nw[k]) & m_bc);
        out[k] = n_or_nw ^ ((w[k] ^ n_or_nw) & sel_w);
    }
}

pub fn slice_xor_copy(src: &[u8], dst: &mut [u8], mask: u8) -> u64 {
    let mut i = 0usize;
    while i < src.len() && i < dst.len() {
        dst[i] = src[i] ^ mask;
        i += 1usize;
    }
    i as u64
}

pub fn impure_host_shell(x: u64) -> u64 {
    println!("host {x}");
    x
}

pub fn flagged_div_by_zero(x: u64) -> u64 {
    if x == 0 {
        x / 0
    } else {
        flagged_div_by_zero(x - 1)
    }
}
"#;

const LAW4_RUSTC_DRIVER: &str = r#"
#[allow(dead_code)]
mod zero_wrapped {
    include!("law4_kernels.rs");
}

fn ref_paeth(w: &[i32; 8], n: &[i32; 8], nw: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        let d_n = n[k] - nw[k];
        let pa = d_n.abs();
        let d_w = w[k] - nw[k];
        let pb = d_w.abs();
        let d_c = d_w + d_n;
        let pc = d_c.abs();
        let m_ab = (pa - pb - 1) >> 31;
        let m_ac = (pa - pc - 1) >> 31;
        let m_bc = (pb - pc - 1) >> 31;
        let sel_w = m_ab & m_ac;
        let n_or_nw = nw[k] ^ ((n[k] ^ nw[k]) & m_bc);
        out[k] = n_or_nw ^ ((w[k] ^ n_or_nw) & sel_w);
    }
}

fn ref_slice_xor_copy(src: &[u8], dst: &mut [u8], mask: u8) -> u64 {
    let n = src.len().min(dst.len());
    for i in 0..n {
        dst[i] = src[i] ^ mask;
    }
    n as u64
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn main() {
    let mut s1 = 0x2468_ACE0_1357_9BDFu64;
    let mut s2 = 0xFDB9_7531_0ECA_8642u64;

    let mut w1 = [0i32; 8];
    let mut n1 = [0i32; 8];
    let mut nw1 = [0i32; 8];
    let mut w2 = [0i32; 8];
    let mut n2 = [0i32; 8];
    let mut nw2 = [0i32; 8];
    for k in 0..8 {
        w1[k] = (splitmix64(&mut s1) & 0xFF) as i32;
        n1[k] = (splitmix64(&mut s1) & 0xFF) as i32;
        nw1[k] = (splitmix64(&mut s1) & 0xFF) as i32;
        w2[k] = (splitmix64(&mut s2) & 0xFF) as i32;
        n2[k] = (splitmix64(&mut s2) & 0xFF) as i32;
        nw2[k] = (splitmix64(&mut s2) & 0xFF) as i32;
    }
    let (mut zp1, mut rp1) = ([0i32; 8], [0i32; 8]);
    let (mut zp2, mut rp2) = ([0i32; 8], [0i32; 8]);
    zero_wrapped::zcc_paeth_pred8(&w1, &n1, &nw1, &mut zp1);
    ref_paeth(&w1, &n1, &nw1, &mut rp1);
    zero_wrapped::zcc_paeth_pred8(&w2, &n2, &nw2, &mut zp2);
    ref_paeth(&w2, &n2, &nw2, &mut rp2);
    assert_eq!(zp1, rp1);
    assert_eq!(zp2, rp2);
    assert_ne!(zp1, zp2);

    for len in [0usize, 1, 7, 31, 32, 33, 63, 64, 97] {
        let src1: Vec<u8> = (0..len).map(|_| (splitmix64(&mut s1) & 0xFF) as u8).collect();
        let src2: Vec<u8> = (0..len).map(|_| (splitmix64(&mut s2) & 0xFF) as u8).collect();
        let m1 = (splitmix64(&mut s1) & 0xFF) as u8;
        let m2 = (splitmix64(&mut s2) & 0xFF) as u8;
        let (mut zd1, mut rd1) = (vec![0u8; len], vec![0u8; len]);
        let (mut zd2, mut rd2) = (vec![0u8; len], vec![0u8; len]);
        let zn1 = zero_wrapped::slice_xor_copy(&src1, &mut zd1, m1);
        let rn1 = ref_slice_xor_copy(&src1, &mut rd1, m1);
        let zn2 = zero_wrapped::slice_xor_copy(&src2, &mut zd2, m2);
        let rn2 = ref_slice_xor_copy(&src2, &mut rd2, m2);
        assert_eq!((zn1, &zd1), (rn1, &rd1));
        assert_eq!((zn2, &zd2), (rn2, &rd2));
        if len >= 8 {
            assert_ne!(zd1, zd2);
        }
    }

    println!("PARITY_OK");
}
"#;

#[test]
fn law4_audit_ssot_matches_emit_archive_zero_false_positives() {
    let tmp = TempDir::new("law4");
    let crate_dir = tmp.path().join("mixed_crate");
    fs::create_dir_all(&crate_dir).expect("create mixed crate dir");
    let src_path = crate_dir.join("lib.rs");
    fs::write(&src_path, LAW4_MIXED_CRATE_SRC).expect("write mixed lib.rs");

    let summary = audit_crate_offload(&crate_dir).expect("audit_crate_offload must succeed");
    let tier_of = |name: &str| {
        summary
            .records
            .iter()
            .find(|r| r.fn_name == name || r.fn_name.ends_with(&format!("::{name}")))
            .unwrap_or_else(|| panic!("missing audit record for {name}: {:?}", summary.records))
            .tier
    };
    assert_eq!(tier_of("tiny_leaf_get"), OffloadTier::NativeElf);
    assert_ne!(
        tier_of("tiny_leaf_get"),
        OffloadTier::Avx2OffloadRecommended
    );
    assert_eq!(
        tier_of("zcc_paeth_pred8"),
        OffloadTier::Avx2OffloadRecommended
    );
    assert_eq!(tier_of("slice_xor_copy"), OffloadTier::NativeElf);
    assert_eq!(
        summary
            .records
            .iter()
            .find(|r| r.fn_name == "slice_xor_copy" || r.fn_name.ends_with("::slice_xor_copy"))
            .and_then(|r| r.assessment.as_ref())
            .map(|a| a.reason),
        Some("scalar_loop_no_avx2_pack")
    );
    assert_eq!(tier_of("impure_host_shell"), OffloadTier::HostShell);

    assert_ne!(summary.audited_safe, summary.avx2_offload_recommended);
    assert_eq!(summary.native_elf, 3);
    assert_eq!(summary.avx2_offload_recommended, 1);
    assert!(summary.host_shell >= 1);
    assert!(summary.safety_discharged >= 1);
    assert!(summary.safety_flagged >= 1);
    assert!(!summary.zipf_blockers.is_empty());

    let out_dir = tmp.path().join("out");
    let ok_cfg = EmitArchiveConfig {
        src: src_path.clone(),
        out_dir: out_dir.clone(),
        lib_name: "law4_kernels".to_owned(),
        verify_tv: false,
        cargo_directives: false,
        fn_filter: vec!["zcc_paeth_pred8".into(), "slice_xor_copy".into()],
    };
    let ok_res = emit_archive_bundle(&ok_cfg).expect("emit_archive_bundle on pure kernels");
    assert_eq!(ok_res.kernels.len(), 2);
    let emitted_tier = |name: &str| {
        ok_res
            .kernels
            .iter()
            .find(|k| k.fn_name == name)
            .unwrap_or_else(|| panic!("missing emitted kernel {name}"))
            .offload_tier
            .as_str()
    };
    assert_eq!(emitted_tier("zcc_paeth_pred8"), "avx2_offload_recommended");
    assert_eq!(emitted_tier("slice_xor_copy"), "native_elf");
    let ar_bytes = fs::read(&ok_res.archive_path).expect("read archive");
    let manifest_json = fs::read_to_string(&ok_res.manifest_path).expect("read manifest");
    let verified =
        verify_archive_against_manifest(&ar_bytes, &manifest_json).expect("verify manifest");
    assert_eq!(verified.members.len(), 2);

    let driver_rs = out_dir.join("driver.rs");
    let bin_avx2 = out_dir.join("driver_avx2");
    let bin_fb = out_dir.join("driver_fb");
    fs::write(&driver_rs, LAW4_RUSTC_DRIVER).expect("write law4 driver");

    let link_avx2 = Command::new("rustc")
        .arg("-O")
        .arg("-C")
        .arg("target-cpu=native")
        .arg("-L")
        .arg(format!("native={}", out_dir.display()))
        .arg("-l")
        .arg("static=law4_kernels")
        .arg(&driver_rs)
        .arg("-o")
        .arg(&bin_avx2)
        .output()
        .expect("invoke rustc for law4");
    assert!(
        link_avx2.status.success(),
        "law4 rustc link failed:\n{}",
        String::from_utf8_lossy(&link_avx2.stderr)
    );
    assert!(
        link_avx2.stderr.is_empty(),
        "law4 rustc warnings:\n{}",
        String::from_utf8_lossy(&link_avx2.stderr)
    );
    let exec_avx2 = Command::new(&bin_avx2).output().expect("run law4 avx2");
    assert!(
        exec_avx2.status.success(),
        "law4 avx2 failed: {}",
        String::from_utf8_lossy(&exec_avx2.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&exec_avx2.stdout).trim(),
        "PARITY_OK"
    );

    let link_fb = Command::new("rustc")
        .arg("-O")
        .arg(&driver_rs)
        .arg("-o")
        .arg(&bin_fb)
        .output()
        .expect("compile law4 fallback");
    assert!(link_fb.status.success());
    let exec_fb = Command::new(&bin_fb).output().expect("run law4 fallback");
    assert!(exec_fb.status.success());
    assert_eq!(String::from_utf8_lossy(&exec_fb.stdout).trim(), "PARITY_OK");

    for bad_fn in ["impure_host_shell", "flagged_div_by_zero"] {
        let bad_out = tmp.path().join(format!("bad_{bad_fn}"));
        let bad_cfg = EmitArchiveConfig {
            src: src_path.clone(),
            out_dir: bad_out.clone(),
            lib_name: format!("bad_{bad_fn}"),
            verify_tv: false,
            cargo_directives: false,
            fn_filter: vec![bad_fn.to_owned()],
        };
        assert!(
            emit_archive_bundle(&bad_cfg).is_err(),
            "{bad_fn} must fail closed in emit-archive"
        );
        assert!(!bad_out.join(format!("libbad_{bad_fn}.a")).exists());
    }

    let zero_cli = env!("CARGO_BIN_EXE_zero-cli");
    let text_out = Command::new(zero_cli)
        .arg("audit")
        .arg(&crate_dir)
        .output()
        .expect("run zero audit text");
    assert!(text_out.status.success());
    let text = String::from_utf8_lossy(&text_out.stdout);
    for needle in [
        "audited_safe=",
        "native_elf=3 ",
        "avx2_offload_recommended=1 ",
        "host_shell=",
        "discharged=",
        "flagged=",
        "ct: audited=",
        "passed=",
        "blocked=",
        "zipf_blockers:",
    ] {
        assert!(text.contains(needle), "missing `{needle}` in:\n{text}");
    }

    let json_out = Command::new(zero_cli)
        .arg("audit")
        .arg(&crate_dir)
        .arg("--json")
        .output()
        .expect("run zero audit json");
    assert!(json_out.status.success());
    let json = String::from_utf8_lossy(&json_out.stdout);
    for needle in [
        "\"audited_safe\":",
        "\"native_elf\":3,",
        "\"avx2_offload_recommended\":1,",
        "\"host_shell\":",
        "\"safety_discharged\":",
        "\"safety_flagged\":",
        "\"ct_audited\":",
        "\"ct_passed\":",
        "\"ct_blocked\":",
        "\"zipf_blockers\":[",
    ] {
        assert!(json.contains(needle), "missing `{needle}` in:\n{json}");
    }
}
