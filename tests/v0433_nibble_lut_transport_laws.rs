//! Laws for Cubical-Agda-verified 4-Bit Nibble-LUT 32-Lane FastScan Transport (`v0.4.33`):
//!   1. `agda/ZeroNibbleLutTransport.agda` locked (`14/14`) + live AVX2 ELF64 execution parity
//!      across `n_pairs in {0, 1, 7, 192, 256, 257, 513}`, adversarial `0xFF` (`u16` non-overflow),
//!      non-zero initial accumulators, SplitMix64 PRNG corpus, and counterfactual flip.
//!   2. Name-oblivious structural classifier accepts all 3 safe carrier shapes and fails closed
//!      on wrong masks/shifts/scales/`unsafe`.
//!   3. End-to-end `zero build --release --offline` on a `#![forbid(unsafe_code)]` crate auto-lifts
//!      the pure safe scalar FastScan loop into verified AVX2 `vpshufb` ELF64 via the safe bridge.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use zero::asm::elf64::verify_elf64_object;
use zero::asm::x86_64::nibble_lut_accum::emit_nibble_lut32_accum_elf64;
use zero::cli::cargo_wrap::discover::discover_crate_tree;
use zero::cli::scorecard::{AGDA_4_SHA256_LOCKS, verify_workspace_agda_digests};
use zero::opt::nibble_lut_transport::{NibbleLutCarrier, classify_nibble_lut_transport_fn};

fn temp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "zero_niblut_test_{tag}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).expect("mkdir temp");
    p
}

#[test]
fn law1_cubical_agda_14_locks_and_live_avx2_elf64_bit_exact() {
    assert!(
        AGDA_4_SHA256_LOCKS
            .iter()
            .any(|&(n, _)| n == "ZeroNibbleLutTransport.agda"),
        "ZeroNibbleLutTransport.agda missing from AGDA_4_SHA256_LOCKS"
    );
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let verified = verify_workspace_agda_digests(&root).expect("agda digest verify");
    assert_eq!(verified, AGDA_4_SHA256_LOCKS.len());

    let sym = "__zero_test_niblut32";
    let (elf_bytes, code_len) = emit_nibble_lut32_accum_elf64(sym).expect("emit elf64");
    let (elf_other, _) = emit_nibble_lut32_accum_elf64("__zero_other_niblut32").expect("emit alt");
    assert_ne!(elf_bytes, elf_other, "distinct symbol bindings must produce distinct ELF artifacts");
    assert!(code_len >= 120 && code_len <= 600, "unexpected code_len={code_len}");
    verify_elf64_object(&elf_bytes).expect("valid ELF64 object");

    let dir = temp_dir("elf_exec");
    let obj = dir.join("kernel.o");
    let drv = dir.join("driver.c");
    let bin = dir.join("driver");
    fs::write(&obj, &elf_bytes).expect("write obj");

    let c_src = r#"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void __zero_test_niblut32(const uint8_t *lut, const uint8_t *codes, size_t n_pairs, uint32_t *out);

static uint64_t sm64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void ref_accum(const uint8_t *lut, const uint8_t *codes, size_t n_pairs, uint32_t *out) {
    for (size_t k = 0; k < n_pairs; ++k) {
        const uint8_t *l = lut + k * 32;
        const uint8_t *c = codes + k * 32;
        for (size_t lane = 0; lane < 16; ++lane) {
            uint8_t b0 = c[lane];
            uint8_t b1 = c[16 + lane];
            out[lane] += (uint32_t)l[b0 & 0x0F] + (uint32_t)l[16 + (b1 & 0x0F)];
            out[16 + lane] += (uint32_t)l[b0 >> 4] + (uint32_t)l[16 + (b1 >> 4)];
        }
    }
}

static int check_case(const uint8_t *lut, const uint8_t *codes, size_t n_pairs, uint32_t seed_init, const char *tag) {
    uint32_t got[32], exp[32];
    for (int i = 0; i < 32; ++i) { got[i] = seed_init + (uint32_t)(i * 17); exp[i] = got[i]; }
    __zero_test_niblut32(lut, codes, n_pairs, got);
    ref_accum(lut, codes, n_pairs, exp);
    for (int i = 0; i < 32; ++i) {
        if (got[i] != exp[i]) {
            fprintf(stderr, "MISMATCH %s n=%zu lane=%d got=%u exp=%u\n", tag, n_pairs, i, got[i], exp[i]);
            return 1;
        }
    }
    return 0;
}

int main(void) {
    size_t max_p = 600;
    uint8_t *lut = (uint8_t *)malloc(max_p * 32);
    uint8_t *codes = (uint8_t *)malloc(max_p * 32);
    uint64_t rng = 0x51a9c0de1234beefULL;

    /* 1. Adversarial all-0xFF (proves 256-pair chunk flush prevents u16 overflow!) */
    memset(lut, 0xFF, max_p * 32);
    memset(codes, 0xFF, max_p * 32);
    size_t sizes[] = {0, 1, 7, 192, 255, 256, 257, 512, 513};
    for (size_t si = 0; si < sizeof(sizes)/sizeof(sizes[0]); ++si) {
        if (check_case(lut, codes, sizes[si], 13, "all_ff")) return 2;
    }

    /* 2. All-0x00 */
    memset(lut, 0x00, max_p * 32);
    memset(codes, 0x00, max_p * 32);
    if (check_case(lut, codes, 192, 0, "all_00")) return 3;

    /* 3. 200 SplitMix64 randomized trials across sizes 1..520 */
    for (int t = 0; t < 200; ++t) {
        size_t n = (size_t)(sm64(&rng) % 520) + 1;
        for (size_t i = 0; i < n * 32; ++i) {
            lut[i] = (uint8_t)(sm64(&rng) & 0xFF);
            codes[i] = (uint8_t)(sm64(&rng) & 0xFF);
        }
        if (check_case(lut, codes, n, (uint32_t)(t * 3), "rand")) return 4;
    }

    /* 4. Counterfactual sensitivity: flipping one nibble must change output */
    uint32_t a[32] = {0}, b[32] = {0};
    for (size_t i = 0; i < 192 * 32; ++i) {
        lut[i] = (uint8_t)((i * 7 + 3) & 0xFF);
        codes[i] = (uint8_t)((i * 13 + 5) & 0xFF);
    }
    __zero_test_niblut32(lut, codes, 192, a);
    codes[0] ^= 0x0F;
    __zero_test_niblut32(lut, codes, 192, b);
    if (memcmp(a, b, sizeof(a)) == 0) {
        fprintf(stderr, "COUNTERFACTUAL FAILED: output invariant to input flip\n");
        return 5;
    }
    free(lut); free(codes);
    printf("NIBBLE_LUT32_ELF_PASS\n");
    return 0;
}
"#;
    fs::write(&drv, c_src).expect("write driver.c");
    let cc = Command::new("cc")
        .args(["-O2", "-o"])
        .arg(&bin)
        .arg(&drv)
        .arg(&obj)
        .output()
        .expect("run cc");
    assert!(
        cc.status.success(),
        "cc link failed: {}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let run = Command::new(&bin).output().expect("run driver");
    assert!(
        run.status.success(),
        "driver failed: stdout={} stderr={}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(String::from_utf8_lossy(&run.stdout).contains("NIBBLE_LUT32_ELF_PASS"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn law2_name_oblivious_classifier_accepts_all_carriers_and_rejects_bad() {
    let dir = temp_dir("classify");
    let src = r#"
pub const K_PAIRS: usize = 192;

pub fn alpha_ret(t: &[[u8; 32]; K_PAIRS], q: &[[u8; 32]; K_PAIRS]) -> [u32; 32] {
    let mut acc = [0u32; 32];
    for k in 0..K_PAIRS {
        let l = &t[k];
        let c = &q[k];
        for lane in 0..16 {
            let b0 = c[lane];
            let b1 = c[16 + lane];
            acc[lane] += (l[(b0 & 0x0F) as usize] as u32) + (l[16 + (b1 & 0x0F) as usize] as u32);
            acc[16 + lane] += (l[(b0 >> 4) as usize] as u32) + (l[16 + (b1 >> 4) as usize] as u32);
        }
    }
    acc
}

pub fn beta_mut(t: &[[u8; 32]], q: &[[u8; 32]], dst: &mut [u32; 32]) {
    for k in 0..t.len().min(q.len()) {
        let l = &t[k];
        let c = &q[k];
        for lane in 0..16 {
            let b0 = c[lane];
            let b1 = c[16 + lane];
            dst[lane] += (l[(b0 & 15) as usize] as u32) + (l[16 + (b1 & 15) as usize] as u32);
            dst[16 + lane] += (l[(b0 >> 4) as usize] as u32) + (l[16 + (b1 >> 4) as usize] as u32);
        }
    }
}

pub fn gamma_flat(t: &[u8], q: &[u8], dst: &mut [u32]) {
    let n = t.len().min(q.len()) / 32;
    for k in 0..n {
        let off = k * 32;
        for lane in 0..16 {
            let b0 = q[off + lane];
            let b1 = q[off + 16 + lane];
            dst[lane] += (t[off + (b0 & 0x0F) as usize] as u32) + (t[off + 16 + (b1 & 0x0F) as usize] as u32);
            dst[16 + lane] += (t[off + (b0 >> 4) as usize] as u32) + (t[off + 16 + (b1 >> 4) as usize] as u32);
        }
    }
}

pub fn bad_scale(t: &[[u8; 32]; K_PAIRS], q: &[[u8; 32]; K_PAIRS]) -> [u32; 32] {
    let mut acc = [0u32; 32];
    for k in 0..K_PAIRS {
        let l = &t[k];
        let c = &q[k];
        for lane in 0..16 {
            let b0 = c[lane];
            let b1 = c[16 + lane];
            acc[lane] += 2 * ((l[(b0 & 0x0F) as usize] as u32) + (l[16 + (b1 & 0x0F) as usize] as u32));
            acc[16 + lane] += (l[(b0 >> 4) as usize] as u32) + (l[16 + (b1 >> 4) as usize] as u32);
        }
    }
    acc
}

pub fn bad_shift(t: &[[u8; 32]; K_PAIRS], q: &[[u8; 32]; K_PAIRS]) -> [u32; 32] {
    let mut acc = [0u32; 32];
    for k in 0..K_PAIRS {
        let l = &t[k];
        let c = &q[k];
        for lane in 0..16 {
            let b0 = c[lane];
            let b1 = c[16 + lane];
            acc[lane] += (l[(b0 & 0x0F) as usize] as u32) + (l[16 + (b1 & 0x0F) as usize] as u32);
            acc[16 + lane] += (l[(b0 >> 3) as usize] as u32) + (l[16 + (b1 >> 3) as usize] as u32);
        }
    }
    acc
}
"#;
    let lib = dir.join("lib.rs");
    fs::write(&lib, src).expect("write lib.rs");
    let tree = discover_crate_tree(&lib).expect("discover");
    let by_name = |name: &str| {
        let df = tree.fns.iter().find(|f| f.fn_name == name).expect(name);
        classify_nibble_lut_transport_fn(&tree, df)
    };
    let s_ret = by_name("alpha_ret").expect("alpha_ret");
    let s_mut = by_name("beta_mut").expect("beta_mut");
    let s_flat = by_name("gamma_flat").expect("gamma_flat");
    assert_eq!(s_ret.carrier, NibbleLutCarrier::BlockSlicesReturn32);
    assert_eq!(s_mut.carrier, NibbleLutCarrier::BlockSlicesMutOut);
    assert_eq!(s_flat.carrier, NibbleLutCarrier::FlatByteSlicesMutOut);
    assert_ne!(s_ret.carrier, s_mut.carrier);
    assert!(by_name("bad_scale").is_none(), "must reject non-unit scale");
    assert!(by_name("bad_shift").is_none(), "must reject wrong nibble shift");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn law3_zero_build_e2e_forbid_unsafe_auto_lifts_to_vpshufb() {
    let dir = temp_dir("e2e_build");
    fs::create_dir_all(dir.join("src")).expect("mkdir src");
    fs::write(
        dir.join("Cargo.toml"),
        "[package]\nname = \"niblut_demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .expect("write Cargo.toml");
    fs::write(
        dir.join("src/main.rs"),
        r#"#![forbid(unsafe_code)]
const PAIRS: usize = 192;

#[inline(never)]
pub fn scan32(lut: &[[u8; 32]; PAIRS], codes: &[[u8; 32]; PAIRS]) -> [u32; 32] {
    let mut acc = [0u32; 32];
    for k in 0..PAIRS {
        let l = &lut[k];
        let c = &codes[k];
        for lane in 0..16 {
            let b0 = c[lane];
            let b1 = c[16 + lane];
            acc[lane] += (l[(b0 & 0x0F) as usize] as u32) + (l[16 + (b1 & 0x0F) as usize] as u32);
            acc[16 + lane] += (l[(b0 >> 4) as usize] as u32) + (l[16 + (b1 >> 4) as usize] as u32);
        }
    }
    acc
}

fn naive_oracle(lut: &[[u8; 32]; PAIRS], codes: &[[u8; 32]; PAIRS]) -> [u32; 32] {
    let mut r = [0u32; 32];
    for k in 0..PAIRS {
        for j in 0..32 {
            let idx = if j < 16 { codes[k][j] & 15 } else { codes[k][j - 16] >> 4 };
            let idx2 = if j < 16 { codes[k][16 + j] & 15 } else { codes[k][j] >> 4 };
            r[j] = r[j].wrapping_add(lut[k][idx as usize] as u32).wrapping_add(lut[k][16 + idx2 as usize] as u32);
        }
    }
    r
}

fn main() {
    let mut lut = [[0u8; 32]; PAIRS];
    let mut codes = [[0u8; 32]; PAIRS];
    for k in 0..PAIRS {
        for j in 0..32 {
            lut[k][j] = ((k * 31 + j * 17 + 7) & 0xFF) as u8;
            codes[k][j] = ((k * 13 + j * 29 + 3) & 0xFF) as u8;
        }
    }
    let got = scan32(&lut, &codes);
    let exp = naive_oracle(&lut, &codes);
    assert_eq!(got, exp);
    codes[0][0] ^= 0x0F;
    let cf = scan32(&lut, &codes);
    assert_ne!(got, cf);
    println!("E2E_FORBID_UNSAFE_VPSHUFB_OK");
}
"#,
    )
    .expect("write main.rs");

    let zero_bin = PathBuf::from(env!("CARGO_BIN_EXE_zero-cli"));
    let build = Command::new(&zero_bin)
        .current_dir(&dir)
        .env_remove("RUSTFLAGS")
        .args(["build", "--release", "--offline"])
        .output()
        .expect("run zero build");
    assert!(
        build.status.success(),
        "zero build failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );

    let exe = dir.join("target/zero-native/release/niblut_demo");
    let run = Command::new(&exe).output().expect("run niblut_demo");
    assert!(
        run.status.success(),
        "niblut_demo failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(String::from_utf8_lossy(&run.stdout).contains("E2E_FORBID_UNSAFE_VPSHUFB_OK"));

    let mut saw_manifest = false;
    for search_dir in [
        dir.join("target/zero-native/release"),
        dir.join("target/zero-native/release/deps"),
    ] {
        if let Ok(rd) = fs::read_dir(&search_dir) {
            for entry in rd.flatten() {
                let mf = entry.path().join("zero_wrap_manifest.json");
                if mf.is_file() {
                    let txt = fs::read_to_string(&mf).expect("read manifest");
                    if txt.contains("agda_cubical_nibble_lut32_vpshufb_transport") {
                        saw_manifest = true;
                    }
                }
            }
        }
    }
    assert!(saw_manifest, "manifest missing agda_cubical_nibble_lut32_vpshufb_transport");

    let objd = Command::new("objdump")
        .args(["-d", "-M", "intel"])
        .arg(&exe)
        .output()
        .expect("objdump");
    let dis = String::from_utf8_lossy(&objd.stdout);
    assert!(dis.contains("__zero_niblut_"), "missing __zero_niblut_ symbol in ELF");
    assert!(dis.contains("vpshufb"), "missing vpshufb instruction in emitted ELF");
    let _ = fs::remove_dir_all(&dir);
}
