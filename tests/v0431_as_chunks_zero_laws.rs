//! v0.4.31 Laws: `slice::as_chunks::<N>()` zero-byte scan transport
//! (`agda/ZeroSliceChunksTransport.agda`) + 64B dual-pipe AVX2 `vpor` scan
//! + static `< 64 B` fixed-buffer bridge-tax skip.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use zero::cli::offload_tier::{OffloadTier, compile_and_classify_native_elf};
use zero::cli::verify_x86_bundle_bytes;
use zero::fe::compile_source_via_rustc_mir_permissive;
use zero::tv::smt2::TvVerdict;

const AS_CHUNKS_SRC: &str = r#"
pub fn soma_sparse_is_all_zero(bytes: &[u8]) -> bool {
    let (chunks, remainder) = bytes.as_chunks::<8>();
    chunks.iter().all(|&word| u64::from_ne_bytes(word) == 0)
        && remainder.iter().all(|&byte| byte == 0)
}

pub fn soma_seal_is_zero_fold(bytes: &[u8]) -> bool {
    let (words, tail) = bytes.as_chunks::<8>();
    words
        .iter()
        .fold(0_u64, |acc, word| acc | u64::from_ne_bytes(*word))
        == 0
        && tail.iter().fold(0_u8, |acc, byte| acc | byte) == 0
}

pub fn chunks4_le_is_zero(bytes: &[u8]) -> bool {
    let (chunks, rem) = bytes.as_chunks::<4>();
    chunks.iter().all(|&w| u32::from_le_bytes(w) == 0)
        && rem.iter().all(|&b| b == 0)
}

pub fn fixed_digest_16_is_zero(bytes: &[u8; 16]) -> bool {
    bytes.iter().all(|&b| b == 0)
}
"#;

#[test]
fn law_as_chunks_zero_scan_lowers_compiles_and_proves_z3_tv() {
    let module = compile_source_via_rustc_mir_permissive("as_chunks_zero_laws", AS_CHUNKS_SRC)
        .expect("MIR lowering of slice::as_chunks::<N>() zero-scans must succeed");

    let mut checked = 0usize;
    for target_name in [
        "soma_sparse_is_all_zero",
        "soma_seal_is_zero_fold",
        "chunks4_le_is_zero",
    ] {
        let f = module
            .functions
            .iter()
            .find(|f| f.name == target_name)
            .unwrap_or_else(|| panic!("missing function {target_name}"));
        let (mut bundle, _, assess) = compile_and_classify_native_elf(f)
            .unwrap_or_else(|e| panic!("compile {target_name} failed: {e}"));
        assert_eq!(
            assess.tier,
            OffloadTier::Avx2OffloadRecommended,
            "{target_name} must classify as Avx2OffloadRecommended (got {assess:?})"
        );
        let rep = verify_x86_bundle_bytes(&mut bundle, 15_000)
            .unwrap_or_else(|e| panic!("Z3 byte TV failed for {target_name}: {e}"));
        assert!(
            matches!(rep.verdict, TvVerdict::ProvenEquivalent),
            "{target_name} Z3 TV verdict must be ProvenEquivalent, got {:?}",
            rep.verdict
        );
        checked += 1;
    }
    assert_eq!(checked, 3);

    let f16 = module
        .functions
        .iter()
        .find(|f| f.name == "fixed_digest_16_is_zero")
        .expect("missing fixed_digest_16_is_zero");
    let (_, _, a16) = compile_and_classify_native_elf(f16).expect("compile f16");
    assert_eq!(a16.tier, OffloadTier::NativeElf);
    assert_ne!(a16.tier, OffloadTier::Avx2OffloadRecommended);
}

#[test]
fn law_as_chunks_64b_avx2_live_exec_exhaustive_parity_and_knockout() {
    let dir = std::env::temp_dir().join(format!("zero_v0431_exec_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("src")).expect("mkdir");
    fs::write(
        dir.join("Cargo.toml"),
        "[package]\nname = \"v0431_probe\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .expect("Cargo.toml");
    fs::write(
        dir.join("src/main.rs"),
        r#"
#[inline(never)]
pub fn is_all_zero_u64(bytes: &[u8]) -> bool {
    let (chunks, remainder) = bytes.as_chunks::<8>();
    chunks.iter().all(|&word| u64::from_ne_bytes(word) == 0)
        && remainder.iter().all(|&byte| byte == 0)
}

#[inline(never)]
pub fn is_zero_fold(bytes: &[u8]) -> bool {
    let (words, tail) = bytes.as_chunks::<8>();
    words.iter().fold(0_u64, |acc, word| acc | u64::from_ne_bytes(*word)) == 0
        && tail.iter().fold(0_u8, |acc, byte| acc | byte) == 0
}

fn main() {
    for len in [0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 191, 192, 193, 255, 256, 257] {
        let mut buf = vec![0u8; len];
        assert!(is_all_zero_u64(&buf), "zero failed at len={len}");
        assert!(is_zero_fold(&buf), "fold zero failed at len={len}");
        for pos in 0..len {
            buf[pos] = 0x01;
            assert!(!is_all_zero_u64(&buf), "sentinel failed at len={len} pos={pos}");
            assert!(!is_zero_fold(&buf), "fold sentinel failed at len={len} pos={pos}");
            assert_ne!(is_all_zero_u64(&buf), true);
            buf[pos] = 0;
        }
    }
    println!("V0431_PARITY_OK");
}
"#,
    )
    .expect("main.rs");

    let bin = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/release/zero-cli");
    if !bin.exists() {
        let _ = fs::remove_dir_all(&dir);
        return;
    }
    let out = Command::new(&bin)
        .args(["cargo", "run", "--release", "--manifest-path"])
        .arg(dir.join("Cargo.toml"))
        .env("RUSTUP_TOOLCHAIN", "1.98.0")
        .output()
        .expect("run zero-cli cargo");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let _ = fs::remove_dir_all(&dir);
    assert!(
        out.status.success() && stdout.contains("V0431_PARITY_OK"),
        "live exec failed:\nstdout={stdout}\nstderr={stderr}"
    );
}
