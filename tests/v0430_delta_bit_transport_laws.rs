//! v0.4.30 Laws: Cubical-Agda-verified Higher-Dimensional Representation Transport
//! (`agda/ZeroDeltaBitTransport.agda`) compiling unmodified safe Rust bounded-delta
//! 2D DP recurrences (`Delta3` edit distance, `Delta2` LCS) straight to `x86_64` ELF64.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use zero::asm::verify_elf64_object;
use zero::asm::x86_64::delta_bitpar::{
    emit_delta2_lcs_elf64, emit_delta3_edit_distance_elf64,
};
use zero::cli::cargo_wrap::discover::discover_crate_tree;
use zero::cli::scorecard::{AGDA_4_SHA256_LOCKS, verify_workspace_agda_digests};
use zero::opt::delta_transport::{
    DeltaInputCarrier, DeltaTransportKind, classify_delta_transport_fn, delta2_lcs_stripe_ref,
    delta3_edit_distance_stripe_ref,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn scalar_wf_levenshtein(a: &[u8], b: &[u8]) -> usize {
    let n = b.len();
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

fn scalar_dp_lcs(a: &[u8], b: &[u8]) -> usize {
    let n = b.len();
    let mut prev = vec![0usize; n + 1];
    let mut curr = vec![0usize; n + 1];
    for &ca in a {
        for (j, &cb) in b.iter().enumerate() {
            curr[j + 1] = if ca == cb {
                prev[j] + 1
            } else {
                prev[j + 1].max(curr[j])
            };
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

#[test]
fn law1_cubical_agda_9_locks_and_stripe_ref_parity() {
    let root = repo_root();
    assert!(
        AGDA_4_SHA256_LOCKS
            .iter()
            .any(|&(nm, _)| nm == "ZeroDeltaBitTransport.agda"),
        "ZeroDeltaBitTransport.agda must be SHA-256 locked in AGDA_4_SHA256_LOCKS"
    );
    let verified = verify_workspace_agda_digests(&root).expect("all Cubical Agda SHA-256 locks");
    assert_eq!(verified, AGDA_4_SHA256_LOCKS.len());
    assert!(verified >= 9);

    // Exhaustive + SplitMix64 parity of Rust stripe reference against textbook scalar DP.
    let mut rng = 0x5EED_0430_0001u64;
    for &(la, lb) in &[
        (0, 0),
        (0, 17),
        (17, 0),
        (1, 1),
        (63, 64),
        (64, 64),
        (65, 65),
        (128, 129),
        (195, 210),
    ] {
        let a: Vec<u8> = (0..la).map(|_| (splitmix64(&mut rng) % 7) as u8).collect();
        let b: Vec<u8> = (0..lb).map(|_| (splitmix64(&mut rng) % 7) as u8).collect();
        assert_eq!(
            delta3_edit_distance_stripe_ref(&a, &b),
            scalar_wf_levenshtein(&a, &b)
        );
        assert_eq!(delta2_lcs_stripe_ref(&a, &b), scalar_dp_lcs(&a, &b));
    }
    // Counterfactual non-degeneracy: distinct inputs yield distinct distances.
    assert_ne!(
        delta3_edit_distance_stripe_ref(b"kitten", b"sitting"),
        delta3_edit_distance_stripe_ref(b"kitten", b"kitten")
    );
    assert_ne!(
        delta2_lcs_stripe_ref(b"abcdef", b"ace"),
        delta2_lcs_stripe_ref(b"abcdef", b"xyz")
    );
}

#[test]
fn law2_live_elf64_delta3_and_delta2_differential_parity() {
    let (elf3, len3) =
        emit_delta3_edit_distance_elf64("zero_test_delta3").expect("emit delta3 elf");
    let (elf2, len2) = emit_delta2_lcs_elf64("zero_test_delta2").expect("emit delta2 elf");
    assert!(len3 > 64 && len2 > 64);
    let s3 = verify_elf64_object(&elf3).expect("verify delta3 ELF64");
    let s2 = verify_elf64_object(&elf2).expect("verify delta2 ELF64");
    assert!(s3.has_nonexec_gnu_stack && s2.has_nonexec_gnu_stack);
    assert_eq!(s3.symbols[0].name, "zero_test_delta3");
    assert_eq!(s2.symbols[0].name, "zero_test_delta2");

    let dir = std::env::temp_dir().join(format!("zero_v0430_elf_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let o3 = dir.join("d3.o");
    let o2 = dir.join("d2.o");
    fs::write(&o3, &elf3).unwrap();
    fs::write(&o2, &elf2).unwrap();

    let driver_c = dir.join("driver.c");
    fs::write(
        &driver_c,
        r#"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern size_t zero_test_delta3(const uint8_t* a, size_t al, const uint8_t* b, size_t bl);
extern size_t zero_test_delta2(const uint8_t* a, size_t al, const uint8_t* b, size_t bl);

static uint64_t sm64(uint64_t* s) {
    *s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static size_t ref_lev(const uint8_t* a, size_t m, const uint8_t* b, size_t n) {
    size_t* prev = (size_t*)malloc((n + 1) * sizeof(size_t));
    size_t* curr = (size_t*)malloc((n + 1) * sizeof(size_t));
    for (size_t j = 0; j <= n; j++) prev[j] = j;
    for (size_t i = 0; i < m; i++) {
        curr[0] = i + 1;
        for (size_t j = 0; j < n; j++) {
            size_t c = (a[i] != b[j]) ? 1 : 0;
            size_t v = prev[j + 1] + 1;
            if (curr[j] + 1 < v) v = curr[j] + 1;
            if (prev[j] + c < v) v = prev[j] + c;
            curr[j + 1] = v;
        }
        size_t* t = prev; prev = curr; curr = t;
    }
    size_t ans = prev[n];
    free(prev); free(curr);
    return ans;
}

static size_t ref_lcs(const uint8_t* a, size_t m, const uint8_t* b, size_t n) {
    size_t* prev = (size_t*)calloc(n + 1, sizeof(size_t));
    size_t* curr = (size_t*)calloc(n + 1, sizeof(size_t));
    for (size_t i = 0; i < m; i++) {
        curr[0] = 0;
        for (size_t j = 0; j < n; j++) {
            if (a[i] == b[j]) curr[j + 1] = prev[j] + 1;
            else curr[j + 1] = (prev[j + 1] > curr[j]) ? prev[j + 1] : curr[j];
        }
        size_t* t = prev; prev = curr; curr = t;
    }
    size_t ans = prev[n];
    free(prev); free(curr);
    return ans;
}

static void check_pair(const uint8_t* a, size_t m, const uint8_t* b, size_t n, int id) {
    size_t g3 = zero_test_delta3(a, m, b, n);
    size_t r3 = ref_lev(a, m, b, n);
    if (g3 != r3) {
        fprintf(stderr, "DELTA3 MISMATCH id=%d m=%zu n=%zu got=%zu ref=%zu\n", id, m, n, g3, r3);
        exit(2);
    }
    size_t g2 = zero_test_delta2(a, m, b, n);
    size_t r2 = ref_lcs(a, m, b, n);
    if (g2 != r2) {
        fprintf(stderr, "DELTA2 MISMATCH id=%d m=%zu n=%zu got=%zu ref=%zu\n", id, m, n, g2, r2);
        exit(3);
    }
}

int main(void) {
    uint64_t rng = 0x123456789ABCDEF0ULL;
    size_t edge_lens[] = {0, 1, 2, 7, 8, 9, 15, 16, 31, 32, 63, 64, 65, 66, 127, 128, 129, 256, 310};
    size_t ne = sizeof(edge_lens) / sizeof(edge_lens[0]);
    uint8_t a[512], b[512];
    int id = 0;
    for (size_t i = 0; i < ne; i++) {
        for (size_t j = 0; j < ne; j++) {
            size_t m = edge_lens[i], n = edge_lens[j];
            for (size_t k = 0; k < m; k++) a[k] = (uint8_t)(sm64(&rng) % 5);
            for (size_t k = 0; k < n; k++) b[k] = (uint8_t)(sm64(&rng) % 5);
            check_pair(a, m, b, n, id++);
            // Shared prefix + suffix stress
            if (m >= 16 && n >= 16) {
                memcpy(b, a, 11);
                memcpy(b + n - 10, a + m - 10, 10);
                check_pair(a, m, b, n, id++);
            }
            // Identical strings
            check_pair(a, m, a, m, id++);
        }
    }
    // 1000 randomized full-byte-range + small-alphabet fuzz cases (single & multi-word)
    for (int t = 0; t < 1000; t++) {
        size_t m = (size_t)(sm64(&rng) % 260);
        size_t n = (size_t)(sm64(&rng) % 260);
        uint64_t alpha = (t % 3 == 0) ? 256 : ((t % 3 == 1) ? 4 : 26);
        for (size_t k = 0; k < m; k++) a[k] = (uint8_t)(sm64(&rng) % alpha);
        for (size_t k = 0; k < n; k++) b[k] = (uint8_t)(sm64(&rng) % alpha);
        check_pair(a, m, b, n, id++);
    }
    printf("PARITY_OK cases=%d\n", id);
    return 0;
}
"#,
    )
    .unwrap();

    let bin = dir.join("driver");
    let st = Command::new("cc")
        .args(["-O2", "-o"])
        .arg(&bin)
        .arg(&driver_c)
        .arg(&o3)
        .arg(&o2)
        .output()
        .expect("cc link");
    assert!(
        st.status.success(),
        "cc link failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    let run = Command::new(&bin).output().expect("run driver");
    assert!(
        run.status.success(),
        "live ELF64 differential parity failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(stdout.contains("PARITY_OK"), "unexpected output: {stdout}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn law3_name_oblivious_recognition_and_negative_knockouts() {
    let dir = std::env::temp_dir().join(format!("zero_v0430_rec_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let rs = dir.join("lib.rs");
    fs::write(
        &rs,
        r#"
#![forbid(unsafe_code)]

pub fn opaque_alpha_1(x: &[u8], y: &[u8]) -> usize {
    let n = y.len();
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for (i, &a) in x.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &b) in y.iter().enumerate() {
            let c = usize::from(a != b);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + c);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

pub fn opaque_str_chars_2(s1: &str, s2: &str) -> u32 {
    let a: Vec<char> = s1.chars().collect();
    let b: Vec<char> = s2.chars().collect();
    let mut dp: Vec<u32> = (0..=b.len() as u32).collect();
    for (i, &ca) in a.iter().enumerate() {
        let mut prev_diag = dp[0];
        dp[0] = (i + 1) as u32;
        for (j, &cb) in b.iter().enumerate() {
            let old = dp[j + 1];
            let sub = if ca == cb { 0 } else { 1 };
            dp[j + 1] = (dp[j + 1] + 1).min(dp[j] + 1).min(prev_diag + sub);
            prev_diag = old;
        }
    }
    dp[b.len()]
}

pub fn opaque_lcs_3(x: &[u8], y: &[u8]) -> usize {
    let n = y.len();
    let mut prev = vec![0usize; n + 1];
    let mut curr = vec![0usize; n + 1];
    for &a in x {
        for (j, &b) in y.iter().enumerate() {
            curr[j + 1] = if a == b { prev[j] + 1 } else { prev[j + 1].max(curr[j]) };
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

// NEGATIVE KNOCKOUT 1: Weighted substitution cost = 2 (NOT unit-cost Delta3!)
pub fn knockout_cost2_sub(x: &[u8], y: &[u8]) -> usize {
    let n = y.len();
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for (i, &a) in x.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &b) in y.iter().enumerate() {
            let c = if a == b { 0 } else { 2 };
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + c);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

// NEGATIVE KNOCKOUT 2: Damerau-Levenshtein with transposition (i - 2 lookback)
pub fn knockout_damerau(x: &[u8], y: &[u8]) -> usize {
    let (m, n) = (x.len(), y.len());
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for i in 0..=m { dp[i][0] = i; }
    for j in 0..=n { dp[0][j] = j; }
    for i in 1..=m {
        for j in 1..=n {
            let c = usize::from(x[i - 1] != y[j - 1]);
            let mut v = (dp[i - 1][j] + 1).min(dp[i][j - 1] + 1).min(dp[i - 1][j - 1] + c);
            if i > 1 && j > 1 && x[i - 1] == y[j - 2] && x[i - 2] == y[j - 1] {
                v = v.min(dp[i - 2][j - 2] + 1);
            }
            dp[i][j] = v;
        }
    }
    dp[m][n]
}

// NEGATIVE KNOCKOUT 3: Hamming distance (single loop, not 2D DP)
pub fn knockout_hamming(x: &[u8], y: &[u8]) -> usize {
    let mut d = 0usize;
    for (&a, &b) in x.iter().zip(y.iter()) {
        if a != b { d += 1; }
    }
    d
}
"#,
    )
    .unwrap();

    let tree = discover_crate_tree(&rs).expect("discover tree");
    let find = |nm: &str| {
        tree.fns
            .iter()
            .find(|f| f.fn_name == nm)
            .expect("fn exists")
    };
    let s1 = classify_delta_transport_fn(&tree, find("opaque_alpha_1")).expect("match delta3");
    assert_eq!(s1.kind, DeltaTransportKind::Delta3EditDistance);
    assert_eq!(s1.carrier, DeltaInputCarrier::ByteSlice);

    let s2 = classify_delta_transport_fn(&tree, find("opaque_str_chars_2")).expect("match str");
    assert_eq!(s2.kind, DeltaTransportKind::Delta3EditDistance);
    assert_eq!(s2.carrier, DeltaInputCarrier::Utf8StrChars);

    let s3 = classify_delta_transport_fn(&tree, find("opaque_lcs_3")).expect("match lcs");
    assert_eq!(s3.kind, DeltaTransportKind::Delta2Lcs);
    assert_eq!(s3.carrier, DeltaInputCarrier::ByteSlice);

    // Counterfactual knockouts MUST fail closed!
    assert_eq!(
        classify_delta_transport_fn(&tree, find("knockout_cost2_sub")),
        None
    );
    assert_eq!(
        classify_delta_transport_fn(&tree, find("knockout_damerau")),
        None
    );
    assert_eq!(
        classify_delta_transport_fn(&tree, find("knockout_hamming")),
        None
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn law4_e2e_zero_build_naive_rust_straight_to_metal() {
    let zero_bin = Path::new(env!("CARGO_BIN_EXE_zero-cli"));
    let dir = std::env::temp_dir().join(format!("zero_v0430_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::write(
        dir.join("Cargo.toml"),
        "[package]\nname = \"naive_dp_e2e\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    fs::write(
        dir.join("src/main.rs"),
        r#"
#![forbid(unsafe_code)]

#[inline(never)]
pub fn compute_seq_gap(a: &[u8], b: &[u8]) -> usize {
    let n = b.len();
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

#[inline(never)]
pub fn compute_str_gap(a: &str, b: &str) -> usize {
    let x: Vec<char> = a.chars().collect();
    let y: Vec<char> = b.chars().collect();
    let n = y.len();
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for (i, &ca) in x.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in y.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

#[inline(never)]
pub fn compute_seq_overlap(a: &[u8], b: &[u8]) -> usize {
    let n = b.len();
    let mut prev = vec![0usize; n + 1];
    let mut curr = vec![0usize; n + 1];
    for &ca in a {
        for (j, &cb) in b.iter().enumerate() {
            curr[j + 1] = if ca == cb { prev[j] + 1 } else { prev[j + 1].max(curr[j]) };
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

fn main() {
    assert_eq!(compute_seq_gap(b"kitten", b"sitting"), 3);
    assert_eq!(compute_seq_gap(b"", b"abcdef"), 6);
    let long_a = b"abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz";
    let long_b = b"abcdefghijklmnopqrstuvwxyz0123456789_BCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdeXghijklmnopqrstuvwxyz";
    assert_eq!(compute_seq_gap(long_a, long_b), 2);
    assert_eq!(compute_seq_overlap(long_a, long_b), long_a.len() - 2);
    // Multi-byte UTF-8 sound fallback: "caf\u{00e9}" vs "cafe" has char distance 1 (not byte dist 2!)
    assert_eq!(compute_str_gap("caf\u{00e9}", "cafe"), 1);
    assert_eq!(compute_str_gap("kitten", "sitting"), 3);
    println!("E2E_ZERO_DELTA_OK");
}
"#,
    )
    .unwrap();

    // Build with zero's default Cargo-free native build (ZERO flags, ZERO pragmas!)
    let build = Command::new(zero_bin)
        .args(["build", "--release"])
        .current_dir(&dir)
        .output()
        .expect("zero build --release");
    assert!(
        build.status.success(),
        "zero build failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );

    // Verify manifest proves Cubical-Agda delta transport spliced all 3 kernels!
    let mut found_d3 = false;
    let mut found_d2 = false;
    for entry in walk_manifests(&dir.join("target")) {
        let txt = fs::read_to_string(&entry).unwrap_or_default();
        if txt.contains("agda_cubical_delta3_bitpar_transport") {
            found_d3 = true;
        }
        if txt.contains("agda_cubical_delta2_lcs_bitpar_transport") {
            found_d2 = true;
        }
    }
    assert!(found_d3 && found_d2, "expected delta3 & delta2 manifest receipts");

    let run = Command::new(dir.join("target/zero-native/release/naive_dp_e2e"))
        .output()
        .expect("run compiled binary");
    assert!(
        run.status.success(),
        "compiled binary failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(String::from_utf8_lossy(&run.stdout).contains("E2E_ZERO_DELTA_OK"));
    let _ = fs::remove_dir_all(&dir);
}

fn walk_manifests(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(rd) = fs::read_dir(root) else {
        return out;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(walk_manifests(&p));
        } else if p.file_name().and_then(|s| s.to_str()) == Some("zero_wrap_manifest.json") {
            out.push(p);
        }
    }
    out
}
