#![forbid(unsafe_code)]

//! Gate `v0.4.13` W13_B: Platonic zero-`build.rs` drop-in `RUSTC_WRAPPER` + `zero cargo`
//! Kill-Switches (`KS-1`..`KS-4`), strictly hermetic with zero external bench paths.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

use zero::ir::util::sha256_hex;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            env::temp_dir().join(format!("zero_v0413_w13b_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn zero_cli_bin() -> PathBuf {
    if let Some(p) = env::var_os("ZERO_CLI_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    if let Some(p) = option_env!("CARGO_BIN_EXE_zero-cli") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    let exe = env::current_exe().expect("current_exe");
    let deps_dir = exe.parent().expect("deps dir");
    let prof_dir = deps_dir.parent().expect("profile dir");
    let same_prof = prof_dir.join("zero-cli");
    if same_prof.is_file() {
        return same_prof;
    }
    let target_root = prof_dir.parent().expect("target dir");
    let rel = target_root.join("release").join("zero-cli");
    if rel.is_file() {
        return rel;
    }
    panic!("could not locate zero-cli binary near {}", exe.display());
}

fn run_zero_cargo_env(
    proj: &Path,
    target_dir: &Path,
    zero_wrap: &str,
    strict: bool,
    extra: &[(&str, &str)],
    cargo_args: &[&str],
) -> Output {
    let mut cmd = Command::new(zero_cli_bin());
    cmd.current_dir(proj)
        .arg("cargo")
        .args(cargo_args)
        .env("CARGO_TARGET_DIR", target_dir)
        .env("ZERO_WRAP", zero_wrap)
        .env_remove("ZERO_WRAP_ALL_FNS")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTUP_TOOLCHAIN");
    if strict {
        cmd.env("ZERO_WRAP_STRICT", "1");
    } else {
        cmd.env_remove("ZERO_WRAP_STRICT");
    }
    for (k, v) in extra {
        cmd.env(k, v);
    }
    cmd.output().expect("spawn zero-cli cargo")
}

fn run_zero_cargo(
    proj: &Path,
    target_dir: &Path,
    zero_wrap: &str,
    strict: bool,
    cargo_args: &[&str],
) -> Output {
    run_zero_cargo_env(proj, target_dir, zero_wrap, strict, &[], cargo_args)
}

fn write_file(path: &Path, contents: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir parent");
    }
    fs::write(path, contents).expect("write file");
}

fn snapshot_tree_sha256(root: &Path) -> BTreeMap<String, String> {
    fn walk(base: &Path, cur: &Path, out: &mut BTreeMap<String, String>) {
        let mut entries: Vec<PathBuf> = fs::read_dir(cur)
            .expect("read_dir")
            .map(|e| e.expect("dir entry").path())
            .collect();
        entries.sort();
        for p in entries {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name == "target" || name == "target_base" || name == "target_wrap" {
                continue;
            }
            if p.is_dir() {
                walk(base, &p, out);
            } else {
                let rel = p
                    .strip_prefix(base)
                    .expect("strip")
                    .to_string_lossy()
                    .into_owned();
                let bytes = fs::read(&p).expect("read file");
                out.insert(rel, sha256_hex(&bytes));
            }
        }
    }
    let mut map = BTreeMap::new();
    walk(root, root, &mut map);
    map
}

fn nm_symbols(bin: &Path) -> String {
    let out = Command::new("nm").arg(bin).output().expect("spawn nm");
    assert!(out.status.success(), "nm failed on {}", bin.display());
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn objdump_disasm(bin: &Path) -> String {
    let out = Command::new("objdump")
        .args(["-d", "--no-show-raw-insn"])
        .arg(bin)
        .output()
        .expect("spawn objdump");
    assert!(out.status.success(), "objdump failed on {}", bin.display());
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn objdump_relocs(bin: &Path) -> String {
    let out = Command::new("objdump")
        .arg("-R")
        .arg(bin)
        .output()
        .expect("spawn objdump -R");
    assert!(
        out.status.success(),
        "objdump -R failed on {}",
        bin.display()
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn verify_sym_called(nm_out: &str, disasm: &str, relocs: &str, needle: &str) {
    let line = nm_out
        .lines()
        .find(|l| l.contains("__zero_wrap_") && l.contains(needle))
        .unwrap_or_else(|| panic!("missing __zero_wrap_ symbol for {needle} in nm:\n{nm_out}"));
    let parts: Vec<&str> = line.split_whitespace().collect();
    assert!(parts.len() >= 3, "unexpected nm line: {line}");
    let addr_hex = parts[0].trim_start_matches('0');
    let sym = parts[2];
    assert!(
        disasm.contains(&format!("<{sym}>:")),
        "missing disasm body for <{sym}>"
    );
    let direct_call = disasm
        .lines()
        .any(|l| l.contains("call") && l.contains(sym));
    let got_slots: Vec<String> = relocs
        .lines()
        .filter(|l| l.contains("R_X86_64_RELATIVE") && l.ends_with(addr_hex))
        .filter_map(|l| l.split_whitespace().next())
        .map(|s| s.trim_start_matches('0').to_owned())
        .collect();
    let got_call = got_slots.iter().any(|slot| {
        disasm
            .lines()
            .any(|l| l.contains("call") && l.contains(&format!("# {slot} ")))
    });
    assert!(
        direct_call || got_call,
        "no direct or GOT call to {sym} (addr=0x{addr_hex}) in objdump"
    );
}

fn find_integ_test_bin(deps_dir: &Path, prefix: &str) -> PathBuf {
    let mut matches: Vec<PathBuf> = fs::read_dir(deps_dir)
        .expect("read deps dir")
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            name.starts_with(prefix)
                && !name.ends_with(".d")
                && !name.ends_with(".rlib")
                && p.is_file()
        })
        .collect();
    matches.sort();
    matches
        .into_iter()
        .next()
        .unwrap_or_else(|| panic!("missing test bin `{prefix}*` in {}", deps_dir.display()))
}

const KS1_CARGO_TOML: &str = r#"[package]
name = "ks1_dropin"
version = "0.1.0"
edition = "2024"
"#;

const KS1_TORIN_RS: &str = r#"pub fn limit_range(val: f32, lo: f32, hi: f32) -> f32 {
    if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}

pub fn resolve_axis(pref: f32, lo: f32, hi: f32, avail: f32, grow: f32) -> f32 {
    let slack = if avail > pref { avail - pref } else { 0.0f32 };
    let target = pref + grow * slack;
    limit_range(target, lo, hi)
}

pub fn merge_area(w: f32, h: f32, pad_x: f32, pad_y: f32) -> f32 {
    let eff_w = if w + pad_x > 0.0f32 { w + pad_x } else { 0.0f32 };
    let eff_h = if h + pad_y > 0.0f32 { h + pad_y } else { 0.0f32 };
    eff_w * eff_h
}

pub fn torin_layout_pass(rects: &[f32], bounds: &[f32], out_areas: &mut [f32], n: usize) -> f32 {
    let mut limit = n;
    if limit > 4096usize {
        limit = 4096usize;
    }
    let mut total = 0.0f32;
    for i in 0..limit {
        let base = i * 4usize;
        if i < out_areas.len() && base + 3usize < rects.len() && base + 3usize < bounds.len() {
            let min_w = rects[base];
            let max_w = rects[base + 1usize];
            let pref_w = rects[base + 2usize];
            let raw_h = rects[base + 3usize];
            let avail = bounds[base];
            let pad_x = bounds[base + 1usize];
            let pad_y = bounds[base + 2usize];
            let grow = bounds[base + 3usize];
            let w = resolve_axis(pref_w, min_w, max_w, avail, grow);
            let h_cap = if avail > 1.0f32 { avail } else { 1.0f32 };
            let h = limit_range(raw_h, 1.0f32, h_cap);
            let area = merge_area(w, h, pad_x, pad_y);
            out_areas[i] = area;
            total += area;
        }
    }
    total
}
"#;

const KS1_DEFLATE_RS: &str = r#"pub fn adler_step(state: u32, byte: u8) -> u32 {
    let s1 = ((state & 65535u32) + (byte as u32)) % 65521u32;
    let s2 = ((state >> 16u32) + s1) % 65521u32;
    (s2 << 16u32) | s1
}

pub fn mix_crc(crc: u32, byte: u8) -> u32 {
    let poly = 0x82F6_3B78u32;
    let mut c = crc ^ (byte as u32);
    let m0 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m0);
    let m1 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m1);
    let m2 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m2);
    let m3 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m3);
    let m4 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m4);
    let m5 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m5);
    let m6 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m6);
    let m7 = 0u32.wrapping_sub(c & 1u32);
    (c >> 1u32) ^ (poly & m7)
}

pub fn pack_lz_token(is_match: u32, val: u32, dist: u32) -> u32 {
    ((is_match & 1u32) << 31u32) | ((val & 32767u32) << 16u32) | (dist & 65535u32)
}

pub fn xor_fold(adler: u32, crc: u32, tok: u32) -> u8 {
    let tag = tok >> 31u32;
    let payload = (tok >> 16u32) & 32767u32;
    let dist = tok & 65535u32;
    let mixed = adler ^ crc ^ payload.wrapping_mul(0x9E37u32) ^ dist ^ tag;
    let folded = mixed ^ (mixed >> 8u32) ^ (mixed >> 16u32) ^ (mixed >> 24u32);
    (folded & 255u32) as u8
}

pub fn deflate_crc_pass(src: &[u8], dst: &mut [u8], n: usize, init_crc: u32) -> u32 {
    let mut limit = n;
    if src.len() < limit {
        limit = src.len();
    }
    if dst.len() < limit {
        limit = dst.len();
    }
    let mut adler = 1u32;
    let mut crc = init_crc;
    for i in 0..limit {
        let b = src[i];
        adler = adler_step(adler, b);
        crc = mix_crc(crc, b);
        let is_match = if (b & 3u8) == 0u8 { 1u32 } else { 0u32 };
        let val = (b as u32) + ((i as u32) & 255u32);
        let dist = (i as u32) & 65535u32;
        let tok = pack_lz_token(is_match, val, dist);
        dst[i] = xor_fold(adler, crc, tok);
    }
    adler ^ crc
}
"#;

const KS1_CHACHA_RS: &str = r#"pub fn arx_rot16(x: u32) -> u32 {
    (x << 16u32) | (x >> 16u32)
}

pub fn arx_rot12(x: u32) -> u32 {
    (x << 12u32) | (x >> 20u32)
}

pub fn arx_rot8(x: u32) -> u32 {
    (x << 8u32) | (x >> 24u32)
}

pub fn arx_rot7(x: u32) -> u32 {
    (x << 7u32) | (x >> 25u32)
}

pub fn qr_mix_d(a: u32, b: u32, d: u32) -> u32 {
    arx_rot16(d ^ a.wrapping_add(b))
}

pub fn qr_mix_b(b: u32, c: u32, d1: u32) -> u32 {
    arx_rot12(b ^ c.wrapping_add(d1))
}

pub fn qr_mix_d2(a1: u32, b1: u32, d1: u32) -> u32 {
    arx_rot8(d1 ^ a1.wrapping_add(b1))
}

pub fn qr_mix_b2(b1: u32, c1: u32, d2: u32) -> u32 {
    arx_rot7(b1 ^ c1.wrapping_add(d2))
}

pub fn chacha_word_round(s0: u32, s1: u32, s2: u32, s3: u32) -> u32 {
    let a1 = s0.wrapping_add(s1);
    let d1 = qr_mix_d(s0, s1, s3);
    let c1 = s2.wrapping_add(d1);
    let b1 = qr_mix_b(s1, s2, d1);
    let a2 = a1.wrapping_add(b1);
    let d2 = qr_mix_d2(a1, b1, d1);
    let c2 = c1.wrapping_add(d2);
    let b2 = qr_mix_b2(b1, c1, d2);
    a2 ^ b2 ^ c2 ^ d2
}

pub fn chacha_stream_pass(
    in_words: &[u32],
    key_words: &[u32],
    out_words: &mut [u32],
    n: usize,
    nonce0: u32,
    nonce1: u32,
) -> u32 {
    let mut limit = n;
    if in_words.len() < limit {
        limit = in_words.len();
    }
    if key_words.len() < limit {
        limit = key_words.len();
    }
    if out_words.len() < limit {
        limit = out_words.len();
    }
    let mut chk = 0u32;
    let mut state = 0x6170_7865u32 ^ nonce0;
    for i in 0..limit {
        let kw = key_words[i];
        let s0 = state ^ 0x3320_646Eu32;
        let s1 = kw;
        let s2 = nonce0.wrapping_add(i as u32);
        let s3 = nonce1 ^ (kw >> 1u32);
        let ks = chacha_word_round(s0, s1, s2, s3);
        let cipher = in_words[i] ^ ks;
        out_words[i] = cipher;
        state = ks.wrapping_add(0x7962_2D32u32);
        chk ^= cipher;
    }
    chk
}
"#;

const KS1_MAIN_RS: &str = r#"mod chacha;
mod deflate;
mod torin;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn rand_f32(state: &mut u64, base: f32, span: f32) -> f32 {
    let raw = (splitmix64(state) & 0xFFFF) as f32 / 65535.0f32;
    base + raw * span
}

fn fnv1a_u32(words: &[u32]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &w in words {
        h ^= u64::from(w);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn fnv1a_u8(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn main() {
    let mut s = 0x1357_9BDF_2468_ACE0u64;
    let n = 4096usize;
    let mut rects = vec![0.0f32; n * 4];
    let mut bounds = vec![0.0f32; n * 4];
    let mut areas = vec![0.0f32; n];
    for i in 0..n {
        let b = i * 4;
        let min_w = rand_f32(&mut s, 4.0, 32.0);
        rects[b] = min_w;
        rects[b + 1] = min_w + rand_f32(&mut s, 16.0, 256.0);
        rects[b + 2] = min_w + rand_f32(&mut s, 0.0, 128.0);
        rects[b + 3] = rand_f32(&mut s, 2.0, 180.0);
        bounds[b] = rand_f32(&mut s, 32.0, 512.0);
        bounds[b + 1] = rand_f32(&mut s, 0.0, 16.0);
        bounds[b + 2] = rand_f32(&mut s, 0.0, 16.0);
        bounds[b + 3] = rand_f32(&mut s, 0.0, 1.0);
    }
    let torin_ret = torin::torin_layout_pass(&rects, &bounds, &mut areas, n);
    let area_bits: Vec<u32> = areas.iter().map(|x| x.to_bits()).collect();
    let torin_hash = fnv1a_u32(&area_bits);

    let mut src_bytes = vec![0u8; n];
    let mut dst_bytes = vec![0u8; n];
    for slot in &mut src_bytes {
        *slot = (splitmix64(&mut s) & 0xFF) as u8;
    }
    let def_ret = deflate::deflate_crc_pass(&src_bytes, &mut dst_bytes, n, 0xFFFF_FFFF);
    let def_hash = fnv1a_u8(&dst_bytes);

    let mut in_words = vec![0u32; n];
    let mut key_words = vec![0u32; n];
    let mut out_words = vec![0u32; n];
    for i in 0..n {
        in_words[i] = splitmix64(&mut s) as u32;
        key_words[i] = splitmix64(&mut s) as u32;
    }
    let cha_ret = chacha::chacha_stream_pass(
        &in_words,
        &key_words,
        &mut out_words,
        n,
        0x1234_5678,
        0x9ABC_DEF0,
    );
    let cha_hash = fnv1a_u32(&out_words);

    println!(
        "KS1 torin={:08x}:{torin_hash:016x} deflate={def_ret:08x}:{def_hash:016x} chacha={cha_ret:08x}:{cha_hash:016x}",
        torin_ret.to_bits()
    );
}
"#;

#[test]
fn ks1_dropin_unmodified_benches_zero_build_rs_parity_and_avx2() {
    let tmp = TempDir::new("ks1");
    let proj = tmp.path();
    write_file(&proj.join("Cargo.toml"), KS1_CARGO_TOML);
    write_file(&proj.join("src/torin.rs"), KS1_TORIN_RS);
    write_file(&proj.join("src/deflate.rs"), KS1_DEFLATE_RS);
    write_file(&proj.join("src/chacha.rs"), KS1_CHACHA_RS);
    write_file(&proj.join("src/main.rs"), KS1_MAIN_RS);

    assert!(
        !proj.join("build.rs").exists(),
        "KS-1 must have zero build.rs"
    );

    let target_base = proj.join("target_base");
    let target_wrap = proj.join("target_wrap");

    let base_out = run_zero_cargo(
        proj,
        &target_base,
        "0",
        false,
        &["run", "--release", "--offline"],
    );
    assert!(
        base_out.status.success(),
        "baseline run failed: {}",
        String::from_utf8_lossy(&base_out.stderr)
    );
    let base_stdout = String::from_utf8_lossy(&base_out.stdout).into_owned();
    let base_stderr = String::from_utf8_lossy(&base_out.stderr);
    assert!(
        !base_stderr.contains("warning:"),
        "baseline warnings:\n{base_stderr}"
    );

    let tree_before = snapshot_tree_sha256(proj);
    let wrap_out = run_zero_cargo(
        proj,
        &target_wrap,
        "1",
        true,
        &["run", "--release", "--offline", "--locked"],
    );
    assert!(
        wrap_out.status.success(),
        "zero cargo run failed: {}",
        String::from_utf8_lossy(&wrap_out.stderr)
    );
    let wrap_stdout = String::from_utf8_lossy(&wrap_out.stdout).into_owned();
    let wrap_stderr = String::from_utf8_lossy(&wrap_out.stderr);
    assert!(
        !wrap_stderr.contains("warning:"),
        "zero cargo emitted warnings:\n{wrap_stderr}"
    );
    assert_eq!(wrap_stdout, base_stdout, "0-ULP bit-exact parity failed");
    assert!(
        wrap_stdout.starts_with("KS1 torin="),
        "unexpected stdout: {wrap_stdout}"
    );

    let tree_after = snapshot_tree_sha256(proj);
    assert_eq!(
        tree_after, tree_before,
        "working tree mutated by zero cargo!"
    );

    let base_bin = target_base.join("release/ks1_dropin");
    let wrap_bin = target_wrap.join("release/ks1_dropin");
    let base_nm = nm_symbols(&base_bin);
    let wrap_nm = nm_symbols(&wrap_bin);
    assert!(
        !base_nm.contains("__zero_wrap_"),
        "baseline unexpectedly contains __zero_wrap_ symbol"
    );
    assert_ne!(
        base_nm.contains("__zero_wrap_"),
        wrap_nm.contains("__zero_wrap_"),
        "counterfactual symbol check failed"
    );
    for needle in [
        "torin_layout_pass",
        "deflate_crc_pass",
        "chacha_stream_pass",
    ] {
        assert!(
            wrap_nm
                .lines()
                .any(|l| l.contains("__zero_wrap_") && l.contains(needle)),
            "missing __zero_wrap_ symbol for {needle} in nm:\n{wrap_nm}"
        );
    }

    let disasm = objdump_disasm(&wrap_bin);
    let relocs = objdump_relocs(&wrap_bin);
    for needle in [
        "torin_layout_pass",
        "deflate_crc_pass",
        "chacha_stream_pass",
    ] {
        verify_sym_called(&wrap_nm, &disasm, &relocs, needle);
    }
    let has_avx2 = disasm.contains("%ymm");
    assert!(has_avx2, "expected AVX2 ymm instructions in wrapped binary");
}

#[test]
fn ks2_forbid_unsafe_lib_const_fn_skip_and_integration_test() {
    let tmp = TempDir::new("ks2");
    let proj = tmp.path();
    write_file(
        &proj.join("Cargo.toml"),
        r#"[package]
name = "ks2_forbid"
version = "0.1.0"
edition = "2024"
"#,
    );
    write_file(
        &proj.join("src/lib.rs"),
        r#"#![forbid(unsafe_code)]

pub const fn const_mix(x: u32) -> u32 {
    (x ^ 0x5A5A).wrapping_mul(3)
}

pub const CONST_VAL: u32 = const_mix(7);

pub fn hot_accum(inp: &[u32], out: &mut [u32], n: usize) -> u32 {
    let mut limit = n;
    if inp.len() < limit {
        limit = inp.len();
    }
    if out.len() < limit {
        limit = out.len();
    }
    let mut acc = 0u32;
    for i in 0..limit {
        let v = inp[i].wrapping_mul(17).wrapping_add(3);
        out[i] = v;
        acc = acc.wrapping_add(v);
    }
    acc
}
"#,
    );
    write_file(
        &proj.join("tests/integ_test.rs"),
        r#"use ks2_forbid::{CONST_VAL, const_mix, hot_accum};

#[test]
fn verify_lib_kernels() {
    assert_eq!(CONST_VAL, const_mix(7));
    assert_eq!(const_mix(11), (11u32 ^ 0x5A5A).wrapping_mul(3));
    let inp: Vec<u32> = (0..128).map(|i| i * 5 + 1).collect();
    let mut out = vec![0u32; 128];
    let got = hot_accum(&inp, &mut out, 128);
    let mut exp_acc = 0u32;
    for (i, &x) in inp.iter().enumerate() {
        let ev = x.wrapping_mul(17).wrapping_add(3);
        assert_eq!(out[i], ev);
        exp_acc = exp_acc.wrapping_add(ev);
    }
    assert_eq!(got, exp_acc);
}
"#,
    );

    let target_base = proj.join("target_base");
    let target_wrap = proj.join("target_wrap");

    let base_out = run_zero_cargo(
        proj,
        &target_base,
        "0",
        false,
        &["test", "--release", "--offline"],
    );
    assert!(
        base_out.status.success(),
        "KS-2 baseline failed: {}",
        String::from_utf8_lossy(&base_out.stderr)
    );

    let wrap_out = run_zero_cargo_env(
        proj,
        &target_wrap,
        "1",
        true,
        &[("ZERO_WRAP_ALL_FNS", "1")],
        &["test", "--release", "--offline"],
    );
    assert!(
        wrap_out.status.success(),
        "KS-2 zero cargo test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&wrap_out.stdout),
        String::from_utf8_lossy(&wrap_out.stderr)
    );
    let wrap_stderr = String::from_utf8_lossy(&wrap_out.stderr);
    assert!(
        !wrap_stderr.contains("warning:"),
        "KS-2 emitted warnings:\n{wrap_stderr}"
    );

    let base_test_bin = find_integ_test_bin(&target_base.join("release/deps"), "integ_test-");
    let wrap_test_bin = find_integ_test_bin(&target_wrap.join("release/deps"), "integ_test-");
    let base_nm = nm_symbols(&base_test_bin);
    let wrap_nm = nm_symbols(&wrap_test_bin);
    assert!(!base_nm.contains("__zero_wrap_"));
    assert_ne!(
        base_nm.contains("__zero_wrap_"),
        wrap_nm.contains("__zero_wrap_")
    );
    assert!(
        wrap_nm
            .lines()
            .any(|l| l.contains("__zero_wrap_") && l.contains("hot_accum")),
        "missing bundled __zero_wrap_ hot_accum in integration test binary"
    );
    assert!(
        !wrap_nm
            .lines()
            .any(|l| l.contains("__zero_wrap_") && l.contains("const_mix")),
        "const fn must fail-closed skip splicing"
    );
}

#[test]
fn ks3_incremental_depinfo_rebuild_on_source_edit() {
    let tmp = TempDir::new("ks3");
    let proj = tmp.path();
    write_file(
        &proj.join("Cargo.toml"),
        r#"[package]
name = "ks3_incr"
version = "0.1.0"
edition = "2024"
"#,
    );
    let kernels_rs = proj.join("src/kernels.rs");
    let mk_kernels = |factor: u32| {
        format!(
            r#"const FACTOR: u32 = {factor};

pub fn scale_sum(inp: &[u32], out: &mut [u32], n: usize) -> u32 {{
    let mut limit = n;
    if inp.len() < limit {{
        limit = inp.len();
    }}
    if out.len() < limit {{
        limit = out.len();
    }}
    let mut acc = 0u32;
    for i in 0..limit {{
        let v = inp[i].wrapping_mul(FACTOR);
        out[i] = v;
        acc = acc.wrapping_add(v);
    }}
    acc
}}
"#
        )
    };
    write_file(&kernels_rs, &mk_kernels(17));
    write_file(
        &proj.join("src/main.rs"),
        r#"mod kernels;

fn main() {
    let inp: Vec<u32> = (0..64).map(|i| i + 1).collect();
    let mut out = vec![0u32; 64];
    let sum = kernels::scale_sum(&inp, &mut out, 64);
    println!("KS3_OUT={sum}:{}", out[63]);
}
"#,
    );

    let target_dir = proj.join("target_wrap");
    let r1 = run_zero_cargo_env(
        proj,
        &target_dir,
        "1",
        true,
        &[("ZERO_WRAP_ALL_FNS", "1")],
        &["run", "--release", "--offline"],
    );
    assert!(
        r1.status.success(),
        "KS-3 first run failed: {}",
        String::from_utf8_lossy(&r1.stderr)
    );
    let out_before = String::from_utf8_lossy(&r1.stdout).trim().to_owned();
    assert_eq!(out_before, "KS3_OUT=35360:1088");
    let nm1 = nm_symbols(&target_dir.join("release/ks3_incr"));
    assert!(nm1.contains("__zero_wrap_") && nm1.contains("scale_sum"));

    thread::sleep(Duration::from_millis(50));
    write_file(&kernels_rs, &mk_kernels(29));

    let r2 = run_zero_cargo_env(
        proj,
        &target_dir,
        "1",
        true,
        &[("ZERO_WRAP_ALL_FNS", "1")],
        &["run", "--release", "--offline"],
    );
    assert!(
        r2.status.success(),
        "KS-3 second run failed: {}",
        String::from_utf8_lossy(&r2.stderr)
    );
    let out_after = String::from_utf8_lossy(&r2.stdout).trim().to_owned();
    assert_ne!(
        out_before, out_after,
        "stale shadow artifact used after edit"
    );
    assert_eq!(out_after, "KS3_OUT=60320:1856");
    let nm2 = nm_symbols(&target_dir.join("release/ks3_incr"));
    assert!(nm2.contains("__zero_wrap_") && nm2.contains("scale_sum"));
}

#[test]
fn ks4_rust_toolchain_fallback_and_strict_fail_loud() {
    let tmp = TempDir::new("ks4");
    let proj = tmp.path();
    write_file(
        &proj.join("rust-toolchain.toml"),
        "[toolchain]\nchannel = \"1.99.0\"\n",
    );
    write_file(
        &proj.join("Cargo.toml"),
        r#"[package]
name = "ks4_tc"
version = "0.1.0"
edition = "2024"
"#,
    );
    write_file(
        &proj.join("src/lib.rs"),
        r#"pub fn probe_sum(inp: &[u32], out: &mut [u32], n: usize) -> u32 {
    let mut limit = n;
    if inp.len() < limit {
        limit = inp.len();
    }
    if out.len() < limit {
        limit = out.len();
    }
    let mut acc = 0u32;
    for i in 0..limit {
        let v = inp[i].wrapping_add(1);
        out[i] = v;
        acc = acc.wrapping_add(v);
    }
    acc
}
"#,
    );

    let target_dir = proj.join("target_tc");
    let tc_out = run_zero_cargo(proj, &target_dir, "0", false, &["check", "--offline"]);
    assert!(
        tc_out.status.success(),
        "rust-toolchain.toml fallback failed: {}",
        String::from_utf8_lossy(&tc_out.stderr)
    );

    let probe_args = [
        "rustc",
        "--crate-name",
        "ks4_probe",
        "--crate-type",
        "lib",
        "src/lib.rs",
    ];
    let strict_fail = Command::new(zero_cli_bin())
        .current_dir(proj)
        .args(probe_args)
        .env("CARGO_PRIMARY_PACKAGE", "1")
        .env("ZERO_WRAP", "1")
        .env("ZERO_WRAP_STRICT", "1")
        .env_remove("RUSTFLAGS")
        .output()
        .expect("spawn strict probe");
    assert!(
        !strict_fail.status.success(),
        "ZERO_WRAP_STRICT=1 must fail loud when wrapping cannot complete"
    );
    let err_txt = String::from_utf8_lossy(&strict_fail.stderr);
    assert!(
        err_txt.contains("missing out-dir"),
        "expected strict error message, got: {err_txt}"
    );
}
