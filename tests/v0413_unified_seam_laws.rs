#![forbid(unsafe_code)]

//! Gate `v0.4.13` I3: Unified witness-first seam (`W13_B -> W13_C` witness-first TV).
//!
//! Law 1: unmodified zero-`build.rs` crate under `zero cargo run --release --offline`.
//! Law 2: witness-first telemetry in `zero_wrap_manifest.json`.
//! Law 3: 1-byte `.text` / `RipConst` pool mutation fails closed (no fallback masking).
//! Law 4: tissue and hygiene lock over `src/**`.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use zero::asm::LoweredFunction;
use zero::cli::cargo_wrap::tv_seam::{
    TV_DISABLED_DOMAIN, WITNESS_TV_DOMAIN, verify_tv_bounded, verify_tv_bounded_with,
};
use zero::cli::{
    CertifiedArtifact, CertifiedFunctionBundle, CompileTarget, compile_and_verify_function,
};
use zero::fe::parse_rust_module;
use zero::ir::ArchProfile;
use zero::ir::util::sha256_hex;
use zero::tv::bisim::ops::patch_elf64_rel_text_byte;
use zero::tv::witness_bisim::{WitnessBisimReceipt, emit_untrusted_witness, verify_with_witness};
use zero::tv::{TvError, TvVerdict};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!("zero_v0413_i3_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

const CARGO_TOML: &str = r#"[package]
name = "ks_i3"
version = "0.1.0"
edition = "2024"

[profile.release]
opt-level = 3
"#;

const KERNELS_RS: &str = r#"pub fn clamp_bound(val: f32, lo: f32, hi: f32) -> f32 {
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
    clamp_bound(target, lo, hi)
}

pub fn merge_area(w: f32, h: f32, pad_x: f32, pad_y: f32) -> f32 {
    let eff_w = if w + pad_x > 0.0f32 {
        w + pad_x
    } else {
        0.0f32
    };
    let eff_h = if h + pad_y > 0.0f32 {
        h + pad_y
    } else {
        0.0f32
    };
    eff_w * eff_h
}

/// @zero
/// @domain n: 0..=4096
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
            let h = clamp_bound(raw_h, 1.0f32, h_cap);
            let area = merge_area(w, h, pad_x, pad_y);
            out_areas[i] = area;
            total += area;
        }
    }
    total
}

pub fn torin_abs_mask(src: &[u32; 8], out: &mut [u32; 8]) {
    for k in 0..8usize {
        out[k] = src[k] & 0x7FFF_FFFFu32;
    }
}

pub fn image_pipe_pass(pixels: &[u32], out: &mut [u32], n: usize) -> u32 {
    let mut acc = 0u32;
    let mut i = 0usize;
    while i < n && i < pixels.len() && i < out.len() {
        let px = pixels[i];
        let r = (px >> 16) & 255u32;
        let g = (px >> 8) & 255u32;
        let b = px & 255u32;
        let y = (r.wrapping_mul(77).wrapping_add(g.wrapping_mul(150)).wrapping_add(b.wrapping_mul(29))) >> 8;
        out[i] = (y << 16) | (y << 8) | y;
        acc = acc.wrapping_add(y);
        i += 1;
    }
    acc
}
"#;

const MAIN_RS: &str = r#"mod kernels;

use std::hint::black_box;
use std::time::Instant;

fn sm(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn fp(s: &mut u64, base: f32, span: f32) -> f32 {
    base + ((sm(s) & 0xFFFF) as f32 / 65535.0f32) * span
}

fn fnv(h: u64, v: u32) -> u64 {
    (h ^ u64::from(v)).wrapping_mul(0x0000_0100_0000_01B3)
}

fn main() {
    let n = 4096usize;
    let mut seed = 0x1357_9BDF_2468_ACE0u64;
    let mut rects = vec![0.0f32; n * 4];
    let mut bounds = vec![0.0f32; n * 4];
    for i in 0..n {
        let b = i * 4;
        let min_w = fp(&mut seed, 4.0, 32.0);
        rects[b] = min_w;
        rects[b + 1] = min_w + fp(&mut seed, 16.0, 256.0);
        rects[b + 2] = min_w + fp(&mut seed, 0.0, 128.0);
        rects[b + 3] = fp(&mut seed, 2.0, 180.0);
        bounds[b] = fp(&mut seed, 32.0, 512.0);
        bounds[b + 1] = fp(&mut seed, 0.0, 16.0);
        bounds[b + 2] = fp(&mut seed, 0.0, 16.0);
        bounds[b + 3] = fp(&mut seed, 0.0, 1.0);
    }
    let mut out = vec![0.0f32; n];
    let total = kernels::torin_layout_pass(&rects, &bounds, &mut out, n);
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for v in &out {
        h = fnv(h, v.to_bits());
    }
    let mut src = [0u32; 8];
    for v in &mut src {
        *v = sm(&mut seed) as u32;
    }
    let mut masked = [0u32; 8];
    kernels::torin_abs_mask(&src, &mut masked);
    let mut ha = 0xCBF2_9CE4_8422_2325u64;
    for v in &masked {
        ha = fnv(ha, *v);
    }
    let pixels: Vec<u32> = (0..1024).map(|_| sm(&mut seed) as u32).collect();
    let mut gray = vec![0u32; 1024];
    let acc = kernels::image_pipe_pass(&pixels, &mut gray, 1024);
    let mut hi = 0xCBF2_9CE4_8422_2325u64;
    for v in &gray {
        hi = fnv(hi, *v);
    }
    println!(
        "I3 total={:08x} out={h:016x} abs={ha:016x} img={acc:08x}:{hi:016x}",
        total.to_bits()
    );
    if std::env::args().any(|a| a == "--bench") {
        let iters = 4000usize;
        let mut bits = 0u64;
        let t0 = Instant::now();
        for _ in 0..iters {
            let s = kernels::torin_layout_pass(
                black_box(&rects),
                black_box(&bounds),
                black_box(&mut out),
                black_box(n),
            );
            bits = bits.wrapping_add(u64::from(s.to_bits()));
        }
        let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
        println!("BENCH ns_per_call={ns:.3} sink={bits}");
    }
}
"#;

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
    let prof_dir = exe
        .parent()
        .and_then(Path::parent)
        .expect("profile dir")
        .to_path_buf();
    let same_prof = prof_dir.join("zero-cli");
    if same_prof.is_file() {
        return same_prof;
    }
    let rel = prof_dir
        .parent()
        .expect("target dir")
        .join("release/zero-cli");
    assert!(
        rel.is_file(),
        "could not locate zero-cli near {}",
        exe.display()
    );
    rel
}

fn run_zero_cargo_cmd(
    proj: &Path,
    target: &Path,
    wrap: &str,
    cargo_args: &[&str],
    extra: &[(&str, &str)],
) -> Output {
    let mut cmd = Command::new(zero_cli_bin());
    cmd.current_dir(proj)
        .arg("cargo")
        .args(cargo_args)
        .env("CARGO_TARGET_DIR", target)
        .env("ZERO_WRAP", wrap)
        .env_remove("ZERO_WRAP_TV")
        .env_remove("ZERO_TV_Z3")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTUP_TOOLCHAIN");
    if wrap == "1" {
        cmd.env("ZERO_WRAP_STRICT", "1");
    } else {
        cmd.env_remove("ZERO_WRAP_STRICT");
    }
    for (k, v) in extra {
        cmd.env(k, v);
    }
    cmd.output().expect("spawn zero-cli cargo")
}

fn run_zero_cargo(proj: &Path, target: &Path, wrap: &str, extra: &[(&str, &str)]) -> Output {
    run_zero_cargo_cmd(
        proj,
        target,
        wrap,
        &["run", "--release", "--offline"],
        extra,
    )
}

fn write_file(path: &Path, contents: &str) {
    fs::create_dir_all(path.parent().expect("parent")).expect("mkdir parent");
    fs::write(path, contents).expect("write file");
}

fn snapshot_tree(root: &Path) -> BTreeMap<String, String> {
    fn walk(base: &Path, cur: &Path, out: &mut BTreeMap<String, String>) {
        let mut entries: Vec<PathBuf> = fs::read_dir(cur)
            .expect("read_dir")
            .map(|e| e.expect("entry").path())
            .collect();
        entries.sort();
        for p in entries {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name.starts_with("target") {
                continue;
            }
            if p.is_dir() {
                walk(base, &p, out);
            } else {
                let rel = p.strip_prefix(base).expect("strip").to_string_lossy();
                out.insert(rel.into_owned(), sha256_hex(&fs::read(&p).expect("read")));
            }
        }
    }
    let mut map = BTreeMap::new();
    walk(root, root, &mut map);
    map
}

fn tool_out(tool: &str, args: &[&str], bin: &Path) -> String {
    let out = Command::new(tool)
        .args(args)
        .arg(bin)
        .output()
        .expect("spawn tool");
    assert!(out.status.success(), "{tool} failed on {}", bin.display());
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

fn find_manifest(target: &Path) -> PathBuf {
    fn walk(dir: &Path, hits: &mut Vec<PathBuf>) {
        for e in fs::read_dir(dir).expect("read_dir").flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, hits);
            } else if p
                .file_name()
                .is_some_and(|n| n == "zero_wrap_manifest.json")
            {
                hits.push(p);
            }
        }
    }
    let mut hits = Vec::new();
    walk(target, &mut hits);
    assert_eq!(hits.len(), 1, "expected exactly one manifest: {hits:?}");
    hits.remove(0)
}

/// Returns `(byte_tv_domain, witness_z3_ms)` for `fn_name` from the manifest JSON.
fn manifest_entry(json: &str, fn_name: &str) -> (String, Option<u64>) {
    let key = format!("\"fn_name\":\"{fn_name}\"");
    let at = json
        .find(&key)
        .unwrap_or_else(|| panic!("{fn_name} not in manifest"));
    let rest = &json[at..];
    let end = rest.find('}').expect("entry end");
    let entry = &rest[..end];
    let dom_at = entry.find("\"byte_tv_domain\":\"").expect("domain") + 18;
    let domain = entry[dom_at..]
        .split('"')
        .next()
        .expect("domain str")
        .to_owned();
    let w_at = entry.find("\"witness_z3_ms\":").expect("witness_z3_ms") + 16;
    let w = entry[w_at..].trim();
    let ms = if w == "null" {
        None
    } else {
        Some(w.parse().expect("ms"))
    };
    (domain, ms)
}

fn bench_ns(bin: &Path, pin: bool) -> f64 {
    let mut cmd = if pin && Command::new("taskset").arg("-V").output().is_ok() {
        let mut c = Command::new("taskset");
        c.args(["-c", "0"]).arg(bin);
        c
    } else {
        Command::new(bin)
    };
    let out = cmd.arg("--bench").output().expect("spawn bench");
    assert!(out.status.success(), "bench failed");
    let txt = String::from_utf8_lossy(&out.stdout);
    let line = txt
        .lines()
        .find(|l| l.starts_with("BENCH "))
        .expect("BENCH line");
    let v = line
        .split("ns_per_call=")
        .nth(1)
        .expect("ns")
        .split(' ')
        .next()
        .expect("tok");
    v.parse().expect("f64")
}

struct Built {
    _tmp: TempDir,
    proj: PathBuf,
    base_bin: PathBuf,
    wrap_bin: PathBuf,
    wrap_target: PathBuf,
    base_stdout: String,
    wrap_stdout: String,
    tree_before: BTreeMap<String, String>,
}

fn build_both() -> Built {
    let tmp = TempDir::new("l1");
    let proj = tmp.path.clone();
    write_file(&proj.join("Cargo.toml"), CARGO_TOML);
    write_file(&proj.join("src/kernels.rs"), KERNELS_RS);
    write_file(&proj.join("src/main.rs"), MAIN_RS);
    assert!(
        !proj.join("build.rs").exists(),
        "I3 must have zero build.rs"
    );
    let (tb, tw) = (proj.join("target_base"), proj.join("target_wrap"));
    let base = run_zero_cargo(&proj, &tb, "0", &[]);
    assert!(
        base.status.success(),
        "baseline: {}",
        String::from_utf8_lossy(&base.stderr)
    );
    let tree_before = snapshot_tree(&proj);
    let wrap = run_zero_cargo(&proj, &tw, "1", &[]);
    assert!(
        wrap.status.success(),
        "wrap: {}",
        String::from_utf8_lossy(&wrap.stderr)
    );
    let stderr = String::from_utf8_lossy(&wrap.stderr);
    assert!(
        !stderr.contains("warning:"),
        "zero cargo warnings:\n{stderr}"
    );
    Built {
        base_bin: tb.join("release/ks_i3"),
        wrap_bin: tw.join("release/ks_i3"),
        wrap_target: tw,
        base_stdout: String::from_utf8_lossy(&base.stdout).into_owned(),
        wrap_stdout: String::from_utf8_lossy(&wrap.stdout).into_owned(),
        tree_before,
        proj,
        _tmp: tmp,
    }
}

fn text_sha(obj: &Path) -> String {
    let out = Command::new("objcopy")
        .args(["-O", "binary", "--only-section=.text"])
        .arg(obj)
        .arg("/dev/stdout")
        .output()
        .expect("spawn objcopy");
    assert!(out.status.success(), "objcopy failed");
    sha256_hex(&out.stdout)
}

fn ar_member(archive: &Path, dir: &Path, needle: &str) -> PathBuf {
    fs::create_dir_all(dir).expect("mkdir ar dir");
    let st = Command::new("ar")
        .arg("x")
        .arg(archive)
        .current_dir(dir)
        .status()
        .expect("spawn ar");
    assert!(st.success(), "ar x failed");
    fs::read_dir(dir)
        .expect("read ar dir")
        .flatten()
        .map(|e| e.path())
        .find(|p| p.to_string_lossy().contains(needle))
        .unwrap_or_else(|| panic!("no member {needle}"))
}

/// Ablation(New == Old): wrapper `torin_layout_pass` `.text` equals `emit-archive --whole-module`.
fn assert_ablation_equals_whole_module(b: &Built) {
    let ea = b.proj.join("ea");
    fs::create_dir_all(&ea).expect("mkdir ea");
    let out = Command::new(zero_cli_bin())
        .current_dir(&b.proj)
        .args(["emit-archive", "--src", "src/kernels.rs", "--out"])
        .arg(&ea)
        .args([
            "--lib-name",
            "kk",
            "--cargo-directives",
            "--tv",
            "--whole-module",
        ])
        .output()
        .expect("spawn emit-archive");
    assert!(
        out.status.success(),
        "emit-archive: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let wrap_ar = fs::read_dir(find_manifest(&b.wrap_target).parent().expect("shadow dir"))
        .expect("read shadow")
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|x| x == "a"))
        .expect("wrap archive");
    let w = ar_member(&wrap_ar, &b.proj.join("ab_w"), "torin_layout_pass");
    let e = ar_member(
        &ea.join("libkk.a"),
        &b.proj.join("ab_e"),
        "torin_layout_pass",
    );
    assert_eq!(
        text_sha(&w),
        text_sha(&e),
        "wrapper .text != whole-module .text"
    );
}

#[test]
fn law1_and_law2_unmodified_torin_dropin_witness_first_telemetry() {
    let b = build_both();
    // Law 1: 0-ULP parity + working-tree immutability.
    assert!(
        b.wrap_stdout.starts_with("I3 total="),
        "stdout: {}",
        b.wrap_stdout
    );
    assert_eq!(b.wrap_stdout, b.base_stdout, "0-ULP output parity failed");
    assert_eq!(
        snapshot_tree(&b.proj),
        b.tree_before,
        "working tree mutated"
    );
    // Law 1: live AVX2 %ymm call edges via nm + objdump.
    let base_nm = tool_out("nm", &[], &b.base_bin);
    let wrap_nm = tool_out("nm", &[], &b.wrap_bin);
    assert!(
        !base_nm.contains("__zero_wrap_"),
        "baseline has wrap symbol"
    );
    for f in ["torin_layout_pass", "torin_abs_mask"] {
        assert!(
            wrap_nm
                .lines()
                .any(|l| l.contains("__zero_wrap_") && l.contains(f)),
            "missing __zero_wrap_ {f}"
        );
    }
    let dis = tool_out("objdump", &["-d", "--no-show-raw-insn"], &b.wrap_bin);
    for (f, needles) in [
        ("torin_abs_mask", &["%ymm"][..]),
        ("torin_layout_pass", &["%ymm", "vpermq", "vpshufd"][..]),
    ] {
        let body: Vec<&str> = dis
            .split("\n\n")
            .filter(|s| s.contains("__zero_wrap_") && s.contains(&format!("{f}>:")))
            .collect();
        assert_eq!(body.len(), 1, "{f} body not found");
        for n in needles {
            assert!(body[0].contains(n), "no {n} in wrapped {f}");
        }
    }
    let relocs = tool_out("objdump", &["-R"], &b.wrap_bin);
    for f in ["torin_layout_pass", "torin_abs_mask"] {
        verify_sym_called(&wrap_nm, &dis, &relocs, f);
    }
    assert_ablation_equals_whole_module(&b);
    // Law 2: witness-first manifest telemetry.
    let manifest = fs::read_to_string(find_manifest(&b.wrap_target)).expect("manifest");
    let (dom, ms) = manifest_entry(&manifest, "torin_abs_mask");
    assert_eq!(dom, WITNESS_TV_DOMAIN);
    assert!(
        ms.is_some_and(|m| m < 50),
        "torin_abs_mask witness_z3_ms={ms:?}"
    );
    for f in [
        "clamp_bound",
        "resolve_axis",
        "merge_area",
        "image_pipe_pass",
    ] {
        assert!(
            !wrap_nm
                .lines()
                .any(|l| l.contains("__zero_wrap_") && l.contains(f)),
            "non-AVX2 kernel {f} should not splice by default"
        );
        assert!(
            !manifest.contains(&format!("\"fn_name\":\"{f}\"")),
            "non-AVX2 kernel {f} should not appear in default manifest"
        );
    }
    // Honest fallback labelling: a kernel without a witness proof never claims the domain.
    let (ld, lm) = manifest_entry(&manifest, "torin_layout_pass");
    assert_eq!(
        ld == WITNESS_TV_DOMAIN,
        lm.is_some(),
        "label/telemetry mismatch"
    );
    assert!(
        ld == WITNESS_TV_DOMAIN || ld == "z3_qf_bv_emitted_bytes_unsat",
        "torin_layout_pass shipped without a proof: {ld}"
    );
    eprintln!("I3 manifest torin_layout_pass domain={ld} witness_z3_ms={lm:?}");
    // Counterfactual: ZERO_WRAP_ALL_FNS=1 forces leaf helpers to splice with WITNESS_TV_DOMAIN.
    let all_tmp = TempDir::new("l2all");
    write_file(&all_tmp.path.join("Cargo.toml"), CARGO_TOML);
    write_file(&all_tmp.path.join("src/kernels.rs"), KERNELS_RS);
    write_file(&all_tmp.path.join("src/main.rs"), MAIN_RS);
    let tall = all_tmp.path.join("target_all");
    let all_out = run_zero_cargo(&all_tmp.path, &tall, "1", &[("ZERO_WRAP_ALL_FNS", "1")]);
    assert!(
        all_out.status.success(),
        "wrap-all: {}",
        String::from_utf8_lossy(&all_out.stderr)
    );
    let all_json = fs::read_to_string(find_manifest(&tall)).expect("manifest all");
    for f in [
        "clamp_bound",
        "resolve_axis",
        "merge_area",
        "image_pipe_pass",
    ] {
        let (d, m) = manifest_entry(&all_json, f);
        assert_eq!(
            d, WITNESS_TV_DOMAIN,
            "{f} not witness-proven under wrap-all"
        );
        assert!(m.is_some(), "{f} missing witness_z3_ms under wrap-all");
    }
    // Counterfactual: TV off must not produce witness-domain telemetry.
    let off_tmp = TempDir::new("l2off");
    write_file(&off_tmp.path.join("Cargo.toml"), CARGO_TOML);
    write_file(&off_tmp.path.join("src/kernels.rs"), KERNELS_RS);
    write_file(&off_tmp.path.join("src/main.rs"), MAIN_RS);
    let toff = off_tmp.path.join("target_off");
    let off = run_zero_cargo(&off_tmp.path, &toff, "1", &[("ZERO_WRAP_TV", "off")]);
    assert!(
        off.status.success(),
        "tv-off: {}",
        String::from_utf8_lossy(&off.stderr)
    );
    let off_json = fs::read_to_string(find_manifest(&toff)).expect("manifest off");
    let (od, om) = manifest_entry(&off_json, "torin_abs_mask");
    assert_eq!(od, TV_DISABLED_DOMAIN, "TV=off must stamp disabled domain");
    assert!(
        !od.starts_with("z3_"),
        "TV=off must never claim z3_* domain"
    );
    assert_eq!(om, None);
    // Law 1: quiet pinned Core-0 timing vs rustc -O3 (alternating rounds, best-of).
    let (mut base_best, mut wrap_best) = (f64::MAX, f64::MAX);
    for _ in 0..7 {
        base_best = base_best.min(bench_ns(&b.base_bin, true));
        wrap_best = wrap_best.min(bench_ns(&b.wrap_bin, true));
    }
    let speedup = base_best / wrap_best;
    eprintln!(
        "I3 torin_layout_pass base_ns={base_best:.1} wrap_ns={wrap_best:.1} speedup={speedup:.3}x"
    );
    assert!(
        speedup >= 1.00,
        "torin_layout_pass speedup {speedup:.3}x < 1.00x vs rustc -O3"
    );
}

struct Kernel {
    bundle: CertifiedFunctionBundle,
}

fn compile_kernel(name: &str) -> Kernel {
    let module = parse_rust_module(KERNELS_RS).expect("parse kernels");
    let f = module
        .functions
        .iter()
        .find(|f| f.name == name)
        .expect("kernel");
    let bundle = compile_and_verify_function(f, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
        .expect("compile_and_verify_function");
    Kernel { bundle }
}

fn x86(b: &CertifiedFunctionBundle) -> &zero::asm::CompiledX86 {
    let (CertifiedArtifact::X86Object(c) | CertifiedArtifact::X86Exec(c)) = &b.artifact else {
        panic!("x86 artifact expected");
    };
    c
}

fn mutate(b: &CertifiedFunctionBundle, pos: usize, new: u8) -> Option<CertifiedFunctionBundle> {
    let c = x86(b);
    let orig = c.code_bytes[pos];
    let elf = patch_elf64_rel_text_byte(&c.elf_bytes, pos, orig, new).ok()?;
    let mut out = b.clone();
    let (CertifiedArtifact::X86Object(m) | CertifiedArtifact::X86Exec(m)) = &mut out.artifact
    else {
        return None;
    };
    m.elf_bytes = elf;
    m.code_bytes[pos] = new;
    Some(out)
}

fn witness_verdict(b: &CertifiedFunctionBundle) -> Option<TvVerdict> {
    let c = x86(b);
    let ir = &b.opt.optimized.func;
    let low: &LoweredFunction = &b.lowered;
    let w = emit_untrusted_witness(ir, low, &c.witness).ok()?;
    verify_with_witness(ir, &c.elf_bytes, &w, 15_000)
        .ok()
        .map(|r| r.verdict)
}

fn assert_seam_fails_closed(
    label: &str,
    clean: &CertifiedFunctionBundle,
    bad: &CertifiedFunctionBundle,
) {
    assert!(
        matches!(witness_verdict(bad), Some(TvVerdict::Counterexample(_))),
        "{label}: witness"
    );
    let mut ok = clean.clone();
    let proven = verify_tv_bounded(&mut ok).expect("clean seam");
    assert!(
        proven.is_some(),
        "{label}: clean bundle must prove via witness"
    );
    assert_eq!(ok.proof.trust_boundary.byte_tv_domain, WITNESS_TV_DOMAIN);
    let mut bad_b = bad.clone();
    let err = verify_tv_bounded(&mut bad_b).expect_err("mutated bundle must fail closed");
    assert!(
        err.contains("witness_bisim counterexample"),
        "{label}: {err}"
    );
    assert_ne!(
        bad_b.proof.trust_boundary.byte_tv_domain, WITNESS_TV_DOMAIN,
        "{label}: label"
    );
}

#[test]
fn law3_one_byte_text_and_ripconst_mutation_fail_closed_without_fallback() {
    assert!(
        env::var("ZERO_WRAP_TV").is_err(),
        "ZERO_WRAP_TV must be unset"
    );
    // 3a: 1 byte of .text[..code_len] on an integer kernel, witness byte-identical.
    let ik = compile_kernel("image_pipe_pass");
    let clean_c = x86(&ik.bundle);
    assert_eq!(
        witness_verdict(&ik.bundle),
        Some(TvVerdict::ProvenEquivalent)
    );
    let mut hit = None;
    'scan: for pos in 0..clean_c.witness.layout.code_len {
        let orig = clean_c.code_bytes[pos];
        if (0x40..=0x4f).contains(&orig) {
            continue;
        }
        for delta in [0x01u8, 0x08, 0x10] {
            if let Some(bad) = mutate(&ik.bundle, pos, orig ^ delta)
                && matches!(witness_verdict(&bad), Some(TvVerdict::Counterexample(_)))
            {
                hit = Some(bad);
                break 'scan;
            }
        }
    }
    let bad_text = hit.expect("a 1-byte .text mutation must yield Counterexample");
    assert_seam_fails_closed("text", &ik.bundle, &bad_text);
    // 3b: 1 byte of .text[code_len..] (RipConst pool) on torin_abs_mask.
    let fk = compile_kernel("torin_abs_mask");
    let fc = x86(&fk.bundle);
    assert!(
        fc.code_bytes.len() > fc.witness.layout.code_len,
        "no RipConst pool"
    );
    let pool_pos = fc.code_bytes.len() - 1;
    let bad_pool = mutate(&fk.bundle, pool_pos, fc.code_bytes[pool_pos] ^ 0x01)
        .expect("patch RipConst pool byte");
    assert_seam_fails_closed("ripconst", &fk.bundle, &bad_pool);
}

fn rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in fs::read_dir(dir).expect("read_dir").flatten() {
        let p = e.path();
        if p.is_dir() {
            rs_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

#[test]
fn law4_tissue_and_hygiene_lock() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    rs_files(&root.join("src"), &mut files);
    assert!(files.len() > 100);
    let caps: [(&str, u64); 6] = [
        ("src/tv/smt2_tactics/", 25_000),
        ("src/cli/cargo_wrap/", 18_000),
        ("src/tv/witness_bisim/", 18_000),
        ("src/tv/x86_decode/cutpoint/mod.rs", 28_000),
        ("src/tv/x86_decode/cutpoint/dispatch.rs", 18_000),
        ("src/", 40_000),
    ];
    let mut seen = [0usize; 6];
    for p in &files {
        let rel = p
            .strip_prefix(&root)
            .expect("rel")
            .to_string_lossy()
            .into_owned();
        let bytes = fs::read(p).expect("read");
        let len = bytes.len() as u64;
        assert!(bytes.is_ascii(), "non-ASCII in {rel}");
        let text = String::from_utf8(bytes).expect("utf8");
        assert!(!text.contains("freya"), "freya in {rel}");
        for (i, (prefix, cap)) in caps.iter().enumerate() {
            if rel.starts_with(prefix) {
                seen[i] += 1;
                assert!(len < *cap, "{rel} is {len} B >= {cap} B");
            }
        }
        for line in text.lines() {
            let t = line.trim_start();
            if t.starts_with("//") || line.contains("for pat in [") {
                continue;
            }
            for banned in ["#[allow(", "#[expect(", ".clamp("] {
                assert!(!line.contains(banned), "{banned} in {rel}: {line}");
            }
        }
    }
    assert!(
        seen.iter().all(|&n| n > 0),
        "cap table missed a path: {seen:?}"
    );
    let mut tests = Vec::new();
    rs_files(&root.join("tests"), &mut tests);
    for p in tests {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with("v0413_") {
            let txt = fs::read_to_string(&p).expect("read test");
            assert!(
                !txt.contains(&format!("#[{}]", "ignore")),
                "ignore in {name}"
            );
        }
    }
}

#[test]
fn law5_zero_cargo_build_and_default_unset_fail_closed_refuses_splicing() {
    assert!(
        env::var("ZERO_WRAP_TV").is_err(),
        "ZERO_WRAP_TV must be unset"
    );
    // 5a. Seam fail-closed by default (ZERO_WRAP_TV unset) on injected Unknown/timeout/Z3Error.
    let k = compile_kernel("torin_abs_mask");
    let mut b_unknown = k.bundle.clone();
    b_unknown.proof.trust_boundary.byte_tv_domain = "tcb_default".to_owned();
    let err_unknown = verify_tv_bounded_with(
        &mut b_unknown,
        |_| {
            Ok(Ok(WitnessBisimReceipt {
                verified_steps: 1,
                total_z3_ms: 0,
                max_step_ms: 0,
                verdict: TvVerdict::Unknown("injected".to_owned()),
            }))
        },
        |_| Err("Z3 byte-level TV wall budget exceeded (10000ms)".to_owned()),
    )
    .expect_err("default unset ZERO_WRAP_TV must fail closed on fallback timeout");
    assert!(
        err_unknown.contains("wall budget exceeded"),
        "{err_unknown}"
    );
    assert!(
        !b_unknown
            .proof
            .trust_boundary
            .byte_tv_domain
            .starts_with("z3_")
    );

    let mut b_wall = k.bundle.clone();
    let err_wall = verify_tv_bounded_with(
        &mut b_wall,
        |_| Err("TV wall timeout".to_owned()),
        |_| panic!("witness wall timeout must fail closed without calling fallback"),
    )
    .expect_err("witness wall timeout must fail closed");
    assert!(err_wall.contains("TV wall timeout"), "{err_wall}");

    let mut b_z3 = k.bundle.clone();
    let err_z3 = verify_tv_bounded_with(
        &mut b_z3,
        |_| Ok(Err(TvError::Z3Protocol("injected z3 failure".to_owned()))),
        |_| panic!("witness Z3Protocol must fail closed without calling fallback"),
    )
    .expect_err("witness Z3Protocol must fail closed");
    assert!(err_z3.contains("witness_bisim failed"), "{err_z3}");

    // 5b. Unmodified zero-build.rs `zero cargo build --release --offline` + refused-splice counterfactual.
    let tmp = TempDir::new("l5build");
    let proj = tmp.path.clone();
    write_file(&proj.join("Cargo.toml"), CARGO_TOML);
    write_file(&proj.join("src/kernels.rs"), KERNELS_RS);
    write_file(&proj.join("src/main.rs"), MAIN_RS);
    let tb = proj.join("target_base");
    let base_out = run_zero_cargo_cmd(&proj, &tb, "0", &["build", "--release", "--offline"], &[]);
    assert!(
        base_out.status.success(),
        "base build: {}",
        String::from_utf8_lossy(&base_out.stderr)
    );
    let tree_before = snapshot_tree(&proj);
    let base_run = Command::new(tb.join("release/ks_i3"))
        .output()
        .expect("run base");
    assert!(base_run.status.success());

    let tw = proj.join("target_wrap");
    let wrap_out = run_zero_cargo_cmd(&proj, &tw, "1", &["build", "--release", "--offline"], &[]);
    assert!(
        wrap_out.status.success(),
        "wrap build: {}",
        String::from_utf8_lossy(&wrap_out.stderr)
    );
    let wrap_run = Command::new(tw.join("release/ks_i3"))
        .output()
        .expect("run wrap");
    assert!(wrap_run.status.success());
    assert_eq!(
        wrap_run.stdout, base_run.stdout,
        "build 0-ULP parity failed"
    );
    assert!(tool_out("nm", &[], &tw.join("release/ks_i3")).contains("__zero_wrap_"));

    let tref = proj.join("target_refused");
    let ref_out = run_zero_cargo_cmd(
        &proj,
        &tref,
        "1",
        &["build", "--release", "--offline"],
        &[("ZERO_TV_Z3", "/bin/false")],
    );
    assert!(
        ref_out.status.success(),
        "refused-tv build: {}",
        String::from_utf8_lossy(&ref_out.stderr)
    );
    let ref_run = Command::new(tref.join("release/ks_i3"))
        .output()
        .expect("run refused");
    assert!(ref_run.status.success());
    assert_eq!(ref_run.stdout, base_run.stdout, "fallback parity failed");
    let ref_nm = tool_out("nm", &[], &tref.join("release/ks_i3"));
    assert!(
        !ref_nm.contains("__zero_wrap_"),
        "default ZERO_WRAP_TV unset must refuse splicing when Z3 fails"
    );
    assert_eq!(snapshot_tree(&proj), tree_before, "working tree mutated");
}
