#![forbid(unsafe_code)]

//! Gate `v0.4.16` Wave-2 Lane `O_W2A` (`&str`, lifetime-only `<'a>`, and `static_buf_below_avx2_width`) laws:
//! (1) End-to-end `zero cargo` (`#![forbid(unsafe_code)]`) splicing + 0-ULP parity on `&str`
//!     (including `&'a str` and crate-local `str` / `&str` type aliases) and lifetime-only
//!     `<'a>` / `<'a, 'b> where 'a: 'b` functions, plus dynamic `&'a [u8]` AVX2 byte-scan parity.
//! (2) Counterfactual UB & E0015 guards: `&mut str`, `<T>`, `<const N: usize>`, `where T: ...`,
//!     and `const fn` are strictly rejected (`assert_ne!` vs valid `&str` / `<'a>`).
//! (3) General physics law `static_buf_below_avx2_width`: `[u8; 6]` (`struct Addr6([u8; 6])`),
//!     `[u8; 8]`, and `[u8; 16]` downgrade to `OffloadTier::NativeElf` (`static_buf_below_avx2_width`)
//!     and do not splice in default mode, while dynamic `&[u8]` and `[u8; 64]` hit
//!     `OffloadTier::Avx2OffloadRecommended` (`assert_ne!`).
//! (4) Hygiene: all `cargo_wrap/*.rs < 18,000 B`, `offload_tier.rs < 40,000 B`, pure 7-bit ASCII,
//!     zero crate/kernel hardcoding, zero `.clamp(` or lint/test suppressions.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use zero::cli::cargo_wrap::bridge::build_bridge_spec;
use zero::cli::cargo_wrap::discover::discover_crate_tree;
use zero::cli::cargo_wrap::tv_seam::WITNESS_TV_DOMAIN;
use zero::cli::offload_tier::{OffloadTier, compile_and_classify_native_elf};
use zero::cli::verify_x86_bundle_bytes;
use zero::fe::mir_bridge::compile_source_via_rustc_mir;
use zero::ir::Op;
use zero::tv::TvVerdict;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            env::temp_dir().join(format!("zero_v0416_w2a_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn zero_cli_bin() -> PathBuf {
    let exe = env::current_exe().expect("current_exe");
    let prof_dir = exe.parent().and_then(Path::parent).expect("profile dir");
    let rel = prof_dir
        .parent()
        .expect("target dir")
        .join("release/zero-cli");
    if rel.is_file() {
        return rel;
    }
    let dbg = prof_dir.join("zero-cli");
    assert!(dbg.is_file(), "missing zero-cli near {}", exe.display());
    dbg
}

fn write_file(path: &Path, contents: &str) {
    fs::create_dir_all(path.parent().expect("parent")).expect("mkdir parent");
    fs::write(path, contents).expect("write file");
}

fn run_zero_cargo(proj: &Path, target: &Path, wrap: &str, extra: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(zero_cli_bin());
    cmd.current_dir(proj)
        .arg("cargo")
        .args(["run", "--release", "--offline"])
        .env("CARGO_TARGET_DIR", target)
        .env("ZERO_WRAP", wrap)
        .env_remove("ZERO_WRAP_ALL_FNS")
        .env_remove("ZERO_WRAP_TV")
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

fn find_manifests(target: &Path) -> Vec<String> {
    fn walk(dir: &Path, hits: &mut Vec<String>) {
        let Ok(rd) = fs::read_dir(dir) else {
            return;
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, hits);
            } else if p
                .file_name()
                .is_some_and(|n| n == "zero_wrap_manifest.json")
            {
                hits.push(fs::read_to_string(&p).expect("read manifest"));
            }
        }
    }
    let mut hits = Vec::new();
    walk(target, &mut hits);
    hits
}

fn manifest_entry(json: &str, fn_name: &str) -> (String, Option<u64>) {
    let key = format!("\"fn_name\":\"{fn_name}\"");
    let at = json
        .find(&key)
        .unwrap_or_else(|| panic!("{fn_name} missing from manifest: {json}"));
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

fn nm_out(bin: &Path) -> String {
    let out = Command::new("nm").arg(bin).output().expect("spawn nm");
    assert!(out.status.success(), "nm failed");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn law1_str_and_lifetime_only_generics_splice_and_0ulp_parity() {
    let tmp = TempDir::new("str_lt_ok");
    let proj = &tmp.path;
    write_file(
        &proj.join("Cargo.toml"),
        "[package]\nname = \"str_lt_ok\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.release]\nopt-level = 3\n",
    );
    write_file(
        &proj.join("src/main.rs"),
        r#"#![forbid(unsafe_code)]

pub type StrAlias = str;
pub type TextRef<'a> = &'a str;

#[inline(never)]
pub fn count_chars_wrap<'a>(s: &'a str) -> u32 {
    let mut n = 0u32;
    for ch in s.chars() {
        if (ch as u32) < 128 {
            n = n.wrapping_add(1);
        }
    }
    n
}

#[inline(never)]
pub fn has_nul_chars(s: &StrAlias) -> bool {
    for ch in s.chars() {
        if ch == '\0' {
            return true;
        }
    }
    false
}

#[inline(never)]
pub fn all_ascii_chars(s: TextRef<'_>) -> bool {
    s.chars().all(|c| (c as u32) < 128)
}

#[inline(never)]
pub fn pack_u32_lt<'a, 'b>(src: &'a [u32; 8], out: &'b mut [u32; 8]) where 'a: 'b {
    for k in 0..8usize {
        out[k] = src[k] ^ 0x5A5A_A5A5u32;
    }
}

fn main() {
    let mut out = [0u32; 8];
    pack_u32_lt(&[1, 2, 3, 4, 5, 6, 7, 8], &mut out);
    let long_ascii = std::hint::black_box(
        "abcdefghijklmnopqrstuvwxyz0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    );
    let long_non_ascii = std::hint::black_box(
        "abcdefghijklmnopqrstuvwxyz0123456789_\u{03bb}ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    );
    println!(
        "{} {} {} {} {} {} {} {} {}",
        count_chars_wrap("hello\u{00e9}world"),
        has_nul_chars("abc\0def"),
        has_nul_chars("abcdef"),
        all_ascii_chars("ascii_only_123"),
        all_ascii_chars("non_ascii_\u{03bb}"),
        all_ascii_chars(long_ascii),
        all_ascii_chars(long_non_ascii),
        out[0],
        out[7],
    );
}
"#,
    );

    let tb = proj.join("target_base");
    let td = proj.join("target_def");
    let ta = proj.join("target_all");
    let base = run_zero_cargo(proj, &tb, "0", &[]);
    let def = run_zero_cargo(proj, &td, "1", &[]);
    let all = run_zero_cargo(proj, &ta, "1", &[("ZERO_WRAP_ALL_FNS", "1")]);
    assert!(base.status.success(), "base failed");
    assert!(
        def.status.success(),
        "default wrap failed: {}",
        String::from_utf8_lossy(&def.stderr)
    );
    assert!(
        all.status.success(),
        "wrap-all failed: {}",
        String::from_utf8_lossy(&all.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&def.stdout),
        String::from_utf8_lossy(&base.stdout),
        "default 0-ULP parity failed"
    );
    assert_eq!(
        String::from_utf8_lossy(&all.stdout),
        String::from_utf8_lossy(&base.stdout),
        "wrap-all 0-ULP parity failed"
    );

    let def_nm = nm_out(&td.join("release/str_lt_ok"));
    let all_nm = nm_out(&ta.join("release/str_lt_ok"));
    assert!(
        def_nm
            .lines()
            .any(|l| l.contains("__zero_wrap_") && l.contains("pack_u32_lt")),
        "lifetime-only AVX2 pack_u32_lt must splice by default:\n{def_nm}"
    );
    for fn_name in [
        "count_chars_wrap",
        "has_nul_chars",
        "all_ascii_chars",
        "pack_u32_lt",
    ] {
        assert!(
            all_nm
                .lines()
                .any(|l| l.contains("__zero_wrap_") && l.contains(fn_name)),
            "{fn_name} must splice under ZERO_WRAP_ALL_FNS=1:\n{all_nm}"
        );
        let man = find_manifests(&ta).join("\n");
        let (dom, ms) = manifest_entry(&man, fn_name);
        if fn_name == "all_ascii_chars" {
            assert_eq!(
                dom, "z3_qf_bv_emitted_bytes_unsat",
                "{fn_name} domain mismatch"
            );
        } else {
            assert_eq!(dom, WITNESS_TV_DOMAIN, "{fn_name} domain mismatch");
            assert!(ms.is_some(), "{fn_name} missing witness_z3_ms");
        }
    }

    // Also verify dynamic &'a [u8] AVX2 byte-scan discovery, ABI bridge, and Z3 equivalence.
    let dyn_probe = proj.join("src/dyn_scan.rs");
    let dyn_src = r#"
pub fn find_pct_lt<'a>(s: &'a [u8]) -> usize {
    let mut i = 0usize;
    while i < s.len() {
        if s[i] == 37 {
            break;
        }
        i += 1;
    }
    i
}

pub fn scan_str_param<'a>(s: &'a str) -> u32 {
    let mut n = 0u32;
    for ch in s.chars() {
        if (ch as u32) < 128 {
            n = n.wrapping_add(1);
        }
    }
    n
}
"#;
    write_file(&dyn_probe, dyn_src);
    let tree = discover_crate_tree(&dyn_probe).expect("discover dyn_probe");
    let rmod = compile_source_via_rustc_mir("dyn_scan", dyn_src).expect("compile dyn_scan MIR");

    let scan_df = tree
        .fns
        .iter()
        .find(|f| f.fn_name == "find_pct_lt")
        .expect("find_pct_lt discovered");
    assert!(scan_df.eligible, "find_pct_lt<'a> must be eligible");
    let scan_ir = rmod
        .functions
        .iter()
        .find(|f| f.name == "find_pct_lt")
        .expect("find_pct_lt IR");
    let (mut scan_bundle, _elf, scan_assess) =
        compile_and_classify_native_elf(scan_ir).expect("compile find_pct_lt");
    assert_eq!(scan_assess.tier, OffloadTier::Avx2OffloadRecommended);
    let scan_spec = build_bridge_spec(
        &tree,
        scan_df,
        scan_ir,
        &scan_bundle.opt.optimized.func,
        &scan_bundle.lowered,
        "__zw_find_pct_lt",
    )
    .expect("bridge find_pct_lt");
    assert_eq!(scan_spec.bridge_params, "s: &[u8]");
    let rep = verify_x86_bundle_bytes(&mut scan_bundle, 60_000).expect("tv find_pct_lt");
    assert_eq!(rep.verdict, TvVerdict::ProvenEquivalent);

    let str_df = tree
        .fns
        .iter()
        .find(|f| f.fn_name == "scan_str_param")
        .expect("scan_str_param discovered");
    assert!(str_df.eligible, "scan_str_param<'a> must be eligible");
    let str_ir = rmod
        .functions
        .iter()
        .find(|f| f.name == "scan_str_param")
        .expect("scan_str_param IR");
    let (str_bundle, _elf, _str_assess) =
        compile_and_classify_native_elf(str_ir).expect("compile scan_str_param");
    let str_spec = build_bridge_spec(
        &tree,
        str_df,
        str_ir,
        &str_bundle.opt.optimized.func,
        &str_bundle.lowered,
        "__zw_scan_str_param",
    )
    .expect("bridge scan_str_param");
    assert_eq!(str_spec.bridge_params, "s: &str");
    assert!(
        str_spec.ret_expr.contains("s.as_bytes().as_ptr()")
            && str_spec.ret_expr.contains("s.as_bytes().len()"),
        "expected safe as_bytes bridge args, got: {}",
        str_spec.ret_expr
    );
}

#[test]
fn law2_counterfactual_mut_str_type_generic_const_fn_rejected() {
    let tmp = TempDir::new("cf_reject");
    let proj = &tmp.path;
    write_file(
        &proj.join("Cargo.toml"),
        "[package]\nname = \"cf_reject\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.release]\nopt-level = 3\n",
    );
    write_file(
        &proj.join("src/main.rs"),
        r#"#![forbid(unsafe_code)]

pub type MutStrAlias<'a> = &'a mut str;

#[inline(never)]
pub fn mut_str_bad(s: &mut str) -> usize {
    let mut n = 0usize;
    for ch in s.chars() {
        if (ch as u32) < 128 {
            n += 1;
        }
    }
    n
}

#[inline(never)]
pub fn mut_str_alias_bad(s: MutStrAlias<'_>) -> bool {
    !s.is_empty()
}

#[inline(never)]
pub fn type_generic_bad<T: Copy>(xs: &[T]) -> usize {
    xs.len()
}

#[inline(never)]
pub fn const_generic_bad<const N: usize>(xs: &[u8; N]) -> u8 {
    let mut acc = 0u8;
    let mut i = 0usize;
    while i < N {
        acc ^= xs[i];
        i += 1;
    }
    acc
}

#[inline(never)]
pub fn where_type_bad<'a, T>(s: &'a [u8], _tag: T) -> usize
where
    T: Copy,
{
    let mut acc = 0usize;
    for &b in s {
        acc = acc.wrapping_add(usize::from(b));
    }
    acc
}

#[inline(never)]
pub const fn const_fn_lt_bad<'a>(s: &'a [u8]) -> usize {
    let mut acc = 0usize;
    let mut i = 0usize;
    while i < s.len() {
        acc = acc.wrapping_add(s[i] as usize);
        i += 1;
    }
    acc
}

#[inline(never)]
pub fn good_imm_str<'a>(s: &'a str) -> bool {
    for ch in s.chars() {
        if ch == '\0' {
            return true;
        }
    }
    false
}

#[inline(never)]
pub fn good_lt_u32<'a>(src: &'a [u32; 8], out: &'a mut [u32; 8]) {
    for k in 0..8usize {
        out[k] = src[k] ^ 0xA5A5_5A5Au32;
    }
}

fn main() {
    let mut buf = String::from("hello");
    let mut arr = [1u32; 8];
    good_lt_u32(&[2u32; 8], &mut arr);
    const C: usize = const_fn_lt_bad(b"abc");
    println!(
        "{} {} {} {} {} {C} {} {}",
        mut_str_bad(&mut buf),
        mut_str_alias_bad(&mut buf),
        type_generic_bad(&[1u8, 2, 3]),
        const_generic_bad(&[1u8, 2, 3, 4]),
        where_type_bad(b"xyz", 9u8),
        good_imm_str("abc\0"),
        arr[0],
    );
}
"#,
    );

    let tb = proj.join("target_base");
    let tw = proj.join("target_wrap");
    let base = run_zero_cargo(proj, &tb, "0", &[]);
    let wrap = run_zero_cargo(proj, &tw, "1", &[("ZERO_WRAP_ALL_FNS", "1")]);
    assert!(base.status.success(), "base failed");
    assert!(
        wrap.status.success(),
        "wrap failed (E0015 / UB check): {}",
        String::from_utf8_lossy(&wrap.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&wrap.stdout),
        String::from_utf8_lossy(&base.stdout),
        "0-ULP parity failed"
    );

    let tree = discover_crate_tree(&proj.join("src/main.rs")).expect("discover main.rs");
    for rejected in [
        "type_generic_bad",
        "const_generic_bad",
        "where_type_bad",
        "const_fn_lt_bad",
    ] {
        let df = tree
            .fns
            .iter()
            .find(|f| f.fn_name == rejected)
            .unwrap_or_else(|| panic!("missing {rejected} in tree"));
        assert!(!df.eligible, "{rejected} must be ineligible");
    }

    let wrap_nm = nm_out(&tw.join("release/cf_reject"));
    for bad in [
        "mut_str_bad",
        "mut_str_alias_bad",
        "type_generic_bad",
        "const_generic_bad",
        "where_type_bad",
        "const_fn_lt_bad",
    ] {
        let bad_spliced = wrap_nm
            .lines()
            .any(|l| l.contains("__zero_wrap_") && l.contains(bad));
        assert!(!bad_spliced, "{bad} must NEVER splice:\n{wrap_nm}");
    }
    for good in ["good_imm_str", "good_lt_u32"] {
        let good_spliced = wrap_nm
            .lines()
            .any(|l| l.contains("__zero_wrap_") && l.contains(good));
        assert!(good_spliced, "{good} must splice:\n{wrap_nm}");
        assert_ne!(
            wrap_nm
                .lines()
                .any(|l| l.contains("__zero_wrap_") && l.contains("mut_str_bad")),
            good_spliced
        );
    }
}

#[test]
fn law3_static_buf_below_avx2_width_physics_guard() {
    let tmp = TempDir::new("static_lt32");
    let proj = &tmp.path;
    write_file(
        &proj.join("Cargo.toml"),
        "[package]\nname = \"static_lt32\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.release]\nopt-level = 3\n",
    );
    write_file(
        &proj.join("src/main.rs"),
        r#"#![forbid(unsafe_code)]

pub struct Addr6(pub [u8; 6]);

impl Addr6 {
    #[inline(never)]
    pub fn eq_addr6(&self, other: &Self) -> bool {
        let mut i = 0usize;
        while i < 6 {
            if self.0[i] != other.0[i] {
                return false;
            }
            i += 1;
        }
        true
    }
}

#[inline(never)]
pub fn eq_fixed_8(a: &[u8; 8], b: &[u8; 8]) -> bool {
    let mut i = 0usize;
    while i < 8 {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[inline(never)]
pub fn eq_fixed_16(a: &[u8; 16], b: &[u8; 16]) -> bool {
    let mut i = 0usize;
    while i < 16 {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[inline(never)]
pub fn pack_u32_32b(src: &[u32; 8], out: &mut [u32; 8]) {
    for k in 0..8usize {
        out[k] = src[k] ^ 0x5A5A_A5A5u32;
    }
}

fn main() {
    let a6 = Addr6([1, 2, 3, 4, 5, 6]);
    let b6 = Addr6([1, 2, 3, 4, 5, 6]);
    let a8 = [2u8; 8];
    let a16 = [3u8; 16];
    let s32 = [4u32; 8];
    let mut o32 = [0u32; 8];
    pack_u32_32b(&s32, &mut o32);
    println!(
        "{} {} {} {}",
        a6.eq_addr6(&b6),
        eq_fixed_8(&a8, &a8),
        eq_fixed_16(&a16, &a16),
        o32[0],
    );
}
"#,
    );

    let tb = proj.join("target_base");
    let td = proj.join("target_def");
    let base = run_zero_cargo(proj, &tb, "0", &[]);
    let def = run_zero_cargo(proj, &td, "1", &[]);
    assert!(base.status.success(), "base failed");
    assert!(
        def.status.success(),
        "default wrap failed: {}",
        String::from_utf8_lossy(&def.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&def.stdout),
        String::from_utf8_lossy(&base.stdout),
        "0-ULP parity failed"
    );

    let def_nm = nm_out(&td.join("release/static_lt32"));
    let ok32_spliced = def_nm
        .lines()
        .any(|l| l.contains("__zero_wrap_") && l.contains("pack_u32_32b"));
    assert!(
        ok32_spliced,
        "[u32; 8] (32 B) counterfactual must splice in default mode:\n{def_nm}"
    );
    for small in ["eq_addr6", "eq_fixed_8", "eq_fixed_16"] {
        let small_spliced = def_nm
            .lines()
            .any(|l| l.contains("__zero_wrap_") && l.contains(small));
        assert!(
            !small_spliced,
            "{small} (< 32 B) must NOT splice in default mode:\n{def_nm}"
        );
        assert_ne!(small_spliced, ok32_spliced);
    }

    // Direct SSOT assessment checks on MIR-lowered functions.
    let mir_src = r#"
pub struct Addr6(pub [u8; 6]);
impl Addr6 {
    pub fn eq_addr6(&self, other: &Self) -> bool {
        let mut i = 0usize;
        while i < 6 {
            if self.0[i] != other.0[i] {
                return false;
            }
            i += 1;
        }
        true
    }
}
pub fn eq_fixed_8(a: &[u8; 8], b: &[u8; 8]) -> bool {
    let mut i = 0usize;
    while i < 8 {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}
pub fn eq_fixed_64(a: &[u8; 64], b: &[u8; 64]) -> bool {
    let mut i = 0usize;
    while i < 64 {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}
pub fn find_pct_dyn(s: &[u8]) -> usize {
    let mut i = 0usize;
    while i < s.len() {
        if s[i] == 37 {
            break;
        }
        i += 1;
    }
    i
}
pub fn mixed_small_and_dyn(a: &[u8; 6], b: &[u8]) -> usize {
    let mut i = 0usize;
    while i < 6 && i < b.len() {
        if a[i] != b[i] {
            break;
        }
        i += 1;
    }
    i
}
"#;
    let rmod = compile_source_via_rustc_mir("static_guard", mir_src).expect("MIR compile");
    let assess_of = |tail: &str| {
        let f = rmod
            .functions
            .iter()
            .find(|f| f.name == tail || f.name.ends_with(&format!("::{tail}")))
            .unwrap_or_else(|| panic!("missing {tail}"));
        compile_and_classify_native_elf(f)
            .unwrap_or_else(|e| panic!("classify {tail} failed: {e}"))
            .2
    };
    let a_addr6 = assess_of("eq_addr6");
    let a_f8 = assess_of("eq_fixed_8");
    let a_f64 = assess_of("eq_fixed_64");
    let a_dyn = assess_of("find_pct_dyn");
    let a_mix = assess_of("mixed_small_and_dyn");
    for (name, a) in [("eq_addr6", &a_addr6), ("eq_fixed_8", &a_f8)] {
        assert_eq!(a.tier, OffloadTier::NativeElf, "{name} tier mismatch");
        assert_eq!(
            a.reason, "static_buf_below_avx2_width",
            "{name} reason mismatch"
        );
    }
    assert_eq!(a_f64.tier, OffloadTier::Avx2OffloadRecommended);
    assert_eq!(a_dyn.tier, OffloadTier::Avx2OffloadRecommended);
    assert_ne!(a_addr6.tier, a_f64.tier);
    assert_ne!(a_f8.tier, a_dyn.tier);
    assert_ne!(
        a_mix.reason, "static_buf_below_avx2_width",
        "mixed static <32B + dynamic slice must NOT trigger static_buf_below_avx2_width"
    );
    assert!(!rmod.functions.iter().any(|f| {
        f.nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. }))
            && f.name == "find_pct_dyn"
    }));
}

#[test]
fn law4_w2a_hygiene_sizes_ascii_and_zero_hardcoding() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    for e in fs::read_dir(root.join("src/cli/cargo_wrap")).expect("read_dir") {
        let p = e.expect("entry").path();
        if p.extension().is_some_and(|x| x == "rs") {
            files.push(p);
        }
    }
    let offload = root.join("src/cli/offload_tier.rs");
    let offload_meta = fs::metadata(&offload).expect("offload_tier meta");
    assert!(
        offload_meta.len() < 40_000,
        "offload_tier.rs exceeded 40KB: {}",
        offload_meta.len()
    );
    files.push(offload);

    let forbidden = [
        "macaddr",
        "MacAddr",
        "cesu8",
        "binascii",
        "urlencoding",
        "difflib",
        "hmac_sha512",
        "hmac-sha512",
        "hmac_sha256",
        "hmac-sha256",
        "cityhash",
        "minimal_lexical",
        "minimal-lexical",
        "crc24",
        "Crc24Hasher",
        ".clamp(",
        "#[allow(",
        "#[expect(",
        "#[ignore]",
    ];
    let mut checked = BTreeSet::new();
    for p in files {
        let s = p.to_string_lossy();
        if s.contains("/cargo_wrap/") {
            let meta = fs::metadata(&p).expect("meta");
            assert!(
                meta.len() < 18_000,
                "{} exceeded 18KB: {}",
                p.display(),
                meta.len()
            );
        }
        let text = fs::read_to_string(&p).expect("read rs");
        assert!(text.is_ascii(), "non-ASCII byte in {}", p.display());
        for pat in forbidden {
            assert!(
                !text.contains(pat),
                "forbidden `{pat}` found in {}",
                p.display()
            );
        }
        checked.insert(p);
    }
    assert!(checked.len() >= 15);
}

#[test]
fn law5_rust_2018_non_mod_rs_transitive_shadowing() {
    use zero::cli::cargo_wrap::splice::write_shadow_tree;

    let tmp = TempDir::new("r2018_transitive");
    let proj = &tmp.path;
    write_file(
        &proj.join("Cargo.toml"),
        "[package]\nname = \"r2018_mod\"\nversion = \"0.1.0\"\nedition = \"2018\"\n\n[profile.release]\nopt-level = 3\n",
    );
    write_file(
        &proj.join("src/lib.rs"),
        "#![forbid(unsafe_code)]\npub mod common;\npub mod reader;\npub mod dirmod;\n",
    );
    write_file(
        &proj.join("src/common.rs"),
        r#"#[inline(never)]
pub fn count_ascii_spaces(bytes: &[u8]) -> usize {
    for (i, &b) in bytes.iter().enumerate() {
        if b != b' ' && b != b'\t' {
            return i;
        }
    }
    bytes.len()
}
"#,
    );
    write_file(
        &proj.join("src/reader.rs"),
        "pub mod sub;\npub mod nested;\n",
    );
    write_file(
        &proj.join("src/reader/sub.rs"),
        "pub fn sub_tag() -> u32 { 7 }\n",
    );
    write_file(&proj.join("src/reader/nested.rs"), "pub mod leaf;\n");
    write_file(
        &proj.join("src/reader/nested/leaf.rs"),
        "pub fn leaf_tag() -> u32 { 35 }\n",
    );
    write_file(&proj.join("src/dirmod/mod.rs"), "pub mod item;\n");
    write_file(
        &proj.join("src/dirmod/item.rs"),
        "pub fn dir_tag() -> u32 { 11 }\n",
    );
    write_file(
        &proj.join("src/main.rs"),
        r#"fn main() {
    let a = r2018_mod::common::count_ascii_spaces(b"   \t\tXYZ");
    let b = r2018_mod::reader::sub::sub_tag();
    let c = r2018_mod::reader::nested::leaf::leaf_tag();
    let d = r2018_mod::dirmod::item::dir_tag();
    println!("{a}:{}:{}:{}", b + c, d, r2018_mod::common::count_ascii_spaces(&[b' '; 64]));
}
"#,
    );

    let tree = discover_crate_tree(&proj.join("src/lib.rs")).expect("discover lib.rs");
    let sh_dir = proj.join("shadow_probe");
    let plan = write_shadow_tree(&tree, &sh_dir, &[]).expect("write_shadow_tree");
    let sh_reader = plan.shadow_src_root.join("reader.rs");
    let sh_nested = plan.shadow_src_root.join("reader/nested.rs");
    let sh_dirmod = plan.shadow_src_root.join("dirmod/mod.rs");
    let sh_leaf = plan.shadow_src_root.join("reader/nested/leaf.rs");
    assert!(
        sh_reader.is_file(),
        "Rust 2018 non-mod.rs directory module reader.rs must be transitively shadowed"
    );
    assert!(
        sh_nested.is_file(),
        "Multi-hop non-mod.rs module reader/nested.rs must be transitively shadowed"
    );
    assert!(
        !sh_dirmod.exists(),
        "mod.rs-style dirmod/mod.rs without spliced children must NOT need shadowing"
    );
    assert!(
        !sh_leaf.exists(),
        "Leaf module without child mods must NOT need shadowing"
    );
    assert_ne!(sh_reader.is_file(), sh_dirmod.exists());
    let reader_txt = fs::read_to_string(&sh_reader).expect("read shadowed reader.rs");
    assert!(
        reader_txt.contains("#[path = ") && reader_txt.contains("sub.rs"),
        "shadowed reader.rs must rewrite child mod sub with exact #[path]:\n{reader_txt}"
    );
    assert!(
        reader_txt.contains(&sh_nested.display().to_string()),
        "shadowed reader.rs must point mod nested to shadowed reader/nested.rs:\n{reader_txt}"
    );

    let tb = proj.join("tgt_base");
    let tw = proj.join("tgt_wrap");
    let base = run_zero_cargo(proj, &tb, "0", &[]);
    let wrap = run_zero_cargo(proj, &tw, "1", &[("ZERO_WRAP_ALL_FNS", "1")]);
    assert!(
        base.status.success(),
        "base failed: {}",
        String::from_utf8_lossy(&base.stderr)
    );
    assert!(
        wrap.status.success(),
        "wrap failed (must have 0 E0583): {}",
        String::from_utf8_lossy(&wrap.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&wrap.stdout),
        String::from_utf8_lossy(&base.stdout),
        "0-ULP parity failed on Rust 2018 non-mod.rs crate"
    );
    let manifests = find_manifests(&tw);
    assert!(
        manifests
            .iter()
            .any(|m| m.contains("\"fn_name\":\"count_ascii_spaces\"")),
        "missing count_ascii_spaces in manifest: {manifests:?}"
    );
    let wrap_nm = nm_out(&tw.join("release/r2018_mod"));
    assert!(
        wrap_nm
            .lines()
            .any(|l| l.contains("__zero_wrap_") && l.contains("count_ascii_spaces")),
        "missing spliced symbol in release binary:\n{wrap_nm}"
    );
}
