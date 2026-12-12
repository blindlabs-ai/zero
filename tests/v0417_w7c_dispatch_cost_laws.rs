#![forbid(unsafe_code)]

//! Gate `v0.4.17` Wave-7 Lane `O_W7C`:
//! - Release `overflow-checks=off` MIR emission counterfactuals + live `zero cargo` wrapping math.
//! - Lean-grounded 0D `DispatchCost` gate rejecting `#[inline]` trivial leaves while admitting
//!   `NibbleLut` and 2-buffer Qdrant reductions (`DotInt`, `XorPopcnt`, `Cosine3`).
//! - `ZERO_ALLOW_FP_ASSOC` fail-closed gate (`false` default vs `"1"` opt-in) and bridge parity
//!   for `(&[u8], &[u8]) -> i32`, `(&[f32], &[f32]) -> f32`, `(&[u64], &[u64]) -> usize`.

#[path = "common/rng.rs"]
mod rng;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use rng::splitmix64;
use zero::asm::{LoweredOp, UnaryKind};
use zero::cli::cargo_wrap::args::{
    RustcInvocation, allow_fp_assoc_enabled, build_mir_emit_args, should_emit_overflow_checks_off,
};
use zero::cli::cargo_wrap::bridge::build_bridge_spec;
use zero::cli::cargo_wrap::bridge_emit::emit_hybrid_body;
use zero::cli::cargo_wrap::discover::discover_crate_tree;
use zero::cli::offload_tier::{
    DispatchCost, OffloadTier, compile_and_classify_native_elf, compute_0d_dispatch_cost,
    is_0d_dispatch_admissible,
};
use zero::fe::mir_bridge::compile_source_via_rustc_mir;
use zero::ir::ProofTier;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            env::temp_dir().join(format!("zero_v0417_w7c_{tag}_{}_{id}", std::process::id()));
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
        .env_remove("ZERO_ALLOW_FP_ASSOC")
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

fn mk_inv(flags: &[&str]) -> RustcInvocation {
    let mut argv = vec!["zero".to_owned(), "rustc".to_owned()];
    argv.extend(flags.iter().map(|s| (*s).to_owned()));
    argv.extend([
        "--crate-name".to_owned(),
        "probe".to_owned(),
        "--crate-type".to_owned(),
        "lib".to_owned(),
        "src/lib.rs".to_owned(),
    ]);
    RustcInvocation::parse(&argv).expect("parse invocation")
}

#[test]
fn law1_release_overflow_checks_off_args_and_live_wrapping_cargo() {
    let rel_cases: &[&[&str]] = &[
        &["-O"],
        &["-C", "opt-level=3"],
        &["-Copt-level=2"],
        &["-C", "opt-level=1", "-Cdebug-assertions=off"],
        &["-C", "opt-level=s", "-C", "overflow-checks=no"],
        &["-Copt-level=z", "-Coverflow-checks=0"],
    ];
    let dbg_cases: &[&[&str]] = &[
        &[],
        &["-C", "opt-level=0"],
        &["-Copt-level=0"],
        &["-C", "opt-level=3", "-C", "debug-assertions"],
        &["-Copt-level=3", "-Cdebug-assertions=yes"],
        &["-C", "opt-level=3", "-C", "overflow-checks=on"],
        &["-Copt-level=3", "-Coverflow-checks=true"],
        &["-O", "-Coverflow-checks"],
    ];

    for flags in rel_cases {
        let inv = mk_inv(flags);
        assert!(
            should_emit_overflow_checks_off(&inv.raw_args),
            "expected overflow-checks=off for {flags:?}"
        );
        let mir_args = build_mir_emit_args(&inv, Path::new("/tmp/p.mir"));
        let pos_opt = mir_args
            .windows(2)
            .position(|w| w[0] == "-C" && w[1] == "opt-level=0")
            .expect("opt-level=0 present");
        let pos_ovf = mir_args
            .windows(2)
            .position(|w| w[0] == "-C" && w[1] == "overflow-checks=off")
            .expect("overflow-checks=off present");
        assert!(
            pos_ovf > pos_opt,
            "overflow-checks=off must follow opt-level=0"
        );
    }

    for flags in dbg_cases {
        let inv = mk_inv(flags);
        assert!(
            !should_emit_overflow_checks_off(&inv.raw_args),
            "must NOT emit overflow-checks=off for {flags:?}"
        );
        let mir_args = build_mir_emit_args(&inv, Path::new("/tmp/p.mir"));
        assert!(
            !mir_args.iter().any(|a| a == "overflow-checks=off"),
            "unexpected overflow-checks=off in {mir_args:?} for {flags:?}"
        );
    }

    let rel_inv = mk_inv(&["-C", "opt-level=3"]);
    let dbg_inv = mk_inv(&["-C", "opt-level=0"]);
    assert_ne!(
        should_emit_overflow_checks_off(&rel_inv.raw_args),
        should_emit_overflow_checks_off(&dbg_inv.raw_args)
    );
    assert_ne!(
        build_mir_emit_args(&rel_inv, Path::new("/tmp/p.mir")),
        build_mir_emit_args(&dbg_inv, Path::new("/tmp/p.mir"))
    );

    let tmp = TempDir::new("rel_wrap_arith");
    let proj = &tmp.path;
    write_file(
        &proj.join("Cargo.toml"),
        "[package]\nname = \"rel_wrap_arith\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.release]\nopt-level = 3\n",
    );
    write_file(
        &proj.join("src/main.rs"),
        r#"#![forbid(unsafe_code)]

#[inline(never)]
pub fn sum_mul_release_wrap(src: &[u32; 8], out: &mut [u32; 8]) {
    let mut k = 0usize;
    while k < 8 {
        out[k] = (src[k] ^ 0x5A5A_A5A5u32) + (src[k] & 0x00FF_00FFu32);
        k = k + 1;
    }
}

fn main() {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut src = [0u32; 8];
    for slot in &mut src {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        *slot = (s >> 32) as u32;
    }
    let mut out = [0u32; 8];
    sum_mul_release_wrap(&src, &mut out);
    println!("{}:{}", out[0], out[7]);
}
"#,
    );
    let tb = proj.join("tgt_base");
    let tw = proj.join("tgt_wrap");
    let base = run_zero_cargo(proj, &tb, "0", &[]);
    let wrap = run_zero_cargo(proj, &tw, "1", &[("ZERO_WRAP_TRACE", "1")]);
    assert!(
        base.status.success(),
        "base failed: {}",
        String::from_utf8_lossy(&base.stderr)
    );
    assert!(
        wrap.status.success(),
        "wrap failed: {}",
        String::from_utf8_lossy(&wrap.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&wrap.stdout),
        String::from_utf8_lossy(&base.stdout),
        "release wrapping dot_u8_release_wrap 0-ULP parity failed"
    );
    let mans = find_manifests(&tw);
    assert!(
        mans.iter()
            .any(|m| m.contains("\"fn_name\":\"sum_mul_release_wrap\"")),
        "expected sum_mul_release_wrap in manifest under release overflow-checks=off: {mans:?}\nstderr:\n{}",
        String::from_utf8_lossy(&wrap.stderr)
    );
}

#[test]
fn law2_0d_dispatch_admissible_rejects_inline_leaf_accepts_nibble_lut_and_twobuf_qdrant() {
    let exact_100 = DispatchCost {
        c0d_scalar: 100,
        c_guard_tax: 1,
        c_vec_step: 200,
    };
    let reject_98 = DispatchCost {
        c0d_scalar: 98,
        c_guard_tax: 1,
        c_vec_step: 196,
    };
    assert!(exact_100.dispatch_admissible(32));
    assert!(!reject_98.dispatch_admissible(32));
    assert!(!exact_100.dispatch_admissible(0));
    assert_ne!(
        exact_100.dispatch_admissible(32),
        reject_98.dispatch_admissible(32)
    );

    let src = r#"
#[inline]
pub fn leaf_bytes_are_bool(bytes: &[u8]) -> bool {
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b != b' ' && b != b'\t' {
            return false;
        }
        i += 1;
    }
    true
}

pub fn nibble_b64_scan(bytes: &[u8]) -> usize {
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'+' | b'/' => {}
            _ => return i,
        }
    }
    bytes.len()
}

pub fn qdrant_dot_u8(a: &[u8], b: &[u8]) -> i32 {
    let n = a.len().min(b.len());
    let mut acc = 0i32;
    for i in 0..n {
        acc = acc.wrapping_add((a[i] as i32) * (b[i] as i32));
    }
    acc
}

pub fn qdrant_xor_popcnt_u64(a: &[u64], b: &[u64]) -> usize {
    let n = a.len().min(b.len());
    let mut acc = 0usize;
    for i in 0..n {
        acc = acc.wrapping_add((a[i] ^ b[i]).count_ones() as usize);
    }
    acc
}

pub fn qdrant_cosine_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..n {
        let x = a[i];
        let y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot + na + nb
}
"#;
    let rmod = compile_source_via_rustc_mir("w7c_vacuum_probe", src).expect("MIR compile");
    let find_fn = |name: &str| {
        rmod.functions
            .iter()
            .find(|f| f.name.ends_with(name))
            .unwrap_or_else(|| panic!("missing {name}"))
    };

    let leaf_fn = find_fn("leaf_bytes_are_bool");
    let (leaf_b, _, leaf_a) =
        compile_and_classify_native_elf(leaf_fn).expect("compile leaf_bytes_are_bool");
    assert_eq!(
        leaf_a.tier,
        OffloadTier::Avx2OffloadRecommended,
        "leaf_bytes_are_bool assessment={leaf_a:?}, has_theta={}, packed={:?}",
        leaf_b.lowered.has_theta,
        leaf_b.lowered.packed_info
    );
    let leaf_vc = compute_0d_dispatch_cost(leaf_fn, true, true);
    let leaf_ok = is_0d_dispatch_admissible(leaf_fn, &leaf_b.lowered, true);
    assert!(
        !leaf_ok,
        "trivial #[inline] 1-op leaf must be rejected by 0D dispatch gate: {leaf_vc:?}"
    );

    let lut_fn = find_fn("nibble_b64_scan");
    let (lut_b, _, lut_a) =
        compile_and_classify_native_elf(lut_fn).expect("compile nibble_b64_scan");
    assert_eq!(lut_a.tier, OffloadTier::Avx2OffloadRecommended);
    let lut_vc = compute_0d_dispatch_cost(lut_fn, false, true);
    let lut_ok = is_0d_dispatch_admissible(lut_fn, &lut_b.lowered, false);
    assert!(
        lut_ok,
        "NibbleLut scan must pass 0D dispatch gate: {lut_vc:?}"
    );
    assert_ne!(leaf_ok, lut_ok);

    let dot_fn = find_fn("qdrant_dot_u8");
    let dot_vc = compute_0d_dispatch_cost(dot_fn, false, true);
    assert!(
        dot_vc.dispatch_admissible(32),
        "2-buf Qdrant DotInt must pass 0D dispatch gate: {dot_vc:?}"
    );
    assert_ne!(leaf_ok, dot_vc.dispatch_admissible(32));

    let xor_fn = find_fn("qdrant_xor_popcnt_u64");
    let xor_vc = compute_0d_dispatch_cost(xor_fn, false, true);
    assert!(
        xor_vc.dispatch_admissible(4),
        "2-buf Qdrant XorPopcnt must pass 0D dispatch gate: {xor_vc:?}"
    );
    assert_ne!(leaf_ok, xor_vc.dispatch_admissible(4));

    let cos_fn = find_fn("qdrant_cosine_f32");
    let cos_vc = compute_0d_dispatch_cost(cos_fn, false, true);
    assert!(
        cos_vc.dispatch_admissible(8),
        "2-buf Qdrant Cosine3 must pass 0D dispatch gate: {cos_vc:?}"
    );
    assert_ne!(leaf_ok, cos_vc.dispatch_admissible(8));

    let tmp = TempDir::new("vacuum_live");
    let proj = &tmp.path;
    write_file(
        &proj.join("Cargo.toml"),
        "[package]\nname = \"vacuum_live\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.release]\nopt-level = 3\n",
    );
    write_file(
        &proj.join("src/main.rs"),
        r#"#![forbid(unsafe_code)]

#[inline]
pub fn leaf_is_bool(bytes: &[u8]) -> bool {
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b != b' ' && b != b'\t' {
            return false;
        }
        i += 1;
    }
    true
}

pub fn nibble_b64_scan(bytes: &[u8]) -> usize {
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'+' | b'/' => {}
            _ => return i,
        }
    }
    bytes.len()
}

fn main() {
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut buf = Vec::with_capacity(64);
    for _ in 0..64 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        buf.push((seed >> 63) as u8);
    }
    let a = leaf_is_bool(&buf);
    let b = nibble_b64_scan(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/?");
    println!("{a}:{b}");
}
"#,
    );
    let tb = proj.join("tgt_base");
    let td = proj.join("tgt_def");
    let ta = proj.join("tgt_all");
    let base = run_zero_cargo(proj, &tb, "0", &[]);
    let def = run_zero_cargo(proj, &td, "1", &[]);
    let all = run_zero_cargo(proj, &ta, "1", &[("ZERO_WRAP_ALL_FNS", "1")]);
    assert!(base.status.success(), "base failed");
    assert!(def.status.success(), "def failed");
    assert!(all.status.success(), "all failed");
    let base_out = String::from_utf8_lossy(&base.stdout);
    assert_eq!(String::from_utf8_lossy(&def.stdout), base_out);
    assert_eq!(String::from_utf8_lossy(&all.stdout), base_out);

    let def_man = find_manifests(&td).join("\n");
    let all_man = find_manifests(&ta).join("\n");
    assert_ne!(def_man, all_man, "vacuum gate counterfactual must differ");
    assert!(
        !def_man.contains("\"fn_name\":\"leaf_is_bool\""),
        "#[inline] leaf_is_bool leaked into default manifest:\n{def_man}"
    );
    assert!(
        def_man.contains("\"fn_name\":\"nibble_b64_scan\""),
        "nibble_b64_scan must splice by default:\n{def_man}"
    );
    assert!(
        all_man.contains("\"fn_name\":\"leaf_is_bool\""),
        "ZERO_WRAP_ALL_FNS=1 counterfactual must splice leaf_is_bool:\n{all_man}"
    );
}

#[test]
fn law3_fp_assoc_gate_and_qdrant_bridge_signatures() {
    assert!(!allow_fp_assoc_enabled());

    let tmp = TempDir::new("fp_assoc_gate");
    let proj = &tmp.path;
    write_file(
        &proj.join("Cargo.toml"),
        "[package]\nname = \"fp_assoc_gate\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.release]\nopt-level = 3\n",
    );
    let lib_src = r#"#![forbid(unsafe_code)]

pub fn f32_scale_inplace(dst: &mut [f32], scale: f32, bias: f32) {
    let mut i = 0usize;
    while i < dst.len() {
        dst[i] = dst[i] * scale + bias;
        i += 1;
    }
}

pub fn sum_mul_u32_int(src: &[u32; 8], out: &mut [u32; 8]) {
    for k in 0..8usize {
        out[k] = (src[k] ^ 0x5A5A_A5A5u32).wrapping_add(src[k] & 0x00FF_00FFu32);
    }
}
"#;
    write_file(&proj.join("src/lib.rs"), lib_src);
    write_file(
        &proj.join("src/main.rs"),
        r#"#![forbid(unsafe_code)]
use fp_assoc_gate::{f32_scale_inplace, sum_mul_u32_int};

fn main() {
    let mut out_f32: Vec<f32> = (0..40).map(|i| (i as f32) * 0.25).collect();
    f32_scale_inplace(&mut out_f32, 1.5, 0.25);
    let src_u32 = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let mut out_u32 = [0u32; 8];
    sum_mul_u32_int(&src_u32, &mut out_u32);
    let s_u32 = out_u32[7];
    println!("{s_u32}:{:.3}", out_f32[39]);
}
"#,
    );

    let tb = proj.join("tgt_base");
    let td = proj.join("tgt_def");
    let tf = proj.join("tgt_fp");
    let base = run_zero_cargo(proj, &tb, "0", &[]);
    let def = run_zero_cargo(proj, &td, "1", &[]);
    let fp = run_zero_cargo(proj, &tf, "1", &[("ZERO_ALLOW_FP_ASSOC", "1")]);
    assert!(base.status.success(), "base failed");
    assert!(
        def.status.success(),
        "def failed: {}",
        String::from_utf8_lossy(&def.stderr)
    );
    assert!(
        fp.status.success(),
        "fp failed: {}",
        String::from_utf8_lossy(&fp.stderr)
    );

    let base_out = String::from_utf8_lossy(&base.stdout);
    assert_eq!(String::from_utf8_lossy(&def.stdout), base_out);
    assert_eq!(String::from_utf8_lossy(&fp.stdout), base_out);

    let def_man = find_manifests(&td).join("\n");
    let fp_man = find_manifests(&tf).join("\n");
    assert_ne!(
        def_man, fp_man,
        "ZERO_ALLOW_FP_ASSOC counterfactual must differ"
    );
    assert!(
        !def_man.contains("\"fn_name\":\"f32_scale_inplace\""),
        "FloatApproxSafety kernel must NOT splice without ZERO_ALLOW_FP_ASSOC=1:\n{def_man}"
    );
    assert!(
        fp_man.contains("\"fn_name\":\"f32_scale_inplace\""),
        "ZERO_ALLOW_FP_ASSOC=1 must allow f32_scale_inplace splice:\n{fp_man}"
    );
    assert!(
        fp_man.contains("\"byte_tv_domain\":\"fp_assoc_opt_in_tcb_structural\""),
        "ZERO_ALLOW_FP_ASSOC=1 must stamp fp_assoc_opt_in_tcb_structural on FloatApproxSafety:\n{fp_man}"
    );
    assert!(
        fp_man.contains("\"byte_tv_domain\":\"z3_"),
        "ZERO_ALLOW_FP_ASSOC=1 must still require Z3 unsat on exact integer kernels:\n{fp_man}"
    );
    assert!(
        def_man.contains("\"fn_name\":\"sum_mul_u32_int\""),
        "BitExactQFBV integer kernel must splice by default:\n{def_man}"
    );

    let sig_src = r#"
pub fn dot_u8_i32(a: &[u8], b: &[u8]) -> i32 {
    let n = a.len().min(b.len());
    let mut acc = 0i32;
    for i in 0..n {
        acc = acc.wrapping_add((a[i] as i32) * (b[i] as i32));
    }
    acc
}

pub fn dot_f32_assoc(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    for i in 0..n {
        acc += a[i] * b[i];
    }
    acc
}

pub fn xor_popcnt_u64(a: &[u64], b: &[u64]) -> usize {
    let n = a.len().min(b.len());
    let mut acc = 0usize;
    for i in 0..n {
        acc = acc.wrapping_add((a[i] ^ b[i]).count_ones() as usize);
    }
    acc
}
"#;
    let sig_path = proj.join("src/sigs.rs");
    write_file(&sig_path, sig_src);
    let tree = discover_crate_tree(&sig_path).expect("discover sigs");
    let rmod = compile_source_via_rustc_mir("sig_probe", sig_src).expect("MIR sigs");
    let mut seed = 0xDEAD_BEEF_CAFE_BABEu64;
    for (fname, expected_ret) in [
        ("dot_u8_i32", "i32"),
        ("dot_f32_assoc", "f32"),
        ("xor_popcnt_u64", "usize"),
    ] {
        let df = tree
            .fns
            .iter()
            .find(|d| d.fn_name == fname)
            .unwrap_or_else(|| panic!("missing df {fname}"));
        let ir_fn = rmod
            .functions
            .iter()
            .find(|f| f.name.ends_with(fname))
            .unwrap_or_else(|| panic!("missing ir {fname}"));
        let (bundle, _, _) = compile_and_classify_native_elf(ir_fn).expect("compile");
        let sym = format!("__zw_test_{fname}_{:x}", splitmix64(&mut seed));
        let spec = build_bridge_spec(
            &tree,
            df,
            ir_fn,
            &bundle.opt.optimized.func,
            &bundle.lowered,
            &sym,
        )
        .expect("build_bridge_spec");
        assert_eq!(spec.rust_ret_ty, expected_ret);
        assert!(spec.extern_decl.contains(&sym));
        assert!(!spec.bridge_params.is_empty());
    }
    let tree_lib = discover_crate_tree(&proj.join("src/lib.rs")).expect("discover lib");
    let rmod_lib = compile_source_via_rustc_mir("fp_assoc_gate", lib_src).expect("MIR lib");
    let df_f32 = tree_lib
        .fns
        .iter()
        .find(|d| d.fn_name == "f32_scale_inplace")
        .expect("df f32_scale_inplace");
    let ir_f32 = rmod_lib
        .functions
        .iter()
        .find(|f| f.name.ends_with("f32_scale_inplace"))
        .expect("ir f32_scale_inplace");
    let (bundle_f32, _, _) = compile_and_classify_native_elf(ir_f32).expect("compile f32");
    assert_eq!(
        bundle_f32.proof.trust_boundary.proof_tier,
        ProofTier::FloatApproxSafety
    );
    let sym_f32 = format!("__zw_test_f32_{:x}", splitmix64(&mut seed));
    let spec_f32 = build_bridge_spec(
        &tree_lib,
        df_f32,
        ir_f32,
        &bundle_f32.opt.optimized.func,
        &bundle_f32.lowered,
        &sym_f32,
    )
    .expect("build_bridge_spec f32");
    let orig_f32 = &tree_lib.files[df_f32.file_idx].source[df_f32.body_start..df_f32.body_end];
    assert!(emit_hybrid_body(Some("__zw_bridge"), 0, &spec_f32, orig_f32, true).is_some());
}

#[test]
fn law4_hygiene_ascii_sizes_no_clamp() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let wrap_dir = root.join("src/cli/cargo_wrap");
    let dot_pat = [".", "clamp("].concat();
    let col_pat = ["::", "clamp("].concat();
    for e in fs::read_dir(&wrap_dir).expect("read_dir").flatten() {
        let p = e.path();
        if p.extension().is_some_and(|x| x == "rs") {
            let len = fs::metadata(&p).expect("meta").len();
            assert!(len < 18_000, "{} exceeded 18,000 B ({len})", p.display());
            let txt = fs::read_to_string(&p).expect("read");
            assert!(txt.is_ascii(), "non-ASCII in {}", p.display());
            assert!(
                !txt.contains(&dot_pat),
                "forbidden dot-clamp in {}",
                p.display()
            );
            assert!(
                !txt.contains(&col_pat),
                "forbidden col-clamp in {}",
                p.display()
            );
        }
    }
    let ot = root.join("src/cli/offload_tier.rs");
    let ot_len = fs::metadata(&ot).expect("meta").len();
    assert!(
        ot_len < 40_000,
        "offload_tier.rs exceeded 40,000 B ({ot_len})"
    );
    let ot_txt = fs::read_to_string(&ot).expect("read");
    assert!(ot_txt.is_ascii());
    assert!(!ot_txt.contains(&dot_pat) && !ot_txt.contains(&col_pat));

    let self_txt =
        fs::read_to_string(root.join("tests/v0417_w7c_dispatch_cost_laws.rs")).expect("read self");
    assert!(self_txt.is_ascii());
    assert!(!self_txt.contains(&dot_pat) && !self_txt.contains(&col_pat));
}

#[test]
fn law5_packed_none_popcnt_counterfactual() {
    let src = r#"
pub fn xor_popcnt_u64(a: &[u64], b: &[u64]) -> usize {
    let n = a.len().min(b.len());
    let mut acc = 0usize;
    for i in 0..n {
        acc = acc.wrapping_add((a[i] ^ b[i]).count_ones() as usize);
    }
    acc
}

pub fn xor_popcnt_u8(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut acc = 0usize;
    for i in 0..n {
        acc = acc.wrapping_add((a[i] ^ b[i]).count_ones() as usize);
    }
    acc
}
"#;
    let rmod = compile_source_via_rustc_mir("w7c_popcnt_cf", src).expect("MIR compile");
    for (name, expect_u8) in [("xor_popcnt_u64", false), ("xor_popcnt_u8", true)] {
        let ir_fn = rmod
            .functions
            .iter()
            .find(|f| f.name.ends_with(name))
            .unwrap_or_else(|| panic!("missing {name}"));
        let (bundle, _, _) = compile_and_classify_native_elf(ir_fn).expect("compile");

        let mut with_popcnt = bundle.lowered.clone();
        with_popcnt.packed_info = None;
        if !with_popcnt.blocks.iter().any(|b| {
            b.instrs.iter().any(|i| {
                matches!(
                    i.op,
                    LoweredOp::Unary {
                        op: UnaryKind::Popcnt,
                        ..
                    }
                )
            })
        }) {
            panic!("expected UnaryKind::Popcnt in lowered.blocks for {name}");
        }
        assert!(with_popcnt.has_theta, "expected has_theta for {name}");
        assert_eq!(
            ir_fn.bufs.iter().any(|b| b.elem_ty == zero::ir::ElemTy::U8),
            expect_u8
        );

        let mut without_popcnt = with_popcnt.clone();
        for blk in &mut without_popcnt.blocks {
            blk.instrs.retain(|i| {
                !matches!(
                    i.op,
                    LoweredOp::Unary {
                        op: UnaryKind::Popcnt,
                        ..
                    }
                )
            });
        }

        let adm_popcnt = is_0d_dispatch_admissible(ir_fn, &with_popcnt, false);
        let adm_no_popcnt = is_0d_dispatch_admissible(ir_fn, &without_popcnt, false);
        assert!(
            adm_popcnt,
            "packed_info == None with UnaryKind::Popcnt must pass 0D dispatch gate for {name}"
        );
        assert!(
            !adm_no_popcnt,
            "packed_info == None without UnaryKind::Popcnt must be rejected for {name}"
        );
        assert_ne!(adm_popcnt, adm_no_popcnt);
    }
}
