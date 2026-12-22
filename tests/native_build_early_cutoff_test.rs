#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::cli::native_build::cache::{hash_crate_source_tree, sha256_file};
use zero::cli::native_build::iface_quotient::{
    canonicalize_rust_interface, compute_rust_pub_interface_sha256,
};
use zero::cli::native_build::{NativeBuildCmd, NativeBuildKind, run_native_build};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("zero_w3_ec_{tag}_{}_{seq}", std::process::id()));
        fs::create_dir_all(&path).expect("mkdir temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn find_rmeta_or_rlib_digest(target_dir: &Path, crate_prefix: &str) -> String {
    let deps = target_dir.join("zero-native/debug/deps");
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for ent in fs::read_dir(&deps).expect("read deps dir") {
        let p = ent.expect("dir entry").path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with(crate_prefix) && name.ends_with(".rmeta") {
            let mt = fs::metadata(&p)
                .and_then(|m| m.modified())
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            if best.as_ref().is_none_or(|(t, _)| mt >= *t) {
                best = Some((mt, p));
            }
        }
    }
    let (_, path) = best.expect("expected emitted .rmeta artifact");
    sha256_file(&path).expect("hash .rmeta")
}

#[test]
fn iface_quotient_strips_private_bodies_and_keeps_all_abi_surfaces() {
    let td = TempDir::new("iface");
    let crate_dir = td.path.join("lib_q");
    fs::create_dir_all(crate_dir.join("src")).expect("mkdir src");
    fs::write(
        crate_dir.join("Cargo.toml"),
        "[package]\nname = \"lib_q\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .expect("write Cargo.toml");

    let base_src = concat!(
        "pub struct Packet { _pad: u32, pub x: i32 }\n",
        "pub const SCALE: i32 = 2;\n",
        "#[macro_export]\n",
        "macro_rules! bump { ($e:expr) => { $e + 1 }; }\n",
        "#[inline]\n",
        "pub fn fast_add(a: i32) -> i32 { a + 1 }\n",
        "const fn priv_const(a: i32) -> i32 { a + 3 }\n",
        "pub fn gen_id<T>(v: T) -> T { v }\n",
        "pub fn entry(x: i32) -> i32 { helper(x) + priv_const(1) }\n",
        "fn helper(x: i32) -> i32 { x + 40 }\n",
        "impl Packet {\n",
        "    pub fn get(&self) -> i32 { self.x + self.priv_m() }\n",
        "    fn priv_m(&self) -> i32 { (self._pad as i32) + 1 }\n",
        "}\n",
        "pub trait Ping { fn ping(&self) -> i32; }\n",
        "impl Ping for Packet { fn ping(&self) -> i32 { 7 } }\n",
    );
    let lib_rs = crate_dir.join("src/lib.rs");
    fs::write(&lib_rs, base_src).expect("write base lib.rs");

    let raw_base = hash_crate_source_tree(&crate_dir, None).expect("raw base");
    let iface_base = compute_rust_pub_interface_sha256(&crate_dir, None).expect("iface base");

    // Private non-inline body + comment + nested comment + whitespace edits.
    let priv_edited = base_src
        .replace(
            "fn helper(x: i32) -> i32 { x + 40 }",
            "// changed logic\nfn helper(x: i32) -> i32 {\n    /* outer /* nested */ */\n    x + 41\n}",
        )
        .replace(
            "fn priv_m(&self) -> i32 { (self._pad as i32) + 1 }",
            "fn priv_m(&self) -> i32 { (self._pad as i32) + 99 }",
        );
    fs::write(&lib_rs, &priv_edited).expect("write priv edit");
    let raw_priv = hash_crate_source_tree(&crate_dir, None).expect("raw priv");
    let iface_priv = compute_rust_pub_interface_sha256(&crate_dir, None).expect("iface priv");
    assert_ne!(raw_base, raw_priv, "raw source hash must change on private edit");
    assert_eq!(
        iface_base, iface_priv,
        "interface quotient must ignore private non-inline body/comment edits"
    );
    assert_eq!(
        canonicalize_rust_interface(base_src),
        canonicalize_rust_interface(&priv_edited)
    );

    // Counterfactual knockouts: every exported ABI/inline/generic/macro/field edit must change digest.
    let knockouts = [
        ("pub_fn_sig", base_src.replace("pub fn entry(x: i32) -> i32", "pub fn entry(x: i64) -> i64")),
        ("pub_fn_body", base_src.replace("helper(x) + priv_const(1)", "helper(x) + priv_const(2)")),
        ("pub_struct_priv_field", base_src.replace("_pad: u32", "_pad: u64")),
        ("pub_const", base_src.replace("SCALE: i32 = 2", "SCALE: i32 = 3")),
        ("inline_body", base_src.replace("a + 1", "a + 5")),
        ("priv_const_fn", base_src.replace("a + 3", "a + 4")),
        ("generic_pub_body", base_src.replace("pub fn gen_id<T>(v: T) -> T { v }", "pub fn gen_id<T>(v: T) -> T { let x = v; x }")),
        ("macro_rules", base_src.replace("$e + 1", "$e + 2")),
        ("trait_impl_body", base_src.replace("fn ping(&self) -> i32 { 7 }", "fn ping(&self) -> i32 { 8 }")),
    ];
    for (label, mutated) in knockouts {
        fs::write(&lib_rs, mutated).expect("write knockout");
        let iface_mut = compute_rust_pub_interface_sha256(&crate_dir, None).expect("iface mut");
        assert_ne!(
            iface_base, iface_mut,
            "counterfactual knockout `{label}` must change interface quotient"
        );
    }
}

#[test]
fn live_three_crate_early_cutoff_and_svh_sound_relink() {
    let td = TempDir::new("3crate");
    let ws = td.path.join("ws");
    let tgt = td.path.join("tgt");
    let a_dir = ws.join("lib_a");
    let b_dir = ws.join("lib_b");
    let c_dir = ws.join("bin_c");
    fs::create_dir_all(a_dir.join("src")).expect("mkdir a");
    fs::create_dir_all(b_dir.join("src")).expect("mkdir b");
    fs::create_dir_all(c_dir.join("src")).expect("mkdir c");

    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"lib_a\", \"lib_b\", \"bin_c\"]\n",
    )
    .expect("write ws Cargo.toml");
    fs::write(
        a_dir.join("Cargo.toml"),
        "[package]\nname = \"lib_a\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .expect("write a Cargo.toml");
    fs::write(
        b_dir.join("Cargo.toml"),
        "[package]\nname = \"lib_b\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\nlib_a = { path = \"../lib_a\" }\n",
    )
    .expect("write b Cargo.toml");
    fs::write(
        c_dir.join("Cargo.toml"),
        "[package]\nname = \"bin_c\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\nlib_a = { path = \"../lib_a\" }\nlib_b = { path = \"../lib_b\" }\n",
    )
    .expect("write c Cargo.toml");

    let a_v1 = concat!(
        "pub struct Cfg { _tag: u32, pub bias: i32 }\n",
        "#[inline]\n",
        "pub fn tweak(x: i32) -> i32 { x + 0 }\n",
        "pub fn compute(x: i32) -> i32 { helper(x) }\n",
        "fn helper(x: i32) -> i32 { x + 40 }\n",
        "pub fn make_cfg(bias: i32) -> Cfg { Cfg { _tag: 1, bias } }\n",
    );
    fs::write(a_dir.join("src/lib.rs"), a_v1).expect("write a v1");
    fs::write(
        b_dir.join("src/lib.rs"),
        "pub fn run(x: i32) -> i32 { let c = lib_a::make_cfg(0); lib_a::tweak(lib_a::compute(x)) + c.bias }\n",
    )
    .expect("write b");
    fs::write(
        c_dir.join("src/main.rs"),
        "fn main() { println!(\"VAL={}\", lib_b::run(1)); }\n",
    )
    .expect("write c");

    let run_full = || {
        run_native_build(&NativeBuildCmd {
            kind: NativeBuildKind::Build,
            manifest_path: Some(ws.join("Cargo.toml")),
            target_dir: Some(tgt.clone()),
            release: false,
            ..NativeBuildCmd::default()
        })
        .expect("full build")
    };
    let run_lib_b = || {
        run_native_build(&NativeBuildCmd {
            kind: NativeBuildKind::Build,
            manifest_path: Some(ws.join("Cargo.toml")),
            target_dir: Some(tgt.clone()),
            release: false,
            packages: vec!["lib_b".to_owned()],
            lib_only: true,
            ..NativeBuildCmd::default()
        })
        .expect("lib_b build")
    };
    let exec_bin_c = |bin: &Path| -> String {
        let out = Command::new(bin).output().expect("exec bin_c");
        assert!(out.status.success(), "bin_c failed: {:?}", out.status);
        String::from_utf8_lossy(&out.stdout).into_owned()
    };

    // 1. Cold full build (lib_a, lib_b, bin_c).
    let r_cold = run_full();
    assert_eq!(r_cold.compiled_crates, 3);
    assert_eq!(r_cold.skipped_cached, 0);
    assert_eq!(r_cold.early_cutoff_crates, 0);
    assert_eq!(exec_bin_c(&r_cold.built_binaries[0]), "VAL=41\n");
    let iface_v1 = compute_rust_pub_interface_sha256(&a_dir, None).expect("iface v1");
    let rmeta_v1 = find_rmeta_or_rlib_digest(&tgt, "liblib_a-");

    // 2. Warm full rebuild.
    let r_warm = run_full();
    assert_eq!(r_warm.compiled_crates, 0);
    assert_eq!(r_warm.skipped_cached, 3);
    assert_eq!(r_warm.early_cutoff_crates, 0);

    // 3. Edit private non-inline body + comment in lib_a (41 -> 42).
    let a_v2 = a_v1.replace(
        "fn helper(x: i32) -> i32 { x + 40 }",
        "// private body edit\nfn helper(x: i32) -> i32 { x + 41 }",
    );
    fs::write(a_dir.join("src/lib.rs"), &a_v2).expect("write a v2");
    let iface_v2 = compute_rust_pub_interface_sha256(&a_dir, None).expect("iface v2");
    assert_eq!(iface_v1, iface_v2, "private edit must preserve Q_iface(lib_a)");

    // 3a. Library-only build of lib_b: lib_a recompiles, lib_b hits TRUE Early Cutoff!
    let r_ec = run_lib_b();
    assert_eq!(r_ec.compiled_crates, 1, "only lib_a should recompile");
    assert_eq!(r_ec.skipped_cached, 1, "lib_b should hit early-cutoff cache");
    assert_eq!(r_ec.early_cutoff_crates, 1, "lib_b must count as early cutoff");
    let rmeta_v2 = find_rmeta_or_rlib_digest(&tgt, "liblib_a-");
    assert_ne!(
        rmeta_v1, rmeta_v2,
        "rustc .rmeta bytes change on private body edit due to span/SVH"
    );

    // 3b. Full static-link build of bin_c: SVH mismatch refreshes lib_b and relinks bin_c cleanly.
    let r_relink = run_full();
    assert_eq!(r_relink.skipped_cached, 1, "lib_a should stay cached");
    assert_eq!(r_relink.compiled_crates, 2, "lib_b SVH refresh + bin_c relink");
    assert_eq!(
        exec_bin_c(&r_relink.built_binaries[0]),
        "VAL=42\n",
        "bin_c must run updated lib_a body (no E0460, no stale VAL=41)"
    );

    // 3c. Warm full rebuild after SVH refresh.
    let r_warm2 = run_full();
    assert_eq!(r_warm2.compiled_crates, 0);
    assert_eq!(r_warm2.skipped_cached, 3);

    // 4. Counterfactual knockout: #[inline] pub fn edit forces lib_b recompile in --lib mode.
    let a_v3 = a_v2.replace("pub fn tweak(x: i32) -> i32 { x + 0 }", "pub fn tweak(x: i32) -> i32 { x + 1 }");
    fs::write(a_dir.join("src/lib.rs"), &a_v3).expect("write a v3");
    let iface_v3 = compute_rust_pub_interface_sha256(&a_dir, None).expect("iface v3");
    assert_ne!(iface_v2, iface_v3);
    let r_inl = run_lib_b();
    assert_eq!(r_inl.compiled_crates, 2, "#[inline] edit must invalidate lib_b");
    assert_eq!(r_inl.early_cutoff_crates, 0);

    // 5. Counterfactual knockout: private field of pub struct forces lib_b recompile in --lib mode.
    let a_v4 = a_v3.replace("_tag: u32", "_tag: u64");
    fs::write(a_dir.join("src/lib.rs"), &a_v4).expect("write a v4");
    let iface_v4 = compute_rust_pub_interface_sha256(&a_dir, None).expect("iface v4");
    assert_ne!(iface_v3, iface_v4);
    let r_fld = run_lib_b();
    assert_eq!(r_fld.compiled_crates, 2, "pub struct field edit must invalidate lib_b");
    assert_eq!(r_fld.early_cutoff_crates, 0);
}
