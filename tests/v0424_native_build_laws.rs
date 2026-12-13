#![forbid(unsafe_code)]

use std::fs;
use std::io::ErrorKind;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("zero_w14_nb_{tag}_{}_{seq}", std::process::id()));
        fs::create_dir_all(&path).expect("mkdir temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn walk_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for ent in fs::read_dir(dir).expect("read_dir") {
        let p = ent.expect("dir entry").path();
        if p.is_dir() {
            walk_rs_files(&p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

fn resolve_real_rustc() -> PathBuf {
    if let Ok(out) = Command::new("rustup")
        .args(["which", "rustc"])
        .env("RUSTUP_AUTO_INSTALL", "0")
        .output()
        && out.status.success()
    {
        let p = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
        if p.is_file() {
            return p;
        }
    }
    let path_os = std::env::var_os("PATH").expect("PATH");
    std::env::split_paths(&path_os)
        .map(|d| d.join("rustc"))
        .find(|p| p.is_file())
        .expect("locate rustc")
}

fn build_cargo_free_path(dir: &Path) -> PathBuf {
    let bin_dir = dir.join("clean_path");
    fs::create_dir_all(&bin_dir).expect("mkdir clean_path");
    let real_rustc = resolve_real_rustc();
    symlink(&real_rustc, bin_dir.join("rustc")).expect("symlink rustc");
    let path_os = std::env::var_os("PATH").unwrap_or_default();
    let path_dirs: Vec<PathBuf> = std::env::split_paths(&path_os).collect();
    for tool in ["cc", "gcc", "ld", "ar", "nm", "z3"] {
        for base in path_dirs
            .iter()
            .map(PathBuf::as_path)
            .chain([Path::new("/usr/bin"), Path::new("/bin")])
        {
            let cand = base.join(tool);
            if cand.is_file() {
                let dst = bin_dir.join(tool);
                if !dst.exists() {
                    let _ = symlink(&cand, &dst);
                }
                break;
            }
        }
    }
    assert_eq!(
        Command::new("cargo")
            .env("PATH", &bin_dir)
            .output()
            .expect_err("cargo must not exist on clean PATH")
            .kind(),
        ErrorKind::NotFound
    );
    assert_eq!(
        Command::new("rustup")
            .env("PATH", &bin_dir)
            .output()
            .expect_err("rustup must not exist on clean PATH")
            .kind(),
        ErrorKind::NotFound
    );
    bin_dir
}

fn zero_cli_bin() -> (PathBuf, bool) {
    let p = PathBuf::from(env!("CARGO_BIN_EXE_zero-cli"));
    assert!(p.is_file(), "missing zero-cli at {}", p.display());
    let is_dbg = p
        .parent()
        .and_then(|d| d.file_name())
        .and_then(|n| n.to_str())
        == Some("debug");
    if is_dbg && let Some(target_root) = p.parent().and_then(|d| d.parent()) {
        let rel = target_root.join("release/zero-cli");
        if let (Ok(rm), Ok(dm)) = (fs::metadata(&rel), fs::metadata(&p))
            && let (Ok(rt), Ok(dt)) = (rm.modified(), dm.modified())
            && rt >= dt
        {
            return (rel, true);
        }
    }
    (p, !is_dbg)
}

fn nm_has_zero_wrap_symbol(bin_path: &Path) -> bool {
    let out = Command::new("nm")
        .arg(bin_path)
        .output()
        .expect("run nm on binary");
    if !out.status.success() {
        return false;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines().any(|l| l.contains("__zero_kernel_"))
}

#[test]
fn law1_native_build_tissue_hygiene_and_zero_cargo_calls() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let nb_dir = root.join("src/cli/native_build");
    for req in [
        "mod.rs",
        "plan.rs",
        "plan_local.rs",
        "plan_targets.rs",
        "cache.rs",
        "build_script.rs",
        "compile.rs",
        "compile_waves.rs",
        "runner.rs",
    ] {
        assert!(nb_dir.join(req).is_file(), "missing {req}");
    }

    let mut nb_files = Vec::new();
    walk_rs_files(&nb_dir, &mut nb_files);
    for p in &nb_files {
        let sz = fs::metadata(p).expect("stat native_build file").len();
        assert!(
            sz < 15_000,
            "{} = {sz} B must be strictly < 15,000 B",
            p.display()
        );
    }

    let mut all_src = Vec::new();
    walk_rs_files(&root.join("src"), &mut all_src);
    for p in &all_src {
        let sz = fs::metadata(p).expect("stat src file").len();
        assert!(sz < 40_000, "{} = {sz} B must be < 40,000 B", p.display());
    }

    let mod_src = fs::read_to_string(nb_dir.join("mod.rs")).expect("read mod.rs");
    assert!(mod_src.contains("#![forbid(unsafe_code)]"));

    let test_self = root.join("tests/v0424_native_build_laws.rs");
    let forbidden_common = [
        concat!(".cla", "mp("),
        concat!("#[ig", "nore]"),
        concat!("#[al", "low("),
        concat!("#[ex", "pect("),
    ];
    let cargo_call = concat!("Command::new(\"car", "go\")");
    for p in &nb_files {
        let s = fs::read_to_string(p).expect("read rs");
        assert!(s.is_ascii(), "non-ASCII in {}", p.display());
        assert!(
            !s.contains(cargo_call),
            "forbidden `{cargo_call}` in {}",
            p.display()
        );
        for pat in forbidden_common {
            assert!(!s.contains(pat), "forbidden `{pat}` in {}", p.display());
        }
    }
    let ts = fs::read_to_string(&test_self).expect("read test_self");
    assert!(ts.is_ascii(), "non-ASCII in {}", test_self.display());
    for pat in forbidden_common {
        assert!(
            !ts.contains(pat),
            "forbidden `{pat}` in {}",
            test_self.display()
        );
    }

    let plan_src = fs::read_to_string(nb_dir.join("plan.rs")).expect("read plan.rs");
    assert!(plan_src.contains("resolve_dep_graph"));
    assert!(plan_src.contains("parse_cargo_toml"));
    assert!(plan_src.contains("parse_cargo_lock"));
}

#[test]
fn law2_cargo_absent_multi_crate_build_run_test_cache_and_invalidation() {
    let td = TempDir::new("multi");
    let clean_path = build_cargo_free_path(&td.path);
    let ws = td.path.join("ws");
    let lib_dir = ws.join("kern_lib");
    let app_dir = ws.join("app_bin");
    let target_dir = td.path.join("tgt");

    fs::create_dir_all(lib_dir.join("src")).expect("mkdir kern_lib/src");
    fs::create_dir_all(app_dir.join("src")).expect("mkdir app_bin/src");
    fs::create_dir_all(app_dir.join("tests")).expect("mkdir app_bin/tests");

    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"kern_lib\", \"app_bin\"]\n",
    )
    .expect("write ws Cargo.toml");

    fs::write(
        lib_dir.join("Cargo.toml"),
        "[package]\nname = \"kern_lib\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .expect("write kern_lib Cargo.toml");

    fs::write(
        lib_dir.join("build.rs"),
        concat!(
            "use std::fs;\n",
            "use std::path::Path;\n",
            "fn main() {\n",
            "    let out = std::env::var(\"OUT_DIR\").unwrap();\n",
            "    fs::write(Path::new(&out).join(\"gen_bias.rs\"), \"pub const GEN_BIAS: i32 = 7;\").unwrap();\n",
            "    println!(\"cargo:rustc-cfg=zero_nb_cfg\");\n",
            "    println!(\"cargo:rustc-env=NB_TAG=build_rs_ok\");\n",
            "}\n",
        ),
    )
    .expect("write build.rs");

    let lib_rs_v1 = concat!(
        "#![forbid(unsafe_code)]\n",
        "include!(concat!(env!(\"OUT_DIR\"), \"/gen_bias.rs\"));\n",
        "pub fn dot_u8(a: &[u8], b: &[u8]) -> i32 {\n",
        "    let mut acc = 0i32;\n",
        "    for (x, y) in a.iter().zip(b.iter()) {\n",
        "        acc += i32::from(*x) * i32::from(*y);\n",
        "    }\n",
        "    acc\n",
        "}\n",
        "pub fn build_meta() -> (bool, &'static str, i32) {\n",
        "    (cfg!(zero_nb_cfg), env!(\"NB_TAG\"), GEN_BIAS)\n",
        "}\n",
        "#[cfg(test)]\n",
        "mod tests {\n",
        "    use super::*;\n",
        "    #[test]\n",
        "    fn unit_dot_works() {\n",
        "        let a = [3u8; 32];\n",
        "        let b = [4u8; 32];\n",
        "        assert_eq!(dot_u8(&a, &b), 384);\n",
        "        assert_eq!(build_meta(), (true, \"build_rs_ok\", 7));\n",
        "    }\n",
        "}\n",
    );
    let lib_rs_path = lib_dir.join("src/lib.rs");
    fs::write(&lib_rs_path, lib_rs_v1).expect("write lib.rs");

    fs::write(
        app_dir.join("Cargo.toml"),
        concat!(
            "[package]\nname = \"app_bin\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n",
            "[dependencies]\nkern = { package = \"kern_lib\", path = \"../kern_lib\" }\n",
        ),
    )
    .expect("write app_bin Cargo.toml");

    fs::write(
        app_dir.join("src/main.rs"),
        concat!(
            "use std::hint::black_box;\n",
            "fn main() {\n",
            "    let a = vec![3u8; 64];\n",
            "    let b = vec![5u8; 64];\n",
            "    let d = kern::dot_u8(black_box(&a), black_box(&b));\n",
            "    let (cfg_ok, tag, bias) = kern::build_meta();\n",
            "    println!(\"APP_RES dot={d} cfg={cfg_ok} tag={tag} bias={bias}\");\n",
            "}\n",
        ),
    )
    .expect("write app main.rs");

    fs::write(
        app_dir.join("tests/int_smoke.rs"),
        concat!(
            "#[test]\n",
            "fn integration_calls_dep_and_build_rs() {\n",
            "    let a = [2u8; 64];\n",
            "    let b = [6u8; 64];\n",
            "    assert_eq!(kern::dot_u8(&a, &b), 768);\n",
            "    assert_eq!(kern::build_meta(), (true, \"build_rs_ok\", 7));\n",
            "}\n",
        ),
    )
    .expect("write tests/int_smoke.rs");

    let (zero_cli, is_rel_cli) = zero_cli_bin();
    let app_manifest = app_dir.join("Cargo.toml");

    // 1. Cold zero build --release with ZERO cargo on PATH
    let b1 = Command::new(&zero_cli)
        .env("PATH", &clean_path)
        .args([
            "build",
            "--release",
            "--manifest-path",
            app_manifest.to_str().unwrap(),
            "--target-dir",
            target_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run zero build");
    let b1_out = String::from_utf8_lossy(&b1.stdout);
    let b1_err = String::from_utf8_lossy(&b1.stderr);
    assert!(
        b1.status.success(),
        "zero build failed:\n{b1_out}\n{b1_err}"
    );
    assert!(b1_out.contains("NATIVE_BUILD profile=release"), "{b1_out}");

    let built_bin = target_dir.join("zero-native/release/app_bin");
    assert!(built_bin.is_file(), "missing built binary");
    assert!(
        nm_has_zero_wrap_symbol(&built_bin),
        "expected __zero_wrap_* symbol in {}",
        built_bin.display()
    );

    // 2. zero run --release with ZERO cargo on PATH
    let r1 = Command::new(&zero_cli)
        .env("PATH", &clean_path)
        .args([
            "run",
            "--release",
            "--manifest-path",
            app_manifest.to_str().unwrap(),
            "--target-dir",
            target_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run zero run");
    let r1_out = String::from_utf8_lossy(&r1.stdout);
    assert!(
        r1.status.success(),
        "zero run failed:\n{r1_out}\n{}",
        String::from_utf8_lossy(&r1.stderr)
    );
    assert!(
        r1_out.contains("APP_RES dot=960 cfg=true tag=build_rs_ok bias=7"),
        "unexpected run output: {r1_out}"
    );

    // 3. zero test --release on workspace root (unit test + integration test)
    let t_run = Command::new(&zero_cli)
        .env("PATH", &clean_path)
        .args([
            "test",
            "--release",
            "--manifest-path",
            ws.join("Cargo.toml").to_str().unwrap(),
            "--target-dir",
            target_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run zero test");
    let t_out = String::from_utf8_lossy(&t_run.stdout);
    assert!(
        t_run.status.success(),
        "zero test failed:\n{t_out}\n{}",
        String::from_utf8_lossy(&t_run.stderr)
    );
    assert!(
        t_out.contains("tests_passed=2") || t_out.contains("2 passed"),
        "expected >= 2 passed tests: {t_out}"
    );

    // 4. Incremental warm 2nd zero build --release must hit cache (< 50 ms, compiled=0)
    let t_warm0 = Instant::now();
    let b2 = Command::new(&zero_cli)
        .env("PATH", &clean_path)
        .args([
            "build",
            "--release",
            "--manifest-path",
            app_manifest.to_str().unwrap(),
            "--target-dir",
            target_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run warm zero build");
    let warm_ms = t_warm0.elapsed().as_millis();
    let b2_out = String::from_utf8_lossy(&b2.stdout);
    assert!(b2.status.success(), "warm build failed: {b2_out}");
    assert!(
        b2_out.contains("compiled=0"),
        "expected compiled=0: {b2_out}"
    );
    assert!(b2_out.contains("cached=2"), "expected cached=2: {b2_out}");
    let warm_cap = if is_rel_cli { 50 } else { 250 };
    assert!(
        warm_ms < warm_cap,
        "warm incremental build took {warm_ms} ms (>= {warm_cap} ms): {b2_out}"
    );

    // 5. Counterfactual: edit 1 line in kern_lib -> invalidates cache and changes runtime output
    let lib_rs_v2 = lib_rs_v1.replace("acc\n", "acc + 100\n");
    fs::write(&lib_rs_path, lib_rs_v2).expect("mutate lib.rs");

    let r2 = Command::new(&zero_cli)
        .env("PATH", &clean_path)
        .args([
            "run",
            "--release",
            "--manifest-path",
            app_manifest.to_str().unwrap(),
            "--target-dir",
            target_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run zero run after mutation");
    let r2_out = String::from_utf8_lossy(&r2.stdout);
    assert!(
        r2.status.success(),
        "mutated run failed:\n{r2_out}\n{}",
        String::from_utf8_lossy(&r2.stderr)
    );
    assert_ne!(r1_out, r2_out);
    assert!(
        r2_out.contains("APP_RES dot=1060 cfg=true tag=build_rs_ok bias=7"),
        "expected dot=1060 after edit: {r2_out}"
    );
    assert!(
        r2_out.contains("compiled=2"),
        "expected counterfactual rebuild of lib+bin (compiled=2): {r2_out}"
    );
}

#[test]
fn law3_real_qdrant_e2e_cargo_free_parity_and_cache_timing() {
    let safe_manifest = Path::new("/mnt/data/e2e_bench/projects/e2e_qdrant_safe/Cargo.toml");
    let tiled_manifest = Path::new("/mnt/data/e2e_bench/projects/e2e_qdrant_zero_tiled/Cargo.toml");
    if !safe_manifest.is_file() || !tiled_manifest.is_file() {
        return;
    }

    let td = TempDir::new("qdrant");
    let clean_path = build_cargo_free_path(&td.path);
    let (zero_cli, is_rel_cli) = zero_cli_bin();

    for (tag, manifest, expected_prefix) in [
        ("safe", safe_manifest, "E2E_METRICS"),
        ("tiled", tiled_manifest, "E2E_TILED"),
    ] {
        let target_dir = td.path.join(format!("tgt_{tag}"));
        let t0 = Instant::now();
        let b1 = Command::new(&zero_cli)
            .env("PATH", &clean_path)
            .args([
                "build",
                "--release",
                "--fp-contract=tree-fma-bound",
                "--manifest-path",
                manifest.to_str().unwrap(),
                "--target-dir",
                target_dir.to_str().unwrap(),
            ])
            .output()
            .expect("zero build qdrant");
        let cold_ms = t0.elapsed().as_millis();
        let b1_out = String::from_utf8_lossy(&b1.stdout);
        let b1_err = String::from_utf8_lossy(&b1.stderr);
        assert!(
            b1.status.success(),
            "{tag} build failed:\n{b1_out}\n{b1_err}"
        );
        assert!(
            b1_out.contains("zero_wrapped=1") || b1_out.contains("zero_wrapped=2"),
            "{tag} expected zero_wrapped >= 1: {b1_out}"
        );

        let bin_name = if tag == "safe" {
            "e2e_qdrant_safe"
        } else {
            "e2e_qdrant_zero_tiled"
        };
        let bin_path = target_dir.join("zero-native/release").join(bin_name);
        assert!(
            nm_has_zero_wrap_symbol(&bin_path),
            "{tag}: missing __zero_wrap_* in {}",
            bin_path.display()
        );

        let r1 = Command::new(&zero_cli)
            .env("PATH", &clean_path)
            .args([
                "run",
                "--release",
                "--fp-contract=tree-fma-bound",
                "--manifest-path",
                manifest.to_str().unwrap(),
                "--target-dir",
                target_dir.to_str().unwrap(),
            ])
            .output()
            .expect("zero run qdrant");
        let r1_out = String::from_utf8_lossy(&r1.stdout);
        assert!(r1.status.success(), "{tag} run failed:\n{r1_out}");
        assert!(r1_out.contains(expected_prefix), "{tag}: {r1_out}");
        assert!(
            r1_out.contains("int_hash=03b4a76e37b0bd93"),
            "{tag} int_hash mismatch: {r1_out}"
        );
        assert!(
            r1_out.contains("fp_top_hash=1e04bd4104fb64ba"),
            "{tag} fp_top_hash mismatch: {r1_out}"
        );

        let tw0 = Instant::now();
        let b2 = Command::new(&zero_cli)
            .env("PATH", &clean_path)
            .args([
                "build",
                "--release",
                "--fp-contract=tree-fma-bound",
                "--manifest-path",
                manifest.to_str().unwrap(),
                "--target-dir",
                target_dir.to_str().unwrap(),
            ])
            .output()
            .expect("warm zero build qdrant");
        let warm_ms = tw0.elapsed().as_millis();
        let b2_out = String::from_utf8_lossy(&b2.stdout);
        assert!(b2.status.success(), "{tag} warm build failed: {b2_out}");
        assert!(
            b2_out.contains("compiled=0"),
            "{tag} expected compiled=0: {b2_out}"
        );
        assert!(
            b2_out.contains("cached=2"),
            "{tag} expected cached=2: {b2_out}"
        );
        let warm_cap = if is_rel_cli { 50 } else { 250 };
        assert!(
            warm_ms < warm_cap,
            "{tag} warm build took {warm_ms} ms (>= {warm_cap} ms)"
        );
        eprintln!("QDRANT_{tag}: cold_ms={cold_ms} warm_ms={warm_ms}");
    }
}
