// Copyright 2026 BlindLabs
//! End-to-end tests for native `.rt` Rattle staging, cross-target compilation, and CLI support.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::fe::{
    RATTLE_COMMENTED_ATTR, RATTLE_DIALECT_ATTR, RATTLE_SUPPORTED_TARGETS,
    compile_rattle_for_target, is_rattle_file, is_supported_rattle_target,
    resolve_crate_entry_with_rattle, rewrite_rattle_source, stage_rattle_source_in,
    stage_rattle_tree_in,
};

const EXEC_CORE_RT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../zero-exec-rattle/crates/exec_core/src/lib.rt");
const RANS8_RT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../zero-rans-rattle/crates/rans8/src/lib.rt");
const KERNEL_CORE_RT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../blindos/crates/kernel_core/src/lib.rt");

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "zero_rattle_native_test_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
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

#[test]
fn rewrite_rattle_source_counterfactual_and_crlf() {
    let lf_src = format!("{RATTLE_DIALECT_ATTR}\npub fn id(x: u32) -> u32 {{ x }}\n");
    let (lf_out, lf_changed) = rewrite_rattle_source(&lf_src);
    assert!(lf_changed);
    assert_ne!(lf_out, lf_src);
    assert_eq!(lf_out.lines().count(), lf_src.lines().count());
    assert_eq!(lf_out.lines().next(), Some(RATTLE_COMMENTED_ATTR));
    assert_eq!(
        lf_out.lines().nth(1),
        Some("pub fn id(x: u32) -> u32 { x }")
    );

    let crlf_src = format!("{RATTLE_DIALECT_ATTR}\r\npub fn id(x: u32) -> u32 {{ x }}\r\n");
    let (crlf_out, crlf_changed) = rewrite_rattle_source(&crlf_src);
    assert!(crlf_changed);
    assert_eq!(
        crlf_out,
        format!("{RATTLE_COMMENTED_ATTR}\r\npub fn id(x: u32) -> u32 {{ x }}\r\n")
    );

    // Line-2 attribute must NOT be rewritten (only line 1 directive is stripped).
    let line2_src = format!("// header\n{RATTLE_DIALECT_ATTR}\npub fn id(x: u32) -> u32 {{ x }}\n");
    let (line2_out, line2_changed) = rewrite_rattle_source(&line2_src);
    assert!(!line2_changed);
    assert_eq!(line2_out, line2_src);
}

#[test]
fn stage_real_rattle_sources_preserves_lines_and_never_mutates_orig() {
    let stage = TempDir::new("stage_real");
    let exec_path = Path::new(EXEC_CORE_RT);
    let rans_path = Path::new(RANS8_RT);
    assert!(is_rattle_file(exec_path));
    assert!(is_rattle_file(rans_path));

    let exec_orig = fs::read_to_string(exec_path).expect("read exec_core/src/lib.rt");
    let rans_orig = fs::read_to_string(rans_path).expect("read rans8/src/lib.rt");

    let exec_st = stage_rattle_source_in(exec_path, stage.path()).expect("stage exec_core");
    let rans_st = stage_rattle_source_in(rans_path, stage.path()).expect("stage rans8");

    for (orig_path, orig_txt, st) in [
        (exec_path, &exec_orig, &exec_st),
        (rans_path, &rans_orig, &rans_st),
    ] {
        assert!(st.directive_stripped);
        assert_ne!(st.orig_sha256, st.staged_sha256);
        assert_eq!(st.orig_lines, orig_txt.lines().count());
        assert_eq!(st.staged_lines, st.orig_lines);

        let staged_txt = fs::read_to_string(&st.staged_path).expect("read staged .rs");
        assert_eq!(staged_txt.lines().count(), orig_txt.lines().count());
        assert_eq!(staged_txt.lines().next(), Some(RATTLE_COMMENTED_ATTR));
        assert_eq!(
            orig_txt.lines().skip(1).collect::<Vec<_>>(),
            staged_txt.lines().skip(1).collect::<Vec<_>>()
        );

        // Original .rt file on disk must remain byte-for-byte untouched.
        let after = fs::read_to_string(orig_path).expect("re-read original .rt");
        assert_eq!(&after, orig_txt);
        assert_eq!(after.lines().next(), Some(RATTLE_DIALECT_ATTR));
    }

    // Counterfactual non-degeneracy across distinct real .rt inputs.
    assert_ne!(exec_st.orig_sha256, rans_st.orig_sha256);
    assert_ne!(exec_st.staged_sha256, rans_st.staged_sha256);
    assert_ne!(exec_st.staged_path, rans_st.staged_path);
}

#[test]
fn crate_entry_fallback_and_tree_staging() {
    let dir = TempDir::new("fallback");

    // Only .rt present -> fallback resolves .rt.
    let rt_only = dir.path().join("rt_only");
    fs::create_dir_all(rt_only.join("src")).expect("mkdir rt_only/src");
    let lib_rt = rt_only.join("src/lib.rt");
    let main_rt = rt_only.join("src/main.rt");
    fs::write(&lib_rt, format!("{RATTLE_DIALECT_ATTR}\npub fn f() {{}}\n")).expect("write lib.rt");
    fs::write(&main_rt, format!("{RATTLE_DIALECT_ATTR}\nfn main() {{}}\n")).expect("write main.rt");
    assert_eq!(
        resolve_crate_entry_with_rattle(&rt_only, "src/lib.rs", "src/lib.rt"),
        Some(lib_rt.clone())
    );
    assert_eq!(
        resolve_crate_entry_with_rattle(&rt_only, "src/main.rs", "src/main.rt"),
        Some(main_rt)
    );

    // Tree staging mirrors .rt -> .rs without mutating original tree.
    let staged_root = stage_rattle_tree_in(&rt_only, &dir.path().join("stage")).expect("stage tree");
    assert_ne!(staged_root, rt_only);
    let staged_lib = staged_root.join("src/lib.rs");
    assert!(staged_lib.is_file());
    let staged_txt = fs::read_to_string(&staged_lib).expect("read staged lib.rs");
    assert_eq!(staged_txt.lines().next(), Some(RATTLE_COMMENTED_ATTR));
    assert_eq!(
        fs::read_to_string(&lib_rt).expect("re-read lib.rt").lines().next(),
        Some(RATTLE_DIALECT_ATTR)
    );

    // Pure .rs tree prefers .rs and returns original directory untouched.
    let rs_only = dir.path().join("rs_only");
    fs::create_dir_all(rs_only.join("src")).expect("mkdir rs_only/src");
    let lib_rs = rs_only.join("src/lib.rs");
    let shadow_rt = rs_only.join("src/lib.rt");
    fs::write(&lib_rs, "pub fn g() {}\n").expect("write lib.rs");
    fs::write(&shadow_rt, format!("{RATTLE_DIALECT_ATTR}\npub fn g() {{}}\n"))
        .expect("write shadow lib.rt");
    assert_eq!(
        resolve_crate_entry_with_rattle(&rs_only, "src/lib.rs", "src/lib.rt"),
        Some(lib_rs)
    );
    fs::remove_file(&shadow_rt).expect("remove shadow lib.rt");
    assert_eq!(
        stage_rattle_tree_in(&rs_only, &dir.path().join("stage")).expect("pure rs tree"),
        rs_only
    );
}

#[test]
fn compile_real_rattle_all_four_targets() {
    let out = TempDir::new("cross_targets");
    assert_eq!(RATTLE_SUPPORTED_TARGETS.len(), 6);

    let cases: &[(&str, &str, &[u8])] = &[
        ("x86_64-unknown-linux-musl", "o", b"\x7fELF"),
        ("aarch64-unknown-linux-musl", "o", b"\x7fELF"),
        ("aarch64-apple-darwin", "o", b"\xcf\xfa\xed\xfe"),
        ("wasm32-unknown-unknown", "wasm", b"\0asm"),
    ];

    for (triple, ext, magic) in cases {
        let exec_out = out.path().join(format!("exec_{triple}.{ext}"));
        let rans_out = out.path().join(format!("rans_{triple}.{ext}"));

        let a_exec = compile_rattle_for_target(
            Path::new(EXEC_CORE_RT),
            triple,
            Some(&exec_out),
            "2021",
        )
        .unwrap_or_else(|e| panic!("exec_core failed for {triple}: {e}"));
        let a_rans = compile_rattle_for_target(
            Path::new(RANS8_RT),
            triple,
            Some(&rans_out),
            "2021",
        )
        .unwrap_or_else(|e| panic!("rans8 failed for {triple}: {e}"));

        assert!(a_exec.staged.directive_stripped);
        assert!(a_rans.staged.directive_stripped);
        assert_eq!(a_exec.staged.orig_lines, a_exec.staged.staged_lines);
        assert_eq!(a_rans.staged.orig_lines, a_rans.staged.staged_lines);
        assert_ne!(a_exec.output_sha256, a_rans.output_sha256);
        assert!(a_exec.output_bytes > magic.len());
        assert!(a_rans.output_bytes > magic.len());

        let eb = fs::read(&exec_out).expect("read exec artifact");
        let rb = fs::read(&rans_out).expect("read rans artifact");
        assert!(eb.starts_with(magic), "bad magic for exec_core on {triple}");
        assert!(rb.starts_with(magic), "bad magic for rans8 on {triple}");

        if *triple == "x86_64-unknown-linux-musl" {
            assert_eq!(u16::from_le_bytes([eb[18], eb[19]]), 62);
            assert_eq!(u16::from_le_bytes([rb[18], rb[19]]), 62);
        } else if *triple == "aarch64-unknown-linux-musl" {
            assert_eq!(u16::from_le_bytes([eb[18], eb[19]]), 183);
            assert_eq!(u16::from_le_bytes([rb[18], rb[19]]), 183);
        }
    }

    // Fail-closed checks for unsupported target and mismatched .wasm extension.
    assert!(
        compile_rattle_for_target(
            Path::new(EXEC_CORE_RT),
            "nonexistent-unknown-none",
            None,
            "2021"
        )
        .is_err()
    );
    assert!(
        compile_rattle_for_target(
            Path::new(EXEC_CORE_RT),
            "x86_64-unknown-linux-musl",
            Some(&out.path().join("bad.wasm")),
            "2021"
        )
        .is_err()
    );
}

#[test]
fn cli_compile_and_catalyze_real_rattle_files() {
    let bin = env!("CARGO_BIN_EXE_zero-cli");
    let out = TempDir::new("cli_rt");
    let stage_dir = out.path().join("stage");

    // 1. `zero-cli compile <file.rt> --target wasm32-unknown-unknown --emit-wasm <out.wasm>`
    let wasm_out = out.path().join("exec_core.wasm");
    let r1 = Command::new(bin)
        .env("ZERO_RATTLE_STAGE_DIR", &stage_dir)
        .args([
            "compile",
            EXEC_CORE_RT,
            "--target",
            "wasm32-unknown-unknown",
            "--emit-wasm",
        ])
        .arg(&wasm_out)
        .output()
        .expect("run zero-cli compile wasm");
    assert!(
        r1.status.success(),
        "cli compile wasm failed: stdout={} stderr={}",
        String::from_utf8_lossy(&r1.stdout),
        String::from_utf8_lossy(&r1.stderr)
    );
    let s1 = String::from_utf8_lossy(&r1.stdout);
    assert!(s1.contains("COMPILED_TARGET target=wasm32-unknown-unknown"));
    assert!(s1.contains("directive_stripped=true"));
    assert!(fs::read(&wasm_out).expect("read wasm").starts_with(b"\0asm"));

    // 2. `zero-cli compile <file.rt> --target aarch64-unknown-linux-musl --emit-elf <out.o>`
    let arm_out = out.path().join("rans8_arm64.o");
    let r2 = Command::new(bin)
        .env("ZERO_RATTLE_STAGE_DIR", &stage_dir)
        .args([
            "compile",
            RANS8_RT,
            "--target",
            "aarch64-unknown-linux-musl",
            "--emit-elf",
        ])
        .arg(&arm_out)
        .output()
        .expect("run zero-cli compile arm64");
    assert!(
        r2.status.success(),
        "cli compile arm64 failed: stdout={} stderr={}",
        String::from_utf8_lossy(&r2.stdout),
        String::from_utf8_lossy(&r2.stderr)
    );
    let arm_bytes = fs::read(&arm_out).expect("read arm64 obj");
    assert!(arm_bytes.starts_with(b"\x7fELF"));
    assert_eq!(u16::from_le_bytes([arm_bytes[18], arm_bytes[19]]), 183);

    // 3. Pure kernel `zero-cli compile <kernel.rt> --frontend fast --emit-elf <out.o>`
    let kernel_rt = out.path().join("kernel.rt");
    fs::write(
        &kernel_rt,
        format!("{RATTLE_DIALECT_ATTR}\npub fn add_bias(x: u64, b: u64) -> u64 {{ x.wrapping_add(b) }}\n"),
    )
    .expect("write kernel.rt");
    let kernel_o = out.path().join("kernel.o");
    let r3 = Command::new(bin)
        .env("ZERO_RATTLE_STAGE_DIR", &stage_dir)
        .args(["compile"])
        .arg(&kernel_rt)
        .args(["--frontend", "fast", "--emit-elf"])
        .arg(&kernel_o)
        .output()
        .expect("run zero-cli compile fast kernel.rt");
    assert!(
        r3.status.success(),
        "cli compile fast kernel.rt failed: stdout={} stderr={}",
        String::from_utf8_lossy(&r3.stdout),
        String::from_utf8_lossy(&r3.stderr)
    );
    assert!(fs::read(&kernel_o).expect("read kernel.o").starts_with(b"\x7fELF"));

    // 4. `zero-cli --catalyze <file.rt> --audit-external` (single real .rt file + dir)
    let r4 = Command::new(bin)
        .env("ZERO_RATTLE_STAGE_DIR", &stage_dir)
        .args(["--catalyze", EXEC_CORE_RT, "--audit-external"])
        .output()
        .expect("run zero-cli --catalyze exec_core/src/lib.rt");
    assert!(
        r4.status.success(),
        "cli --catalyze exec_core failed: stdout={} stderr={}",
        String::from_utf8_lossy(&r4.stdout),
        String::from_utf8_lossy(&r4.stderr)
    );
    let s4 = String::from_utf8_lossy(&r4.stdout);
    assert!(
        !s4.trim().is_empty(),
        "cli --catalyze produced empty output"
    );

    let r5 = Command::new(bin)
        .env("ZERO_RATTLE_STAGE_DIR", &stage_dir)
        .args(["--catalyze", RANS8_RT, "--audit-external"])
        .output()
        .expect("run zero-cli --catalyze rans8/src/lib.rt");
    assert!(
        r5.status.success(),
        "cli --catalyze rans8 failed: stdout={} stderr={}",
        String::from_utf8_lossy(&r5.stdout),
        String::from_utf8_lossy(&r5.stderr)
    );
    let s5 = String::from_utf8_lossy(&r5.stdout);
    assert_ne!(s4, s5, "catalyze output must differ across distinct .rt files");

    // 5. `zero-cli --catalyze <crate_dir> --audit-external` on directory containing lib.rt
    let r6 = Command::new(bin)
        .env("ZERO_RATTLE_STAGE_DIR", &stage_dir)
        .args([
            "--catalyze",
            concat!(env!("CARGO_MANIFEST_DIR"), "/../zero-exec-rattle/crates/exec_core"),
            "--audit-external",
        ])
        .output()
        .expect("run zero-cli --catalyze exec_core dir");
    assert!(
        r6.status.success(),
        "cli --catalyze exec_core dir failed: stdout={} stderr={}",
        String::from_utf8_lossy(&r6.stdout),
        String::from_utf8_lossy(&r6.stderr)
    );
    assert!(!String::from_utf8_lossy(&r6.stdout).trim().is_empty());
}

#[test]
fn stage_tree_idempotence_and_bare_metal_targets() {
    let dir = TempDir::new("idempotent_bare_metal");
    let src_root = dir.path().join("ws");
    let stage_dir = dir.path().join("stage");
    fs::create_dir_all(src_root.join("src")).expect("mkdir ws/src");
    let lib_rt = src_root.join("src/lib.rt");
    let util_rs = src_root.join("src/util.rs");
    let v1 = format!("{RATTLE_DIALECT_ATTR}\npub fn val() -> u32 {{ 1 }}\n");
    let v2 = format!("{RATTLE_DIALECT_ATTR}\npub fn val() -> u32 {{ 2 }}\n");
    let util_src = "pub fn id(x: u32) -> u32 { x }\n";
    fs::write(&lib_rt, &v1).expect("write lib.rt");
    fs::write(&util_rs, util_src).expect("write util.rs");

    // 1. Idempotence: second call returns same dir, preserves exact files and mtimes.
    let staged_1 = stage_rattle_tree_in(&src_root, &stage_dir).expect("stage tree 1");
    let staged_lib = staged_1.join("src/lib.rs");
    let staged_util = staged_1.join("src/util.rs");
    let lib_txt_1 = fs::read_to_string(&staged_lib).expect("read staged lib.rs 1");
    let util_txt_1 = fs::read_to_string(&staged_util).expect("read staged util.rs 1");
    assert_eq!(lib_txt_1.lines().next(), Some(RATTLE_COMMENTED_ATTR));
    assert_eq!(util_txt_1, util_src);
    let lib_mtime_1 = fs::metadata(&staged_lib)
        .expect("meta lib.rs 1")
        .modified()
        .expect("mtime lib.rs 1");
    let util_mtime_1 = fs::metadata(&staged_util)
        .expect("meta util.rs 1")
        .modified()
        .expect("mtime util.rs 1");

    let staged_2 = stage_rattle_tree_in(&src_root, &stage_dir).expect("stage tree 2");
    assert_eq!(staged_1, staged_2);
    assert_eq!(fs::read_to_string(&staged_lib).expect("read staged lib.rs 2"), lib_txt_1);
    assert_eq!(fs::read_to_string(&staged_util).expect("read staged util.rs 2"), util_txt_1);
    assert_eq!(
        fs::metadata(&staged_lib)
            .expect("meta lib.rs 2")
            .modified()
            .expect("mtime lib.rs 2"),
        lib_mtime_1
    );
    assert_eq!(
        fs::metadata(&staged_util)
            .expect("meta util.rs 2")
            .modified()
            .expect("mtime util.rs 2"),
        util_mtime_1
    );

    // 2. Same-length edit (even inside same mtime tick) must invalidate and update staged output.
    assert_eq!(v1.len(), v2.len());
    fs::write(&lib_rt, &v2).expect("overwrite lib.rt");
    let staged_3 = stage_rattle_tree_in(&src_root, &stage_dir).expect("stage tree 3");
    assert_eq!(staged_1, staged_3);
    let lib_txt_3 = fs::read_to_string(&staged_lib).expect("read staged lib.rs 3");
    assert_ne!(lib_txt_3, lib_txt_1);
    assert!(lib_txt_3.contains("2"));

    // 3. Deleted staged file must be restored cleanly.
    fs::remove_file(&staged_util).expect("remove staged util.rs");
    assert!(!staged_util.exists());
    let staged_4 = stage_rattle_tree_in(&src_root, &stage_dir).expect("stage tree 4");
    assert_eq!(staged_1, staged_4);
    assert_eq!(fs::read_to_string(&staged_util).expect("restored util.rs"), util_src);

    // 4. Bare-metal target support checks (6-target matrix).
    assert!(is_supported_rattle_target("aarch64-unknown-none"));
    assert!(is_supported_rattle_target("x86_64-unknown-none"));
    assert_eq!(RATTLE_SUPPORTED_TARGETS.len(), 6);

    // 5. Bare-metal compile_rattle_for_target on kernel_core/src/lib.rt.
    let kernel_path = Path::new(KERNEL_CORE_RT);
    let arm_out = dir.path().join("kernel_core_arm64.o");
    let x86_out = dir.path().join("kernel_core_x86_64.o");
    let a_arm = compile_rattle_for_target(kernel_path, "aarch64-unknown-none", Some(&arm_out), "2021")
        .expect("compile kernel_core for aarch64-unknown-none");
    let a_x86 = compile_rattle_for_target(kernel_path, "x86_64-unknown-none", Some(&x86_out), "2021")
        .expect("compile kernel_core for x86_64-unknown-none");

    let arm_bytes = fs::read(&arm_out).expect("read arm64 kernel_core obj");
    let x86_bytes = fs::read(&x86_out).expect("read x86_64 kernel_core obj");
    assert!(arm_bytes.starts_with(b"\x7fELF"), "expected ELF magic for arm64");
    assert_eq!(arm_bytes[4], 2, "expected ELF64 class for arm64");
    assert_eq!(u16::from_le_bytes([arm_bytes[18], arm_bytes[19]]), 183);

    assert!(x86_bytes.starts_with(b"\x7fELF"), "expected ELF magic for x86_64");
    assert_eq!(x86_bytes[4], 2, "expected ELF64 class for x86_64");
    assert_eq!(u16::from_le_bytes([x86_bytes[18], x86_bytes[19]]), 62);

    assert_ne!(a_arm.output_sha256, a_x86.output_sha256);
    assert_ne!(arm_bytes, x86_bytes);
}
