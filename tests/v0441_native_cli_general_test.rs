// Copyright 2026 BlindLabs
//! Counterfactual verification suite for unified `NativePolicy`, universal CLI flags,
//! in-process zero-dep spill auditing, and Two-Key SVH early cutoff (`zero v0.4.41`, Lane 4).

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::cli::native_build::NativeBuildKind;
use zero::cli::native_build::plan::ProfileSettings;
use zero::cli::native_build::policy::NativePolicy;
use zero::cli::native_build::runner::parse_native_build_args;
use zero::cli::spill_audit::{
    SpillReport, audit_objdump_text, audit_x86_code_bytes, discover_zero_nd_functions,
    enforce_zero_spills,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "zero_v0441_lane4_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("mkdir temp dir");
        Self(path)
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

fn svec(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

fn zero_bin() -> &'static str {
    env!("CARGO_BIN_EXE_zero-cli")
}

#[test]
fn native_policy_commutes_across_all_commands() {
    let cmds = [
        "build",
        "run",
        "test",
        "compile",
        "verify",
        "audit",
        "--catalyze",
        "--perf",
        "cargo",
    ];
    let prof = ProfileSettings::default();

    for cmd in cmds {
        let (clean_def, p_def) =
            NativePolicy::parse_universal_flags(&svec(&["zero", cmd, "--release"]))
                .expect("parse default release");
        assert!(p_def.release, "cmd={cmd}");
        assert!(!p_def.portable, "cmd={cmd}");
        assert!(p_def.native_cpu, "cmd={cmd}");
        assert!(p_def.native_nd, "cmd={cmd}");
        assert!(p_def.lto_thin, "cmd={cmd}");
        assert_eq!(p_def.codegen_units, Some(1), "cmd={cmd}");
        assert!(!p_def.audit_spills, "cmd={cmd}");
        assert!(!p_def.strict_spills, "cmd={cmd}");
        if matches!(cmd, "cargo" | "build" | "run" | "test") {
            assert!(clean_def.iter().any(|a| a == "--release"), "cmd={cmd}");
        } else {
            assert!(!clean_def.iter().any(|a| a == "--release"), "cmd={cmd}");
        }

        // Order-invariant permutations of `--native-nd`, `--audit-spills`, `--release`.
        let orders = [
            svec(&["zero", cmd, "--release", "--native-nd", "--audit-spills"]),
            svec(&["zero", cmd, "--audit-spills", "--release", "--native-nd"]),
            svec(&["zero", cmd, "--native-nd", "--audit-spills", "--release"]),
        ];
        let mut parsed = Vec::new();
        for argv in &orders {
            let (cleaned, p) = NativePolicy::parse_universal_flags(argv).expect("parse order");
            assert!(!cleaned.iter().any(|a| a == "--native-nd" || a == "--audit-spills"));
            parsed.push(p);
        }
        assert_eq!(parsed[0], parsed[1], "commutativity failed for {cmd}");
        assert_eq!(parsed[1], parsed[2], "commutativity failed for {cmd}");
        assert!(parsed[0].native_nd);
        assert!(parsed[0].audit_spills);
        assert!(parsed[0].native_cpu);

        // `--portable` flips `native_cpu=false`, `lto_thin=false`, `codegen_units=None` in any order.
        let (_, p_port_a) = NativePolicy::parse_universal_flags(&svec(&[
            "zero",
            cmd,
            "--release",
            "--portable",
            "--native-nd",
            "--strict-spills",
        ]))
        .expect("parse portable A");
        let (_, p_port_b) = NativePolicy::parse_universal_flags(&svec(&[
            "zero",
            cmd,
            "--strict-spills",
            "--native-nd",
            "--portable",
            "--release",
        ]))
        .expect("parse portable B");
        assert_eq!(p_port_a, p_port_b, "portable commutativity failed for {cmd}");
        assert!(!p_port_a.native_cpu);
        assert!(!p_port_a.lto_thin);
        assert_eq!(p_port_a.codegen_units, None);
        assert!(p_port_a.native_nd);
        assert!(p_port_a.audit_spills);
        assert!(p_port_a.strict_spills);

        // `--portable` commutes with `--native-nd` in either order (zero last-flag-wins).
        let (_, p_ord_a) =
            NativePolicy::parse_universal_flags(&svec(&["zero", cmd, "--portable", "--native-nd"]))
                .expect("parse portable then native-nd");
        let (_, p_ord_b) =
            NativePolicy::parse_universal_flags(&svec(&["zero", cmd, "--native-nd", "--portable"]))
                .expect("parse native-nd then portable");
        assert_eq!(p_ord_a, p_ord_b, "portable/native-nd order mismatch for {cmd}");
        assert!(!p_ord_a.native_cpu);
        assert!(!p_ord_a.lto_thin);
        assert_eq!(p_ord_a.codegen_units, None);
        assert!(p_ord_a.native_nd);

        // Args after `--` remain untouched.
        let (clean_sep, p_sep) = NativePolicy::parse_universal_flags(&svec(&[
            "zero",
            cmd,
            "--native-nd",
            "--",
            "--portable",
            "--audit-spills",
        ]))
        .expect("parse after --");
        assert!(!p_sep.portable);
        assert!(!p_sep.audit_spills);
        assert_eq!(
            &clean_sep[clean_sep.len() - 3..],
            &["--", "--portable", "--audit-spills"]
        );
    }

    // Verify effective rustc codegen flags for native release vs portable.
    let rel = NativePolicy::for_release(true);
    let port = NativePolicy {
        portable: true,
        ..NativePolicy::for_release(true)
    }
    .finalize();
    let bin_flags = rel.effective_rustc_flags("bin", &prof);
    assert!(bin_flags.contains(&"codegen-units=1".to_owned()), "{bin_flags:?}");
    assert!(bin_flags.contains(&"lto=thin".to_owned()), "{bin_flags:?}");
    assert!(bin_flags.contains(&"target-cpu=native".to_owned()), "{bin_flags:?}");
    let rlib_flags = rel.effective_rustc_flags("rlib", &prof);
    assert!(rlib_flags.contains(&"codegen-units=1".to_owned()), "{rlib_flags:?}");
    assert!(!rlib_flags.contains(&"lto=thin".to_owned()), "{rlib_flags:?}");
    assert!(rlib_flags.contains(&"target-cpu=native".to_owned()), "{rlib_flags:?}");
    assert!(port.effective_rustc_flags("bin", &prof).is_empty());
    assert_ne!(
        rel.cache_tag(Some("native"), &prof),
        port.cache_tag(None, &prof)
    );

    // Direct `parse_native_build_args` accepts universal flags cleanly.
    let nb = parse_native_build_args(
        NativeBuildKind::Build,
        &svec(&["--release", "--native-nd", "--audit-spills", "--portable"]),
    )
    .expect("parse_native_build_args universal");
    assert!(nb.release);
    assert!(nb.native_nd);
    assert!(nb.audit_spills);
    assert!(nb.portable);
}

#[test]
fn spill_audit_counterfactual_x86_bytes_loop_spill_bomb() {
    // Clean loop: push rbp; sub rsp,0x20; xor eax,eax; [L: add rax,1; sub rdi,1; jne L]; add rsp,0x20; pop rbp; ret
    let clean_code: Vec<u8> = vec![
        0x55, // push rbp
        0x48, 0x83, 0xEC, 0x20, // sub rsp, 0x20
        0x31, 0xC0, // xor eax, eax
        0x48, 0x83, 0xC0, 0x01, // add rax, 1      (offset 7)
        0x48, 0x83, 0xEF, 0x01, // sub rdi, 1      (offset 11)
        0x75, 0xF6, // jne -10 -> offset 7         (offset 15..17)
        0x48, 0x83, 0xC4, 0x20, // add rsp, 0x20
        0x5D, // pop rbp
        0xC3, // ret
    ];

    // Mutated loop: injects `mov [rsp+0x10], rax` (48 89 44 24 10) inside the loop body.
    let spilled_rsp_code: Vec<u8> = vec![
        0x55, // push rbp
        0x48, 0x83, 0xEC, 0x20, // sub rsp, 0x20
        0x31, 0xC0, // xor eax, eax
        0x48, 0x83, 0xC0, 0x01, // add rax, 1      (offset 7)
        0x48, 0x89, 0x44, 0x24, 0x10, // mov [rsp+0x10], rax (offset 11)
        0x48, 0x83, 0xEF, 0x01, // sub rdi, 1      (offset 16)
        0x75, 0xF1, // jne -15 -> offset 7         (offset 20..22)
        0x48, 0x83, 0xC4, 0x20, // add rsp, 0x20
        0x5D, // pop rbp
        0xC3, // ret
    ];

    // Mutated loop: injects `mov [rbp-0x8], rax` (48 89 45 f8) inside the loop body.
    let spilled_rbp_code: Vec<u8> = vec![
        0x55, // push rbp
        0x48, 0x83, 0xEC, 0x20, // sub rsp, 0x20
        0x31, 0xC0, // xor eax, eax
        0x48, 0x83, 0xC0, 0x01, // add rax, 1      (offset 7)
        0x48, 0x89, 0x45, 0xF8, // mov [rbp-0x8], rax (offset 11)
        0x48, 0x83, 0xEF, 0x01, // sub rdi, 1      (offset 15)
        0x75, 0xF2, // jne -14 -> offset 7         (offset 19..21)
        0x48, 0x83, 0xC4, 0x20, // add rsp, 0x20
        0x5D, // pop rbp
        0xC3, // ret
    ];

    // Mutated loop: injects zero-displacement `mov rax, [rsp]` (48 8b 04 24) inside loop.
    let spilled_rsp_zero_code: Vec<u8> = vec![
        0x55, // push rbp
        0x48, 0x83, 0xEC, 0x20, // sub rsp, 0x20
        0x31, 0xC0, // xor eax, eax
        0x48, 0x83, 0xC0, 0x01, // add rax, 1       (offset 7)
        0x48, 0x8B, 0x04, 0x24, // mov rax, [rsp]   (offset 11)
        0x48, 0x83, 0xEF, 0x01, // sub rdi, 1       (offset 15)
        0x75, 0xF2, // jne -14 -> offset 7          (offset 19..21)
        0x48, 0x83, 0xC4, 0x20, // add rsp, 0x20
        0x5D, // pop rbp
        0xC3, // ret
    ];

    // Mutated loop: injects zero-displacement `vmovdqu [rsp], ymm0` (c5 fe 7f 04 24) inside loop.
    let spilled_vex_rsp_zero_code: Vec<u8> = vec![
        0x55, // push rbp
        0x48, 0x83, 0xEC, 0x20, // sub rsp, 0x20
        0x31, 0xC0, // xor eax, eax
        0x48, 0x83, 0xC0, 0x01, // add rax, 1           (offset 7)
        0xC5, 0xFE, 0x7F, 0x04, 0x24, // vmovdqu [rsp], ymm0 (offset 11)
        0x48, 0x83, 0xEF, 0x01, // sub rdi, 1           (offset 16)
        0x75, 0xF1, // jne -15 -> offset 7              (offset 20..22)
        0x48, 0x83, 0xC4, 0x20, // add rsp, 0x20
        0x5D, // pop rbp
        0xC3, // ret
    ];

    // Prologue-only stack store (outside loop) must NOT trigger a hot-loop spill.
    let prologue_store_code: Vec<u8> = vec![
        0x55, // push rbp
        0x48, 0x83, 0xEC, 0x20, // sub rsp, 0x20
        0x48, 0x89, 0x44, 0x24, 0x10, // mov [rsp+0x10], rax (prologue)
        0x31, 0xC0, // xor eax, eax
        0x48, 0x83, 0xC0, 0x01, // add rax, 1      (offset 12)
        0x48, 0x83, 0xEF, 0x01, // sub rdi, 1      (offset 16)
        0x75, 0xF6, // jne -10 -> offset 12        (offset 20..22)
        0x48, 0x83, 0xC4, 0x20, // add rsp, 0x20
        0x5D, // pop rbp
        0xC3, // ret
    ];

    let clean: SpillReport = audit_x86_code_bytes("clean_loop", &clean_code).expect("clean ok");
    assert_eq!(clean.source, "x86_decode");
    assert_eq!(clean.rsp_mem, 0);
    assert_eq!(clean.loop_insns, 3);
    assert!(enforce_zero_spills(&clean).is_ok());

    let spilled = audit_x86_code_bytes("spilled_rsp", &spilled_rsp_code).expect("spilled ok");
    assert_eq!(spilled.rsp_mem, 1);
    assert_ne!(clean.rsp_mem, spilled.rsp_mem);
    let err = enforce_zero_spills(&spilled).expect_err("must fail closed on rsp spill");
    assert!(err.contains("spilled_rsp") && err.contains("rsp_mem=1"), "{err}");

    let spilled_rbp = audit_x86_code_bytes("spilled_rbp", &spilled_rbp_code).expect("rbp ok");
    assert_eq!(spilled_rbp.rsp_mem, 1);
    assert_ne!(clean.rsp_mem, spilled_rbp.rsp_mem);
    assert!(enforce_zero_spills(&spilled_rbp).is_err());

    let spilled_zero =
        audit_x86_code_bytes("spilled_rsp_zero", &spilled_rsp_zero_code).expect("rsp0 ok");
    assert_eq!(spilled_zero.rsp_mem, 1);
    assert_ne!(clean.rsp_mem, spilled_zero.rsp_mem);
    let err_z = enforce_zero_spills(&spilled_zero).expect_err("must catch [rsp] zero-disp");
    assert!(err_z.contains("spilled_rsp_zero") && err_z.contains("--portable"), "{err_z}");

    let spilled_vex0 =
        audit_x86_code_bytes("spilled_vex_rsp0", &spilled_vex_rsp_zero_code).expect("vex0 ok");
    assert_eq!(spilled_vex0.rsp_mem, 1);
    assert_ne!(clean.rsp_mem, spilled_vex0.rsp_mem);
    assert!(enforce_zero_spills(&spilled_vex0).is_err());

    let prologue_ok =
        audit_x86_code_bytes("prologue_only", &prologue_store_code).expect("prologue ok");
    assert_eq!(prologue_ok.rsp_mem, 0);
    assert!(enforce_zero_spills(&prologue_ok).is_ok());
}

#[test]
fn spill_audit_counterfactual_objdump_and_zero_nd_discovery() {
    let td = TempDir::new("discover");
    let src_dir = td.path().join("src");
    fs::create_dir_all(&src_dir).expect("mkdir src");
    fs::write(
        src_dir.join("lib.rs"),
        concat!(
            "#[zero_nd]\n",
            "pub fn hot_kernel(n: u64) -> u64 { n }\n",
            "#[zero::zero_nd]\n",
            "#[inline(never)]\n",
            "pub fn hot_vec_sum(n: u64) -> u64 { n + 1 }\n",
            "pub fn cold_helper() -> u64 { 0 }\n",
        ),
    )
    .expect("write lib.rs");
    let discovered = discover_zero_nd_functions(&[td.path().to_path_buf()]);
    assert_eq!(
        discovered,
        vec!["hot_kernel".to_owned(), "hot_vec_sum".to_owned()]
    );

    let clean_disasm = concat!(
        "0000000000001000 <my_crate::hot_kernel>:\n",
        "    1000:\t55                   \tpush   %rbp\n",
        "    1001:\t48 83 ec 20          \tsub    $0x20,%rsp\n",
        "    1005:\t48 8d 7c 24 10       \tlea    0x10(%rsp),%rdi\n",
        "    100a:\t48 83 c0 01          \tadd    $0x1,%rax\n",
        "    100e:\t48 83 ef 01          \tsub    $0x1,%rdi\n",
        "    1012:\t75 f6                \tjne    100a <my_crate::hot_kernel+0xa>\n",
        "    1014:\t48 83 c4 20          \tadd    $0x20,%rsp\n",
        "    1018:\t5d                   \tpop    %rbp\n",
        "    1019:\tc3                   \tret\n",
    );
    let spilled_disasm = concat!(
        "0000000000001000 <my_crate::hot_kernel>:\n",
        "    1000:\t55                   \tpush   %rbp\n",
        "    1001:\t48 83 ec 20          \tsub    $0x20,%rsp\n",
        "    1005:\t48 83 c0 01          \tadd    $0x1,%rax\n",
        "    1009:\t48 89 44 24 10       \tmov    %rax,0x10(%rsp)\n",
        "    100e:\t48 83 ef 01          \tsub    $0x1,%rdi\n",
        "    1012:\t75 f1                \tjne    1005 <my_crate::hot_kernel+0x5>\n",
        "    1014:\t48 83 c4 20          \tadd    $0x20,%rsp\n",
        "    1018:\t5d                   \tpop    %rbp\n",
        "    1019:\tc3                   \tret\n",
    );

    let clean = audit_objdump_text("clean.bin", clean_disasm, &discovered);
    let spilled = audit_objdump_text("spilled.bin", spilled_disasm, &discovered);
    assert_eq!(clean.rsp_mem, 0);
    assert_eq!(spilled.rsp_mem, 1);
    assert_ne!(clean.rsp_mem, spilled.rsp_mem);
    assert!(enforce_zero_spills(&clean).is_ok());
    let err = enforce_zero_spills(&spilled).expect_err("objdump spill must fail closed");
    assert!(err.contains("hot_kernel"), "{err}");

    let zero_disp_disasm = concat!(
        "0000000000001000 <my_crate::hot_kernel>:\n",
        "    1000:\t55                   \tpush   %rbp\n",
        "    1001:\t48 83 ec 20          \tsub    $0x20,%rsp\n",
        "    1005:\t48 8b 04 24          \tmov    (%rsp),%rax\n",
        "    1009:\tc5 fe 7f 04 cc       \tvmovdqu %ymm0,(%rsp,%rcx,8)\n",
        "    100e:\t48 83 ef 01          \tsub    $0x1,%rdi\n",
        "    1012:\t75 f1                \tjne    1005 <my_crate::hot_kernel+0x5>\n",
        "    1014:\t48 83 c4 20          \tadd    $0x20,%rsp\n",
        "    1018:\t5d                   \tpop    %rbp\n",
        "    1019:\tc3                   \tret\n",
    );
    let zero_disp = audit_objdump_text("zdisp.bin", zero_disp_disasm, &discovered);
    assert_eq!(zero_disp.rsp_mem, 2);
    assert_ne!(clean.rsp_mem, zero_disp.rsp_mem);
    assert!(enforce_zero_spills(&zero_disp).is_err());
}

#[test]
fn e2e_cli_compile_and_build_release_native_nd_audit_spills() {
    let td = TempDir::new("e2e");

    // 1. `zero compile --audit-spills --native-nd` and `zero verify --audit-spills --native-nd`
    let rs_path = td.path().join("kernel.rs");
    let obj_path = td.path().join("kernel.o");
    fs::write(&rs_path, "pub fn mix_add(a: i64, b: i64) -> i64 { (a + b) * 3 }\n")
        .expect("write kernel.rs");

    let c_out = Command::new(zero_bin())
        .args([
            "compile",
            rs_path.to_str().expect("utf8 path"),
            "--emit-elf",
            obj_path.to_str().expect("utf8 path"),
            "--native-nd",
            "--audit-spills",
        ])
        .output()
        .expect("spawn zero compile");
    let c_stdout = String::from_utf8_lossy(&c_out.stdout);
    let c_stderr = String::from_utf8_lossy(&c_out.stderr);
    assert!(
        c_out.status.success(),
        "compile failed:\nstdout={c_stdout}\nstderr={c_stderr}"
    );
    assert!(c_stdout.contains("COMPILED_ELF fn=mix_add"), "{c_stdout}");
    assert!(
        c_stderr.contains("SPILL_AUDIT target=mix_add source=x86_decode")
            && c_stderr.contains("rsp_mem=0 status=ok"),
        "{c_stderr}"
    );

    let v_out = Command::new(zero_bin())
        .args([
            "verify",
            rs_path.to_str().expect("utf8 path"),
            "--audit-spills",
            "--native-nd",
        ])
        .output()
        .expect("spawn zero verify");
    let v_stdout = String::from_utf8_lossy(&v_out.stdout);
    let v_stderr = String::from_utf8_lossy(&v_out.stderr);
    assert!(
        v_out.status.success(),
        "verify failed:\nstdout={v_stdout}\nstderr={v_stderr}"
    );
    assert!(v_stdout.contains("VERIFIED fn=mix_add"), "{v_stdout}");
    assert!(v_stderr.contains("SPILL_AUDIT target=mix_add"), "{v_stderr}");

    // 2. `zero build --release --native-nd --audit-spills` preserving Two-Key SVH early cutoff
    let ws = td.path().join("ws");
    let tgt = td.path().join("tgt");
    let a_dir = ws.join("lib_a");
    let b_dir = ws.join("bin_b");
    fs::create_dir_all(a_dir.join("src")).expect("mkdir a");
    fs::create_dir_all(b_dir.join("src")).expect("mkdir b");
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"lib_a\", \"bin_b\"]\n",
    )
    .expect("write ws Cargo.toml");
    fs::write(
        a_dir.join("Cargo.toml"),
        "[package]\nname = \"lib_a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .expect("write a Cargo.toml");
    fs::write(
        a_dir.join("src/lib.rs"),
        "pub fn compute(x: u64) -> u64 { helper(x) }\nfn helper(x: u64) -> u64 { x.wrapping_add(1) }\n",
    )
    .expect("write a lib.rs");
    fs::write(
        b_dir.join("Cargo.toml"),
        "[package]\nname = \"bin_b\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nlib_a = { path = \"../lib_a\" }\n",
    )
    .expect("write b Cargo.toml");
    fs::write(
        b_dir.join("src/main.rs"),
        "fn main() { println!(\"{}\", lib_a::compute(41)); }\n",
    )
    .expect("write b main.rs");

    let b1 = Command::new(zero_bin())
        .args([
            "build",
            "--release",
            "--native-nd",
            "--audit-spills",
            "--manifest-path",
            ws.join("Cargo.toml").to_str().expect("utf8"),
            "--target-dir",
            tgt.to_str().expect("utf8"),
        ])
        .output()
        .expect("spawn zero build 1");
    let b1_out = String::from_utf8_lossy(&b1.stdout);
    let b1_err = String::from_utf8_lossy(&b1.stderr);
    assert!(
        b1.status.success(),
        "build 1 failed:\nstdout={b1_out}\nstderr={b1_err}"
    );
    assert!(b1_out.contains("NATIVE_BUILD profile=release"), "{b1_out}");
    assert!(b1_out.contains("target_cpu=native"), "{b1_out}");
    assert!(b1_out.contains("native_nd=true audit_spills=true"), "{b1_out}");
    assert!(b1_err.contains("SPILL_AUDIT"), "{b1_err}");

    // Warm build must hit cache cleanly.
    let b2 = Command::new(zero_bin())
        .args([
            "build",
            "--audit-spills",
            "--native-nd",
            "--release",
            "--manifest-path",
            ws.join("Cargo.toml").to_str().expect("utf8"),
            "--target-dir",
            tgt.to_str().expect("utf8"),
        ])
        .output()
        .expect("spawn zero build 2");
    let b2_out = String::from_utf8_lossy(&b2.stdout);
    assert!(b2.status.success(), "build 2 failed: {b2_out}");
    assert!(b2_out.contains("compiled=0"), "warm build must be cached: {b2_out}");

    // `--portable` must opt out of `target-cpu=native` cleanly.
    let b_port = Command::new(zero_bin())
        .args([
            "build",
            "--release",
            "--portable",
            "--native-nd",
            "--manifest-path",
            ws.join("Cargo.toml").to_str().expect("utf8"),
            "--target-dir",
            tgt.to_str().expect("utf8"),
        ])
        .output()
        .expect("spawn zero build portable");
    let bp_out = String::from_utf8_lossy(&b_port.stdout);
    assert!(b_port.status.success(), "portable build failed: {bp_out}");
    assert!(bp_out.contains("target_cpu=portable native_nd=true"), "{bp_out}");
}
