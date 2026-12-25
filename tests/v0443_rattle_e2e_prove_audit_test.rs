// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! End-to-end tests for seamless `zero rattle` / `rattle` CLI wiring,
//! `zero verify` GPU auto-routing, `zero audit` `.rt` E2E verification,
//! fail-closed counterfactual knockouts, and live Cubical Agda <-> Rattle commuting squares.

use std::fs;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicU64, Ordering};

use zero::cli::rattle_cli::try_handle_rattle_cli;
use zero::fe::agda::resolve_agda_bin;
use zero::fe::rattle::{
    RATTLE_DIALECT_ATTR, RattleAgdaCommuteReport, format_agda_commute_report,
    prove_and_audit_agda_rattle_commute, prove_and_audit_rattle_file, prove_and_audit_rattle_path,
};

const ZERO_BIN: &str = env!("CARGO_BIN_EXE_zero-cli");
const MANIFEST_DIR: &str = env!("CARGO_MANIFEST_DIR");

static SEQ: AtomicU64 = AtomicU64::new(1);

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "zero_v0443_r2_{tag}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn s(v: &str) -> String {
    v.to_owned()
}

fn rattle_dir() -> PathBuf {
    Path::new(MANIFEST_DIR).join("rattle")
}

fn require_live_agda() -> bool {
    if resolve_agda_bin().is_some() {
        return true;
    }
    if std::env::var_os("ZERO_SKIP_LIVE_AGDA").is_some() {
        return false;
    }
    panic!("live Agda 2.8.0 binary is required (set ZERO_SKIP_LIVE_AGDA=1 only for offline CI)");
}

#[test]
fn rattle_cli_proves_and_audits_self_hosted_cpu_and_gpu_contracts() {
    let dir = rattle_dir();
    let nd_rt = dir.join("nd_contract.rt");
    let gpu_rt = dir.join("gpu_contract.rt");
    assert!(nd_rt.is_file(), "missing {}", nd_rt.display());
    assert!(gpu_rt.is_file(), "missing {}", gpu_rt.display());

    // Direct CLI handler dispatch on directory (`zero rattle rattle/`).
    let cli_args = vec![s("zero"), s("rattle"), dir.to_string_lossy().into_owned()];
    let res = try_handle_rattle_cli(&cli_args).expect("zero rattle should match");
    assert_eq!(res.expect("zero rattle rattle/ should succeed"), ExitCode::SUCCESS);

    // Structured report assertions across both CPU and GPU contracts.
    let reports = prove_and_audit_rattle_path(&dir, true).expect("prove_and_audit_rattle_path");
    assert!(reports.len() >= 2, "expected at least nd_contract.rt and gpu_contract.rt");

    let nd_rep = reports
        .iter()
        .find(|r| r.path.file_name().and_then(|n| n.to_str()) == Some("nd_contract.rt"))
        .expect("missing nd_contract.rt report");
    let gpu_rep = reports
        .iter()
        .find(|r| r.path.file_name().and_then(|n| n.to_str()) == Some("gpu_contract.rt"))
        .expect("missing gpu_contract.rt report");

    for rep in [nd_rep, gpu_rep] {
        assert!(
            rep.all_passed(),
            "contract failed {}: dialect={} unsafe={} lint={} errors={:?} lint_msgs={:?}",
            rep.path.display(),
            rep.dialect_verified,
            rep.unsafe_count,
            rep.lint_findings,
            rep.errors,
            rep.lint_messages
        );
        assert!(rep.dialect_verified);
        assert_eq!(rep.unsafe_count, 0);
        assert_eq!(rep.lint_findings, 0);
        assert!(rep.errors.is_empty());
        assert!(!rep.fn_proofs.is_empty());
        for p in &rep.fn_proofs {
            assert!(p.z3_icf, "expected z3_icf=true for {}", p.fn_name);
        }
    }

    // CPU contract: zero stack spills across all proved functions.
    for p in &nd_rep.fn_proofs {
        assert_eq!(p.spills, 0, "expected 0 spills on CPU fn {}", p.fn_name);
    }

    // GPU contract: 64-lane parity verified across all GPU kernels.
    assert!(
        gpu_rep.fn_proofs.iter().any(|p| p.parity_lanes >= 64),
        "expected at least one GPU kernel with parity_lanes >= 64"
    );
    for p in &gpu_rep.fn_proofs {
        assert!(
            p.parity_lanes >= 64,
            "expected parity_lanes >= 64 for GPU fn {}, got {}",
            p.fn_name,
            p.parity_lanes
        );
    }

    // Subprocess JSON check via zero-cli.
    let out = Command::new(ZERO_BIN)
        .args(["rattle", dir.to_str().expect("utf8 path"), "--json"])
        .output()
        .expect("run zero-cli rattle --json");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout={stdout}\nstderr={stderr}");
    assert!(stdout.contains("nd_contract.rt"), "missing nd_contract.rt in json: {stdout}");
    assert!(stdout.contains("gpu_contract.rt"), "missing gpu_contract.rt in json: {stdout}");
}

#[test]
fn rattle_argv0_alias_and_zero_verify_auto_route_gpu_rt() {
    let dir = rattle_dir();
    let nd_rt = dir.join("nd_contract.rt");
    let gpu_rt = dir.join("gpu_contract.rt");

    // argv[0] basename "rattle" dispatch variants.
    assert_eq!(
        try_handle_rattle_cli(&[s("rattle"), s("--help")])
            .expect("argv0 help")
            .expect("help ok"),
        ExitCode::SUCCESS
    );
    assert_eq!(
        try_handle_rattle_cli(&[s("/usr/local/bin/rattle"), s("--version")])
            .expect("argv0 version")
            .expect("version ok"),
        ExitCode::SUCCESS
    );
    assert_eq!(
        try_handle_rattle_cli(&[
            s("/usr/local/bin/rattle"),
            gpu_rt.to_string_lossy().into_owned(),
        ])
        .expect("argv0 gpu_rt")
        .expect("gpu_rt ok"),
        ExitCode::SUCCESS
    );
    assert_eq!(
        try_handle_rattle_cli(&[
            s("rattle"),
            s("audit"),
            nd_rt.to_string_lossy().into_owned(),
        ])
        .expect("argv0 audit nd_rt")
        .expect("nd_rt audit ok"),
        ExitCode::SUCCESS
    );
    assert_eq!(
        try_handle_rattle_cli(&[
            s("rattle"),
            s("prove"),
            gpu_rt.to_string_lossy().into_owned(),
        ])
        .expect("argv0 prove gpu_rt")
        .expect("gpu_rt prove ok"),
        ExitCode::SUCCESS
    );
    // Non-matching argv[0] and subcommand returns None.
    assert!(try_handle_rattle_cli(&[s("zero"), s("check-tcb")]).is_none());

    // Live `zero verify rattle/gpu_contract.rt --tv` WITHOUT `--target metal`!
    let verify_out = Command::new(ZERO_BIN)
        .args(["verify", gpu_rt.to_str().expect("utf8 path"), "--tv"])
        .output()
        .expect("run zero-cli verify gpu_contract.rt --tv");
    let v_stdout = String::from_utf8_lossy(&verify_out.stdout);
    let v_stderr = String::from_utf8_lossy(&verify_out.stderr);
    assert!(
        verify_out.status.success(),
        "zero verify auto-route failed:\nstdout={v_stdout}\nstderr={v_stderr}"
    );
    assert!(
        v_stdout.contains("VERIFIED_AGX"),
        "expected AGX auto-route verification output, got:\n{v_stdout}"
    );
    assert!(
        v_stdout.contains("z3_icf=true"),
        "expected z3_icf=true in verify output, got:\n{v_stdout}"
    );

    // Live `zero audit` on both GPU and CPU `.rt` files (including `--audit-spills`).
    for path in [&gpu_rt, &nd_rt] {
        let audit_out = Command::new(ZERO_BIN)
            .args(["audit", path.to_str().expect("utf8 path")])
            .output()
            .expect("run zero-cli audit");
        let a_stdout = String::from_utf8_lossy(&audit_out.stdout);
        let a_stderr = String::from_utf8_lossy(&audit_out.stderr);
        assert!(
            audit_out.status.success(),
            "zero audit failed for {}:\nstdout={a_stdout}\nstderr={a_stderr}",
            path.display()
        );
    }
    let audit_spills = Command::new(ZERO_BIN)
        .args(["audit", gpu_rt.to_str().expect("utf8 path"), "--audit-spills"])
        .output()
        .expect("run zero-cli audit --audit-spills on gpu_contract.rt");
    assert!(
        audit_spills.status.success(),
        "zero audit --audit-spills failed on .rt source:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&audit_spills.stdout),
        String::from_utf8_lossy(&audit_spills.stderr)
    );

    // Live subprocess argv[0] = "rattle" tests inside Cargo workspace dir.
    let bare_out = Command::new(ZERO_BIN)
        .arg0("rattle")
        .current_dir(MANIFEST_DIR)
        .output()
        .expect("run bare rattle in Cargo workspace");
    let bare_stdout = String::from_utf8_lossy(&bare_out.stdout);
    let bare_stderr = String::from_utf8_lossy(&bare_out.stderr);
    assert!(
        bare_out.status.success(),
        "bare rattle failed in workspace:\nstdout={bare_stdout}\nstderr={bare_stderr}"
    );
    assert!(
        bare_stdout.contains("zero rattle") && bare_stdout.contains("rattle [prove|audit|verify|check]"),
        "bare rattle was hijacked instead of printing RATTLE_USAGE:\nstdout={bare_stdout}\nstderr={bare_stderr}"
    );

    let help_out = Command::new(ZERO_BIN)
        .arg0("rattle")
        .arg("--help")
        .current_dir(MANIFEST_DIR)
        .output()
        .expect("run rattle --help");
    let help_stdout = String::from_utf8_lossy(&help_out.stdout);
    assert!(
        help_out.status.success() && help_stdout.contains("rattle [prove|audit|verify|check]"),
        "rattle --help failed:\nstdout={help_stdout}\nstderr={}",
        String::from_utf8_lossy(&help_out.stderr)
    );

    let fp_out = Command::new(ZERO_BIN)
        .arg0("rattle")
        .arg(gpu_rt.to_str().expect("utf8 path"))
        .current_dir(MANIFEST_DIR)
        .env("ZERO_FP_CONTRACT", "tree-fma-bound")
        .output()
        .expect("run rattle gpu_contract.rt with ZERO_FP_CONTRACT=tree-fma-bound");
    let fp_stdout = String::from_utf8_lossy(&fp_out.stdout);
    let fp_stderr = String::from_utf8_lossy(&fp_out.stderr);
    assert!(
        fp_out.status.success(),
        "rattle with ZERO_FP_CONTRACT failed:\nstdout={fp_stdout}\nstderr={fp_stderr}"
    );
    assert!(
        fp_stdout.contains("RATTLE_AUDIT status=PASS"),
        "expected RATTLE_AUDIT status=PASS under ZERO_FP_CONTRACT:\nstdout={fp_stdout}\nstderr={fp_stderr}"
    );
}

#[test]
fn rattle_e2e_audit_fails_closed_on_divergent_barrier_ro_atomic_and_unsafe() {
    let tmp = ScratchDir::new("knockout");

    // Clean baseline control for counterfactual assert_ne! verification.
    let good_rt = tmp.path().join("good_gpu.rt");
    let good_src = format!(
        "{RATTLE_DIALECT_ATTR}\n\
#![no_std]\n\
pub fn good_sync(inp: &[f32], out: &mut [f32], ctr: &mut [u32], tid_x: u32, tgid_x: u32, gid_x: u32) -> f32 {{\n\
    let x = inp[gid_x];\n\
    let s = simd_sum_f32(x);\n\
    tg_store_f32(tid_x, s);\n\
    tg_barrier();\n\
    let y = tg_load_f32(tid_x);\n\
    let _p = atomic_add_u32(ctr, tgid_x, 1u32);\n\
    out[gid_x] = y;\n\
    y\n\
}}\n"
    );
    fs::write(&good_rt, &good_src).expect("write good_gpu.rt");
    let good_rep = prove_and_audit_rattle_file(&good_rt, true).expect("audit good_gpu.rt");
    assert!(
        good_rep.all_passed(),
        "baseline control should pass: errors={:?} lint={:?} unsafe={} dialect={}",
        good_rep.errors,
        good_rep.lint_messages,
        good_rep.unsafe_count,
        good_rep.dialect_verified
    );

    // (a) Divergent tg_barrier() inside `if tid_x < 16`.
    let div_rt = tmp.path().join("divergent_barrier.rt");
    let div_src = format!(
        "{RATTLE_DIALECT_ATTR}\n\
#![no_std]\n\
pub fn bad_div_barrier(inp: &[f32], out: &mut [f32], tid_x: u32, gid_x: u32) -> f32 {{\n\
    let x = inp[gid_x];\n\
    if tid_x < 16u32 {{\n\
        tg_barrier();\n\
    }}\n\
    out[gid_x] = x;\n\
    x\n\
}}\n"
    );
    fs::write(&div_rt, &div_src).expect("write divergent_barrier.rt");

    // (b) atomic_add_u32 on read-only `&[u32]` buffer.
    let ro_atomic_rt = tmp.path().join("ro_atomic.rt");
    let ro_atomic_src = format!(
        "{RATTLE_DIALECT_ATTR}\n\
#![no_std]\n\
pub fn bad_ro_atomic(ro_buf: &[u32], out: &mut [u32], gid_x: u32) -> u32 {{\n\
    let prev = atomic_add_u32(ro_buf, gid_x, 1u32);\n\
    out[gid_x] = prev;\n\
    prev\n\
}}\n"
    );
    fs::write(&ro_atomic_rt, &ro_atomic_src).expect("write ro_atomic.rt");

    // (c) `unsafe { ... }` block.
    let unsafe_rt = tmp.path().join("has_unsafe.rt");
    let unsafe_src = format!(
        "{RATTLE_DIALECT_ATTR}\n\
#![no_std]\n\
pub fn bad_unsafe(x: u64) -> u64 {{\n\
    unsafe {{ x.wrapping_add(1u64) }}\n\
}}\n"
    );
    fs::write(&unsafe_rt, &unsafe_src).expect("write has_unsafe.rt");

    // (d) Missing `#![dialect(Rust)]`.
    let nodialect_rt = tmp.path().join("missing_dialect.rt");
    let nodialect_src = "\
#![no_std]\n\
pub fn bad_no_dialect(x: u64) -> u64 {\n\
    x.wrapping_add(1u64)\n\
}\n";
    fs::write(&nodialect_rt, nodialect_src).expect("write missing_dialect.rt");

    for (label, bad_path) in [
        ("divergent_barrier", &div_rt),
        ("ro_atomic", &ro_atomic_rt),
        ("has_unsafe", &unsafe_rt),
        ("missing_dialect", &nodialect_rt),
    ] {
        // Check structured API fails closed (either Err or !all_passed()).
        match prove_and_audit_rattle_file(bad_path, true) {
            Ok(bad_rep) => {
                assert_ne!(
                    bad_rep.all_passed(),
                    good_rep.all_passed(),
                    "knockout {label} must flip all_passed() from true to false"
                );
                assert!(!bad_rep.all_passed(), "knockout {label} must fail");
                if label == "has_unsafe" {
                    assert!(bad_rep.unsafe_count > 0, "expected unsafe_count > 0");
                }
                if label == "missing_dialect" {
                    assert!(!bad_rep.dialect_verified, "expected dialect_verified=false");
                }
            }
            Err(_) => {
                // Hard error also fails closed.
            }
        }

        // Check `zero-cli audit <bad.rt>` exits non-zero.
        let audit_out = Command::new(ZERO_BIN)
            .args(["audit", bad_path.to_str().expect("utf8 path")])
            .output()
            .expect("run zero-cli audit on knockout");
        assert!(
            !audit_out.status.success(),
            "knockout {label} must fail `zero audit`, got exit 0:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&audit_out.stdout),
            String::from_utf8_lossy(&audit_out.stderr)
        );
    }
}

const COMMUTE_GPU_AGDA_SRC: &str = r#"{-# OPTIONS --cubical --safe --guardedness #-}
module ZeroV0443RattleCliCommute where

open import Agda.Builtin.Bool using (Bool; true; false)
open import Agda.Builtin.Nat using (Nat; _==_)
open import Agda.Builtin.Float using (Float; primFloatPlus; primFloatTimes)

if_then_else_ : {A : Set} -> Bool -> A -> A -> A
if true  then x else _ = x
if false then _ else y = y

infix 0 if_then_else_

U32 : Set
U32 = Nat

F32 : Set
F32 = Float

BufR : Set -> Set
BufR A = Nat -> A

BufRW : Set -> Set
BufRW A = Nat -> A

loadBuf : {A : Set} -> BufR A -> Nat -> A
loadBuf b i = b i

storeBuf : {A : Set} -> BufRW A -> Nat -> A -> BufRW A
storeBuf b i v j = if i == j then v else b j

fadd : F32 -> F32 -> F32
fadd = primFloatPlus

fmul : F32 -> F32 -> F32
fmul = primFloatTimes

data Token : Set where
  tok : Token

gpuTgStoreF32 : U32 -> F32 -> Token
gpuTgStoreF32 _ _ = tok

gpuTgBarrier : Token
gpuTgBarrier = tok

gpuTgLoadF32 : U32 -> F32
gpuTgLoadF32 _ = 0.0

gpuSimdSumF32 : F32 -> F32
gpuSimdSumF32 x = x

gpuRsqrt : F32 -> F32
gpuRsqrt x = x

rmsSyncKernel : BufR F32 -> BufRW F32 -> U32 -> U32 -> BufRW F32
rmsSyncKernel inp out tid_x gid_x =
  let x = loadBuf inp gid_x
      sq = fadd (fmul x x) 0.0001
      s = gpuSimdSumF32 sq
      inv = gpuRsqrt s
      y = fmul x inv
      _ = gpuTgStoreF32 tid_x y
      _ = gpuTgBarrier
      z = gpuTgLoadF32 tid_x
  in storeBuf out gid_x z
"#;

#[test]
fn rattle_cli_proves_and_audits_live_cubical_agda_commuting_square() {
    if !require_live_agda() {
        return;
    }
    let tmp = ScratchDir::new("agda_commute");
    let agda_file = tmp.path().join("ZeroV0443RattleCliCommute.agda");
    let emitted_rt = tmp.path().join("emitted_gpu.rt");
    fs::write(&agda_file, COMMUTE_GPU_AGDA_SRC.as_bytes()).expect("write .agda");

    // Verify structured commuting report directly.
    let rep = prove_and_audit_agda_rattle_commute(&agda_file, true)
        .expect("prove_and_audit_agda_rattle_commute");
    assert!(rep.agda_verified, "agda verification failed: {:?}", rep.errors);
    assert!(rep.errors.is_empty(), "commute errors: {:?}", rep.errors);
    assert!(rep.parity_lanes >= 64, "expected parity_lanes >= 64, got {}", rep.parity_lanes);
    assert!(!rep.fn_proofs.is_empty(), "expected non-empty fn_proofs");
    assert!(
        rep.fn_proofs.iter().any(|p| p.fn_name == "rmsSyncKernel"),
        "expected rmsSyncKernel in fn_proofs, got {:?}",
        rep.fn_proofs.iter().map(|p| p.fn_name.as_str()).collect::<Vec<_>>()
    );
    for p in &rep.fn_proofs {
        assert!(p.z3_icf, "expected z3_icf=true for {}", p.fn_name);
    }
    assert!(rep.emitted_rattle_src.starts_with(RATTLE_DIALECT_ATTR));

    // Exercise live `zero-cli rattle <file.agda> --emit-rattle <out.rt>`.
    let out = Command::new(ZERO_BIN)
        .args([
            "rattle",
            agda_file.to_str().expect("utf8 agda path"),
            "--emit-rattle",
            emitted_rt.to_str().expect("utf8 rt path"),
        ])
        .output()
        .expect("run zero-cli rattle <file.agda>");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "zero rattle agda failed:\nstdout={stdout}\nstderr={stderr}"
    );
    assert!(emitted_rt.is_file(), "emitted .rt file was not created");
    let rt_src = fs::read_to_string(&emitted_rt).expect("read emitted .rt");
    assert!(rt_src.starts_with(RATTLE_DIALECT_ATTR));
    assert!(rt_src.contains("tg_barrier"), "emitted .rt missing tg_barrier:\n{rt_src}");
    assert!(rt_src.contains("simd_sum_f32"), "emitted .rt missing simd_sum_f32:\n{rt_src}");
    assert!(rt_src.contains("rsqrt"), "emitted .rt missing rsqrt:\n{rt_src}");

    // The emitted .rt file must also pass `zero-cli audit <out.rt>`.
    let audit_out = Command::new(ZERO_BIN)
        .args(["audit", emitted_rt.to_str().expect("utf8 rt path")])
        .output()
        .expect("run zero-cli audit on emitted .rt");
    assert!(
        audit_out.status.success(),
        "audit on emitted .rt failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&audit_out.stdout),
        String::from_utf8_lossy(&audit_out.stderr)
    );

    // Counterfactual knockout: adding `postulate` breaks `--safe` and must fail closed.
    let bad_agda = tmp.path().join("BadPostulate.agda");
    let bad_src = COMMUTE_GPU_AGDA_SRC
        .replace("module ZeroV0443RattleCliCommute where", "module BadPostulate where")
        + "\npostulate cheat : Nat\n";
    fs::write(&bad_agda, bad_src.as_bytes()).expect("write BadPostulate.agda");
    let bad_out = Command::new(ZERO_BIN)
        .args(["rattle", bad_agda.to_str().expect("utf8 bad agda")])
        .output()
        .expect("run zero-cli rattle on BadPostulate.agda");
    assert!(
        !bad_out.status.success(),
        "postulate knockout must fail closed, got exit 0:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&bad_out.stdout),
        String::from_utf8_lossy(&bad_out.stderr)
    );

    // Non-vacuity knockout: empty valid `--cubical --safe --guardedness` module MUST
    // exit non-zero and never emit `status=PASS` (either `status=FAIL` or lowerer error).
    let empty_agda = tmp.path().join("EmptyValid.agda");
    let empty_src = "{-# OPTIONS --cubical --safe --guardedness #-}\nmodule EmptyValid where\n";
    fs::write(&empty_agda, empty_src.as_bytes()).expect("write EmptyValid.agda");
    let empty_out = Command::new(ZERO_BIN)
        .args(["rattle", empty_agda.to_str().expect("utf8 empty agda")])
        .output()
        .expect("run zero-cli rattle on EmptyValid.agda");
    let e_stdout = String::from_utf8_lossy(&empty_out.stdout);
    let e_stderr = String::from_utf8_lossy(&empty_out.stderr);
    assert!(
        !empty_out.status.success(),
        "empty .agda must exit non-zero:\nstdout={e_stdout}\nstderr={e_stderr}"
    );
    assert!(
        !e_stdout.contains("status=PASS"),
        "empty .agda must never print status=PASS:\nstdout={e_stdout}\nstderr={e_stderr}"
    );
    assert!(
        e_stdout.contains("status=FAIL") || e_stderr.contains("no lowerable pure Agda kernel"),
        "empty .agda must report status=FAIL or lowerer error:\nstdout={e_stdout}\nstderr={e_stderr}"
    );

    // SSOT non-vacuity check on `RattleAgdaCommuteReport::all_passed()` vs formatter.
    let empty_rep = RattleAgdaCommuteReport {
        agda_path: empty_agda,
        agda_verified: true,
        emitted_rattle_src: String::new(),
        fn_proofs: Vec::new(),
        parity_lanes: 0,
        errors: Vec::new(),
    };
    assert!(!empty_rep.all_passed(), "empty fn_proofs must fail all_passed()");
    assert!(
        format_agda_commute_report(&empty_rep, false).contains("status=FAIL"),
        "formatter must agree with all_passed()==false"
    );
}
