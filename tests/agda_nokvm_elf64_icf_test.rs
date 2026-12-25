// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! End-to-end and counterfactual knockout tests verifying that
//! `zero agda compile --emit-exec --tv` seals a live Z3 `X86_64Avx2Isa`
//! `ZICF0001` `.note.zero.icf` + trailer onto emitted `ELF64` executables
//! across both `--target x86_64` and `--target all` (plus all 4 containers).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

const ZERO_BIN: &str = env!("CARGO_BIN_EXE_zero-cli");
static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("{prefix}_{pid}_{id}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn agda_nokvm_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("agda/ZeroBlindOsNoKvmQuotient.agda")
}

fn run_zero(args: &[&str]) -> Output {
    Command::new(ZERO_BIN)
        .args(args)
        .output()
        .expect("spawn zero-cli")
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn assert_icf_pass(bin: &Path, expected_container: &str, source: Option<&Path>) -> String {
    let bin_s = bin.to_str().expect("utf8 bin path");
    let out = match source {
        Some(src) => {
            let src_s = src.to_str().expect("utf8 src path");
            run_zero(&["verify-icf", bin_s, "--source", src_s, "--json"])
        }
        None => run_zero(&["verify-icf", bin_s, "--json"]),
    };
    let s = stdout_str(&out);
    assert!(
        out.status.success(),
        "verify-icf failed for {bin_s}: stdout={s} stderr={}",
        stderr_str(&out)
    );
    assert!(s.contains("\"status\":\"PASS\""), "missing PASS: {s}");
    assert!(
        s.contains(&format!("\"container\":\"{expected_container}\"")),
        "wrong container (expected {expected_container}): {s}"
    );
    assert!(s.contains("\"z3_unsat\":true"), "missing z3_unsat: {s}");
    if source.is_some() {
        assert!(
            s.contains("\"source_checked\":true"),
            "missing source_checked: {s}"
        );
    }
    s
}

#[test]
fn agda_nokvm_elf64_emit_exec_tv_and_counterfactual_knockouts() {
    let tmp = TempDir::new("zero_agda_nokvm_elf64_icf");
    let agda_file = agda_nokvm_path();
    let agda_s = agda_file.to_str().expect("utf8 agda path");
    let exec_tv = tmp.path.join("blindos_step_tv.exec");
    let exec_tv_s = exec_tv.to_str().expect("utf8 exec_tv path");

    // 1. `--target x86_64 --emit-exec --tv` emits certified ELF64 with ZICF0001.
    let comp = run_zero(&[
        "agda",
        "compile",
        agda_s,
        "--fn",
        "blindosAgdaStep",
        "--target",
        "x86_64",
        "--emit-exec",
        exec_tv_s,
        "--tv",
        "--json",
    ]);
    let comp_out = stdout_str(&comp);
    assert!(
        comp.status.success(),
        "agda compile failed: stdout={comp_out} stderr={}",
        stderr_str(&comp)
    );
    assert!(comp_out.contains("\"ok\":true"), "missing ok: {comp_out}");
    assert!(
        comp_out.contains("\"z3_icf_certified\":true"),
        "expected z3_icf_certified:true for x86_64 --tv: {comp_out}"
    );

    let pass_nosrc = assert_icf_pass(&exec_tv, "elf64", None);
    let pass_src = assert_icf_pass(&exec_tv, "elf64", Some(&agda_file));
    assert!(
        pass_src.contains("\"target\":\"x86_64-avx2\""),
        "expected x86_64-avx2 target: {pass_src}"
    );
    assert!(
        !pass_src.contains("\"smt2_bytes\":0,"),
        "expected non-zero smt2_bytes: {pass_src}"
    );

    // Execute the bundled ELF64 directly on Linux to confirm PT_LOAD / execve ignores trailer.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&exec_tv).expect("stat exec_tv").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&exec_tv, perms).expect("chmod +x exec_tv");
        let run_out = Command::new(&exec_tv)
            .output()
            .expect("execute sealed ELF64 binary");
        assert!(
            run_out.status.success(),
            "sealed ELF64 failed execve: status={:?} stderr={}",
            run_out.status,
            stderr_str(&run_out)
        );
    }

    // Counterfactual knockout: flip 1 byte in source file -> fail-closed rejection.
    let mut bad_src_bytes = fs::read(&agda_file).expect("read agda source");
    let src_len = bad_src_bytes.len();
    bad_src_bytes[src_len - 2] ^= 0x01;
    let bad_src_p = tmp.path.join("tampered.agda");
    fs::write(&bad_src_p, &bad_src_bytes).expect("write tampered.agda");
    let bad_src_out = run_zero(&[
        "verify-icf",
        exec_tv_s,
        "--source",
        bad_src_p.to_str().expect("utf8 tampered src"),
        "--json",
    ]);
    assert!(
        !bad_src_out.status.success(),
        "1-byte source flip MUST fail verify-icf --source"
    );
    assert_ne!(
        bad_src_out.status.code(),
        Some(0),
        "tampered source exit code must be non-zero"
    );

    // 2. Counterfactual knockout: flip 1 byte in ELF64 payload -> fail-closed rejection.
    let orig_bytes = fs::read(&exec_tv).expect("read exec_tv");
    assert!(orig_bytes.len() > 256, "unexpectedly small ELF64");

    let mut flipped_payload = orig_bytes.clone();
    flipped_payload[64] ^= 0x01;
    let bad_payload = tmp.path.join("bad_payload.exec");
    fs::write(&bad_payload, &flipped_payload).expect("write bad_payload");
    let bad_payload_out = run_zero(&[
        "verify-icf",
        bad_payload.to_str().expect("utf8 path"),
        "--json",
    ]);
    assert_ne!(
        bad_payload_out.status.success(),
        true,
        "1-byte ELF64 payload flip MUST fail verify-icf (valid={pass_nosrc})"
    );
    assert_ne!(
        stdout_str(&bad_payload_out),
        pass_nosrc,
        "tampered ELF64 MUST differ from valid PASS report"
    );

    // 3. Counterfactual knockout: flip 1 byte in trailer -> fail-closed rejection.
    let mut flipped_trailer = orig_bytes.clone();
    let last = flipped_trailer.len() - 1;
    flipped_trailer[last] ^= 0x01;
    let bad_trailer = tmp.path.join("bad_trailer.exec");
    fs::write(&bad_trailer, &flipped_trailer).expect("write bad_trailer");
    let bad_trailer_out = run_zero(&[
        "verify-icf",
        bad_trailer.to_str().expect("utf8 path"),
        "--json",
    ]);
    assert!(
        !bad_trailer_out.status.success(),
        "1-byte ZICF trailer flip MUST fail verify-icf"
    );
    assert_ne!(
        bad_trailer_out.status.code(),
        Some(0),
        "tampered trailer exit code must be non-zero"
    );

    // 4. Counterfactual knockout: omitting `--tv` MUST NOT claim z3_icf_certified.
    let exec_notv = tmp.path.join("blindos_step_notv.exec");
    let exec_notv_s = exec_notv.to_str().expect("utf8 exec_notv path");
    let comp_notv = run_zero(&[
        "agda",
        "compile",
        agda_s,
        "--fn",
        "blindosAgdaStep",
        "--target",
        "x86_64",
        "--emit-exec",
        exec_notv_s,
        "--json",
    ]);
    let comp_notv_out = stdout_str(&comp_notv);
    assert!(comp_notv.status.success(), "no-tv compile failed");
    assert!(
        comp_notv_out.contains("\"z3_icf_certified\":false"),
        "expected z3_icf_certified:false without --tv: {comp_notv_out}"
    );
    let notv_verify = run_zero(&["verify-icf", exec_notv_s, "--json"]);
    assert!(
        !notv_verify.status.success(),
        "unsealed --emit-exec (without --tv) MUST fail verify-icf"
    );
    assert_ne!(
        comp_notv_out.contains("\"z3_icf_certified\":true"),
        comp_out.contains("\"z3_icf_certified\":true"),
        "tv vs no-tv certification state must differ"
    );
}

#[test]
fn agda_nokvm_target_all_emits_four_verified_zicf_containers() {
    let tmp = TempDir::new("zero_agda_nokvm_all_icf");
    let agda_file = agda_nokvm_path();
    let agda_s = agda_file.to_str().expect("utf8 agda path");
    let elf_p = tmp.path.join("step.exec");
    let wasm_p = tmp.path.join("step.wasm");
    let macho_p = tmp.path.join("step.macho");
    let metal_p = tmp.path.join("step.zmtl");

    let comp = run_zero(&[
        "agda",
        "compile",
        agda_s,
        "--fn",
        "blindosAgdaStep",
        "--target",
        "all",
        "--emit-exec",
        elf_p.to_str().expect("utf8 elf"),
        "--emit-wasm",
        wasm_p.to_str().expect("utf8 wasm"),
        "--emit-macho",
        macho_p.to_str().expect("utf8 macho"),
        "--emit-metal",
        metal_p.to_str().expect("utf8 metal"),
        "--tv",
        "--json",
    ]);
    let comp_out = stdout_str(&comp);
    assert!(
        comp.status.success(),
        "target=all compile failed: stdout={comp_out} stderr={}",
        stderr_str(&comp)
    );
    assert!(
        comp_out.contains("\"z3_icf_certified\":true"),
        "missing z3_icf_certified:true: {comp_out}"
    );

    let r_elf = assert_icf_pass(&elf_p, "elf64", Some(&agda_file));
    let r_wasm = assert_icf_pass(&wasm_p, "wasm32", Some(&agda_file));
    let r_macho = assert_icf_pass(&macho_p, "macho-arm64", Some(&agda_file));
    let r_metal = assert_icf_pass(&metal_p, "metal-zmtl", Some(&agda_file));
    assert_ne!(r_elf, r_wasm);
    assert_ne!(r_macho, r_metal);
}
