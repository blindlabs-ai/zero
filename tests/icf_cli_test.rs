// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use zero::cli::icf_cli::{
    IcfContainer, VerifyIcfOptions, format_icf_report, icf_target_name, parse_verify_icf_args,
    run_verify_icf, verify_icf_bytes, verify_icf_bytes_with_cert,
};
use zero::tv::arm64_machine::build_minimal_macho_arm64;
use zero::tv::icf_pipeline::verify_bundled_container;
use zero::tv::is_compiled_from::{
    ELF64_CLASS_64, ELF64_DATA_LSB, ELF64_MAGIC, ELF64_MIN_HDR_LEN, IcfTarget,
    IsCompiledFromCert, append_elf64_icf_note, append_macho_icf_trailer,
    append_wasm_icf_section, append_zmtl_icf_trailer, sha256_bytes,
};
use zero::tv::metal_machine::{MetalOp, build_zmtl_container};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("zero_icf_cli_{label}_{pid}_{nanos}_{seq}"));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let full = self.path.join(name);
        fs::write(&full, bytes).expect("write temp test file");
        full
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn s(val: &str) -> String {
    val.to_string()
}

fn hex32(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn sample_wasm_module() -> Vec<u8> {
    vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f,
        0x03, 0x02, 0x01, 0x00,
        0x07, 0x05, 0x01, 0x01, b'f', 0x00, 0x00,
        0x0a, 0x06, 0x01, 0x04, 0x00, 0x41, 0x2a, 0x0b,
    ]
}

fn sample_elf64_for_machine(e_machine: u16) -> Vec<u8> {
    let mut elf = vec![0u8; ELF64_MIN_HDR_LEN];
    elf[0..4].copy_from_slice(&ELF64_MAGIC);
    elf[4] = ELF64_CLASS_64;
    elf[5] = ELF64_DATA_LSB;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&2u16.to_le_bytes());
    elf[18..20].copy_from_slice(&e_machine.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[52..54].copy_from_slice(&64u16.to_le_bytes());
    elf.extend_from_slice(&[0xb8, 0x2a, 0x00, 0x00, 0x00, 0xc3]);
    elf
}

fn sample_elf64_binary() -> Vec<u8> {
    sample_elf64_for_machine(62)
}

fn make_cert(target: IcfTarget, source: &[u8], binary: &[u8], smt2: &[u8]) -> IsCompiledFromCert {
    IsCompiledFromCert::from_artifacts(target, source, binary, smt2, true)
        .expect("sample cert must seal")
}

#[test]
fn test_parse_verify_icf_args_valid_and_fail_closed() {
    let bare = parse_verify_icf_args(&[s("out.elf")]).expect("bare binary path must parse");
    assert_eq!(
        bare,
        VerifyIcfOptions {
            binary_path: PathBuf::from("out.elf"),
            source_path: None,
            json: false,
        }
    );

    let full_json = parse_verify_icf_args(&[
        s("out.wasm"),
        s("--source"),
        s("kernel.rs"),
        s("--json"),
    ])
    .expect("full --json args must parse");
    assert_eq!(
        full_json,
        VerifyIcfOptions {
            binary_path: PathBuf::from("out.wasm"),
            source_path: Some(PathBuf::from("kernel.rs")),
            json: true,
        }
    );
    assert_ne!(full_json.json, bare.json);
    assert_ne!(full_json.source_path, bare.source_path);

    let fmt_json = parse_verify_icf_args(&[
        s("--format"),
        s("json"),
        s("--source=lib.rs"),
        s("a.elf"),
    ])
    .expect("--format json and --source= must parse");
    assert!(fmt_json.json);
    assert_eq!(fmt_json.source_path, Some(PathBuf::from("lib.rs")));
    assert_eq!(fmt_json.binary_path, PathBuf::from("a.elf"));

    let fmt_text = parse_verify_icf_args(&[s("a.elf"), s("--format=text")])
        .expect("--format=text must parse");
    assert!(!fmt_text.json);

    // Fail-closed error cases (including --source / --source= leading-dash parity).
    let bad_cases: [&[String]; 15] = [
        &[],
        &[s("--json")],
        &[s("")],
        &[s("a.elf"), s("b.elf")],
        &[s("a.elf"), s("--source")],
        &[s("a.elf"), s("--source"), s("--json")],
        &[s("a.elf"), s("--source=")],
        &[s("a.elf"), s("--source=--json")],
        &[s("a.elf"), s("--source=-bad.rs")],
        &[s("a.elf"), s("--source"), s("x.rs"), s("--source"), s("y.rs")],
        &[s("a.elf"), s("--format")],
        &[s("a.elf"), s("--format"), s("md")],
        &[s("a.elf"), s("--format=xml")],
        &[s("a.elf"), s("--json"), s("--format"), s("text")],
        &[s("a.elf"), s("--unknown")],
    ];
    for case in bad_cases {
        assert!(
            parse_verify_icf_args(case).is_err(),
            "expected parse_verify_icf_args to reject {case:?}"
        );
    }
}

#[test]
fn test_verify_icf_bytes_elf64_and_wasm32() {
    let source = b"pub fn answer() -> i32 { 42 }";
    let smt2 = b"(set-logic QF_BV)(declare-const r (_ BitVec 32))(assert (not (= r r)))(check-sat)";

    let elf = sample_elf64_binary();
    let elf_cert = make_cert(IcfTarget::X86_64Avx2, source, &elf, smt2);
    let elf_bundled = append_elf64_icf_note(&elf, &elf_cert).expect("bundle elf64");

    let elf_no_src = verify_icf_bytes(&elf_bundled, None).expect("elf64 verify without source");
    let elf_with_src =
        verify_icf_bytes(&elf_bundled, Some(source)).expect("elf64 verify with source");
    assert_eq!(elf_no_src.container, IcfContainer::Elf64);
    assert_eq!(elf_no_src.target, IcfTarget::X86_64Avx2);
    assert_eq!(elf_no_src.smt2_bytes, smt2.len() as u32);
    assert!(elf_no_src.z3_unsat);
    assert!(!elf_no_src.source_checked);
    assert!(elf_with_src.source_checked);
    assert_ne!(elf_no_src.source_checked, elf_with_src.source_checked);
    assert_eq!(elf_with_src.binary_sha256, sha256_bytes(&elf));
    assert_eq!(elf_with_src.source_sha256, sha256_bytes(source));
    assert_eq!(elf_with_src.cert_sha256, elf_cert.cert_sha256);

    let wasm = sample_wasm_module();
    let wasm_cert = make_cert(IcfTarget::Wasm32Simd128, source, &wasm, smt2);
    let wasm_bundled = append_wasm_icf_section(&wasm, &wasm_cert).expect("bundle wasm32");

    let wasm_with_src =
        verify_icf_bytes(&wasm_bundled, Some(source)).expect("wasm32 verify with source");
    assert_eq!(wasm_with_src.container, IcfContainer::Wasm32);
    assert_eq!(wasm_with_src.target, IcfTarget::Wasm32Simd128);
    assert!(wasm_with_src.source_checked);
    assert_ne!(wasm_with_src.container, elf_with_src.container);
    assert_ne!(wasm_with_src.binary_sha256, elf_with_src.binary_sha256);
    assert_ne!(wasm_with_src.cert_sha256, elf_with_src.cert_sha256);

    let text = format_icf_report(&elf_with_src, false);
    let json = format_icf_report(&elf_with_src, true);
    assert!(text.is_ascii());
    assert!(json.is_ascii());
    assert_ne!(text, json);

    let bin_hex = hex32(&elf_with_src.binary_sha256);
    let src_hex = hex32(&elf_with_src.source_sha256);
    let cert_hex = hex32(&elf_with_src.cert_sha256);
    let tgt = icf_target_name(IcfTarget::X86_64Avx2);

    assert!(text.contains("status=PASS"));
    assert!(text.contains("container=elf64"));
    assert!(text.contains(&format!("target={tgt}")));
    assert!(text.contains(&format!("smt2_bytes={}", smt2.len())));
    assert!(text.contains("z3_unsat=true"));
    assert!(text.contains(&format!("binary_sha256={bin_hex}")));
    assert!(text.contains(&format!("source_sha256={src_hex}")));
    assert!(text.contains("source_checked=true"));
    assert!(text.contains(&format!("cert_sha256={cert_hex}")));

    assert!(json.contains("\"status\":\"PASS\""));
    assert!(json.contains("\"container\":\"elf64\""));
    assert!(json.contains(&format!("\"target\":\"{tgt}\"")));
    assert!(json.contains(&format!("\"smt2_bytes\":{}", smt2.len())));
    assert!(json.contains("\"z3_unsat\":true"));
    assert!(json.contains(&format!("\"binary_sha256\":\"{bin_hex}\"")));
    assert!(json.contains(&format!("\"source_sha256\":\"{src_hex}\"")));
    assert!(json.contains("\"source_checked\":true"));
    assert!(json.contains(&format!("\"cert_sha256\":\"{cert_hex}\"")));
}

#[test]
fn test_verify_icf_bytes_fail_closed_tamper_knockouts() {
    let source = b"pub fn kernel(x: i32) -> i32 { x + 1 }";
    let mut wrong_source = source.to_vec();
    wrong_source[0] ^= 0x01;
    assert_ne!(wrong_source.as_slice(), source.as_slice());

    let smt2 = b"(set-logic QF_BV)(assert false)(check-sat)";

    let elf = sample_elf64_binary();
    let elf_cert = make_cert(IcfTarget::X86_64Avx2, source, &elf, smt2);
    let elf_bundled = append_elf64_icf_note(&elf, &elf_cert).expect("bundle elf64");

    // 1-bit tamper in ELF64 binary body.
    let mut elf_bad_body = elf_bundled.clone();
    elf_bad_body[ELF64_MIN_HDR_LEN] ^= 0x01;
    assert_ne!(elf_bad_body, elf_bundled);
    assert!(verify_icf_bytes(&elf_bad_body, None).is_err());
    assert!(verify_icf_bytes(&elf_bad_body, Some(source)).is_err());

    // 1-bit tamper in ELF64 cert payload and trailer.
    let mut elf_bad_cert = elf_bundled.clone();
    elf_bad_cert[elf.len() + 30] ^= 0x01;
    assert!(verify_icf_bytes(&elf_bad_cert, Some(source)).is_err());
    let mut elf_bad_trailer = elf_bundled.clone();
    let last_elf = elf_bad_trailer.len() - 1;
    elf_bad_trailer[last_elf] ^= 0x01;
    assert!(verify_icf_bytes(&elf_bad_trailer, None).is_err());

    // Wrong source fails closed while source=None still passes.
    assert!(verify_icf_bytes(&elf_bundled, None).is_ok());
    assert!(verify_icf_bytes(&elf_bundled, Some(&wrong_source)).is_err());

    let wasm = sample_wasm_module();
    let wasm_cert = make_cert(IcfTarget::Wasm32Simd128, source, &wasm, smt2);
    let wasm_bundled = append_wasm_icf_section(&wasm, &wasm_cert).expect("bundle wasm32");

    // 1-bit tamper in Wasm32 binary body and cert payload.
    let mut wasm_bad_body = wasm_bundled.clone();
    let body_idx = wasm.len() - 2;
    wasm_bad_body[body_idx] ^= 0x01;
    assert_ne!(wasm_bad_body, wasm_bundled);
    assert!(verify_icf_bytes(&wasm_bad_body, None).is_err());
    assert!(verify_icf_bytes(&wasm_bad_body, Some(source)).is_err());

    let mut wasm_bad_cert = wasm_bundled.clone();
    let last_wasm = wasm_bad_cert.len() - 1;
    wasm_bad_cert[last_wasm] ^= 0x01;
    assert!(verify_icf_bytes(&wasm_bad_cert, None).is_err());

    // Wrong source fails closed while source=None still passes.
    assert!(verify_icf_bytes(&wasm_bundled, None).is_ok());
    assert!(verify_icf_bytes(&wasm_bundled, Some(&wrong_source)).is_err());

    // Unbundled ELF64 / Wasm32 fail closed.
    assert!(verify_icf_bytes(&elf, None).is_err());
    assert!(verify_icf_bytes(&wasm, None).is_err());

    // Unknown or truncated container formats fail closed.
    let mut elf32 = elf.clone();
    elf32[4] = 1;
    let unknown_inputs: [&[u8]; 6] = [
        b"",
        b"plain text",
        b"MZ\x90\x00\x03\x00\x00\x00",
        b"\x7fELF",
        b"\x00asm",
        &elf32,
    ];
    for sample in unknown_inputs {
        assert!(verify_icf_bytes(sample, None).is_err());
    }
}

#[test]
fn test_run_verify_icf_files_elf64_and_wasm32() {
    let dir = TempDirGuard::new("files");
    let source = b"pub fn id(v: u64) -> u64 { v }";
    let mut wrong_source = source.to_vec();
    let flip_idx = wrong_source.len() - 2;
    wrong_source[flip_idx] ^= 0x02;
    let smt2 = b"(set-logic QF_BV)(assert (distinct #x01 #x01))(check-sat)";

    let elf = sample_elf64_binary();
    let elf_cert = make_cert(IcfTarget::X86_64Avx2, source, &elf, smt2);
    let elf_bundled = append_elf64_icf_note(&elf, &elf_cert).expect("bundle elf64");
    let mut elf_tampered = elf_bundled.clone();
    elf_tampered[ELF64_MIN_HDR_LEN + 1] ^= 0x01;

    let wasm = sample_wasm_module();
    let wasm_cert = make_cert(IcfTarget::Wasm32Simd128, source, &wasm, smt2);
    let wasm_bundled = append_wasm_icf_section(&wasm, &wasm_cert).expect("bundle wasm32");
    let mut wasm_tampered = wasm_bundled.clone();
    wasm_tampered[wasm.len() - 2] ^= 0x01;

    let p_src = dir.write("kernel.rs", source);
    let p_wrong_src = dir.write("wrong.rs", &wrong_source);
    let p_elf = dir.write("kernel.elf", &elf_bundled);
    let p_elf_raw = dir.write("unbundled.elf", &elf);
    let p_elf_bad = dir.write("tampered.elf", &elf_tampered);
    let p_wasm = dir.write("kernel.wasm", &wasm_bundled);
    let p_wasm_raw = dir.write("unbundled.wasm", &wasm);
    let p_wasm_bad = dir.write("tampered.wasm", &wasm_tampered);
    let p_unknown = dir.write("mystery.bin", b"NOT_A_BINARY_FORMAT");

    let run = |args: &[String]| {
        let opts = parse_verify_icf_args(args).expect("args must parse");
        run_verify_icf(&opts)
    };

    let elf_text = run(&[
        p_elf.display().to_string(),
        s("--source"),
        p_src.display().to_string(),
    ])
    .expect("elf64 text with source");
    let elf_json = run(&[
        p_elf.display().to_string(),
        s("--source"),
        p_src.display().to_string(),
        s("--json"),
    ])
    .expect("elf64 json with source");
    let elf_no_src_json = run(&[
        p_elf.display().to_string(),
        s("--format"),
        s("json"),
    ])
    .expect("elf64 json without source");

    assert!(elf_text.is_ascii() && elf_text.contains("container=elf64") && elf_text.contains("source_checked=true"));
    assert!(elf_json.is_ascii() && elf_json.contains("\"container\":\"elf64\"") && elf_json.contains("\"source_checked\":true"));
    assert!(elf_no_src_json.is_ascii() && elf_no_src_json.contains("\"source_checked\":false"));
    assert_ne!(elf_text, elf_json);
    assert_ne!(elf_json, elf_no_src_json);

    let wasm_text = run(&[
        p_wasm.display().to_string(),
        s("--source"),
        p_src.display().to_string(),
        s("--format"),
        s("text"),
    ])
    .expect("wasm32 text with source");
    let wasm_no_src_json = run(&[p_wasm.display().to_string(), s("--json")])
        .expect("wasm32 json without source");
    assert!(wasm_text.is_ascii() && wasm_text.contains("container=wasm32") && wasm_text.contains("target=wasm32-simd128"));
    assert!(wasm_no_src_json.is_ascii() && wasm_no_src_json.contains("\"container\":\"wasm32\"") && wasm_no_src_json.contains("\"source_checked\":false"));

    // Fail-closed CLI file knockouts.
    assert!(run(&[p_elf_bad.display().to_string()]).is_err());
    assert!(run(&[p_wasm_bad.display().to_string()]).is_err());
    assert!(run(&[p_elf.display().to_string(), s("--source"), p_wrong_src.display().to_string()]).is_err());
    assert!(run(&[p_wasm.display().to_string(), s("--source"), p_wrong_src.display().to_string()]).is_err());
    assert!(run(&[p_elf_raw.display().to_string()]).is_err());
    assert!(run(&[p_wasm_raw.display().to_string()]).is_err());
    assert!(run(&[p_unknown.display().to_string()]).is_err());
    assert!(run(&[dir.path.join("missing.elf").display().to_string()]).is_err());
    assert!(run(&[p_elf.display().to_string(), s("--source"), dir.path.join("missing.rs").display().to_string()]).is_err());
}

#[test]
fn test_k3_container_target_bijection_rejects_confused_deputy() {
    let source = b"pub fn kernel(x: i64) -> i64 { x }";
    let smt2 = b"(set-logic QF_BV)(assert (not (= #x00 #x00)))(check-sat)";

    let elf_x86 = sample_elf64_for_machine(62);
    let elf_arm64 = sample_elf64_for_machine(183);
    let elf_bpf = sample_elf64_for_machine(247);
    let elf_sbpf = sample_elf64_for_machine(263);
    let wasm = sample_wasm_module();

    // Valid matched pairs MUST pass (with and without source).
    let valid_elf_cases: [(&[u8], IcfTarget); 6] = [
        (&elf_x86, IcfTarget::X86_64Avx2),
        (&elf_arm64, IcfTarget::Aarch64Neon),
        (&elf_bpf, IcfTarget::SbpfV2),
        (&elf_sbpf, IcfTarget::SbpfV2),
        (&elf_x86, IcfTarget::BareMetalNone),
        (&elf_arm64, IcfTarget::BareMetalNone),
    ];
    for (elf, target) in valid_elf_cases {
        let cert = make_cert(target, source, elf, smt2);
        let bundled = append_elf64_icf_note(elf, &cert).expect("bundle matched elf64");
        let summary =
            verify_icf_bytes(&bundled, Some(source)).expect("matched elf64 target must pass");
        assert_eq!(summary.container, IcfContainer::Elf64);
        assert_eq!(summary.target, target);
        assert!(verify_icf_bytes(&bundled, None).is_ok());
    }

    let wasm_cert = make_cert(IcfTarget::Wasm32Simd128, source, &wasm, smt2);
    let wasm_bundled = append_wasm_icf_section(&wasm, &wasm_cert).expect("bundle matched wasm32");
    let wasm_ok = verify_icf_bytes(&wasm_bundled, Some(source)).expect("matched wasm32 must pass");
    assert_eq!(wasm_ok.container, IcfContainer::Wasm32);
    assert_eq!(wasm_ok.target, IcfTarget::Wasm32Simd128);

    // Cross-container and wrong-e_machine confused-deputy bundles MUST fail closed.
    let bad_elf_cases: [(&[u8], IcfTarget); 6] = [
        (&elf_x86, IcfTarget::Wasm32Simd128),
        (&elf_x86, IcfTarget::MachoArm64),
        (&elf_x86, IcfTarget::Aarch64Neon),
        (&elf_x86, IcfTarget::SbpfV2),
        (&elf_arm64, IcfTarget::X86_64Avx2),
        (&elf_bpf, IcfTarget::BareMetalNone),
    ];
    for (elf, wrong_target) in bad_elf_cases {
        let cert = make_cert(wrong_target, source, elf, smt2);
        let bundled = append_elf64_icf_note(elf, &cert).expect("bundle forged elf64");
        assert_ne!(
            verify_icf_bytes(&bundled, None).is_ok(),
            true,
            "elf64 must reject target {:?}",
            wrong_target
        );
        assert!(
            verify_icf_bytes(&bundled, Some(source)).is_err(),
            "elf64 with source must reject target {:?}",
            wrong_target
        );
    }

    let bad_wasm_targets = [
        IcfTarget::X86_64Avx2,
        IcfTarget::Aarch64Neon,
        IcfTarget::MachoArm64,
        IcfTarget::SbpfV2,
        IcfTarget::BareMetalNone,
    ];
    for wrong_target in bad_wasm_targets {
        let cert = make_cert(wrong_target, source, &wasm, smt2);
        let bundled = append_wasm_icf_section(&wasm, &cert).expect("bundle forged wasm32");
        assert!(
            verify_icf_bytes(&bundled, None).is_err(),
            "wasm32 must reject target {:?}",
            wrong_target
        );
        assert!(
            verify_icf_bytes(&bundled, Some(source)).is_err(),
            "wasm32 with source must reject target {:?}",
            wrong_target
        );
    }
}

#[test]
fn test_four_container_cli_and_bijection_knockouts() {
    let dir = TempDirGuard::new("four_container");
    let source = b"pub fn k(a: i64, b: i64) -> i64 { a + b }";
    let wrong_source = b"pub fn k(a: i64, b: i64) -> i64 { a - b }";
    let smt2 = b"(set-logic QF_BV)(assert (not (= #x00 #x00)))(check-sat)";

    let elf = sample_elf64_binary();
    let wasm = sample_wasm_module();
    let macho = build_minimal_macho_arm64(&[0xC0, 0x03, 0x5F, 0xD6]);
    let zmtl = build_zmtl_container(64, &[MetalOp::Ret]).expect("build zmtl container");

    let elf_cert = make_cert(IcfTarget::X86_64Avx2, source, &elf, smt2);
    let wasm_cert = make_cert(IcfTarget::Wasm32Simd128, source, &wasm, smt2);
    let macho_cert = make_cert(IcfTarget::MachoArm64, source, &macho, smt2);
    let zmtl_cert = make_cert(IcfTarget::MetalAir, source, &zmtl, smt2);

    let elf_b = append_elf64_icf_note(&elf, &elf_cert).expect("bundle elf");
    let wasm_b = append_wasm_icf_section(&wasm, &wasm_cert).expect("bundle wasm");
    let macho_b = append_macho_icf_trailer(&macho, &macho_cert).expect("bundle macho");
    let zmtl_b = append_zmtl_icf_trailer(&zmtl, &zmtl_cert).expect("bundle zmtl");

    let p_src = dir.write("k.rs", source);
    let p_wrong_src = dir.write("wrong.rs", wrong_source);

    let cases: [(&str, &[u8], IcfContainer, IcfTarget, &IsCompiledFromCert); 4] = [
        ("elf64", &elf_b, IcfContainer::Elf64, IcfTarget::X86_64Avx2, &elf_cert),
        ("wasm32", &wasm_b, IcfContainer::Wasm32, IcfTarget::Wasm32Simd128, &wasm_cert),
        ("macho-arm64", &macho_b, IcfContainer::MachoArm64, IcfTarget::MachoArm64, &macho_cert),
        ("metal-zmtl", &zmtl_b, IcfContainer::MetalZmtl, IcfTarget::MetalAir, &zmtl_cert),
    ];

    for (name, bytes, exp_container, exp_target, exp_cert) in cases {
        let (summary, cert_cli) = verify_icf_bytes_with_cert(bytes, Some(source))
            .unwrap_or_else(|e| panic!("{name}: verify_icf_bytes_with_cert failed: {e}"));
        let cert_pipeline = verify_bundled_container(source, bytes)
            .unwrap_or_else(|e| panic!("{name}: verify_bundled_container failed: {e}"));
        assert_eq!(cert_cli, *exp_cert);
        assert_eq!(cert_pipeline, cert_cli);
        assert_eq!(summary.container, exp_container);
        assert_eq!(summary.target, exp_target);
        assert!(summary.z3_unsat && summary.source_checked);

        let p_bin = dir.write(&format!("{name}.bin"), bytes);
        let opts_json = parse_verify_icf_args(&[
            p_bin.display().to_string(),
            s("--source"),
            p_src.display().to_string(),
            s("--json"),
        ])
        .expect("parse json args");
        let report_json = run_verify_icf(&opts_json).expect("run_verify_icf json");
        assert!(report_json.is_ascii());
        assert!(report_json.contains(&format!("\"container\":\"{}\"", exp_container.as_str())));
        assert!(report_json.contains(&format!("\"target\":\"{}\"", icf_target_name(exp_target))));
        assert!(report_json.contains("\"source_checked\":true"));

        let opts_wrong_src = parse_verify_icf_args(&[
            p_bin.display().to_string(),
            s("--source"),
            p_wrong_src.display().to_string(),
        ])
        .expect("parse wrong source args");
        assert!(run_verify_icf(&opts_wrong_src).is_err());

        // 1-byte tamper knockout.
        let mut tampered = bytes.to_vec();
        tampered[bytes.len() - 1] ^= 0x01;
        assert_ne!(tampered, bytes);
        assert!(verify_icf_bytes(&tampered, Some(source)).is_err());
        assert!(verify_bundled_container(source, &tampered).is_err());
    }

    // Confused-deputy target mismatch knockouts on Mach-O ARM64, Metal ZMTL, and ELF64.
    let mut bad_macho_cpu = macho.clone();
    bad_macho_cpu[4..8].copy_from_slice(&0x0100_0007u32.to_le_bytes());
    let bad_cpu_cert = make_cert(IcfTarget::MachoArm64, source, &bad_macho_cpu, smt2);
    let bad_cpu_b = append_macho_icf_trailer(&bad_macho_cpu, &bad_cpu_cert).expect("bundle bad cpu");
    assert!(verify_icf_bytes(&bad_cpu_b, Some(source)).is_err());
    assert!(verify_bundled_container(source, &bad_cpu_b).is_err());

    for wrong_target in [IcfTarget::X86_64Avx2, IcfTarget::Aarch64Neon, IcfTarget::MetalAir] {
        let c = make_cert(wrong_target, source, &macho, smt2);
        let b = append_macho_icf_trailer(&macho, &c).expect("bundle forged macho");
        assert!(verify_icf_bytes(&b, None).is_err());
        assert!(verify_bundled_container(source, &b).is_err());
    }
    for wrong_target in [IcfTarget::X86_64Avx2, IcfTarget::MachoArm64, IcfTarget::Wasm32Simd128] {
        let c = make_cert(wrong_target, source, &zmtl, smt2);
        let b = append_zmtl_icf_trailer(&zmtl, &c).expect("bundle forged zmtl");
        assert!(verify_icf_bytes(&b, None).is_err());
        assert!(verify_bundled_container(source, &b).is_err());
    }
    let elf_metal_cert = make_cert(IcfTarget::MetalAir, source, &elf, smt2);
    let elf_metal_b = append_elf64_icf_note(&elf, &elf_metal_cert).expect("bundle elf with metal");
    assert!(verify_icf_bytes(&elf_metal_b, None).is_err());
    assert!(verify_bundled_container(source, &elf_metal_b).is_err());
}
