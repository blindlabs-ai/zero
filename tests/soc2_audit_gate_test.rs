// Copyright 2026 BlindLabs
//! Counterfactual verification laws for `zero audit --soc2` CC6/CC7/CC8 checks
//! and loopback SQL endpoint `soc2_evidence` publishing.

#![forbid(unsafe_code)]

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use zero::audit::lint::soc2_gate::{
    Soc2Status, evaluate_soc2_controls, format_soc2_json, format_soc2_sql, publish_soc2_to_endpoint,
};
use zero::audit::{LintOptions, scan_crate_dir_with_opts};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "zero_soc2_gate_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("mkdir");
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn control_status(rep: &zero::audit::lint::soc2_gate::Soc2AuditReport, name: &str) -> Soc2Status {
    rep.controls
        .iter()
        .find(|c| c.control == name)
        .unwrap_or_else(|| panic!("missing control {name}"))
        .status
}

#[test]
fn soc2_cc6_cc7_cc8_counterfactual_knockouts() {
    let dir = TempDir::new("cc_all");
    let src = dir.0.join("src");
    fs::create_dir_all(&src).expect("mkdir src");
    fs::write(
        src.join("lib.rs"),
        "#![forbid(unsafe_code)]\npub fn add_u64(a: u64, b: u64) -> u64 { a.wrapping_add(b) }\n",
    )
    .expect("write lib.rs");
    fs::write(dir.0.join("debt_baseline.tsv"), "rel_path\tkind\tmax_count\n").expect("write tsv");
    let maat_ok = dir.0.join("maat-layout-lint.min.js");
    fs::write(&maat_ok, "(()=>{/* clean */})();\n").expect("write maat clean");

    let opts = LintOptions {
        include_perf: false,
        exclude_cfg_test: true,
        audit_external: false,
        no_ledger: false,
    };
    let clean_lint = scan_crate_dir_with_opts(&dir.0, &[], opts).expect("scan clean");
    let clean = evaluate_soc2_controls(&clean_lint, &dir.0, Some(&maat_ok));
    assert_eq!(clean.fail_count(), 0, "clean={clean:?}");
    assert_eq!(control_status(&clean, "CC6.1_ZERO_SECRET_HYGIENE"), Soc2Status::Pass);
    assert_eq!(control_status(&clean, "CC6.6_SYSCALL_MEMORY_FENCE"), Soc2Status::Pass);
    assert_eq!(control_status(&clean, "CC7.1_AUDIT_ERROR_INTEGRITY"), Soc2Status::Pass);
    assert_eq!(control_status(&clean, "CC8.1_MAAT_LAYOUT_LINT"), Soc2Status::Pass);
    let sql = format_soc2_sql(&clean);
    assert!(sql.contains("INSERT INTO soc2_evidence (control, status, source) VALUES ('CC6.1_ZERO_SECRET_HYGIENE', 'PASS'"));
    let json = format_soc2_json(&clean);
    assert!(json.contains("\"schema\":\"blindlabs.zero_soc2.v1\""));

    // Counterfactual 1 (CC6.1): inject embedded secret prefix -> PASS flips to FAIL.
    let secret_file = src.join("leak.rs");
    fs::write(
        &secret_file,
        format!("pub const K: &str = \"{}1234567890abcdef\";\n", concat!("sk_", "live_")),
    )
    .expect("write secret");
    let r1 = evaluate_soc2_controls(&clean_lint, &dir.0, Some(&maat_ok));
    assert_eq!(control_status(&r1, "CC6.1_ZERO_SECRET_HYGIENE"), Soc2Status::Fail);
    assert_ne!(
        control_status(&clean, "CC6.1_ZERO_SECRET_HYGIENE"),
        control_status(&r1, "CC6.1_ZERO_SECRET_HYGIENE")
    );
    fs::remove_file(&secret_file).expect("rm secret");

    // Counterfactual 2 (CC6.6): inject io_uring API usage -> PASS flips to FAIL.
    let uring_file = src.join("uring.rs");
    fs::write(&uring_file, "pub fn bad() { let _ = io_uring::IoUring::new(8); }\n").expect("write uring");
    let r2 = evaluate_soc2_controls(&clean_lint, &dir.0, Some(&maat_ok));
    assert_eq!(control_status(&r2, "CC6.6_SYSCALL_MEMORY_FENCE"), Soc2Status::Fail);
    assert_ne!(
        control_status(&clean, "CC6.6_SYSCALL_MEMORY_FENCE"),
        control_status(&r2, "CC6.6_SYSCALL_MEMORY_FENCE")
    );
    fs::remove_file(&uring_file).expect("rm uring");

    // Counterfactual 3 (CC7.1): inject Python silent except: pass -> PASS flips to FAIL.
    let py_file = dir.0.join("bad.py");
    fs::write(&py_file, "try:\n    x = 1\nexcept Exception:\n    pass\n").expect("write py");
    let r3 = evaluate_soc2_controls(&clean_lint, &dir.0, Some(&maat_ok));
    assert_eq!(control_status(&r3, "CC7.1_AUDIT_ERROR_INTEGRITY"), Soc2Status::Fail);
    assert_ne!(
        control_status(&clean, "CC7.1_AUDIT_ERROR_INTEGRITY"),
        control_status(&r3, "CC7.1_AUDIT_ERROR_INTEGRITY")
    );
    fs::remove_file(&py_file).expect("rm py");

    // Counterfactual 4 (CC8.1 debt ratchet): inject unbudgeted unwrap() -> PASS flips to FAIL.
    let panic_file = src.join("panic_reg.rs");
    fs::write(&panic_file, "pub fn boom(v: Option<u64>) -> u64 { v.unwrap() }\n").expect("write panic");
    let bad_lint = scan_crate_dir_with_opts(&dir.0, &[], opts).expect("scan bad");
    let r4 = evaluate_soc2_controls(&bad_lint, &dir.0, Some(&maat_ok));
    assert_eq!(control_status(&r4, "CC8.1_DEBT_RATCHET_GATE"), Soc2Status::Fail);
    assert_ne!(
        control_status(&clean, "CC8.1_DEBT_RATCHET_GATE"),
        control_status(&r4, "CC8.1_DEBT_RATCHET_GATE")
    );
    fs::remove_file(&panic_file).expect("rm panic");

    // Counterfactual 5 (CC8.1 maat-layout-lint): inject forbidden DOM sink -> PASS flips to FAIL.
    let maat_bad = dir.0.join("maat_bad.min.js");
    fs::write(&maat_bad, format!("x.{} = y;\n", concat!("inner", "HTML"))).expect("write maat bad");
    let r5 = evaluate_soc2_controls(&clean_lint, &dir.0, Some(&maat_bad));
    assert_eq!(control_status(&r5, "CC8.1_MAAT_LAYOUT_LINT"), Soc2Status::Fail);
    assert_ne!(
        control_status(&clean, "CC8.1_MAAT_LAYOUT_LINT"),
        control_status(&r5, "CC8.1_MAAT_LAYOUT_LINT")
    );
}

#[test]
fn soc2_loopback_endpoint_publish_and_non_loopback_fail_closed() {
    let dir = TempDir::new("pub");
    let src = dir.0.join("src");
    fs::create_dir_all(&src).expect("mkdir src");
    fs::write(src.join("lib.rs"), "pub fn id(x: u64) -> u64 { x }\n").expect("write lib.rs");
    let opts = LintOptions {
        include_perf: false,
        exclude_cfg_test: true,
        audit_external: false,
        no_ledger: false,
    };
    let lint = scan_crate_dir_with_opts(&dir.0, &[], opts).expect("scan");
    let rep = evaluate_soc2_controls(&lint, &dir.0, None);
    let expected_n = rep.controls.len();

    // Non-loopback publish URL must fail closed.
    let err = publish_soc2_to_endpoint(&rep, "http://example.com:8788", Some("tok"))
        .expect_err("non-loopback must fail closed");
    assert!(err.contains("non-loopback"), "err={err}");

    // Loopback mock server captures all POST /api/v1/query requests.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("addr").port();
    let handle = thread::spawn(move || {
        let mut received = Vec::new();
        for _ in 0..expected_n {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).expect("read");
            received.push(String::from_utf8_lossy(&buf[..n]).to_string());
            let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\n\r\n{\"ok\":true}");
        }
        received
    });

    let url = format!("http://127.0.0.1:{port}");
    let inserted = publish_soc2_to_endpoint(&rep, &url, Some("test_tok_zero"))
        .expect("publish loopback");
    assert_eq!(inserted, expected_n);

    let reqs = handle.join().expect("join mock server");
    assert_eq!(reqs.len(), expected_n);
    assert!(reqs[0].starts_with("POST /api/v1/query HTTP/1.1"));
    assert!(reqs[0].contains("Authorization: Bearer test_tok_zero"));
    assert!(reqs[0].contains("INSERT INTO soc2_evidence (control, status, source) VALUES ("));
}

#[test]
fn no_ledger_option_skips_auto_debt_baseline_counterfactual() {
    let dir = TempDir::new("no_ledger");
    let src = dir.0.join("src");
    fs::create_dir_all(&src).expect("mkdir src");
    fs::write(src.join("lib.rs"), "pub fn id(x: u64) -> u64 { x }\n").expect("write lib.rs");
    // 7-column summary TSV (like paas-security-contract/debt_baseline.tsv), not 3-column ratchet TSV.
    fs::write(
        dir.0.join("debt_baseline.tsv"),
        "app\truntime\tunsafe_blocks\texcept_pass\tlegacy_non_test\tlegacy_test\tstatus\n",
    )
    .expect("write summary tsv");

    let with_ledger = scan_crate_dir_with_opts(
        &dir.0,
        &[],
        LintOptions {
            include_perf: false,
            exclude_cfg_test: true,
            audit_external: false,
            no_ledger: false,
        },
    );
    let without_ledger = scan_crate_dir_with_opts(
        &dir.0,
        &[],
        LintOptions {
            include_perf: false,
            exclude_cfg_test: true,
            audit_external: false,
            no_ledger: true,
        },
    );
    assert!(with_ledger.is_err(), "ledger mode must reject malformed 7-col TSV");
    assert!(without_ledger.is_ok(), "no_ledger mode must skip debt_baseline.tsv");
    assert_ne!(with_ledger.is_ok(), without_ledger.is_ok());
}

#[test]
fn scanner_skips_bazel_dirs_counterfactual() {
    let dir = TempDir::new("bazel_skip");
    let src = dir.0.join("src");
    let bazel = dir.0.join("bazel-out");
    fs::create_dir_all(&src).expect("mkdir src");
    fs::create_dir_all(&bazel).expect("mkdir bazel-out");
    fs::write(src.join("lib.rt"), "pub fn ok(x: u64) -> u64 { x }\n").expect("write lib.rt");
    fs::write(bazel.join("cached.rs"), "pub fn bad(x: Option<u64>) -> u64 { x.unwrap() }\n")
        .expect("write bazel cached");

    let opts = LintOptions {
        include_perf: false,
        exclude_cfg_test: true,
        audit_external: false,
        no_ledger: true,
    };
    let clean = scan_crate_dir_with_opts(&dir.0, &[], opts).expect("scan skipping bazel-out");
    assert_eq!(clean.files_scanned, 1);
    assert_eq!(clean.error_count(), 0);

    // Counterfactual: same file inside a normal crate subdir MUST be scanned and flagged.
    let real_sub = dir.0.join("sub");
    fs::create_dir_all(&real_sub).expect("mkdir sub");
    fs::write(real_sub.join("bad.rs"), "pub fn bad(x: Option<u64>) -> u64 { x.unwrap() }\n")
        .expect("write sub bad");
    let with_sub = scan_crate_dir_with_opts(&dir.0, &[], opts).expect("scan with sub");
    assert_eq!(with_sub.files_scanned, 2);
    assert!(with_sub.error_count() > 0);
    assert_ne!(clean.error_count(), with_sub.error_count());
}
