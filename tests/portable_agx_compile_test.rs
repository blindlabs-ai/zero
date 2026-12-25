//! Counterfactual tests for portable embedded Lean/TCB digest resolution in standalone `zero-cli`.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};

use zero::cli::scorecard::{LEAN_6_SHA256_LOCKS, verify_workspace_lean_digests};
use zero::cli::{
    EMBEDDED_ZERO_AXIOMS_LEAN, audit_tcb, find_forbidden_lean_tokens, resolve_zero_axioms_bytes,
};
use zero::tcb::{ZERO_AXIOMS_SHA256, verify_zero_axioms_digest};

struct TmpDirGuard(PathBuf);

impl TmpDirGuard {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("zero_portable_o1_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TmpDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn ws_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn copy_all_locked_lean_files(dst_lean: &Path) {
    fs::create_dir_all(dst_lean).expect("mkdir tmp lean");
    let src_lean = ws_root().join("lean");
    for (name, _) in LEAN_6_SHA256_LOCKS {
        fs::copy(src_lean.join(name), dst_lean.join(name)).expect("copy locked lean file");
    }
}

#[test]
fn missing_workspace_uses_verified_embedded_lean_and_tcb() {
    let missing = std::env::temp_dir().join(format!(
        "nonexistent_zero_ws_xyz_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&missing);
    assert!(!missing.exists(), "test precondition: path must not exist");

    // Invariant 2: embedded bytes are still verified against ZERO_AXIOMS_SHA256.
    verify_zero_axioms_digest(EMBEDDED_ZERO_AXIOMS_LEAN).expect("embedded ZeroAxioms digest");
    assert!(
        find_forbidden_lean_tokens(
            std::str::from_utf8(EMBEDDED_ZERO_AXIOMS_LEAN).expect("utf8 ZeroAxioms")
        )
        .is_empty(),
        "embedded ZeroAxioms.lean must have zero forbidden tokens"
    );

    let (resolved_path, resolved_bytes, used_embedded) =
        resolve_zero_axioms_bytes(&missing).expect("resolve embedded ZeroAxioms");
    assert!(used_embedded);
    assert_eq!(resolved_path, PathBuf::from("<embedded:ZeroAxioms.lean>"));
    assert_eq!(resolved_bytes, EMBEDDED_ZERO_AXIOMS_LEAN);

    let live = audit_tcb(&ws_root()).expect("live workspace audit_tcb");
    let remote = audit_tcb(&missing).expect("missing workspace audit_tcb must succeed");
    assert!(remote.pass, "embedded audit_tcb must pass: {remote:?}");
    assert_eq!(
        remote.lean_path,
        PathBuf::from("<embedded:ZeroAxioms.lean>")
    );
    assert_ne!(
        remote.lean_path, live.lean_path,
        "live audit_tcb must read from disk, remote from embedded"
    );
    assert_eq!(remote.lean_sha256_hex, ZERO_AXIOMS_SHA256);
    assert_eq!(remote.lean_sha256_hex, live.lean_sha256_hex);
    assert_eq!(remote.tcb_src_files, live.tcb_src_files);
    assert_eq!(remote.tcb_loc, live.tcb_loc);
    assert_eq!(remote.tcb_loc, 9927);
    assert_eq!(remote.tcb_max_file_bytes, live.tcb_max_file_bytes);
    assert!(remote.tcb_all_files_under_40kib);
    assert!(remote.forbidden_lean_tokens.is_empty());
    assert!(remote.tcb_forbidden_rust_tokens.is_empty());
    assert!(remote.tcb_forbidden_imports.is_empty());

    let lean_count =
        verify_workspace_lean_digests(&missing).expect("missing workspace lean digest check");
    assert_eq!(lean_count, LEAN_6_SHA256_LOCKS.len());
}

#[test]
fn tampered_on_disk_zero_axioms_fails_closed_counterfactual() {
    let missing = std::env::temp_dir().join(format!(
        "nonexistent_zero_ws_ko_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&missing);
    let missing_audit_ok = audit_tcb(&missing).is_ok();
    let missing_lean_ok = verify_workspace_lean_digests(&missing).is_ok();
    assert!(missing_audit_ok);
    assert!(missing_lean_ok);

    // Valid on-disk copy succeeds.
    let tmp = TmpDirGuard::new("tamper_zero_axioms");
    let lean_dir = tmp.path().join("lean");
    copy_all_locked_lean_files(&lean_dir);
    assert!(audit_tcb(tmp.path()).is_ok());
    assert_eq!(verify_workspace_lean_digests(tmp.path()), Ok(8));

    // 1-byte tamper in ZeroAxioms.lean MUST fail closed in both entrypoints.
    let zero_axioms = lean_dir.join("ZeroAxioms.lean");
    let mut bytes = fs::read(&zero_axioms).expect("read copied ZeroAxioms.lean");
    bytes.push(b'\n');
    fs::write(&zero_axioms, &bytes).expect("write tampered ZeroAxioms.lean");

    let tampered_audit_ok = audit_tcb(tmp.path()).is_ok();
    let tampered_lean_ok = verify_workspace_lean_digests(tmp.path()).is_ok();
    assert_ne!(
        missing_audit_ok, tampered_audit_ok,
        "audit_tcb must flip PASS -> FAIL on 1-byte tamper"
    );
    assert_ne!(
        missing_lean_ok, tampered_lean_ok,
        "verify_workspace_lean_digests must flip PASS -> FAIL on 1-byte tamper"
    );
}

#[test]
fn partial_delete_and_non_axioms_tamper_fail_closed() {
    let tmp = TmpDirGuard::new("partial_delete");
    let lean_dir = tmp.path().join("lean");
    copy_all_locked_lean_files(&lean_dir);

    // Tamper a secondary Lean spec lock (not ZeroAxioms.lean).
    let spec_path = lean_dir.join("ZeroGuardedBailoutSpec.lean");
    let orig_spec = fs::read(&spec_path).expect("read secondary spec");
    let mut bad_spec = orig_spec.clone();
    bad_spec.push(b' ');
    fs::write(&spec_path, &bad_spec).expect("write tampered secondary spec");
    assert_ne!(
        verify_workspace_lean_digests(&ws_root()).is_ok(),
        verify_workspace_lean_digests(tmp.path()).is_ok(),
        "secondary spec 1-byte tamper must fail closed"
    );

    // Restore secondary spec, then delete ZeroAxioms.lean inside existing lean/ dir.
    fs::write(&spec_path, &orig_spec).expect("restore secondary spec");
    assert_eq!(verify_workspace_lean_digests(tmp.path()), Ok(8));
    fs::remove_file(lean_dir.join("ZeroAxioms.lean")).expect("delete ZeroAxioms.lean");
    assert!(
        audit_tcb(tmp.path()).is_err(),
        "partial delete in existing lean/ dir must fail closed (no downgrade)"
    );
    assert!(
        verify_workspace_lean_digests(tmp.path()).is_err(),
        "partial delete in existing lean/ dir must fail closed (no downgrade)"
    );

    // Existing src/ dir missing src/tcb/ must fail closed (no downgrade).
    let src_only = TmpDirGuard::new("src_without_tcb");
    fs::create_dir_all(src_only.path().join("src")).expect("mkdir src");
    assert!(
        audit_tcb(src_only.path()).is_err(),
        "existing src/ without src/tcb must fail closed"
    );
}

#[cfg(unix)]
#[test]
fn broken_symlink_lean_dir_and_file_fail_closed() {
    use std::os::unix::fs::symlink;

    let tmp_dir = TmpDirGuard::new("broken_symlink_dir");
    symlink(
        "/tmp/definitely_missing_target_zero_o1",
        tmp_dir.path().join("lean"),
    )
    .expect("create broken lean dir symlink");
    assert!(
        audit_tcb(tmp_dir.path()).is_err(),
        "broken lean/ symlink must fail closed"
    );
    assert!(
        verify_workspace_lean_digests(tmp_dir.path()).is_err(),
        "broken lean/ symlink must fail closed"
    );

    let tmp_file = TmpDirGuard::new("broken_symlink_file");
    let lean_dir = tmp_file.path().join("lean");
    fs::create_dir_all(&lean_dir).expect("mkdir lean");
    symlink(
        "/tmp/definitely_missing_file_zero_o1",
        lean_dir.join("ZeroAxioms.lean"),
    )
    .expect("create broken ZeroAxioms.lean symlink");
    assert!(
        audit_tcb(tmp_file.path()).is_err(),
        "broken ZeroAxioms.lean symlink must fail closed"
    );
    assert!(
        verify_workspace_lean_digests(tmp_file.path()).is_err(),
        "broken ZeroAxioms.lean symlink must fail closed"
    );
}

#[cfg(unix)]
#[test]
fn unreadable_lean_dir_permission_denied_fails_closed() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TmpDirGuard::new("eacces_lean_dir");
    let lean_dir = tmp.path().join("lean");
    copy_all_locked_lean_files(&lean_dir);

    struct RestorePerm(PathBuf);
    impl Drop for RestorePerm {
        fn drop(&mut self) {
            let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o755));
        }
    }
    let restore = RestorePerm(lean_dir.clone());
    fs::set_permissions(&lean_dir, fs::Permissions::from_mode(0o000)).expect("chmod 000 lean");

    // Only assert EACCES failure when running unprivileged (root bypasses DAC mode 000).
    if fs::read(lean_dir.join("ZeroAxioms.lean")).is_err() {
        assert!(
            resolve_zero_axioms_bytes(tmp.path()).is_err(),
            "EACCES on lean/ must fail closed (no embedded fallback)"
        );
        assert!(
            audit_tcb(tmp.path()).is_err(),
            "EACCES on lean/ must fail closed in audit_tcb"
        );
        assert!(
            verify_workspace_lean_digests(tmp.path()).is_err(),
            "EACCES on lean/ must fail closed in verify_workspace_lean_digests"
        );
    }
    drop(restore);
}
