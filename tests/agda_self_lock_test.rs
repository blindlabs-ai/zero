// Copyright 2026 BlindLabs
//! [ADM] Rust Laws for Wave 3 Lane 4: self-hosted declarative `agda.lock`
//! and generalized `# zero-agda-extract v1` extraction manifests.

#![forbid(unsafe_code)]

use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use zero::cli::agda_sync::{run_agda_sync_manifest, run_agda_sync_with_options};
use zero::cli::scorecard::dudect::AGDA_4_SHA256_LOCKS;
use zero::fe::agda::driver::{
    AGDA_EXTRACT_HEADER, parse_agda_extract_manifest, parse_agda_lock_str,
    run_agda_extract_manifest, verify_agda_lock_strict,
};
use zero::fe::agda::{AgdaCheckOptions, AgdaLockEntry, lock_agda_dir, verify_agda_lock};
use zero::tcb::sha256_hex;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(1);

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "zero_agda_self_lock_{tag}_{}_{}",
            std::process::id(),
            seq
        ));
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

fn count_agdai_files(dir: &Path) -> usize {
    let mut count = 0usize;
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.is_dir() {
            count += count_agdai_files(&p);
        } else if p.extension().and_then(|e| e.to_str()) == Some("agdai") {
            count += 1;
        }
    }
    count
}

#[test]
fn law1_self_hosted_agda_lock_matches_constants_and_verifies_live() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let lock_path = root.join("agda.lock");
    let raw = fs::read_to_string(&lock_path).expect("read root agda.lock");
    let entries = parse_agda_lock_str(&raw).expect("parse root agda.lock");

    let mut expected: Vec<AgdaLockEntry> = AGDA_4_SHA256_LOCKS
        .iter()
        .map(|&(name, sha)| AgdaLockEntry {
            rel_path: name.to_owned(),
            sha256: sha.to_owned(),
        })
        .collect();
    expected.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));

    assert_eq!(entries.len(), AGDA_4_SHA256_LOCKS.len());
    assert_eq!(entries.len(), 23);
    assert!(
        entries
            .iter()
            .any(|e| e.rel_path == "ZeroBlindOsNoKvmQuotient.agda"),
        "ZeroBlindOsNoKvmQuotient.agda must be sealed in agda.lock (23/23)"
    );
    for (got, exp) in entries.iter().zip(expected.iter()) {
        assert_eq!(got.rel_path, exp.rel_path);
        assert_eq!(got.sha256, exp.sha256);
    }

    // Counterfactual: malformed / duplicate / traversal / 1-byte tampered agda.lock MUST fail closed.
    assert!(parse_agda_lock_str("bad header\n").is_err());
    let dup = format!(
        "# zero-agda-lock v1\n{}  {}\n{}  {}\n",
        entries[0].sha256, entries[0].rel_path, entries[0].sha256, entries[0].rel_path
    );
    assert!(parse_agda_lock_str(&dup).is_err());
    let trav = format!("# zero-agda-lock v1\n{}  ../escape.agda\n", entries[0].sha256);
    assert!(parse_agda_lock_str(&trav).is_err());
    let bad_lock_ws = ScratchDir::new("tampered_lock");
    let bad_lock_path = bad_lock_ws.path().join("agda.lock");
    let orig_sha = &entries[0].sha256;
    let flipped = if orig_sha.starts_with('0') {
        format!("1{}", &orig_sha[1..])
    } else {
        format!("0{}", &orig_sha[1..])
    };
    assert_ne!(&flipped, orig_sha);
    let tampered = raw.replacen(orig_sha, &flipped, 1);
    assert_ne!(tampered, raw);
    fs::write(&bad_lock_path, tampered).expect("write tampered agda.lock");
    let opts = AgdaCheckOptions::default();
    assert!(
        verify_agda_lock(&root.join("agda"), &bad_lock_path, &opts).is_err(),
        "1-byte tampered agda.lock MUST fail verify_agda_lock"
    );
    let rep = verify_agda_lock(&root.join("agda"), &lock_path, &opts)
        .expect("verify_agda_lock on repo agda.lock");
    assert_eq!(rep.entries.len(), 23);
    assert_eq!(rep.check_report.modules_checked, 23);

    // Repo agda/ contains extra non-locked modules, so strict_dir MUST reject it.
    let strict = verify_agda_lock_strict(&root.join("agda"), &lock_path, &opts);
    assert!(strict.is_err());
    assert_ne!(rep.entries.len(), 0);
}

#[test]
fn law2_extract_manifest_roundtrip_and_counterfactual_drift_knockout() {
    let ws = ScratchDir::new("extract_manifest");
    let cache = ScratchDir::new("extract_cache");
    let agda_dir = ws.path().join("agda");
    fs::create_dir_all(&agda_dir).expect("mkdir agda");

    let agda_src = "\
{-# OPTIONS --cubical --safe --guardedness #-}
module ExtractSample where
open import Agda.Builtin.String using (String)
renderBanner : String
renderBanner = \"hello-zero-extract\\n\"
";
    fs::write(agda_dir.join("ExtractSample.agda"), agda_src).expect("write ExtractSample.agda");

    let expected_body = "hello-zero-extract\n";
    let expected_sha = sha256_hex(expected_body.as_bytes());
    let out_rel = "gen/banner.txt";
    let out_path = ws.path().join(out_rel);
    let manifest_path = ws.path().join("agda.extract.lock");
    let manifest_body = format!(
        "{AGDA_EXTRACT_HEADER}\n# comment line\nagda/ExtractSample.agda | renderBanner | {out_rel} | {expected_sha}\n"
    );
    fs::write(&manifest_path, &manifest_body).expect("write extract manifest");

    // Negative parse knockouts: bad header, traversal, wrong field count, duplicate out path.
    assert!(parse_agda_extract_manifest("wrong\n").is_err());
    assert!(
        parse_agda_extract_manifest(&format!(
            "{AGDA_EXTRACT_HEADER}\nagda/ExtractSample.agda | renderBanner | ../evil.txt | {expected_sha}\n"
        ))
        .is_err()
    );
    assert!(
        parse_agda_extract_manifest(&format!(
            "{AGDA_EXTRACT_HEADER}\nagda/ExtractSample.agda | renderBanner | {out_rel}\n"
        ))
        .is_err()
    );
    assert!(
        parse_agda_extract_manifest(&format!(
            "{AGDA_EXTRACT_HEADER}\nagda/ExtractSample.agda | renderBanner | {out_rel} | {expected_sha}\nagda/ExtractSample.agda | renderBanner | {out_rel} | {expected_sha}\n"
        ))
        .is_err()
    );

    // Sync write mode: creates extracted artifact atomically with mode 0o600.
    let wrote = run_agda_extract_manifest(ws.path(), &manifest_path, false)
        .expect("run_agda_extract_manifest write");
    assert_eq!(wrote.entries.len(), 1);
    assert_eq!(wrote.updated_count, 1);
    assert_eq!(wrote.receipts[0].output_sha256, expected_sha);
    let disk_bytes = fs::read(&out_path).expect("read extracted artifact");
    assert_eq!(disk_bytes, expected_body.as_bytes());
    let mode = fs::metadata(&out_path)
        .expect("stat extracted artifact")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600);

    // Check mode on exact match succeeds with 0 updates.
    let checked = run_agda_extract_manifest(ws.path(), &manifest_path, true)
        .expect("run_agda_extract_manifest check");
    assert_eq!(checked.updated_count, 0);
    assert_eq!(checked.receipts[0].output_sha256, expected_sha);

    // Full declarative agda-sync (lock + extract manifest) on downstream repo root.
    let lock_path = ws.path().join("agda.lock");
    let opts = AgdaCheckOptions {
        use_cache: true,
        cache_dir: Some(cache.path().to_path_buf()),
        jobs: 2,
        require_safe_options: true,
        max_file_bytes: None,
    };
    let _ = lock_agda_dir(&agda_dir, &lock_path, &opts).expect("lock scratch agda");
    let sync_rep = run_agda_sync_manifest(
        ws.path(),
        Some(&lock_path),
        Some(&manifest_path),
        true,
        true,
        &opts,
    )
    .expect("declarative run_agda_sync_manifest");
    assert_eq!(sync_rep.agda_modules_checked, 1);
    assert_eq!(sync_rep.rust_targets_verified, 1);
    assert_eq!(sync_rep.rust_targets_updated, 0);

    // Counterfactual drift knockout A: mutate 1 byte of extracted artifact on disk.
    let mutated_body = "hello-zero-extracX\n";
    assert_ne!(mutated_body.as_bytes(), expected_body.as_bytes());
    fs::write(&out_path, mutated_body).expect("mutate extracted artifact");
    assert!(
        run_agda_extract_manifest(ws.path(), &manifest_path, true).is_err(),
        "mutated extracted artifact MUST fail check_only=true"
    );

    // Restore exact artifact; Counterfactual drift knockout B: mutate 1 hex char in manifest SHA.
    fs::write(&out_path, expected_body).expect("restore extracted artifact");
    let bad_sha = if expected_sha.starts_with('0') {
        format!("1{}", &expected_sha[1..])
    } else {
        format!("0{}", &expected_sha[1..])
    };
    assert_ne!(bad_sha, expected_sha);
    let bad_manifest = ws.path().join("agda.extract.bad.lock");
    fs::write(
        &bad_manifest,
        format!(
            "{AGDA_EXTRACT_HEADER}\nagda/ExtractSample.agda | renderBanner | {out_rel} | {bad_sha}\n"
        ),
    )
    .expect("write bad extract manifest");
    assert!(
        run_agda_extract_manifest(ws.path(), &bad_manifest, true).is_err(),
        "mutated manifest sha256 MUST fail check_only=true"
    );
    assert!(
        run_agda_extract_manifest(ws.path(), &bad_manifest, false).is_err(),
        "mutated manifest sha256 MUST fail check_only=false without overwriting disk"
    );
    assert_eq!(fs::read(&out_path).expect("re-read"), expected_body.as_bytes());
    assert_eq!(count_agdai_files(&agda_dir), 0);
}

#[test]
fn law3_agda_sync_warm_check_passes_23_with_zero_agdai() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let opts = AgdaCheckOptions::default();
    let rep = run_agda_sync_with_options(root, true, &opts).expect("run_agda_sync_with_options");
    assert_eq!(rep.agda_modules_checked, 23);
    assert_eq!(rep.rust_targets_verified, 3);
    assert_eq!(rep.rust_targets_updated, 0);
    assert_eq!(
        rep.fuzzer.positive_passed + rep.fuzzer.adversarial_rejected,
        rep.fuzzer.total_vectors
    );
    assert_ne!(rep.fuzzer.total_vectors, 0);
    assert_eq!(count_agdai_files(&root.join("agda")), 0);
}

#[test]
fn law4_symlink_escape_knockouts() {
    let ws = ScratchDir::new("symlink_ws");
    let outside = ScratchDir::new("symlink_outside");
    let cache = ScratchDir::new("symlink_cache");
    let agda_dir = ws.path().join("agda");
    fs::create_dir_all(&agda_dir).expect("mkdir agda");

    // (a) Symlinked agda module pointing outside agda/ MUST fail verify_agda_lock fail-closed.
    let outside_agda = outside.path().join("Evil.agda");
    let agda_src = "\
{-# OPTIONS --cubical --safe --guardedness #-}
module Evil where
open import Agda.Builtin.String using (String)
renderOut : String
renderOut = \"escaped\\n\"
";
    fs::write(&outside_agda, agda_src).expect("write outside Evil.agda");
    let evil_sha = sha256_hex(agda_src.as_bytes());
    let link_agda = agda_dir.join("Evil.agda");
    symlink(&outside_agda, &link_agda).expect("symlink Evil.agda");

    let lock_path = ws.path().join("agda.lock");
    fs::write(&lock_path, format!("# zero-agda-lock v1\n{evil_sha}  Evil.agda\n"))
        .expect("write agda.lock");
    let opts = AgdaCheckOptions {
        use_cache: true,
        cache_dir: Some(cache.path().to_path_buf()),
        jobs: 2,
        require_safe_options: true,
        max_file_bytes: None,
    };
    assert!(
        verify_agda_lock(&agda_dir, &lock_path, &opts).is_err(),
        "symlinked agda/Evil.agda escaping root MUST fail verify_agda_lock"
    );

    // (b) Symlinked output leaf AND symlinked output parent dir MUST fail run_agda_extract_manifest.
    let local_agda = agda_dir.join("Local.agda");
    let local_src = "\
{-# OPTIONS --cubical --safe --guardedness #-}
module Local where
open import Agda.Builtin.String using (String)
renderOut : String
renderOut = \"safe-payload\\n\"
";
    fs::write(&local_agda, local_src).expect("write Local.agda");
    let payload = "safe-payload\n";
    let payload_sha = sha256_hex(payload.as_bytes());

    let outside_target = outside.path().join("target.txt");
    fs::write(&outside_target, "sentinel").expect("write outside target");
    let gen_dir = ws.path().join("gen");
    fs::create_dir_all(&gen_dir).expect("mkdir gen");
    symlink(&outside_target, gen_dir.join("linked.txt")).expect("symlink output leaf");

    let leaf_manifest = ws.path().join("extract_leaf.lock");
    fs::write(
        &leaf_manifest,
        format!("{AGDA_EXTRACT_HEADER}\nagda/Local.agda | renderOut | gen/linked.txt | {payload_sha}\n"),
    )
    .expect("write leaf manifest");
    assert!(run_agda_extract_manifest(ws.path(), &leaf_manifest, false).is_err());
    assert!(run_agda_extract_manifest(ws.path(), &leaf_manifest, true).is_err());
    assert_eq!(fs::read_to_string(&outside_target).expect("re-read"), "sentinel");

    let outside_dir = outside.path().join("dir");
    fs::create_dir_all(&outside_dir).expect("mkdir outside dir");
    symlink(&outside_dir, ws.path().join("gen_link")).expect("symlink output parent dir");
    let dir_manifest = ws.path().join("extract_dir.lock");
    fs::write(
        &dir_manifest,
        format!("{AGDA_EXTRACT_HEADER}\nagda/Local.agda | renderOut | gen_link/out.txt | {payload_sha}\n"),
    )
    .expect("write dir manifest");
    assert!(run_agda_extract_manifest(ws.path(), &dir_manifest, false).is_err());
    assert!(run_agda_extract_manifest(ws.path(), &dir_manifest, true).is_err());
    assert_ne!(payload, "sentinel");
}
