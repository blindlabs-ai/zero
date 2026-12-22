// Copyright 2026 BlindLabs
//! Automatic Cubical Agda (`--cubical --safe --guardedness`) proof & fuzzer compiler
//! (`zero agda-sync [--check] [--manifest <agda.lock>] [--extract-manifest <file>] [--strict-dir] [--no-cache] [--jobs <N>] [--root <dir>]`).
//!
//! Uses `zero::fe::agda` for fail-closed static hygiene, parallel Kahn-DAG checking,
//! and content-addressed warm SHA-256 caching (zero `.agdai` artifacts in the repository),
//! extracts or verifies the three Agda-generated Rust tables byte-for-byte, and executes
//! the 130-vector live VEX/EVEX fuzzer against `zero::tcb`.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use crate::cli::agda_fuzzer_gen::{
    AGDA_FUZZ_ADVERSARIAL_COUNT, AGDA_FUZZ_POSITIVE_COUNT, AGDA_VEX_FUZZ_VECTORS,
};
use crate::cli::scorecard::dudect::{AGDA_4_SHA256_LOCKS, AGDA_EXTRACTED_RUST_LOCKS};
use crate::fe::agda::driver::{
    parse_agda_lock_str, run_agda_extract_manifest, verify_agda_lock_entries,
};
use crate::fe::agda::{AgdaCheckOptions, AgdaLockEntry, extract_agda_expr};
use crate::tcb::check_lowering::check_vex_basis_probe;
use crate::tcb::sha256_hex;
use crate::tv::is_compiled_from::ct_eq_bytes;

pub use crate::fe::agda::resolve_agda_bin;

/// Result of executing the Agda-compiled VEX/EVEX fuzzer live against `zero::tcb`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaFuzzerSummary {
    pub positive_passed: usize,
    pub adversarial_rejected: usize,
    pub total_vectors: usize,
    pub elapsed_us: u64,
}

/// Summary returned by [`run_agda_sync`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaSyncReport {
    pub check_only: bool,
    pub agda_modules_checked: usize,
    pub cache_hits: usize,
    pub cold_checked: usize,
    pub rust_targets_verified: usize,
    pub rust_targets_updated: usize,
    pub fuzzer: AgdaFuzzerSummary,
    pub elapsed_ms: u64,
    pub target_sha256s: Vec<(String, String)>,
}

/// Executes all 130 Agda-compiled positive + adversarial VEX/EVEX vectors live against the TCB.
pub fn run_agda_vex_fuzzer() -> Result<AgdaFuzzerSummary, String> {
    let t0 = Instant::now();
    let mut pos = 0usize;
    let mut adv = 0usize;
    for (idx, v) in AGDA_VEX_FUZZ_VECTORS.iter().enumerate() {
        let actual = check_vex_basis_probe(
            v.cls_tag, v.map, v.pp, v.l, v.w, v.opc, v.evex, v.rm, v.vd,
        );
        if actual != v.expect_accept {
            return Err(format!(
                "Agda VEX fuzzer mismatch at vector #{idx} ({}): expected accept={}, got {actual} \
                 [cls={} map={} pp={} l={} w={} opc={} evex={} rm={} vd={}]",
                v.tag,
                v.expect_accept,
                v.cls_tag,
                v.map,
                v.pp,
                v.l,
                v.w,
                v.opc,
                v.evex,
                v.rm,
                v.vd
            ));
        }
        if v.expect_accept {
            pos += 1;
        } else {
            adv += 1;
        }
    }
    if pos != AGDA_FUZZ_POSITIVE_COUNT || adv != AGDA_FUZZ_ADVERSARIAL_COUNT {
        return Err(format!(
            "Agda VEX fuzzer cardinality drift: pos={pos} (expected {AGDA_FUZZ_POSITIVE_COUNT}), \
             adv={adv} (expected {AGDA_FUZZ_ADVERSARIAL_COUNT})"
        ));
    }
    Ok(AgdaFuzzerSummary {
        positive_passed: pos,
        adversarial_rejected: adv,
        total_vectors: AGDA_VEX_FUZZ_VECTORS.len(),
        elapsed_us: t0.elapsed().as_micros() as u64,
    })
}

/// Type-checks all locked Cubical Agda specs via the shared parallel/cached `fe::agda` engine,
/// verifies or extracts the 3 generated Rust files, and runs the 130-vector live TCB fuzzer.
pub fn run_agda_sync(root: &Path, check_only: bool) -> Result<AgdaSyncReport, String> {
    run_agda_sync_with_options(root, check_only, &AgdaCheckOptions::default())
}

/// Verifies declarative `agda.lock` parity against `AGDA_4_SHA256_LOCKS`, type-checks all
/// locked Cubical Agda specs via the shared parallel/cached `fe::agda` engine, verifies or
/// extracts the 3 generated Rust files, and runs the 130-vector live TCB fuzzer.
pub fn run_agda_sync_with_options(
    root: &Path,
    check_only: bool,
    opts: &AgdaCheckOptions,
) -> Result<AgdaSyncReport, String> {
    let t0 = Instant::now();
    let canon_root =
        fs::canonicalize(root).map_err(|e| format!("canonicalize root {}: {e}", root.display()))?;
    let agda_dir = canon_root.join("agda");
    let lock_path = canon_root.join("agda.lock");
    let canon_lock = fs::canonicalize(&lock_path)
        .map_err(|e| format!("canonicalize agda.lock {}: {e}", lock_path.display()))?;
    if !canon_lock.starts_with(&canon_root) {
        return Err(format!(
            "agda.lock symlink escape disallowed: {} resolves outside {}",
            lock_path.display(),
            canon_root.display()
        ));
    }
    let lock_raw = fs::read_to_string(&canon_lock)
        .map_err(|e| format!("read agda.lock {}: {e}", canon_lock.display()))?;
    let lock_entries = parse_agda_lock_str(&lock_raw)?;

    let mut expected_const: Vec<AgdaLockEntry> = AGDA_4_SHA256_LOCKS
        .iter()
        .map(|&(file_name, sha)| AgdaLockEntry {
            rel_path: file_name.to_owned(),
            sha256: sha.to_owned(),
        })
        .collect();
    expected_const.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    let mut sorted_lock = lock_entries.clone();
    sorted_lock.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    let lock_matches_const = sorted_lock.len() == expected_const.len()
        && sorted_lock
            .iter()
            .zip(expected_const.iter())
            .all(|(g, e)| g.rel_path == e.rel_path && ct_eq_bytes(g.sha256.as_bytes(), e.sha256.as_bytes()));
    if !lock_matches_const {
        return Err(format!(
            "agda.lock {} drifted from AGDA_4_SHA256_LOCKS (lock={}, const={})",
            lock_path.display(),
            sorted_lock.len(),
            expected_const.len()
        ));
    }

    let lock_rep = verify_agda_lock_entries(&agda_dir, &lock_path, &sorted_lock, opts, false)?;
    let check_rep = lock_rep.check_report;
    let total_cache_hits = check_rep.cache_hits;
    let total_cold = check_rep.cold_checked;
    let extractors_warm = opts.use_cache
        && check_rep
            .files
            .iter()
            .filter(|f| f.module_name == "ZeroTcbBasis" || f.module_name == "ZeroProofFuzzer")
            .all(|f| f.cache_hit);

    let extraction_specs = [
        (
            "ZeroTcbBasis.agda",
            "renderVexBasisRust",
            "src/tcb/check_lowering/vex_basis_gen.rs",
        ),
        (
            "ZeroTcbBasis.agda",
            "renderIsleBasisRust",
            "src/asm/isle/basis_gen.rs",
        ),
        (
            "ZeroProofFuzzer.agda",
            "renderAgdaFuzzerRust",
            "src/cli/agda_fuzzer_gen.rs",
        ),
    ];

    let mut updated = 0usize;
    let mut target_sha256s = Vec::with_capacity(extraction_specs.len());

    // Fast path: when both extractor Agda sources are verified cache hits AND all 3 generated
    // Rust files match their locked SHA-256 digests on disk, skip redundant normal-form extraction.
    let mut all_targets_match_locks = extractors_warm && check_only;
    if all_targets_match_locks {
        for &(rel, expected_sha) in &AGDA_EXTRACTED_RUST_LOCKS {
            let dst = root.join(rel);
            match fs::read(&dst) {
                Ok(raw) if sha256_hex(&raw) == expected_sha => {
                    target_sha256s.push((rel.to_owned(), expected_sha.to_owned()));
                }
                _ => {
                    all_targets_match_locks = false;
                    target_sha256s.clear();
                    break;
                }
            }
        }
    }

    if !all_targets_match_locks {
        for (agda_name, expr, rel) in extraction_specs {
            let rec = extract_agda_expr(&agda_dir.join(agda_name), expr, &root.join(rel), check_only)?;
            if rec.updated {
                updated += 1;
            }
            target_sha256s.push((rel.to_owned(), rec.output_sha256));
        }
    }

    let fuzzer = run_agda_vex_fuzzer()?;
    Ok(AgdaSyncReport {
        check_only,
        agda_modules_checked: AGDA_4_SHA256_LOCKS.len(),
        cache_hits: total_cache_hits,
        cold_checked: total_cold,
        rust_targets_verified: extraction_specs.len(),
        rust_targets_updated: updated,
        fuzzer,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        target_sha256s,
    })
}

/// Runs declarative `agda-sync` against any downstream repository manifest pair with zero
/// hardcoded module lists or extraction tables.
pub fn run_agda_sync_manifest(
    root: &Path,
    manifest_path: Option<&Path>,
    extract_manifest: Option<&Path>,
    check_only: bool,
    strict_dir: bool,
    opts: &AgdaCheckOptions,
) -> Result<AgdaSyncReport, String> {
    let t0 = Instant::now();
    let mut modules_checked = 0usize;
    let mut cache_hits = 0usize;
    let mut cold_checked = 0usize;
    if let Some(mp) = manifest_path {
        let raw = fs::read_to_string(mp)
            .map_err(|e| format!("read agda.lock {}: {e}", mp.display()))?;
        let entries = parse_agda_lock_str(&raw)?;
        let rep = verify_agda_lock_entries(&root.join("agda"), mp, &entries, opts, strict_dir)?;
        modules_checked = rep.entries.len();
        cache_hits = rep.check_report.cache_hits;
        cold_checked = rep.check_report.cold_checked;
    }
    let mut rust_targets_verified = 0usize;
    let mut rust_targets_updated = 0usize;
    let mut target_sha256s = Vec::new();
    if let Some(ep) = extract_manifest {
        let erep = run_agda_extract_manifest(root, ep, check_only)?;
        rust_targets_verified = erep.receipts.len();
        rust_targets_updated = erep.updated_count;
        for r in erep.receipts {
            target_sha256s.push((r.out_path.display().to_string(), r.output_sha256));
        }
    }
    Ok(AgdaSyncReport {
        check_only,
        agda_modules_checked: modules_checked,
        cache_hits,
        cold_checked,
        rust_targets_verified,
        rust_targets_updated,
        fuzzer: AgdaFuzzerSummary {
            positive_passed: 0,
            adversarial_rejected: 0,
            total_vectors: 0,
            elapsed_us: 0,
        },
        elapsed_ms: t0.elapsed().as_millis() as u64,
        target_sha256s,
    })
}

/// Dispatches `zero agda-sync [--check] [--manifest <agda.lock>] [--extract-manifest <file>] [--strict-dir] [--no-cache] [--jobs <N>] [--root <dir>]`.
#[must_use]
pub fn try_handle_agda_sync(args: &[String], default_root: &Path) -> Option<Result<ExitCode, String>> {
    if args.get(1).map(String::as_str) != Some("agda-sync") {
        return None;
    }
    Some(parse_and_run_agda_sync(&args[2..], default_root))
}

fn parse_and_run_agda_sync(tail: &[String], default_root: &Path) -> Result<ExitCode, String> {
    let mut check_only = false;
    let mut strict_dir = false;
    let mut root = default_root.to_path_buf();
    let mut manifest: Option<PathBuf> = None;
    let mut extract_manifest: Option<PathBuf> = None;
    let mut opts = AgdaCheckOptions::default();
    let mut i = 0usize;
    while i < tail.len() {
        match tail[i].as_str() {
            "--check" => check_only = true,
            "--strict-dir" => strict_dir = true,
            "--no-cache" => opts.use_cache = false,
            "--manifest" => {
                let v = tail.get(i + 1).ok_or("--manifest requires <agda.lock>")?;
                manifest = Some(PathBuf::from(v));
                i += 1;
            }
            "--extract-manifest" => {
                let v = tail
                    .get(i + 1)
                    .ok_or("--extract-manifest requires <file>")?;
                extract_manifest = Some(PathBuf::from(v));
                i += 1;
            }
            "--jobs" => {
                let v = tail.get(i + 1).ok_or("--jobs requires <N>")?;
                opts.jobs = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --jobs `{v}`"))?
                    .max(1);
                i += 1;
            }
            "--root" => {
                let v = tail.get(i + 1).ok_or("--root requires <dir>")?;
                root = PathBuf::from(v);
                i += 1;
            }
            other => return Err(format!("unknown flag `{other}` for agda-sync")),
        }
        i += 1;
    }
    let is_declarative = manifest.is_some() || extract_manifest.is_some();
    let rep = if is_declarative {
        run_agda_sync_manifest(
            &root,
            manifest.as_deref(),
            extract_manifest.as_deref(),
            check_only,
            strict_dir,
            &opts,
        )?
    } else {
        run_agda_sync_with_options(&root, check_only, &opts)?
    };
    let mode = if rep.check_only { "check" } else { "sync" };
    if is_declarative {
        println!(
            "AGDA_SYNC mode={mode} declarative=true modules={} cache_hits={} cold={} targets={} updated={} elapsed_ms={}",
            rep.agda_modules_checked,
            rep.cache_hits,
            rep.cold_checked,
            rep.rust_targets_verified,
            rep.rust_targets_updated,
            rep.elapsed_ms,
        );
    } else {
        println!(
            "AGDA_SYNC mode={mode} modules={} cache_hits={} cold={} targets={} updated={} fuzz_pos={}/{} fuzz_adv={}/{} fuzz_us={} elapsed_ms={}",
            rep.agda_modules_checked,
            rep.cache_hits,
            rep.cold_checked,
            rep.rust_targets_verified,
            rep.rust_targets_updated,
            rep.fuzzer.positive_passed,
            AGDA_FUZZ_POSITIVE_COUNT,
            rep.fuzzer.adversarial_rejected,
            AGDA_FUZZ_ADVERSARIAL_COUNT,
            rep.fuzzer.elapsed_us,
            rep.elapsed_ms,
        );
    }
    Ok(ExitCode::SUCCESS)
}
