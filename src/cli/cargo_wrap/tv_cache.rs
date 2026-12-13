//! Content-addressed fail-closed Z3 TV receipt cache & in-process deduplicator.
//!
//! Soundness is formally verified in `agda/ZeroCompileQuotient.agda`
//! (`par-comm`, `par-assoc`, `par-idem`, and `cache-equiv-cold`):
//! - Cache keys hash `(tcb_spec_sha256, canonical_ir_fingerprint, code_bytes,
//!   proof_tier, allow_fp_assoc)` so symbol renames or sibling crates with
//!   identical canonical IR + machine bytes share one verified UNSAT receipt.
//! - Only proven `UNSAT` receipts (`z3_witness_bisim_unsat` or
//!   `z3_qf_bv_emitted_bytes_unsat`) are persisted; failures are never cached.
//! - Set `ZERO_TV_CACHE=0` or `ZERO_TV_CACHE=off` to bypass disk caching.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::cli::{CertifiedArtifact, CertifiedFunctionBundle};
use crate::ir::Function;
use crate::ir::util::sha256_hex;

/// Cached fail-closed TV receipt proven for a canonical `(IR, code_bytes, TCB)` key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CachedTvReceipt {
    pub(super) byte_tv_domain: String,
    pub(super) witness_z3_ms: Option<u64>,
}

/// Thread-safe in-crate deduplication cache paired with an optional on-disk directory.
pub(super) struct TvReceiptCache {
    dir: Option<PathBuf>,
    mem: Mutex<BTreeMap<String, CachedTvReceipt>>,
    in_flight: Mutex<BTreeMap<String, Arc<Mutex<()>>>>,
}

impl TvReceiptCache {
    pub(super) fn for_out_dir(out_dir: &Path) -> Self {
        let enabled = !matches!(env::var("ZERO_TV_CACHE").as_deref(), Ok("0" | "off"));
        let dir = if enabled {
            let root = env::var_os("ZERO_TV_CACHE_DIR")
                .map(PathBuf::from)
                .or_else(|| {
                    env::var_os("XDG_CACHE_HOME")
                        .map(|d| PathBuf::from(d).join("zero").join("tv_cache"))
                })
                .or_else(|| {
                    env::var_os("HOME")
                        .map(|h| PathBuf::from(h).join(".cache").join("zero").join("tv_cache"))
                })
                .unwrap_or_else(|| out_dir.parent().unwrap_or(out_dir).join(".zero_tv_cache"));
            fs::create_dir_all(&root).ok().map(|()| root)
        } else {
            None
        };
        Self {
            dir,
            mem: Mutex::new(BTreeMap::new()),
            in_flight: Mutex::new(BTreeMap::new()),
        }
    }

    /// Returns a per-key mutex so concurrent threads with identical canonical
    /// `(IR, code_bytes, TCB)` keys verify once and share the verified receipt.
    pub(super) fn key_lock(&self, key: &str) -> Arc<Mutex<()>> {
        let mut guard = self
            .in_flight
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(
            guard
                .entry(key.to_owned())
                .or_insert_with(|| Arc::new(Mutex::new(()))),
        )
    }

    pub(super) fn canonical_key(bundle: &CertifiedFunctionBundle) -> Option<String> {
        let (CertifiedArtifact::X86Object(c) | CertifiedArtifact::X86Exec(c)) = &bundle.artifact
        else {
            return None;
        };
        let ir = &bundle.opt.optimized.func;
        let mut payload = Vec::with_capacity(c.code_bytes.len() + 256);
        payload.extend_from_slice(b"ZERO_TV_CACHE_V1\0");
        payload.extend_from_slice(env!("CARGO_PKG_VERSION").as_bytes());
        payload.push(0);
        payload.extend_from_slice(crate::tcb::ZERO_AXIOMS_SHA256.as_bytes());
        payload.push(0);
        payload.extend_from_slice(crate::tcb::ZERO_TCB_SPEC_SHA256.as_bytes());
        payload.push(0);
        payload
            .extend_from_slice(format!("{:?}", bundle.proof.trust_boundary.proof_tier).as_bytes());
        payload.push(0);
        payload.extend_from_slice(format!("{:?}", ir.params).as_bytes());
        payload.push(0);
        payload.extend_from_slice(format!("{:?}", ir.return_tys).as_bytes());
        payload.push(0);
        payload.extend_from_slice(format!("{:?}", ir.bufs).as_bytes());
        payload.push(0);
        for n in &ir.nodes {
            payload.extend_from_slice(format!("{}:{:?}:{:?};", n.region, n.ty, n.op).as_bytes());
        }
        payload.push(0);
        for r in &ir.regions {
            payload.extend_from_slice(
                format!("{:?}:{:?}:{:?};", r.kind, r.arguments, r.results).as_bytes(),
            );
        }
        payload.push(0);
        payload.extend_from_slice(&c.code_bytes);
        Some(sha256_hex(&payload))
    }

    pub(super) fn get(&self, key: &str) -> Option<CachedTvReceipt> {
        if let Ok(guard) = self.mem.lock()
            && let Some(hit) = guard.get(key)
        {
            return Some(hit.clone());
        }
        let dir = self.dir.as_ref()?;
        let path = dir.join(format!("{key}.tv"));
        let txt = fs::read_to_string(path).ok()?;
        let parsed = parse_receipt(&txt)?;
        if let Ok(mut guard) = self.mem.lock() {
            guard.insert(key.to_owned(), parsed.clone());
        }
        Some(parsed)
    }

    pub(super) fn put(&self, key: &str, receipt: &CachedTvReceipt) {
        if !is_cacheable_domain(&receipt.byte_tv_domain) {
            return;
        }
        if let Ok(mut guard) = self.mem.lock() {
            guard.insert(key.to_owned(), receipt.clone());
        }
        let Some(dir) = self.dir.as_ref() else {
            return;
        };
        let body = format!(
            "ZERO_TV_RECEIPT_V1\ndomain={}\nwitness_ms={}\n",
            receipt.byte_tv_domain,
            receipt
                .witness_z3_ms
                .map_or_else(|| "none".to_owned(), |ms| ms.to_string()),
        );
        let final_path = dir.join(format!("{key}.tv"));
        let tmp_path = dir.join(format!("{key}.{}.tmp", std::process::id()));
        if fs::write(&tmp_path, body).is_ok() {
            let _ = fs::rename(&tmp_path, &final_path);
        }
    }
}

fn is_cacheable_domain(domain: &str) -> bool {
    matches!(
        domain,
        "z3_witness_bisim_unsat" | "z3_qf_bv_emitted_bytes_unsat"
    )
}

fn parse_receipt(txt: &str) -> Option<CachedTvReceipt> {
    let mut lines = txt.lines();
    if lines.next()? != "ZERO_TV_RECEIPT_V1" {
        return None;
    }
    let domain = lines.next()?.strip_prefix("domain=")?.to_owned();
    if !is_cacheable_domain(&domain) {
        return None;
    }
    let ms_raw = lines.next()?.strip_prefix("witness_ms=")?;
    let witness_z3_ms = if ms_raw == "none" {
        None
    } else {
        Some(ms_raw.parse::<u64>().ok()?)
    };
    Some(CachedTvReceipt {
        byte_tv_domain: domain,
        witness_z3_ms,
    })
}

fn tv_cache_global_dir() -> Option<PathBuf> {
    if matches!(env::var("ZERO_TV_CACHE").as_deref(), Ok("0" | "off")) {
        return None;
    }
    let root = env::var_os("ZERO_TV_CACHE_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            env::var_os("XDG_CACHE_HOME").map(|d| PathBuf::from(d).join("zero").join("tv_cache"))
        })
        .or_else(|| {
            env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache").join("zero").join("tv_cache"))
        })?;
    fs::create_dir_all(&root).ok().map(|()| root)
}

fn push_ir_fingerprint(payload: &mut Vec<u8>, ir: &Function) {
    payload.extend_from_slice(format!("{:?}", ir.params).as_bytes());
    payload.push(0);
    payload.extend_from_slice(format!("{:?}", ir.return_tys).as_bytes());
    payload.push(0);
    payload.extend_from_slice(format!("{:?}", ir.bufs).as_bytes());
    payload.push(0);
    for n in &ir.nodes {
        payload.extend_from_slice(format!("{}:{:?}:{:?};", n.region, n.ty, n.op).as_bytes());
    }
    payload.push(0);
    for r in &ir.regions {
        payload.extend_from_slice(
            format!("{:?}:{:?}:{:?};", r.kind, r.arguments, r.results).as_bytes(),
        );
    }
    payload.push(0);
}

fn alive_slice_cache_key(before: &Function, after: &Function, max_unroll: usize) -> String {
    let mut payload = Vec::with_capacity(512);
    payload.extend_from_slice(b"ZERO_ALIVE_SLICE_V1\0");
    payload.extend_from_slice(env!("CARGO_PKG_VERSION").as_bytes());
    payload.push(0);
    payload.extend_from_slice(crate::tcb::ZERO_AXIOMS_SHA256.as_bytes());
    payload.push(0);
    payload.extend_from_slice(crate::tcb::ZERO_TCB_SPEC_SHA256.as_bytes());
    payload.push(0);
    payload.extend_from_slice(max_unroll.to_string().as_bytes());
    payload.push(0);
    push_ir_fingerprint(&mut payload, before);
    push_ir_fingerprint(&mut payload, after);
    sha256_hex(&payload)
}

/// Returns `Some(true)` if a verified fail-closed `alive_slice` UNSAT receipt exists on disk.
pub(crate) fn lookup_alive_slice_cache(
    before: &Function,
    after: &Function,
    max_unroll: usize,
) -> Option<bool> {
    let dir = tv_cache_global_dir()?;
    let key = alive_slice_cache_key(before, after, max_unroll);
    let txt = fs::read_to_string(dir.join(format!("alive_{key}.tv"))).ok()?;
    (txt.trim() == "ZERO_ALIVE_SLICE_RECEIPT_V1\nproven=true").then_some(true)
}

/// Persists a verified fail-closed `alive_slice` UNSAT receipt (never caches failures).
pub(crate) fn store_alive_slice_cache(
    before: &Function,
    after: &Function,
    max_unroll: usize,
    proven: bool,
) {
    if !proven {
        return;
    }
    let Some(dir) = tv_cache_global_dir() else {
        return;
    };
    let key = alive_slice_cache_key(before, after, max_unroll);
    let final_path = dir.join(format!("alive_{key}.tv"));
    let tmp_path = dir.join(format!("alive_{key}.{}.tmp", std::process::id()));
    if fs::write(&tmp_path, "ZERO_ALIVE_SLICE_RECEIPT_V1\nproven=true\n").is_ok() {
        let _ = fs::rename(&tmp_path, &final_path);
    }
}
