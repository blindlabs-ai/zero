//! Cached batch crate-level `rustc --emit=mir` compilation and `.mir` text reuse.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

use super::parse_mir_crate_text;
use super::resolve::{
    find_manifest, parse_crate_edition, resolve_crate_collection_mir, resolve_crate_mir,
    tool_command_for_dir,
};
use crate::fe::FrontendError;
use crate::ir::Function;

static MIR_CACHE: OnceLock<Mutex<BTreeMap<String, (u64, String)>>> = OnceLock::new();

fn cache_map() -> &'static Mutex<BTreeMap<String, (u64, String)>> {
    MIR_CACHE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

#[must_use]
pub fn cached_mir_crate_count() -> usize {
    cache_map().lock().map(|g| g.len()).unwrap_or(0)
}

pub fn compile_crate_via_rustc_mir(
    crate_path: &Path,
) -> Result<Vec<(String, Function)>, FrontendError> {
    parse_mir_crate_text(&load_or_emit_crate_mir(crate_path)?)
}

pub(super) fn cached_by_fp<T: Clone>(
    cache: &OnceLock<Mutex<BTreeMap<String, (u64, T)>>>,
    path: &Path,
    compute_fp: impl FnOnce(&Path) -> u64,
    build: impl FnOnce(&Path, u64) -> Result<T, FrontendError>,
) -> Result<T, FrontendError> {
    let resolved = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let key = resolved.to_string_lossy().into_owned();
    let fp = compute_fp(&resolved);
    let map = cache.get_or_init(|| Mutex::new(BTreeMap::new()));
    if let Ok(g) = map.lock()
        && let Some((cfp, val)) = g.get(&key)
        && *cfp == fp
    {
        return Ok(val.clone());
    }
    let val = build(&resolved, fp)?;
    if let Ok(mut g) = map.lock() {
        g.insert(key, (fp, val.clone()));
    }
    Ok(val)
}

pub(super) fn load_or_emit_crate_mir(crate_path: &Path) -> Result<String, FrontendError> {
    cached_by_fp(
        &MIR_CACHE,
        crate_path,
        compute_path_fingerprint,
        emit_mir_for_path,
    )
}

fn emit_mir_for_path(path: &Path, fp: u64) -> Result<String, FrontendError> {
    if let Some(manifest) = find_manifest(path) {
        match resolve_crate_mir(&manifest, fp) {
            Ok(text) => return Ok(text),
            Err(err) if err.message.starts_with("offline_missing_dep:") => return Err(err),
            Err(_) => {}
        }
        let edition = parse_crate_edition(&manifest);
        let dir = manifest.parent().unwrap_or(path);
        for rel in ["src/lib.rs", "src/lib.rt", "src/main.rs", "src/main.rt"] {
            let p = dir.join(rel);
            if p.exists() {
                return emit_single_rs_mir(&p, &edition);
            }
        }
    }
    if path.is_dir()
        && let Some(text) = resolve_crate_collection_mir(path, fp)
    {
        return Ok(text);
    }
    let rs_path = if path.is_dir() {
        [
            "src/lib.rs",
            "src/lib.rt",
            "lib.rs",
            "lib.rt",
            "src/main.rs",
            "src/main.rt",
        ]
        .into_iter()
        .map(|r| path.join(r))
        .find(|p| p.exists())
        .unwrap_or_else(|| path.join("src/main.rs"))
    } else {
        path.to_path_buf()
    };
    if !rs_path.exists() {
        return Err(FrontendError::new(format!(
            "cannot locate Cargo.toml or .rs/.rt entry under {}",
            path.display()
        )));
    }
    emit_single_rs_mir(&rs_path, "2021")
}

fn emit_single_rs_mir(rs_path: &Path, edition: &str) -> Result<String, FrontendError> {
    let staged_path = crate::fe::rattle::stage_path_if_rattle(rs_path)?;
    let h = fnv1a_bytes(rs_path.to_string_lossy().as_bytes());
    let stem = format!("zero_fe_batch_{}_{h:016x}", std::process::id());
    let mir_path = std::env::temp_dir().join(format!("{stem}.mir"));
    let out = tool_command_for_dir(false, rs_path.parent().unwrap_or(rs_path))
        .args([
            "--crate-type",
            "lib",
            "--crate-name",
            &stem,
            "--edition",
            edition,
            "--emit=mir",
            "-C",
            "opt-level=0",
            "-A",
            "warnings",
        ])
        .arg("-o")
        .arg(&mir_path)
        .arg(&staged_path)
        .output()
        .map_err(|e| FrontendError::new(format!("spawn rustc: {e}")))?;
    if !out.status.success() {
        let _ = fs::remove_file(&mir_path);
        return Err(FrontendError::new(format!(
            "rustc --emit=mir failed: {}",
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    let mir_text = fs::read_to_string(&mir_path);
    let _ = fs::remove_file(&mir_path);
    mir_text.map_err(|e| FrontendError::new(format!("read MIR output: {e}")))
}

fn compute_path_fingerprint(path: &Path) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let m_opt = find_manifest(path);
    let root = if let Some(ref m) = m_opt {
        m.parent().unwrap_or(path)
    } else if path.is_file() {
        hash_file_meta(path, &mut h);
        return h;
    } else {
        path
    };
    let manifest = root.join("Cargo.toml");
    if manifest.exists() {
        hash_file_meta(&manifest, &mut h);
    }
    let mut stack = vec![root.join("src")];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        let mut paths: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            if p.is_dir() {
                stack.push(p);
            } else if crate::fe::rattle::is_rust_or_rattle_file(&p) {
                hash_file_meta(&p, &mut h);
            }
        }
    }
    h
}

fn hash_file_meta(path: &Path, h: &mut u64) {
    let mix = |h: &mut u64, v: u64| *h = (*h ^ v).wrapping_mul(0x0100_0000_01b3);
    mix(h, fnv1a_bytes(path.to_string_lossy().as_bytes()));
    if let Ok(meta) = fs::metadata(path) {
        mix(h, meta.len());
        if let Ok(mtime) = meta.modified()
            && let Ok(dur) = mtime.duration_since(SystemTime::UNIX_EPOCH)
        {
            mix(h, dur.as_nanos() as u64);
        }
    }
}

pub(super) fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}
