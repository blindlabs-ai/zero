//! Content-addressed SHA-256 build artifact cache for `zero build/run/test`.

use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::UNIX_EPOCH;

static RECEIPT_TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

use crate::ir::util::sha256_hex;

/// Returns `target/zero-native/<profile>/.zero_build_cache` for a build plan.
#[must_use]
pub fn cache_root_dir(target_dir: &Path, release: bool) -> PathBuf {
    let prof = if release { "release" } else { "debug" };
    target_dir
        .join("zero-native")
        .join(prof)
        .join(".zero_build_cache")
}

/// Computes SHA-256 over a single file's raw bytes.
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("read '{}': {e}", path.display()))?;
    Ok(sha256_hex(&bytes))
}

fn collect_rs_paths(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect_rs_paths(&p, out);
        } else if crate::fe::is_rust_or_rattle_file(&p) {
            out.push(p);
        }
    }
}

/// Computes a deterministic SHA-256 over `Cargo.toml`, `build.rs`, and all `src/**/*.rs`.
/// Editing any `.rs` file or manifest immediately changes this digest.
pub fn hash_crate_source_tree(
    crate_dir: &Path,
    extra_file: Option<&Path>,
) -> Result<String, String> {
    let mut files = Vec::new();
    let toml_p = crate_dir.join("Cargo.toml");
    if toml_p.is_file() {
        files.push(toml_p);
    }
    let build_p = crate_dir.join("build.rs");
    if build_p.is_file() {
        files.push(build_p);
    }
    let src_dir = crate_dir.join("src");
    if src_dir.is_dir() {
        collect_rs_paths(&src_dir, &mut files);
    } else {
        collect_rs_paths(crate_dir, &mut files);
    }
    if let Some(ex) = extra_file
        && ex.is_file()
    {
        files.push(ex.to_path_buf());
    }
    files.sort();
    files.dedup();

    let mut acc = String::with_capacity(files.len() * 96);
    for p in &files {
        let rel = p
            .strip_prefix(crate_dir)
            .unwrap_or(p.as_path())
            .to_string_lossy();
        let digest = sha256_file(p)?;
        let _ = writeln!(acc, "{rel}={digest}");
    }
    Ok(sha256_hex(acc.as_bytes()))
}

/// Deterministic SHA-256 over direct dependencies' `.rmeta` / SVH digests.
#[must_use]
pub fn compute_dep_svh_key(dep_rmetas: &[(String, String)]) -> String {
    let mut deps = dep_rmetas.to_vec();
    deps.sort();
    let mut buf = String::with_capacity(deps.len() * 80);
    for (alias, h) in &deps {
        let _ = writeln!(buf, "svh:{alias}={h}");
    }
    sha256_hex(buf.as_bytes())
}

/// Complete key material identifying one compiled crate target artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheKeyInputs {
    pub target_tag: String,
    pub source_tree_sha256: String,
    pub dep_mode: String,
    pub dep_rlib_sha256s: Vec<(String, String)>,
    pub rustc_version_hash: String,
    pub zero_version: String,
    pub opt_profile: String,
    pub fp_contract: String,
    pub features: Vec<String>,
    pub build_script_hash: String,
}

impl CacheKeyInputs {
    /// Computes the deterministic SHA-256 cache key over all inputs.
    #[must_use]
    pub fn compute_key(&self) -> String {
        let mut deps = self.dep_rlib_sha256s.clone();
        deps.sort();
        let mut feats = self.features.clone();
        feats.sort();
        feats.dedup();

        let mut buf = String::with_capacity(512);
        let _ = writeln!(buf, "tag={}", self.target_tag);
        let _ = writeln!(buf, "src={}", self.source_tree_sha256);
        let _ = writeln!(buf, "mode={}", self.dep_mode);
        for (alias, h) in &deps {
            let _ = writeln!(buf, "dep:{alias}={h}");
        }
        let _ = writeln!(buf, "rustc={}", self.rustc_version_hash);
        let _ = writeln!(buf, "zero={}", self.zero_version);
        let _ = writeln!(buf, "prof={}", self.opt_profile);
        let _ = writeln!(buf, "fp={}", self.fp_contract);
        for f in &feats {
            let _ = writeln!(buf, "feat={f}");
        }
        let _ = writeln!(buf, "bs={}", self.build_script_hash);
        sha256_hex(buf.as_bytes())
    }
}

/// Cached compiled artifact receipt stored on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedArtifact {
    pub key: String,
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub iface_sha256: String,
    pub rmeta_sha256: String,
    pub dep_svh_key: String,
    pub zero_wrapped: bool,
}

fn sanitize_name(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn receipt_path(cache_dir: &Path, crate_id: &str, target_tag: &str) -> PathBuf {
    cache_dir.join(format!(
        "{}__{}.receipt",
        sanitize_name(crate_id),
        sanitize_name(target_tag)
    ))
}

fn file_sig(path: &Path) -> Option<(u64, u128)> {
    let m = fs::metadata(path).ok()?;
    if !m.is_file() {
        return None;
    }
    let ns = m
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    Some((m.len(), ns))
}

/// Looks up a cached artifact receipt and verifies key, size, and mtime (plus SHA-256 on demand).
#[must_use]
pub fn lookup_cached(
    cache_dir: &Path,
    crate_id: &str,
    target_tag: &str,
    expected_key: &str,
) -> Option<CachedArtifact> {
    let rp = receipt_path(cache_dir, crate_id, target_tag);
    let raw = fs::read_to_string(&rp).ok()?;
    let mut key = None;
    let mut art_path = None;
    let mut art_sha = None;
    let mut iface_sha = String::new();
    let mut rmeta_sha = String::new();
    let mut dep_svh_key = String::new();
    let mut art_size = None;
    let mut art_mtime = None;
    let mut wrapped = false;
    for line in raw.lines() {
        if let Some((k, v)) = line.split_once('=') {
            match k {
                "key" => key = Some(v.to_owned()),
                "artifact_path" => art_path = Some(PathBuf::from(v)),
                "artifact_sha256" => art_sha = Some(v.to_owned()),
                "iface_sha256" => iface_sha = v.to_owned(),
                "rmeta_sha256" => rmeta_sha = v.to_owned(),
                "dep_svh_key" => dep_svh_key = v.to_owned(),
                "artifact_size" => art_size = v.parse::<u64>().ok(),
                "artifact_mtime_ns" => art_mtime = v.parse::<u128>().ok(),
                "zero_wrapped" => wrapped = v == "true",
                _ => {}
            }
        }
    }
    let k = key?;
    if k != expected_key {
        return None;
    }
    let path = art_path?;
    let expected_sha = art_sha?;
    let (sz, mt) = file_sig(&path)?;
    if art_size != Some(sz) || art_mtime != Some(mt) {
        return None;
    }
    if std::env::var("ZERO_BUILD_VERIFY_SHA").as_deref() == Ok("1") {
        let actual_sha = sha256_file(&path).ok()?;
        if actual_sha != expected_sha {
            return None;
        }
    }
    if rmeta_sha.is_empty() {
        rmeta_sha = expected_sha.clone();
    }
    Some(CachedArtifact {
        key: k,
        artifact_path: path,
        artifact_sha256: expected_sha,
        iface_sha256: iface_sha,
        rmeta_sha256: rmeta_sha,
        dep_svh_key,
        zero_wrapped: wrapped,
    })
}

/// Persists a compiled artifact receipt under `cache_dir`.
pub fn store_cached(
    cache_dir: &Path,
    crate_id: &str,
    target_tag: &str,
    entry: &CachedArtifact,
) -> Result<(), String> {
    let mut db = fs::DirBuilder::new();
    db.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        db.mode(0o700);
    }
    db.create(cache_dir).map_err(|e| format!("mkdir cache dir: {e}"))?;
    let (sz, mt) = file_sig(&entry.artifact_path).unwrap_or((0, 0));
    let rp = receipt_path(cache_dir, crate_id, target_tag);
    let body = format!(
        "key={}\nartifact_path={}\nartifact_sha256={}\niface_sha256={}\nrmeta_sha256={}\ndep_svh_key={}\nartifact_size={sz}\nartifact_mtime_ns={mt}\nzero_wrapped={}\n",
        entry.key,
        entry.artifact_path.display(),
        entry.artifact_sha256,
        entry.iface_sha256,
        entry.rmeta_sha256,
        entry.dep_svh_key,
        entry.zero_wrapped
    );
    let pid = std::process::id();
    let seq = RECEIPT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = rp.with_extension(format!("receipt.tmp.{pid}.{seq}"));
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(&tmp)
        .map_err(|e| format!("create cache receipt temp: {e}"))?;
    if let Err(e) = file.write_all(body.as_bytes()) {
        drop(file);
        let _ = fs::remove_file(&tmp);
        return Err(format!("write cache receipt: {e}"));
    }
    drop(file);
    if let Err(e) = fs::rename(&tmp, &rp) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("commit cache receipt: {e}"));
    }
    Ok(())
}

/// Cached `build.rs` directives stored under `cache_dir`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BuildScriptDirectives {
    pub cfgs: Vec<String>,
    pub link_libs: Vec<String>,
    pub link_search: Vec<String>,
    pub envs: Vec<(String, String)>,
    pub metadata: Vec<(String, String)>,
    pub out_dir: PathBuf,
    pub digest: String,
}

impl BuildScriptDirectives {
    /// Computes a deterministic digest over all captured `build.rs` directives.
    pub fn recompute_digest(&mut self) {
        let mut s = String::new();
        let _ = writeln!(s, "out={}", self.out_dir.display());
        for c in &self.cfgs {
            let _ = writeln!(s, "cfg={c}");
        }
        for l in &self.link_libs {
            let _ = writeln!(s, "lib={l}");
        }
        for p in &self.link_search {
            let _ = writeln!(s, "search={p}");
        }
        for (k, v) in &self.envs {
            let _ = writeln!(s, "env:{k}={v}");
        }
        for (k, v) in &self.metadata {
            let _ = writeln!(s, "meta:{k}={v}");
        }
        self.digest = sha256_hex(s.as_bytes());
    }
}

fn build_script_receipt_path(cache_dir: &Path, crate_id: &str) -> PathBuf {
    cache_dir.join(format!("{}__build_script.bs", sanitize_name(crate_id)))
}

/// Looks up cached `build.rs` directives when `build_key` matches.
#[must_use]
pub fn lookup_build_script_cache(
    cache_dir: &Path,
    crate_id: &str,
    build_key: &str,
) -> Option<BuildScriptDirectives> {
    let rp = build_script_receipt_path(cache_dir, crate_id);
    let raw = fs::read_to_string(&rp).ok()?;
    let mut lines = raw.lines();
    let first = lines.next()?;
    let saved_key = first.strip_prefix("key=")?;
    if saved_key != build_key {
        return None;
    }
    let mut out = BuildScriptDirectives::default();
    for line in lines {
        if let Some(v) = line.strip_prefix("out=") {
            out.out_dir = PathBuf::from(v);
        } else if let Some(v) = line.strip_prefix("cfg=") {
            out.cfgs.push(v.to_owned());
        } else if let Some(v) = line.strip_prefix("lib=") {
            out.link_libs.push(v.to_owned());
        } else if let Some(v) = line.strip_prefix("search=") {
            out.link_search.push(v.to_owned());
        } else if let Some(v) = line.strip_prefix("env=")
            && let Some((ek, ev)) = v.split_once('\t')
        {
            out.envs.push((ek.to_owned(), ev.to_owned()));
        } else if let Some(v) = line.strip_prefix("meta=")
            && let Some((mk, mv)) = v.split_once('\t')
        {
            out.metadata.push((mk.to_owned(), mv.to_owned()));
        }
    }
    if !out.out_dir.is_dir() {
        return None;
    }
    out.recompute_digest();
    Some(out)
}

/// Persists captured `build.rs` directives under `cache_dir`.
pub fn store_build_script_cache(
    cache_dir: &Path,
    crate_id: &str,
    build_key: &str,
    dir: &BuildScriptDirectives,
) -> Result<(), String> {
    fs::create_dir_all(cache_dir).map_err(|e| format!("mkdir cache dir: {e}"))?;
    let rp = build_script_receipt_path(cache_dir, crate_id);
    let mut body = format!("key={build_key}\nout={}\n", dir.out_dir.display());
    for c in &dir.cfgs {
        let _ = writeln!(body, "cfg={c}");
    }
    for l in &dir.link_libs {
        let _ = writeln!(body, "lib={l}");
    }
    for p in &dir.link_search {
        let _ = writeln!(body, "search={p}");
    }
    for (k, v) in &dir.envs {
        let _ = writeln!(body, "env={k}\t{v}");
    }
    for (k, v) in &dir.metadata {
        let _ = writeln!(body, "meta={k}\t{v}");
    }
    let tmp = rp.with_extension("bs.tmp");
    fs::write(&tmp, body).map_err(|e| format!("write bs cache: {e}"))?;
    fs::rename(&tmp, &rp).map_err(|e| format!("commit bs cache: {e}"))?;
    Ok(())
}
