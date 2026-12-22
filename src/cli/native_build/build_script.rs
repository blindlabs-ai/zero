//! Direct `rustc` discovery and `build.rs` compilation/directive capture.

use std::env;
use std::fs;
use std::io::Write as _;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::UNIX_EPOCH;

static NAMED_CACHE_TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

use crate::ir::util::sha256_hex;

use super::cache::{
    BuildScriptDirectives, lookup_build_script_cache, sha256_file, store_build_script_cache,
};
use super::cfg_eval::HostCfg;
use super::compile::DepExtern;
use super::plan::{BuildPlanNode, ProfileSettings};

/// Toolchain binary and metadata resolved without invoking `cargo`.
#[derive(Clone, Debug)]
pub struct RustcToolchain {
    pub rustc_bin: PathBuf,
    pub version_text: String,
    pub version_hash: String,
    pub host_triple: String,
    pub host_cfg: HostCfg,
}

fn is_executable_file(p: &Path) -> bool {
    fs::metadata(p)
        .map(|m| m.is_file() && (m.permissions().mode() & 0o111) != 0)
        .unwrap_or(false)
}

/// Locates `rustc` from `RUSTC`, `PATH`, or `rustup which rustc` without touching `cargo`.
pub fn resolve_rustc_toolchain(cache_dir: Option<&Path>) -> Result<RustcToolchain, String> {
    let rustc_bin = if let Some(v) = env::var_os("RUSTC").filter(|s| !s.is_empty()) {
        PathBuf::from(v)
    } else if let Some(path_os) = env::var_os("PATH")
        && let Some(found) = env::split_paths(&path_os)
            .map(|d| d.join("rustc"))
            .find(|p| is_executable_file(p))
    {
        found
    } else {
        let out = Command::new("rustup")
            .args(["which", "rustc"])
            .env("RUSTUP_AUTO_INSTALL", "0")
            .output()
            .map_err(|e| format!("failed to locate rustc on PATH or via rustup: {e}"))?;
        if !out.status.success() {
            return Err("rustc not found in PATH and `rustup which rustc` failed".to_owned());
        }
        PathBuf::from(String::from_utf8_lossy(&out.stdout).trim())
    };

    let canon = fs::canonicalize(&rustc_bin).unwrap_or_else(|_| rustc_bin.clone());
    let bin_sig = fs::metadata(&canon)
        .ok()
        .map(|m| {
            let ns = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            format!("{}:{}:{ns}", canon.display(), m.len())
        })
        .unwrap_or_default();

    let global_vv_dir = env::var_os("XDG_CACHE_HOME")
        .map(|d| PathBuf::from(d).join("zero"))
        .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache").join("zero")));
    let version_text = if !bin_sig.is_empty()
        && let Some(cached_vv) = cache_dir
            .and_then(|cd| read_vv_cache(cd, &bin_sig))
            .or_else(|| global_vv_dir.as_deref().and_then(|gd| read_vv_cache(gd, &bin_sig)))
    {
        cached_vv
    } else {
        let vv = Command::new(&rustc_bin)
            .arg("-vV")
            .output()
            .map_err(|e| format!("spawn `{}` -vV: {e}", rustc_bin.display()))?;
        if !vv.status.success() {
            return Err(format!(
                "`{}` -vV failed: {}",
                rustc_bin.display(),
                String::from_utf8_lossy(&vv.stderr)
            ));
        }
        let txt = String::from_utf8_lossy(&vv.stdout).trim().to_owned();
        if !bin_sig.is_empty() {
            if let Some(cd) = cache_dir {
                let _ = write_vv_cache(cd, &bin_sig, &txt);
            }
            if let Some(gd) = global_vv_dir.as_deref() {
                let _ = write_vv_cache(gd, &bin_sig, &txt);
            }
        }
        txt
    };
    let version_hash = sha256_hex(version_text.as_bytes());
    let host_triple = version_text
        .lines()
        .find_map(|l| l.strip_prefix("host:").map(|r| r.trim().to_owned()))
        .unwrap_or_else(|| "x86_64-unknown-linux-gnu".to_owned());
    let cfg_text = if !bin_sig.is_empty()
        && let Some(cached_cfg) = cache_dir
            .and_then(|cd| read_named_cache(cd, ".rustc_cfg.cache", &bin_sig))
            .or_else(|| {
                global_vv_dir
                    .as_deref()
                    .and_then(|gd| read_named_cache(gd, ".rustc_cfg.cache", &bin_sig))
            })
    {
        cached_cfg
    } else {
        let cfg_out = Command::new(&rustc_bin)
            .args(["--print", "cfg"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default();
        if !bin_sig.is_empty() && !cfg_out.is_empty() {
            if let Some(cd) = cache_dir {
                let _ = write_named_cache(cd, ".rustc_cfg.cache", &bin_sig, &cfg_out);
            }
            if let Some(gd) = global_vv_dir.as_deref() {
                let _ = write_named_cache(gd, ".rustc_cfg.cache", &bin_sig, &cfg_out);
            }
        }
        cfg_out
    };
    let host_cfg = if cfg_text.trim().is_empty() {
        HostCfg::from_triple_fallback(&host_triple)
    } else {
        HostCfg::from_rustc_cfg_text(&cfg_text, &host_triple)
    };
    Ok(RustcToolchain {
        rustc_bin,
        version_text,
        version_hash,
        host_triple,
        host_cfg,
    })
}

fn read_named_cache(cache_dir: &Path, file: &str, bin_ver: &str) -> Option<String> {
    let raw = fs::read_to_string(cache_dir.join(file)).ok()?;
    let (cached_ver, rest) = raw.split_once("\n---\n")?;
    (cached_ver == bin_ver).then(|| rest.to_owned())
}

fn write_named_cache(cache_dir: &Path, file: &str, bin_sig: &str, body: &str) -> Result<(), String> {
    fs::create_dir_all(cache_dir).map_err(|e| format!("mkdir cache: {e}"))?;
    let dst = cache_dir.join(file);
    let pid = std::process::id();
    let seq = NAMED_CACHE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = cache_dir.join(format!("{file}.tmp.{pid}.{seq}"));
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut out = opts
        .open(&tmp)
        .map_err(|e| format!("create {file} temp: {e}"))?;
    let payload = format!("{bin_sig}\n---\n{body}");
    if let Err(e) = out.write_all(payload.as_bytes()) {
        drop(out);
        let _ = fs::remove_file(&tmp);
        return Err(format!("write {file}: {e}"));
    }
    drop(out);
    if let Err(e) = fs::rename(&tmp, &dst) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("commit {file}: {e}"));
    }
    Ok(())
}

fn read_vv_cache(cache_dir: &Path, bin_sig: &str) -> Option<String> {
    read_named_cache(cache_dir, ".rustc_vv.cache", bin_sig)
}

fn write_vv_cache(cache_dir: &Path, bin_sig: &str, vv: &str) -> Result<(), String> {
    write_named_cache(cache_dir, ".rustc_vv.cache", bin_sig, vv)
}

pub(super) fn opt_profile_tag(release: bool, prof: &ProfileSettings) -> String {
    if release {
        let ol = prof.opt_level.as_deref().unwrap_or("3");
        let ov = prof.overflow_checks.unwrap_or(false);
        format!("release:opt={ol}:ovf={ov}")
    } else {
        let ol = prof.opt_level.as_deref().unwrap_or("0");
        let ov = prof.overflow_checks.unwrap_or(true);
        format!("debug:opt={ol}:ovf={ov}")
    }
}

pub(super) fn crate_pkg_envs(
    node: &BuildPlanNode,
    tc: &RustcToolchain,
    release: bool,
    dirs: Option<&BuildScriptDirectives>,
) -> Vec<(String, String)> {
    let mut envs = vec![
        ("CARGO_PKG_NAME".to_owned(), node.name.clone()),
        ("CARGO_PKG_VERSION".to_owned(), node.version.clone()),
        ("CARGO_CRATE_NAME".to_owned(), node.name.replace('-', "_")),
        (
            "CARGO_MANIFEST_DIR".to_owned(),
            node.crate_dir.to_string_lossy().into_owned(),
        ),
        (
            "CARGO_MANIFEST_PATH".to_owned(),
            node.crate_dir
                .join("Cargo.toml")
                .to_string_lossy()
                .into_owned(),
        ),
        ("HOST".to_owned(), tc.host_triple.clone()),
        ("TARGET".to_owned(), tc.host_triple.clone()),
        (
            "PROFILE".to_owned(),
            if release { "release" } else { "debug" }.to_owned(),
        ),
        (
            "RUSTC".to_owned(),
            tc.rustc_bin.to_string_lossy().into_owned(),
        ),
    ];
    let (ver_main, ver_pre) = node
        .version
        .split_once('-')
        .map_or((node.version.as_str(), ""), |(a, b)| (a, b));
    let mut vp = ver_main.split('.');
    envs.push((
        "CARGO_PKG_VERSION_MAJOR".to_owned(),
        vp.next().unwrap_or("0").to_owned(),
    ));
    envs.push((
        "CARGO_PKG_VERSION_MINOR".to_owned(),
        vp.next().unwrap_or("0").to_owned(),
    ));
    envs.push((
        "CARGO_PKG_VERSION_PATCH".to_owned(),
        vp.next().unwrap_or("0").to_owned(),
    ));
    envs.push(("CARGO_PKG_VERSION_PRE".to_owned(), ver_pre.to_owned()));
    for k in [
        "CARGO_PKG_AUTHORS",
        "CARGO_PKG_DESCRIPTION",
        "CARGO_PKG_HOMEPAGE",
        "CARGO_PKG_REPOSITORY",
        "CARGO_PKG_LICENSE",
    ] {
        envs.push((k.to_owned(), String::new()));
    }
    envs.extend(tc.host_cfg.to_cargo_cfg_envs());
    for f in &node.active_features {
        let key = format!("CARGO_FEATURE_{}", f.to_ascii_uppercase().replace('-', "_"));
        envs.push((key, "1".to_owned()));
    }
    if let Some(links) = &node.links {
        envs.push(("CARGO_MANIFEST_LINKS".to_owned(), links.clone()));
    }
    if let Some(d) = dirs {
        if !d.out_dir.as_os_str().is_empty() {
            envs.push((
                "OUT_DIR".to_owned(),
                d.out_dir.to_string_lossy().into_owned(),
            ));
        }
        for (k, v) in &d.envs {
            envs.push((k.clone(), v.clone()));
        }
    }
    envs
}

/// Compiles and executes `build.rs` when present (with cache reuse), capturing directives.
pub(super) fn ensure_build_script(
    node: &BuildPlanNode,
    build_deps: &[DepExtern],
    dep_link_envs: &[(String, String)],
    deps_dir: &Path,
    tc: &RustcToolchain,
    profile_dir: &Path,
    cache_dir: &Path,
    release: bool,
    prof_tag: &str,
) -> Result<BuildScriptDirectives, String> {
    let Some(bs_path) = &node.build_script else {
        return Ok(BuildScriptDirectives::default());
    };
    let bs_sha = sha256_file(bs_path)?;
    let bdep_sig: String = build_deps
        .iter()
        .map(|d| format!("{}={}", d.alias, d.cache_key))
        .collect::<Vec<_>>()
        .join(",");
    let dep_env_sig: String = dep_link_envs
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(";");
    let bs_key = sha256_hex(
        format!(
            "{bs_sha}:{}:{prof_tag}:{}:{bdep_sig}:{dep_env_sig}",
            tc.version_hash,
            node.active_features.join(",")
        )
        .as_bytes(),
    );
    if let Some(hit) = lookup_build_script_cache(cache_dir, &node.id, &bs_key) {
        return Ok(hit);
    }

    let safe_id = node.id.replace('@', "_").replace('-', "_");
    let build_root = profile_dir.join("build").join(&safe_id);
    let out_dir = build_root.join("out");
    fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir OUT_DIR: {e}"))?;
    let bs_bin = build_root.join("build_script_build");

    let pkg_envs = crate_pkg_envs(node, tc, release, None);
    let mut comp_cmd = Command::new(&tc.rustc_bin);
    comp_cmd.envs(pkg_envs.iter().cloned());
    comp_cmd.args([
        "--crate-name",
        "build_script_build",
        "--crate-type",
        "bin",
        "--edition",
        &node.edition,
        "--cap-lints",
        "allow",
        "-L",
    ]);
    comp_cmd.arg(format!("dependency={}", deps_dir.display()));
    for bd in build_deps {
        comp_cmd.args(["--extern", &format!("{}={}", bd.alias, bd.link_path.display())]);
    }
    for f in &node.active_features {
        comp_cmd.args(["--cfg", &format!("feature=\"{f}\"")]);
    }
    comp_cmd.arg("-o").arg(&bs_bin).arg(bs_path);
    let comp = comp_cmd
        .output()
        .map_err(|e| format!("compile build.rs for {}: {e}", node.id))?;
    if !comp.status.success() {
        return Err(format!(
            "build.rs compile failed for {}:\n{}",
            node.id,
            String::from_utf8_lossy(&comp.stderr)
        ));
    }

    let mut envs = pkg_envs;
    envs.push(("OUT_DIR".to_owned(), out_dir.to_string_lossy().into_owned()));
    envs.push((
        "OPT_LEVEL".to_owned(),
        if release { "3" } else { "0" }.to_owned(),
    ));
    envs.extend(dep_link_envs.iter().cloned());
    let run = Command::new(&bs_bin)
        .current_dir(&node.crate_dir)
        .envs(envs)
        .output()
        .map_err(|e| format!("run build.rs for {}: {e}", node.id))?;
    if !run.status.success() {
        return Err(format!(
            "build.rs execution failed for {}:\n{}",
            node.id,
            String::from_utf8_lossy(&run.stderr)
        ));
    }

    let mut dirs = BuildScriptDirectives {
        out_dir,
        ..BuildScriptDirectives::default()
    };
    for line in String::from_utf8_lossy(&run.stdout).lines() {
        let (is_modern, cmd) = if let Some(v) = line.strip_prefix("cargo::") {
            (true, v)
        } else if let Some(v) = line.strip_prefix("cargo:") {
            (false, v)
        } else {
            continue;
        };
        if let Some(v) = cmd.strip_prefix("rustc-cfg=") {
            dirs.cfgs.push(v.trim().to_owned());
        } else if let Some(v) = cmd.strip_prefix("rustc-link-lib=") {
            dirs.link_libs.push(v.trim().to_owned());
        } else if let Some(v) = cmd.strip_prefix("rustc-link-search=") {
            dirs.link_search.push(v.trim().to_owned());
        } else if let Some(v) = cmd.strip_prefix("rustc-env=")
            && let Some((ek, ev)) = v.split_once('=')
        {
            dirs.envs.push((ek.trim().to_owned(), ev.trim().to_owned()));
        } else if is_modern
            && let Some(v) = cmd.strip_prefix("metadata=")
            && let Some((mk, mv)) = v.split_once('=')
        {
            dirs.metadata.push((mk.trim().to_owned(), mv.trim().to_owned()));
        } else if !is_modern
            && let Some((mk, mv)) = cmd.split_once('=')
        {
            let k = mk.trim();
            let reserved = k.starts_with("rustc-")
                || k.starts_with("rerun-if-")
                || k == "warning"
                || k == "error";
            if !reserved && !k.is_empty() {
                dirs.metadata.push((k.to_owned(), mv.trim().to_owned()));
            }
        }
    }
    dirs.recompute_digest();
    store_build_script_cache(cache_dir, &node.id, &bs_key, &dirs)?;
    Ok(dirs)
}
