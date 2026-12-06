//! Offline `build.rs` compilation and `cargo:rustc-cfg` / `cargo:rustc-env` execution.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

use super::apply_pkg_env;
use super::manifest::ManifestInfo;
use crate::fe::FrontendError;

#[derive(Clone, Debug, Default)]
pub(super) struct BuildScriptOutput {
    pub(super) out_dir: PathBuf,
    pub(super) cfgs: Vec<String>,
    pub(super) envs: Vec<(String, String)>,
    pub(super) link_paths: Vec<PathBuf>,
}

struct HostRustcEnv {
    host_triple: String,
    cfg_vars: BTreeMap<String, String>,
}

pub(super) struct HostToolchain {
    pub(super) rustc_bin: String,
    pub(super) cargo_bin: String,
    pub(super) active_toolchain: Option<String>,
}

static HOST_RUSTC_ENV: OnceLock<HostRustcEnv> = OnceLock::new();
static HOST_TOOLCHAIN: OnceLock<HostToolchain> = OnceLock::new();
static TOOLCHAIN_FALLBACK_CACHE: OnceLock<Mutex<BTreeMap<PathBuf, bool>>> = OnceLock::new();

pub(super) fn host_toolchain() -> &'static HostToolchain {
    HOST_TOOLCHAIN.get_or_init(|| {
        let tmp = std::env::temp_dir();
        let query = |args: &[&str]| -> Option<String> {
            let out = Command::new("rustup")
                .current_dir(&tmp)
                .env_remove("RUSTUP_TOOLCHAIN")
                .args(args)
                .output()
                .ok()?;
            out.status
                .success()
                .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
                .filter(|s| !s.is_empty())
        };
        let active_toolchain = query(&["show", "active-toolchain"])
            .and_then(|s| s.split_whitespace().next().map(str::to_owned));
        let rustc_bin = query(&["which", "rustc"]).unwrap_or_else(|| "rustc".to_owned());
        let cargo_bin = query(&["which", "cargo"]).unwrap_or_else(|| "cargo".to_owned());
        HostToolchain {
            rustc_bin,
            cargo_bin,
            active_toolchain,
        }
    })
}

fn needs_host_toolchain_fallback(dir: &Path) -> bool {
    let key = dir.to_path_buf();
    let cache = TOOLCHAIN_FALLBACK_CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    if let Ok(g) = cache.lock()
        && let Some(&cached) = g.get(&key)
    {
        return cached;
    }
    let fallback = Command::new("rustup")
        .current_dir(dir)
        .env_remove("RUSTUP_TOOLCHAIN")
        .env("RUSTUP_AUTO_INSTALL", "0")
        .args(["which", "rustc"])
        .output()
        .is_ok_and(|o| !o.status.success());
    if let Ok(mut g) = cache.lock() {
        g.insert(key, fallback);
    }
    fallback
}

pub(super) fn apply_toolchain_for_dir(cmd: &mut Command, dir: &Path, pass_rustc_env: bool) {
    cmd.env("RUSTUP_AUTO_INSTALL", "0");
    if needs_host_toolchain_fallback(dir) {
        let tc = host_toolchain();
        if let Some(ref active) = tc.active_toolchain {
            cmd.env("RUSTUP_TOOLCHAIN", active);
        } else {
            cmd.env_remove("RUSTUP_TOOLCHAIN");
        }
        if pass_rustc_env {
            cmd.env("RUSTC", &tc.rustc_bin);
        }
    } else {
        cmd.env_remove("RUSTUP_TOOLCHAIN");
        if pass_rustc_env {
            cmd.env("RUSTC", "rustc");
        }
    }
}

pub(in super::super) fn tool_command_for_dir(is_cargo: bool, dir: &Path) -> Command {
    let bin = match (is_cargo, needs_host_toolchain_fallback(dir)) {
        (true, true) => host_toolchain().cargo_bin.as_str(),
        (false, true) => host_toolchain().rustc_bin.as_str(),
        (true, false) => "cargo",
        (false, false) => "rustc",
    };
    let mut cmd = Command::new(bin);
    if is_cargo {
        cmd.current_dir(dir);
    }
    apply_toolchain_for_dir(&mut cmd, dir, is_cargo);
    cmd
}

fn clean_rustc(arg: &str) -> Option<String> {
    let out = tool_command_for_dir(false, &std::env::temp_dir())
        .arg(arg)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

fn host_rustc_env() -> &'static HostRustcEnv {
    HOST_RUSTC_ENV.get_or_init(|| {
        let mut host_triple = if cfg!(target_arch = "x86_64") && cfg!(target_os = "linux") {
            "x86_64-unknown-linux-gnu".to_owned()
        } else if cfg!(target_arch = "aarch64") && cfg!(target_os = "linux") {
            "aarch64-unknown-linux-gnu".to_owned()
        } else {
            "unknown-unknown-unknown".to_owned()
        };
        if let Some(vv) = clean_rustc("-vV") {
            for h in vv
                .lines()
                .filter_map(|l| l.strip_prefix("host:"))
                .map(str::trim)
            {
                if !h.is_empty() {
                    host_triple = h.to_owned();
                }
            }
        }
        let mut cfg_map: BTreeMap<String, Vec<String>> = BTreeMap::new();
        if let Some(cfgs) = clean_rustc("--print=cfg") {
            for t in cfgs.lines().map(str::trim).filter(|t| !t.is_empty()) {
                if let Some((k, v)) = t.split_once('=') {
                    let val = v.trim().trim_matches('"').to_owned();
                    cfg_map.entry(k.trim().to_owned()).or_default().push(val);
                } else {
                    cfg_map.entry(t.to_owned()).or_default();
                }
            }
        }
        let cfg_vars = cfg_map
            .into_iter()
            .map(|(k, v)| {
                (
                    format!("CARGO_CFG_{}", k.to_ascii_uppercase().replace('-', "_")),
                    v.join(","),
                )
            })
            .collect();
        HostRustcEnv {
            host_triple,
            cfg_vars,
        }
    })
}

pub(super) fn run_build_script(
    crate_dir: &Path,
    info: &ManifestInfo,
    script_rel: &Path,
    enabled_feats: &[String],
    externs: &[(String, PathBuf)],
    deps_dir: &Path,
    cache_tag: &str,
) -> Result<BuildScriptOutput, FrontendError> {
    let script_path = crate_dir.join(script_rel);
    if !script_path.exists() {
        return Err(FrontendError::new(format!(
            "missing build script {} for {}",
            script_path.display(),
            info.pkg_name
        )));
    }
    let ident = info.crate_ident();
    let out_dir = deps_dir
        .join("build_out")
        .join(format!("{ident}_{cache_tag}"));
    fs::create_dir_all(&out_dir)
        .map_err(|e| FrontendError::new(format!("create {}: {e}", out_dir.display())))?;
    let bin_path = out_dir.join(format!("build_script_{ident}"));

    let mut cc = super::base_rustc_cmd(
        crate_dir,
        "bin",
        "build_script_build",
        &info.edition,
        deps_dir,
    );
    apply_pkg_env(&mut cc, crate_dir, info);
    for f in enabled_feats {
        cc.args(["--cfg", &format!("feature=\"{f}\"")]);
    }
    for (alias, art) in externs {
        cc.args(["--extern", &format!("{alias}={}", art.display())]);
    }
    let comp_out = cc
        .arg("-o")
        .arg(&bin_path)
        .arg(&script_path)
        .output()
        .map_err(|e| FrontendError::new(format!("spawn rustc build.rs {}: {e}", info.pkg_name)))?;
    if !comp_out.status.success() {
        return Err(FrontendError::new(format!(
            "build.rs compile failed for {}: {}",
            info.pkg_name,
            String::from_utf8_lossy(&comp_out.stderr)
        )));
    }

    let host = host_rustc_env();
    let mut rc = Command::new(&bin_path);
    rc.current_dir(crate_dir);
    apply_toolchain_for_dir(&mut rc, crate_dir, true);
    rc.envs([
        ("HOST", host.host_triple.as_str()),
        ("TARGET", host.host_triple.as_str()),
        ("OPT_LEVEL", "0"),
        ("DEBUG", "true"),
        ("PROFILE", "debug"),
        ("NUM_JOBS", "1"),
    ]);
    rc.env("OUT_DIR", &out_dir).envs(&host.cfg_vars);
    apply_pkg_env(&mut rc, crate_dir, info);
    for f in enabled_feats {
        rc.env(
            format!("CARGO_FEATURE_{}", f.to_ascii_uppercase().replace('-', "_")),
            "1",
        );
    }
    let run_out = rc
        .output()
        .map_err(|e| FrontendError::new(format!("run build.rs for {}: {e}", info.pkg_name)))?;
    if !run_out.status.success() {
        return Err(FrontendError::new(format!(
            "build.rs execution failed for {}: {}",
            info.pkg_name,
            String::from_utf8_lossy(&run_out.stderr)
        )));
    }
    let mut parsed = parse_build_script_stdout(&String::from_utf8_lossy(&run_out.stdout));
    parsed.out_dir = out_dir;
    Ok(parsed)
}

pub(super) fn parse_build_script_stdout(stdout: &str) -> BuildScriptOutput {
    let mut out = BuildScriptOutput::default();
    for line in stdout.lines().map(str::trim) {
        let Some(dir) = line
            .strip_prefix("cargo::")
            .or_else(|| line.strip_prefix("cargo:"))
        else {
            continue;
        };
        if let Some(c) = dir
            .strip_prefix("rustc-cfg=")
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            out.cfgs.push(c.to_owned());
        } else if let Some((k, v)) = dir
            .strip_prefix("rustc-env=")
            .and_then(|s| s.split_once('='))
        {
            out.envs.push((k.trim().to_owned(), v.to_owned()));
        } else if let Some(ls) = dir.strip_prefix("rustc-link-search=") {
            let p = ls.split_once('=').map_or(ls, |(_, p)| p).trim();
            if !p.is_empty() {
                out.link_paths.push(PathBuf::from(p));
            }
        }
    }
    out
}
