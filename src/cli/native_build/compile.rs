//! Direct `rustc` + `zero` per-target compilation driver (zero `cargo` subprocesses).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use crate::audit::dep_graph::DepOrigin;
use crate::cli::cargo_wrap::args::RustcInvocation;
use crate::cli::cargo_wrap::wrap_driver::wrap_and_compile;
use crate::cli::fp_contract::{
    ENV_ALLOW_FP_ASSOC, ENV_FP_CONTRACT, FpContractMode, resolve_env_mode,
};

use super::build_script::{RustcToolchain, crate_pkg_envs};
use super::cache::{
    BuildScriptDirectives, CacheKeyInputs, CachedArtifact, hash_crate_source_tree, lookup_cached,
    sha256_file, store_cached,
};
use super::plan::{BuildPlan, BuildPlanNode, ProfileSettings};

/// Result of compiling or reusing one crate target.
#[derive(Clone, Debug)]
pub struct BuiltTarget {
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
    pub cached: bool,
    pub zero_wrapped: bool,
}

pub(super) struct BuildCtx<'a> {
    pub plan: &'a BuildPlan,
    pub tc: &'a RustcToolchain,
    pub profile_dir: &'a Path,
    pub deps_dir: &'a Path,
    pub cache_dir: &'a Path,
    pub release: bool,
    pub target_cpu: Option<&'a str>,
    pub prof: &'a ProfileSettings,
    pub prof_tag: &'a str,
    pub fp_contract: FpContractMode,
}

pub(super) struct TargetSpec<'a> {
    pub crate_name: &'a str,
    pub crate_type: &'a str,
    pub input_rs: &'a Path,
    pub is_test: bool,
    pub target_tag: &'a str,
    pub out_bin_path: Option<&'a Path>,
}

pub(super) fn compile_one_target(
    node: &BuildPlanNode,
    spec: &TargetSpec<'_>,
    deps: &[(String, BuiltTarget)],
    bs_dirs: &BuildScriptDirectives,
    ctx: &BuildCtx<'_>,
) -> Result<BuiltTarget, String> {
    let extra = (!spec.input_rs.starts_with(node.crate_dir.join("src"))).then_some(spec.input_rs);
    let src_sha = hash_crate_source_tree(&node.crate_dir, extra)?;
    let mut sorted_deps: Vec<&(String, BuiltTarget)> = deps.iter().collect();
    sorted_deps.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.artifact_path.cmp(&b.1.artifact_path))
    });
    let dep_hashes = sorted_deps
        .iter()
        .map(|(a, b)| (a.clone(), b.artifact_sha256.clone()))
        .collect();
    let key_inputs = CacheKeyInputs {
        target_tag: spec.target_tag.to_owned(),
        source_tree_sha256: src_sha,
        dep_rlib_sha256s: dep_hashes,
        rustc_version_hash: ctx.tc.version_hash.clone(),
        zero_version: env!("CARGO_PKG_VERSION").to_owned(),
        opt_profile: ctx.prof_tag.to_owned(),
        fp_contract: ctx.fp_contract.as_cli_str().to_owned(),
        features: node.active_features.clone(),
        build_script_hash: bs_dirs.digest.clone(),
    };
    let cache_key = key_inputs.compute_key();
    if let Some(hit) = lookup_cached(ctx.cache_dir, &node.id, spec.target_tag, &cache_key) {
        return Ok(BuiltTarget {
            artifact_path: hit.artifact_path,
            artifact_sha256: hit.artifact_sha256,
            cached: true,
            zero_wrapped: hit.zero_wrapped,
        });
    }

    let h8 = &cache_key[..8];
    let mut args = vec![
        "--crate-name".to_owned(),
        spec.crate_name.to_owned(),
        "--edition".to_owned(),
        node.edition.clone(),
    ];
    if spec.is_test {
        args.push("--test".to_owned());
    } else {
        args.extend(["--crate-type".to_owned(), spec.crate_type.to_owned()]);
    }
    if ctx.release {
        let ol = ctx.prof.opt_level.as_deref().unwrap_or("3");
        args.extend([
            "-C".to_owned(),
            format!("opt-level={ol}"),
            "-C".to_owned(),
            "codegen-units=1".to_owned(),
        ]);
        if let Some(cpu) = ctx.target_cpu {
            args.extend(["-C".to_owned(), format!("target-cpu={cpu}")]);
        }
        if ctx.prof.overflow_checks != Some(true) {
            args.extend(["-C".to_owned(), "overflow-checks=off".to_owned()]);
        }
    } else if let Some(ol) = &ctx.prof.opt_level {
        args.extend(["-C".to_owned(), format!("opt-level={ol}")]);
    }
    if spec.crate_type == "proc-macro" {
        args.extend(["--extern".to_owned(), "proc_macro".to_owned()]);
    }
    if node.origin == DepOrigin::RegistryCached {
        args.extend(["--cap-lints".to_owned(), "allow".to_owned()]);
    }

    let out_path = if let Some(bp) = spec.out_bin_path {
        if let Some(p) = bp.parent() {
            fs::create_dir_all(p).map_err(|e| format!("mkdir bin parent: {e}"))?;
        }
        args.extend(["-o".to_owned(), bp.to_string_lossy().into_owned()]);
        bp.to_path_buf()
    } else {
        fs::create_dir_all(ctx.deps_dir).map_err(|e| format!("mkdir deps_dir: {e}"))?;
        args.extend([
            "-C".to_owned(),
            format!("extra-filename=-{h8}"),
            "--out-dir".to_owned(),
            ctx.deps_dir.to_string_lossy().into_owned(),
        ]);
        let ext = if spec.crate_type == "proc-macro" {
            "so"
        } else {
            "rlib"
        };
        ctx.deps_dir
            .join(format!("lib{}-{h8}.{ext}", spec.crate_name))
    };

    args.extend([
        "-L".to_owned(),
        format!("dependency={}", ctx.deps_dir.display()),
    ]);
    for (alias, bt) in &sorted_deps {
        args.extend([
            "--extern".to_owned(),
            format!("{alias}={}", bt.artifact_path.display()),
        ]);
    }
    for f in &node.active_features {
        args.extend(["--cfg".to_owned(), format!("feature=\"{f}\"")]);
    }
    for c in &bs_dirs.cfgs {
        args.extend(["--cfg".to_owned(), c.clone()]);
    }
    for s in &bs_dirs.link_search {
        args.extend(["-L".to_owned(), s.clone()]);
    }
    for l in &bs_dirs.link_libs {
        args.extend(["-l".to_owned(), l.clone()]);
    }
    args.push(spec.input_rs.to_string_lossy().into_owned());

    let envs = crate_pkg_envs(node, ctx.tc, ctx.release, Some(bs_dirs));
    let zero_wrapped = invoke_rustc_or_zero(spec, &args, &envs, bs_dirs, ctx)?;
    let art_sha = sha256_file(&out_path)?;
    store_cached(
        ctx.cache_dir,
        &node.id,
        spec.target_tag,
        &CachedArtifact {
            key: cache_key,
            artifact_path: out_path.clone(),
            artifact_sha256: art_sha.clone(),
            zero_wrapped,
        },
    )?;
    Ok(BuiltTarget {
        artifact_path: out_path,
        artifact_sha256: art_sha,
        cached: false,
        zero_wrapped,
    })
}

fn invoke_rustc_or_zero(
    spec: &TargetSpec<'_>,
    args: &[String],
    envs: &[(String, String)],
    bs_dirs: &BuildScriptDirectives,
    ctx: &BuildCtx<'_>,
) -> Result<bool, String> {
    let allow_wrap = spec.crate_type != "proc-macro" && env::var("ZERO_WRAP").as_deref() != Ok("0");
    let mut zero_wrapped = false;
    let env_fp_matches = resolve_env_mode().is_ok_and(|m| m == ctx.fp_contract);

    if allow_wrap && env_fp_matches && bs_dirs.envs.is_empty() && bs_dirs.out_dir.as_os_str().is_empty() {
        let mut wrap_argv = Vec::with_capacity(args.len() + 2);
        wrap_argv.push("zero".to_owned());
        wrap_argv.push(ctx.tc.rustc_bin.to_string_lossy().into_owned());
        wrap_argv.extend(args.iter().cloned());
        if let Some(inv) = RustcInvocation::parse(&wrap_argv) {
            match wrap_and_compile(&inv) {
                Ok(Some(code)) if code == ExitCode::SUCCESS => zero_wrapped = true,
                Ok(Some(code)) => return Err(format!("zero wrap driver exited with {:?}", code)),
                Ok(None) => {}
                Err(e) if env::var("ZERO_WRAP_STRICT").as_deref() == Ok("1") => return Err(e),
                Err(_) => {}
            }
        }
    } else if allow_wrap
        && let Ok(exe) = env::current_exe()
        && exe
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n == "zero" || n == "zero-cli")
    {
        let st = Command::new(&exe)
            .arg(&ctx.tc.rustc_bin)
            .args(args)
            .env("ZERO_WRAP", "1")
            .env("CARGO_PRIMARY_PACKAGE", "1")
            .env(ENV_FP_CONTRACT, ctx.fp_contract.as_cli_str())
            .env(
                ENV_ALLOW_FP_ASSOC,
                if ctx.fp_contract.allows_tree_fma() {
                    "1"
                } else {
                    "0"
                },
            )
            .envs(envs.iter().cloned())
            .output()
            .map_err(|e| format!("spawn zero wrapper: {e}"))?;
        if st.status.success() {
            let out_dir = spec
                .out_bin_path
                .and_then(|p| p.parent())
                .unwrap_or(ctx.deps_dir);
            return Ok(has_zero_wrap_archive(out_dir, spec.crate_name));
        }
    }

    if !zero_wrapped {
        let out = Command::new(&ctx.tc.rustc_bin)
            .args(args)
            .envs(envs.iter().cloned())
            .output()
            .map_err(|e| format!("spawn rustc for {}: {e}", spec.crate_name))?;
        if !out.status.success() {
            return Err(format!(
                "rustc failed for {} ({}):\n{}",
                spec.crate_name,
                spec.input_rs.display(),
                String::from_utf8_lossy(&out.stderr)
            ));
        }
    }
    Ok(zero_wrapped)
}

fn has_zero_wrap_archive(out_dir: &Path, crate_name: &str) -> bool {
    let prefix = format!("zero_wrap_{crate_name}_");
    let Ok(rd) = fs::read_dir(out_dir) else {
        return false;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.is_dir()
            && p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.starts_with(&prefix))
            && let Ok(sub) = fs::read_dir(&p)
            && sub
                .flatten()
                .any(|f| f.path().extension().is_some_and(|e| e == "a"))
        {
            return true;
        }
    }
    false
}
