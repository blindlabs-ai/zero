//! Direct `rustc` + `zero` per-target compilation driver (zero `cargo` subprocesses).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use crate::audit::dep_graph::DepOrigin;
use crate::cli::cargo_wrap::args::RustcInvocation;
use crate::cli::cargo_wrap::profit;
use crate::cli::cargo_wrap::wrap_driver::{
    WrapPipelineHooks, run_rustc_streamed, wrap_and_compile_with_hooks,
};
use crate::cli::fp_contract::FpContractMode;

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
    pub cache_key: String,
    pub cached: bool,
    pub zero_wrapped: bool,
}

/// One upstream dependency passed to `rustc --extern`.
#[derive(Clone, Debug)]
pub(super) struct DepExtern {
    pub alias: String,
    pub link_path: PathBuf,
    pub meta_path: PathBuf,
    pub cache_key: String,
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
    pub host_override: bool,
}

/// Optional pipelining callbacks for `compile_one_target`.
#[derive(Default)]
pub(super) struct CompileCallbacks<'a> {
    /// Fired immediately when an `rlib` target finishes `.rmeta` emission (`(rmeta, rlib, key)`).
    pub on_rmeta: Option<&'a (dyn Fn(PathBuf, PathBuf, String) + Sync)>,
    /// Fired right before final `rustc` link for targets that started MIR early against `.rmeta`.
    pub before_link: Option<&'a (dyn Fn() -> Result<(), String> + Sync)>,
}

fn lto_enabled(prof: &ProfileSettings) -> bool {
    matches!(
        prof.lto.as_deref(),
        Some("true" | "fat" | "thin" | "yes" | "on")
    )
}

pub(super) fn compile_one_target(
    node: &BuildPlanNode,
    spec: &TargetSpec<'_>,
    deps: &[DepExtern],
    bs_dirs: &BuildScriptDirectives,
    ctx: &BuildCtx<'_>,
    cbs: &CompileCallbacks<'_>,
) -> Result<BuiltTarget, String> {
    let extra = (!spec.input_rs.starts_with(node.crate_dir.join("src"))).then_some(spec.input_rs);
    let src_sha = hash_crate_source_tree(&node.crate_dir, extra)?;
    let mut sorted_deps: Vec<&DepExtern> = deps.iter().collect();
    sorted_deps.sort_by(|a, b| {
        a.alias
            .cmp(&b.alias)
            .then_with(|| a.link_path.cmp(&b.link_path))
    });
    let dep_hashes = sorted_deps
        .iter()
        .map(|d| (d.alias.clone(), d.cache_key.clone()))
        .collect();
    let prof_key = if spec.host_override {
        format!("{}:host-override", ctx.prof_tag)
    } else {
        ctx.prof_tag.to_owned()
    };
    let key_inputs = CacheKeyInputs {
        target_tag: spec.target_tag.to_owned(),
        source_tree_sha256: src_sha,
        dep_rlib_sha256s: dep_hashes,
        rustc_version_hash: ctx.tc.version_hash.clone(),
        zero_version: env!("CARGO_PKG_VERSION").to_owned(),
        opt_profile: prof_key,
        fp_contract: ctx.fp_contract.as_cli_str().to_owned(),
        features: node.active_features.clone(),
        build_script_hash: bs_dirs.digest.clone(),
    };
    let cache_key = key_inputs.compute_key();
    if let Some(hit) = lookup_cached(ctx.cache_dir, &node.id, spec.target_tag, &cache_key) {
        if let Some(cb) = cbs.on_rmeta {
            cb(
                hit.artifact_path.clone(),
                hit.artifact_path.clone(),
                cache_key.clone(),
            );
        }
        return Ok(BuiltTarget {
            artifact_path: hit.artifact_path,
            artifact_sha256: hit.artifact_sha256,
            cache_key,
            cached: true,
            zero_wrapped: hit.zero_wrapped,
        });
    }

    let h8 = &cache_key[..8];
    let pipeline_rmeta = spec.crate_type == "rlib" && cbs.on_rmeta.is_some();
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
    if pipeline_rmeta {
        args.extend([
            "--emit=metadata,link".to_owned(),
            "--error-format=json".to_owned(),
            "--json=artifacts".to_owned(),
        ]);
    }
    if spec.host_override {
        // Match Cargo's build-override cone for proc-macro / build-script-only crates:
        // skip -O3, codegen-units=1, and target-cpu=native so host crates compile fast
        // in parallel across rustc's default 16 CGUs without degrading target runtime code.
        args.extend([
            "-C".to_owned(),
            "embed-bitcode=no".to_owned(),
            "-C".to_owned(),
            "debug-assertions=off".to_owned(),
        ]);
        if spec.crate_type == "proc-macro" {
            args.extend(["-C".to_owned(), "prefer-dynamic".to_owned()]);
        }
    } else if ctx.release {
        let ol = ctx.prof.opt_level.as_deref().unwrap_or("3");
        args.extend(["-C".to_owned(), format!("opt-level={ol}")]);
        if let Some(cgu) = ctx.prof.codegen_units {
            args.extend(["-C".to_owned(), format!("codegen-units={cgu}")]);
        }
        if !lto_enabled(ctx.prof) {
            args.extend(["-C".to_owned(), "embed-bitcode=no".to_owned()]);
        }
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
    } else if !node.rust_lints.is_empty() {
        for (lint, level) in &node.rust_lints {
            let flag = match level.as_str() {
                "forbid" => "-F",
                "deny" => "-D",
                "warn" => "-W",
                "allow" => "-A",
                _ => continue,
            };
            args.extend([flag.to_owned(), lint.clone()]);
        }
    }
    if ctx.release
        && !spec.is_test
        && spec.crate_type == "bin"
        && let Some(st) = ctx.prof.strip.as_deref()
        && st != "none"
        && st != "false"
    {
        let sv = if st == "true" { "symbols" } else { st };
        args.extend(["-C".to_owned(), format!("strip={sv}")]);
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
            format!("metadata={h8}"),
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
    let use_meta_externs = spec.crate_type == "rlib" && !spec.is_test;
    let mut mir_overrides = Vec::new();
    for d in &sorted_deps {
        let chosen = if use_meta_externs {
            &d.meta_path
        } else {
            if d.meta_path != d.link_path {
                mir_overrides.push((d.alias.clone(), d.meta_path.clone()));
            }
            &d.link_path
        };
        args.extend([
            "--extern".to_owned(),
            format!("{}={}", d.alias, chosen.display()),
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
    let staged_input = if crate::fe::is_rattle_file(spec.input_rs) {
        if let (Some(parent), Some(stem)) = (spec.input_rs.parent(), spec.input_rs.file_stem()) {
            let staged_dir = crate::fe::stage_rattle_tree(parent)
                .map_err(|e| format!("stage rattle tree '{}': {e}", parent.display()))?;
            staged_dir.join(format!("{}.rs", stem.to_string_lossy()))
        } else {
            crate::fe::stage_path_if_rattle(spec.input_rs)
                .map_err(|e| format!("stage rattle source '{}': {e}", spec.input_rs.display()))?
        }
    } else {
        spec.input_rs.to_path_buf()
    };
    args.push(staged_input.to_string_lossy().into_owned());

    let envs = crate_pkg_envs(node, ctx.tc, ctx.release, Some(bs_dirs));
    let out_for_cb = out_path.clone();
    let key_for_cb = cache_key.clone();
    let rmeta_notifier = |rmeta_path: PathBuf| {
        if let Some(cb) = cbs.on_rmeta {
            cb(rmeta_path, out_for_cb.clone(), key_for_cb.clone());
        }
    };
    let on_rmeta_ref: Option<&(dyn Fn(PathBuf) + Sync)> =
        pipeline_rmeta.then_some(&rmeta_notifier as &(dyn Fn(PathBuf) + Sync));

    let zero_wrapped = invoke_rustc_or_zero(
        node,
        spec,
        &args,
        &envs,
        &mir_overrides,
        cbs.before_link,
        on_rmeta_ref,
        ctx,
    )?;
    let art_sha = sha256_file(&out_path)?;
    store_cached(
        ctx.cache_dir,
        &node.id,
        spec.target_tag,
        &CachedArtifact {
            key: cache_key.clone(),
            artifact_path: out_path.clone(),
            artifact_sha256: art_sha.clone(),
            zero_wrapped,
        },
    )?;
    Ok(BuiltTarget {
        artifact_path: out_path,
        artifact_sha256: art_sha,
        cache_key,
        cached: false,
        zero_wrapped,
    })
}

fn invoke_rustc_or_zero(
    node: &BuildPlanNode,
    spec: &TargetSpec<'_>,
    args: &[String],
    envs: &[(String, String)],
    mir_overrides: &[(String, PathBuf)],
    before_link: Option<&(dyn Fn() -> Result<(), String> + Sync)>,
    on_rmeta: Option<&(dyn Fn(PathBuf) + Sync)>,
    ctx: &BuildCtx<'_>,
) -> Result<bool, String> {
    let allow_wrap = spec.crate_type != "proc-macro"
        && env::var("ZERO_WRAP").as_deref() != Ok("0")
        && (node.origin != DepOrigin::RegistryCached || profit::wrap_all_enabled());
    let mut zero_wrapped = false;

    if allow_wrap {
        let mut wrap_argv = Vec::with_capacity(args.len() + 2);
        wrap_argv.push("zero".to_owned());
        wrap_argv.push(ctx.tc.rustc_bin.to_string_lossy().into_owned());
        wrap_argv.extend(args.iter().cloned());
        if let Some(inv) = RustcInvocation::parse(&wrap_argv) {
            let hooks = WrapPipelineHooks {
                extra_envs: envs,
                mir_extern_overrides: mir_overrides,
                before_shadow_link: before_link,
                on_rmeta,
                span_transport_only: false,
            };
            match wrap_and_compile_with_hooks(&inv, &hooks) {
                Ok(Some(code)) if code == ExitCode::SUCCESS => zero_wrapped = true,
                Ok(Some(code)) => return Err(format!("zero wrap driver exited with {:?}", code)),
                Ok(None) => {}
                Err(e) if env::var("ZERO_WRAP_STRICT").as_deref() == Ok("1") => return Err(e),
                Err(_) => {}
            }
        }
    }

    if !zero_wrapped {
        if let Some(wait_fn) = before_link {
            wait_fn()?;
        }
        run_rustc_streamed(&ctx.tc.rustc_bin, args, envs, on_rmeta).map_err(|e| {
            format!(
                "rustc failed for {} ({}):\n{e}",
                spec.crate_name,
                spec.input_rs.display()
            )
        })?;
    }
    Ok(zero_wrapped)
}
