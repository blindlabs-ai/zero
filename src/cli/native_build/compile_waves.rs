//! Wave-parallel Kahn DAG execution and root bin/test target compilation.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;

use crate::cli::fp_contract::FpContractMode;

use super::build_script::{ensure_build_script, opt_profile_tag, resolve_rustc_toolchain};
use super::compile::{BuildCtx, BuiltTarget, TargetSpec, compile_one_target};
use super::plan::BuildPlan;

/// Output of executing all waves and targets for a build plan.
#[derive(Clone, Debug)]
pub struct BuildExecSummary {
    pub total_crates: usize,
    pub compiled_crates: usize,
    pub skipped_cached: usize,
    pub zero_wrapped_crates: usize,
    pub built_binaries: Vec<PathBuf>,
    pub test_binaries: Vec<PathBuf>,
    pub rustc_version: String,
}

/// Compiles all DAG waves, plus root binaries or test harnesses as requested.
pub fn execute_build_plan(
    plan: &BuildPlan,
    release: bool,
    target_cpu: Option<&str>,
    fp_contract: FpContractMode,
    bin_filter: Option<&str>,
    build_tests: bool,
    cache_dir: &Path,
) -> Result<BuildExecSummary, String> {
    let tc = resolve_rustc_toolchain(Some(cache_dir))?;
    let prof_name = if release { "release" } else { "debug" };
    let profile_dir = plan.target_dir.join("zero-native").join(prof_name);
    let deps_dir = profile_dir.join("deps");
    fs::create_dir_all(&deps_dir).map_err(|e| format!("mkdir deps_dir: {e}"))?;
    let prof = if release {
        &plan.release_profile
    } else {
        &plan.dev_profile
    };
    let cpu_tag = target_cpu.unwrap_or("portable");
    let prof_tag = format!("{}:cpu={cpu_tag}", opt_profile_tag(release, prof));
    let ctx = BuildCtx {
        plan,
        tc: &tc,
        profile_dir: &profile_dir,
        deps_dir: &deps_dir,
        cache_dir,
        release,
        target_cpu,
        prof,
        prof_tag: &prof_tag,
        fp_contract,
    };

    let mut built_libs: BTreeMap<String, BuiltTarget> = BTreeMap::new();
    let (mut compiled_crates, mut skipped_cached, mut zero_wrapped_crates) =
        (0usize, 0usize, 0usize);

    for wave in &plan.waves {
        let wave_results: Vec<Result<(String, Option<BuiltTarget>), String>> = if wave.len() <= 1 {
            wave.iter()
                .map(|id| compile_wave_node(id, &built_libs, &ctx))
                .collect()
        } else {
            let libs_ref = &built_libs;
            let ctx_ref = &ctx;
            thread::scope(|s| {
                let hs: Vec<_> = wave
                    .iter()
                    .map(|id| s.spawn(move || compile_wave_node(id, libs_ref, ctx_ref)))
                    .collect();
                hs.into_iter()
                    .map(|h| h.join().map_err(|_| "worker thread panicked".to_owned())?)
                    .collect()
            })
        };
        for res in wave_results {
            if let (id, Some(bt)) = res? {
                record_counts(
                    &bt,
                    &mut compiled_crates,
                    &mut skipped_cached,
                    &mut zero_wrapped_crates,
                );
                built_libs.insert(id, bt);
            }
        }
    }

    let (mut built_binaries, mut test_binaries) = (Vec::new(), Vec::new());
    for root_id in &plan.root_ids {
        let Some(node) = plan.nodes.get(root_id) else {
            continue;
        };
        let bs_dirs = ensure_build_script(
            node,
            ctx.tc,
            ctx.profile_dir,
            ctx.cache_dir,
            ctx.release,
            ctx.prof_tag,
        )?;
        let mut ext_deps: Vec<(String, BuiltTarget)> = node
            .deps
            .iter()
            .filter_map(|e| {
                built_libs
                    .get(&e.node_id)
                    .map(|bt| (e.alias.clone(), bt.clone()))
            })
            .collect();
        ext_deps.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.artifact_path.cmp(&b.1.artifact_path))
        });
        let mut all_deps = ext_deps.clone();
        if let Some(lib) = &node.lib
            && let Some(self_bt) = built_libs.get(root_id)
        {
            all_deps.push((lib.name.clone(), self_bt.clone()));
            all_deps.sort_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| a.1.artifact_path.cmp(&b.1.artifact_path))
            });
        }

        if build_tests {
            if let Some(lib) = &node.lib {
                let out = deps_dir.join(format!("test_unit_{}", lib.name));
                let spec = TargetSpec {
                    crate_name: &lib.name,
                    crate_type: "bin",
                    input_rs: &lib.path,
                    is_test: true,
                    target_tag: &format!("test_lib:{}", lib.name),
                    out_bin_path: Some(&out),
                };
                let bt = compile_one_target(node, &spec, &ext_deps, &bs_dirs, &ctx)?;
                record_counts(
                    &bt,
                    &mut compiled_crates,
                    &mut skipped_cached,
                    &mut zero_wrapped_crates,
                );
                test_binaries.push(bt.artifact_path);
            }
            for b in &node.bins {
                let cn = b.name.replace('-', "_");
                let out = deps_dir.join(format!("test_bin_{cn}"));
                let spec = TargetSpec {
                    crate_name: &cn,
                    crate_type: "bin",
                    input_rs: &b.path,
                    is_test: true,
                    target_tag: &format!("test_bin:{}", b.name),
                    out_bin_path: Some(&out),
                };
                let bt = compile_one_target(node, &spec, &all_deps, &bs_dirs, &ctx)?;
                record_counts(
                    &bt,
                    &mut compiled_crates,
                    &mut skipped_cached,
                    &mut zero_wrapped_crates,
                );
                test_binaries.push(bt.artifact_path);
            }
            for it in &node.integration_tests {
                let cn = it.name.replace('-', "_");
                let out = deps_dir.join(format!("test_int_{cn}"));
                let spec = TargetSpec {
                    crate_name: &cn,
                    crate_type: "bin",
                    input_rs: &it.path,
                    is_test: true,
                    target_tag: &format!("test_int:{cn}"),
                    out_bin_path: Some(&out),
                };
                let bt = compile_one_target(node, &spec, &all_deps, &bs_dirs, &ctx)?;
                record_counts(
                    &bt,
                    &mut compiled_crates,
                    &mut skipped_cached,
                    &mut zero_wrapped_crates,
                );
                test_binaries.push(bt.artifact_path);
            }
        } else {
            for b in &node.bins {
                if bin_filter.is_some_and(|w| b.name != w) {
                    continue;
                }
                let cn = b.name.replace('-', "_");
                let out = profile_dir.join(&b.name);
                let spec = TargetSpec {
                    crate_name: &cn,
                    crate_type: "bin",
                    input_rs: &b.path,
                    is_test: false,
                    target_tag: &format!("bin:{}", b.name),
                    out_bin_path: Some(&out),
                };
                let bt = compile_one_target(node, &spec, &all_deps, &bs_dirs, &ctx)?;
                record_counts(
                    &bt,
                    &mut compiled_crates,
                    &mut skipped_cached,
                    &mut zero_wrapped_crates,
                );
                built_binaries.push(bt.artifact_path);
            }
        }
    }

    Ok(BuildExecSummary {
        total_crates: plan.nodes.len(),
        compiled_crates,
        skipped_cached,
        zero_wrapped_crates,
        built_binaries,
        test_binaries,
        rustc_version: tc.version_text,
    })
}

fn record_counts(bt: &BuiltTarget, compiled: &mut usize, cached: &mut usize, wrapped: &mut usize) {
    if bt.cached {
        *cached += 1;
    } else {
        *compiled += 1;
    }
    if bt.zero_wrapped {
        *wrapped += 1;
    }
}

fn compile_wave_node(
    id: &str,
    built_libs: &BTreeMap<String, BuiltTarget>,
    ctx: &BuildCtx<'_>,
) -> Result<(String, Option<BuiltTarget>), String> {
    let node = ctx
        .plan
        .nodes
        .get(id)
        .ok_or_else(|| format!("missing DAG node `{id}`"))?;
    let Some(lib) = &node.lib else {
        return Ok((id.to_owned(), None));
    };
    let bs_dirs = ensure_build_script(
        node,
        ctx.tc,
        ctx.profile_dir,
        ctx.cache_dir,
        ctx.release,
        ctx.prof_tag,
    )?;
    let mut deps: Vec<(String, BuiltTarget)> = node
        .deps
        .iter()
        .filter_map(|e| {
            built_libs
                .get(&e.node_id)
                .map(|bt| (e.alias.clone(), bt.clone()))
        })
        .collect();
    deps.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.artifact_path.cmp(&b.1.artifact_path))
    });
    let ct = if lib.proc_macro { "proc-macro" } else { "rlib" };
    let tag = format!("lib:{}", lib.name);
    let spec = TargetSpec {
        crate_name: &lib.name,
        crate_type: ct,
        input_rs: &lib.path,
        is_test: false,
        target_tag: &tag,
        out_bin_path: None,
    };
    let target = compile_one_target(node, &spec, &deps, &bs_dirs, ctx)?;
    Ok((id.to_owned(), Some(target)))
}
