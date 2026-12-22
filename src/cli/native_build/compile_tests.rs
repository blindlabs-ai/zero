//! Root integration/unit test compilation and shared dep sorting for native builds.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use crate::audit::dep_graph::DepOrigin;
use crate::cli::cargo_wrap::args::RustcInvocation;
use crate::cli::cargo_wrap::profit;
use crate::cli::cargo_wrap::wrap_driver::{
    WrapPipelineHooks, run_rustc_streamed, wrap_and_compile_with_hooks,
};

use super::build_script::ensure_build_script;
use super::cache::BuildScriptDirectives;
use super::compile::{
    BuildCtx, BuiltTarget, CompileCallbacks, DepExtern, TargetSpec, compile_one_target,
};
use super::plan::{BuildPlan, BuildPlanNode, DepEdge};

#[derive(Clone)]
pub(super) enum LibState {
    Pending,
    Running,
    MetaReady {
        rmeta_path: PathBuf,
        rlib_path: PathBuf,
        cache_key: String,
        iface_sha256: String,
        rmeta_sha256: String,
    },
    Done(Option<BuiltTarget>),
}

impl LibState {
    pub(super) fn is_meta_or_done(&self) -> bool {
        matches!(self, Self::MetaReady { .. } | Self::Done(_))
    }

    pub(super) fn is_done(&self) -> bool {
        matches!(self, Self::Done(_))
    }

    pub(super) fn to_dep_extern(&self, alias: &str) -> Option<DepExtern> {
        match self {
            Self::MetaReady {
                rmeta_path,
                rlib_path,
                cache_key,
                iface_sha256,
                rmeta_sha256,
            } => Some(DepExtern {
                alias: alias.to_owned(),
                link_path: rlib_path.clone(),
                meta_path: rmeta_path.clone(),
                cache_key: cache_key.clone(),
                iface_sha256: iface_sha256.clone(),
                rmeta_sha256: rmeta_sha256.clone(),
            }),
            Self::Done(Some(bt)) => Some(DepExtern {
                alias: alias.to_owned(),
                link_path: bt.artifact_path.clone(),
                meta_path: bt.artifact_path.clone(),
                cache_key: bt.cache_key.clone(),
                iface_sha256: bt.iface_sha256.clone(),
                rmeta_sha256: bt.rmeta_sha256.clone(),
            }),
            _ => None,
        }
    }
}

pub(super) struct RootBinTask {
    pub(super) root_id: String,
    pub(super) bin_name: String,
    pub(super) bin_path: PathBuf,
    pub(super) dep_specs: Vec<(String, String)>,
}

pub(super) fn collect_root_bin_tasks(
    plan: &BuildPlan,
    bin_filter: Option<&str>,
    build_tests: bool,
    lib_only: bool,
) -> Vec<RootBinTask> {
    let mut bin_tasks = Vec::new();
    if build_tests || lib_only {
        return bin_tasks;
    }
    for root_id in &plan.root_ids {
        let Some(node) = plan.nodes.get(root_id) else {
            continue;
        };
        let mut dep_specs: Vec<(String, String)> = node
            .deps
            .iter()
            .map(|e| (e.alias.clone(), e.node_id.clone()))
            .collect();
        if let Some(lib) = &node.lib {
            dep_specs.push((lib.name.clone(), root_id.clone()));
        }
        for b in &node.bins {
            if bin_filter.is_some_and(|w| b.name != w) {
                continue;
            }
            bin_tasks.push(RootBinTask {
                root_id: root_id.clone(),
                bin_name: b.name.clone(),
                bin_path: b.path.clone(),
                dep_specs: dep_specs.clone(),
            });
        }
    }
    bin_tasks
}

pub(super) fn dep_is_proc_macro(plan: &BuildPlan, id: &str) -> bool {
    plan.nodes
        .get(id)
        .is_some_and(|n| n.lib.as_ref().is_some_and(|l| l.proc_macro))
}

pub(super) fn sorted_deps(mut deps: Vec<DepExtern>) -> Vec<DepExtern> {
    deps.sort_by(|a, b| {
        a.alias
            .cmp(&b.alias)
            .then_with(|| a.link_path.cmp(&b.link_path))
    });
    deps
}

pub(super) fn record_counts(
    bt: &BuiltTarget,
    compiled: &mut usize,
    cached: &mut usize,
    early_cutoff: &mut usize,
    wrapped: &mut usize,
) {
    if bt.cached {
        *cached += 1;
        if bt.early_cutoff {
            *early_cutoff += 1;
        }
    } else {
        *compiled += 1;
    }
    if bt.zero_wrapped {
        *wrapped += 1;
    }
}

pub(super) fn collect_dep_link_envs(
    plan: &BuildPlan,
    deps: &[DepEdge],
    bs_map: &BTreeMap<String, BuildScriptDirectives>,
) -> Vec<(String, String)> {
    let mut envs = Vec::new();
    let norm = |s: &str| s.to_ascii_uppercase().replace('-', "_");
    for edge in deps {
        let Some(dep_node) = plan.nodes.get(&edge.node_id) else {
            continue;
        };
        let Some(links) = dep_node.links.as_deref() else {
            continue;
        };
        let Some(bs) = bs_map.get(&edge.node_id) else {
            continue;
        };
        let lp = norm(links);
        for (k, v) in &bs.metadata {
            envs.push((format!("DEP_{lp}_{}", norm(k)), v.clone()));
        }
    }
    envs.sort();
    envs.dedup();
    envs
}

pub(super) fn merge_transitive_link_search(
    dst: &mut BuildScriptDirectives,
    bs_map: &BTreeMap<String, BuildScriptDirectives>,
) {
    let mut seen: BTreeSet<String> = dst.link_search.iter().cloned().collect();
    for bs in bs_map.values() {
        for s in &bs.link_search {
            if seen.insert(s.clone()) {
                dst.link_search.push(s.clone());
            }
        }
    }
}

pub(super) fn build_root_tests(
    plan: &BuildPlan,
    built_libs: &BTreeMap<String, BuiltTarget>,
    bs_map: &BTreeMap<String, BuildScriptDirectives>,
    deps_dir: &Path,
    ctx: &BuildCtx<'_>,
    lib_only: bool,
    counts: (&mut usize, &mut usize, &mut usize, &mut usize),
    test_binaries: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let no_cbs = CompileCallbacks::default();
    let (compiled, cached, early_cutoff, wrapped) = counts;
    for root_id in &plan.root_ids {
        let Some(node) = plan.nodes.get(root_id) else {
            continue;
        };
        let bdeps = sorted_deps(
            node.build_deps
                .iter()
                .filter_map(|e| {
                    built_libs.get(&e.node_id).map(|bt| DepExtern {
                        alias: e.alias.clone(),
                        link_path: bt.artifact_path.clone(),
                        meta_path: bt.artifact_path.clone(),
                        cache_key: bt.cache_key.clone(),
                        iface_sha256: bt.iface_sha256.clone(),
                        rmeta_sha256: bt.rmeta_sha256.clone(),
                    })
                })
                .collect(),
        );
        let dep_link_envs = collect_dep_link_envs(plan, &node.deps, bs_map);
        let mut bs_dirs = ensure_build_script(
            node,
            &bdeps,
            &dep_link_envs,
            deps_dir,
            ctx.tc,
            ctx.profile_dir,
            ctx.cache_dir,
            ctx.release,
            ctx.prof_tag,
        )?;
        merge_transitive_link_search(&mut bs_dirs, bs_map);
        let mut seen_aliases = std::collections::BTreeSet::new();
        let ext_deps = sorted_deps(
            node.deps
                .iter()
                .chain(node.dev_deps.iter())
                .filter_map(|e| {
                    if !seen_aliases.insert((e.alias.clone(), e.node_id.clone())) {
                        return None;
                    }
                    built_libs.get(&e.node_id).map(|bt| DepExtern {
                        alias: e.alias.clone(),
                        link_path: bt.artifact_path.clone(),
                        meta_path: bt.artifact_path.clone(),
                        cache_key: bt.cache_key.clone(),
                        iface_sha256: bt.iface_sha256.clone(),
                        rmeta_sha256: bt.rmeta_sha256.clone(),
                    })
                })
                .collect(),
        );
        let mut all_deps = ext_deps.clone();
        if let Some(lib) = &node.lib
            && let Some(self_bt) = built_libs.get(root_id)
        {
            all_deps.push(DepExtern {
                alias: lib.name.clone(),
                link_path: self_bt.artifact_path.clone(),
                meta_path: self_bt.artifact_path.clone(),
                cache_key: self_bt.cache_key.clone(),
                iface_sha256: self_bt.iface_sha256.clone(),
                rmeta_sha256: self_bt.rmeta_sha256.clone(),
            });
            all_deps = sorted_deps(all_deps);
        }
        let mut run_one =
            |cn: &str, path: &Path, tag: String, out: PathBuf, ds: &[DepExtern]| -> Result<(), String> {
                let spec = TargetSpec {
                    crate_name: cn,
                    crate_type: "bin",
                    input_rs: path,
                    is_test: true,
                    target_tag: &tag,
                    out_bin_path: Some(&out),
                    host_override: false,
                };
                let bt = compile_one_target(node, &spec, ds, &bs_dirs, ctx, &no_cbs)?;
                record_counts(&bt, compiled, cached, early_cutoff, wrapped);
                test_binaries.push(bt.artifact_path);
                Ok(())
            };
        if let Some(lib) = &node.lib {
            run_one(
                &lib.name,
                &lib.path,
                format!("test_lib:{}", lib.name),
                deps_dir.join(format!("test_unit_{}", lib.name)),
                &ext_deps,
            )?;
        }
        if !lib_only {
            for b in &node.bins {
                let cn = b.name.replace('-', "_");
                run_one(
                    &cn,
                    &b.path,
                    format!("test_bin:{}", b.name),
                    deps_dir.join(format!("test_bin_{cn}")),
                    &all_deps,
                )?;
            }
            for it in &node.integration_tests {
                let cn = it.name.replace('-', "_");
                run_one(
                    &cn,
                    &it.path,
                    format!("test_int:{cn}"),
                    deps_dir.join(format!("test_int_{cn}")),
                    &all_deps,
                )?;
            }
        }
    }
    Ok(())
}

pub(super) fn invoke_rustc_or_zero(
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
