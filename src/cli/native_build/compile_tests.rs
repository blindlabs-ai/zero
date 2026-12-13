//! Root integration/unit test compilation and shared dep sorting for native builds.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::build_script::ensure_build_script;
use super::compile::{
    BuildCtx, BuiltTarget, CompileCallbacks, DepExtern, TargetSpec, compile_one_target,
};
use super::plan::BuildPlan;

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
    wrapped: &mut usize,
) {
    if bt.cached {
        *cached += 1;
    } else {
        *compiled += 1;
    }
    if bt.zero_wrapped {
        *wrapped += 1;
    }
}

pub(super) fn build_root_tests(
    plan: &BuildPlan,
    built_libs: &BTreeMap<String, BuiltTarget>,
    deps_dir: &Path,
    ctx: &BuildCtx<'_>,
    counts: (&mut usize, &mut usize, &mut usize),
    test_binaries: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let no_cbs = CompileCallbacks::default();
    let (compiled, cached, wrapped) = counts;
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
        let ext_deps = sorted_deps(
            node.deps
                .iter()
                .filter_map(|e| {
                    built_libs.get(&e.node_id).map(|bt| DepExtern {
                        alias: e.alias.clone(),
                        link_path: bt.artifact_path.clone(),
                        meta_path: bt.artifact_path.clone(),
                        cache_key: bt.cache_key.clone(),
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
                };
                let bt = compile_one_target(node, &spec, ds, &bs_dirs, ctx, &no_cbs)?;
                record_counts(&bt, compiled, cached, wrapped);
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
    Ok(())
}
