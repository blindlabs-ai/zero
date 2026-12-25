//! Pipelined ready-queue Kahn DAG execution (`.rmeta` overlap) and root bin/test builds.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex};
use std::thread;

use crate::cli::fp_contract::FpContractMode;

use super::build_script::{RustcToolchain, ensure_build_script, opt_profile_tag};
use super::compile::{
    BuildCtx, BuiltTarget, CompileCallbacks, DepExtern, TargetSpec, compile_one_target,
};
use super::compile_tests::{
    LibState, RootBinTask, build_root_tests, collect_dep_link_envs, collect_root_bin_tasks,
    merge_transitive_link_search, record_counts,
};
use super::plan::BuildPlan;
use super::policy::NativePolicy;
use super::schedule::{BinState, DagSched, NextWork, compute_svh_link_needed, pop_next_work};
pub use super::schedule::{compute_build_override_only, compute_cp_heights};
use super::trim_meta::probe_rustc_1101_caps;

/// Output of executing all DAG crates and root targets for a build plan.
#[derive(Clone, Debug)]
pub struct BuildExecSummary {
    pub total_crates: usize,
    pub compiled_crates: usize,
    pub skipped_cached: usize,
    pub early_cutoff_crates: usize,
    pub zero_wrapped_crates: usize,
    pub built_binaries: Vec<PathBuf>,
    pub test_binaries: Vec<PathBuf>,
    pub rustc_version: String,
}

/// Compiles all DAG crates with `.rmeta` pipelining, plus root binaries or test harnesses.
pub fn execute_build_plan(
    plan: &BuildPlan,
    tc: &RustcToolchain,
    release: bool,
    target_cpu: Option<&str>,
    fp_contract: FpContractMode,
    bin_filter: Option<&str>,
    build_tests: bool,
    lib_only: bool,
    cache_dir: &Path,
) -> Result<BuildExecSummary, String> {
    execute_build_plan_with_trim(
        plan,
        tc,
        release,
        target_cpu,
        fp_contract,
        bin_filter,
        build_tests,
        lib_only,
        cache_dir,
        true,
    )
}

/// Compiles all DAG crates with an explicit `trim_paths` flag.
pub fn execute_build_plan_with_trim(
    plan: &BuildPlan,
    tc: &RustcToolchain,
    release: bool,
    target_cpu: Option<&str>,
    fp_contract: FpContractMode,
    bin_filter: Option<&str>,
    build_tests: bool,
    lib_only: bool,
    cache_dir: &Path,
    trim_paths: bool,
) -> Result<BuildExecSummary, String> {
    let env_jobs = env::var("ZERO_NATIVE_JOBS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1);
    let (summary, _) = execute_build_plan_inner(
        plan,
        tc,
        release,
        target_cpu,
        fp_contract,
        bin_filter,
        build_tests,
        lib_only,
        cache_dir,
        trim_paths,
        env_jobs,
    )?;
    Ok(summary)
}

/// Executes `plan` with an explicit worker-count cap and returns sorted per-library SHA-256 digests.
pub fn execute_build_plan_with_workers(
    plan: &BuildPlan,
    tc: &RustcToolchain,
    release: bool,
    target_cpu: Option<&str>,
    fp_contract: FpContractMode,
    bin_filter: Option<&str>,
    build_tests: bool,
    lib_only: bool,
    cache_dir: &Path,
    worker_override: Option<usize>,
) -> Result<(BuildExecSummary, BTreeMap<String, String>), String> {
    execute_build_plan_inner(
        plan,
        tc,
        release,
        target_cpu,
        fp_contract,
        bin_filter,
        build_tests,
        lib_only,
        cache_dir,
        true,
        worker_override,
    )
}

fn execute_build_plan_inner(
    plan: &BuildPlan,
    tc: &RustcToolchain,
    release: bool,
    target_cpu: Option<&str>,
    fp_contract: FpContractMode,
    bin_filter: Option<&str>,
    build_tests: bool,
    lib_only: bool,
    cache_dir: &Path,
    trim_paths: bool,
    worker_override: Option<usize>,
) -> Result<(BuildExecSummary, BTreeMap<String, String>), String> {
    let prof_name = if release { "release" } else { "debug" };
    let profile_dir = plan.target_dir.join("zero-native").join(prof_name);
    let deps_dir = profile_dir.join("deps");
    fs::create_dir_all(&deps_dir).map_err(|e| format!("mkdir deps_dir: {e}"))?;
    let prof = if release { &plan.release_profile } else { &plan.dev_profile };
    let rustc_caps = probe_rustc_1101_caps(&tc.rustc_bin);
    let policy = NativePolicy {
        portable: target_cpu.is_none(),
        trim_paths,
        ..NativePolicy::for_release(release)
    }
    .finalize()
    .with_rustc_caps(&rustc_caps);
    let prof_tag = format!(
        "{}:{}",
        opt_profile_tag(release, prof),
        policy.cache_tag(target_cpu, prof)
    );
    let bin_tasks = collect_root_bin_tasks(plan, bin_filter, build_tests, lib_only);
    let svh_link_needed = compute_svh_link_needed(plan, &bin_tasks, build_tests);
    let ctx = BuildCtx {
        plan,
        tc,
        profile_dir: &profile_dir,
        deps_dir: &deps_dir,
        cache_dir,
        release,
        target_cpu,
        prof,
        prof_tag: &prof_tag,
        fp_contract,
        trim_paths: policy.trim_paths,
        rustc_caps,
        svh_link_needed: &svh_link_needed,
    };

    let host_overrides = compute_build_override_only(plan);
    let cp_heights = compute_cp_heights(plan);
    let (mut lib_states, mut lib_order) = (BTreeMap::new(), Vec::new());
    for wave in &plan.waves {
        for id in wave {
            let has_lib = plan.nodes.get(id).is_some_and(|n| n.lib.is_some());
            lib_states.insert(
                id.clone(),
                if has_lib { LibState::Pending } else { LibState::Done(None) },
            );
            if has_lib {
                lib_order.push(id.clone());
            }
        }
    }
    lib_order.sort_by(|a, b| {
        let ha = cp_heights.get(a).copied().unwrap_or(0);
        let hb = cp_heights.get(b).copied().unwrap_or(0);
        hb.cmp(&ha).then_with(|| a.cmp(b))
    });

    let bin_states: Vec<BinState> = (0..bin_tasks.len()).map(|_| BinState::Pending).collect();
    let total_tasks = lib_order.len() + bin_tasks.len();
    let avail = thread::available_parallelism().map(std::num::NonZeroUsize::get).unwrap_or(4);
    let workers = match worker_override {
        Some(n) => n.max(1).min(total_tasks.max(1)),
        None => avail.max(2).min(24).min(total_tasks.max(1)),
    };
    let sched = (
        Mutex::new(DagSched {
            libs: lib_states,
            bs_dirs: BTreeMap::new(),
            lib_order,
            bins: bin_states,
            active_bins: 0,
            first_err: None,
        }),
        Condvar::new(),
    );

    thread::scope(|s| {
        for _ in 0..workers {
            let (sched_ref, ctx_ref, bins_ref, ho_ref) = (&sched, &ctx, &bin_tasks, &host_overrides);
            s.spawn(move || loop {
                let work = {
                    let mut g = sched_ref.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    loop {
                        match pop_next_work(&mut g, ctx_ref.plan, bins_ref, workers) {
                            NextWork::Wait => {
                                g = sched_ref.1.wait(g).unwrap_or_else(std::sync::PoisonError::into_inner);
                            }
                            other => break other,
                        }
                    }
                };
                match work {
                    NextWork::Exit | NextWork::Wait => break,
                    NextWork::Lib(id, deps, bdeps) => {
                        let is_ho = ho_ref.contains(&id);
                        let res = compile_lib_pipelined(&id, &deps, &bdeps, is_ho, ctx_ref, sched_ref);
                        let mut g = sched_ref.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        match res {
                            Ok(bt) => {
                                g.libs.insert(id, LibState::Done(Some(bt)));
                            }
                            Err(e) if g.first_err.is_none() => g.first_err = Some(e),
                            Err(_) => {}
                        }
                        sched_ref.1.notify_all();
                    }
                    NextWork::Bin(idx, deps, bdeps) => {
                        let res = compile_root_bin_pipelined(
                            &bins_ref[idx],
                            &deps,
                            &bdeps,
                            ctx_ref,
                            sched_ref,
                        );
                        let mut g = sched_ref.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        g.active_bins = g.active_bins.saturating_sub(1);
                        match res {
                            Ok(bt) => g.bins[idx] = BinState::Done(bt),
                            Err(e) if g.first_err.is_none() => g.first_err = Some(e),
                            Err(_) => {}
                        }
                        sched_ref.1.notify_all();
                    }
                }
            });
        }
    });

    let final_st = sched.0.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(err) = final_st.first_err {
        return Err(err);
    }

    let (mut compiled, mut cached, mut early_cutoff, mut wrapped) = (0, 0, 0, 0);
    let mut built_libs = BTreeMap::new();
    let mut lib_digests = BTreeMap::new();
    for (id, ls) in final_st.libs {
        if let LibState::Done(Some(bt)) = ls {
            record_counts(&bt, &mut compiled, &mut cached, &mut early_cutoff, &mut wrapped);
            lib_digests.insert(id.clone(), bt.artifact_sha256.clone());
            built_libs.insert(id, bt);
        }
    }
    let mut built_binaries = Vec::new();
    for bs in final_st.bins {
        if let BinState::Done(bt) = bs {
            record_counts(&bt, &mut compiled, &mut cached, &mut early_cutoff, &mut wrapped);
            built_binaries.push(bt.artifact_path);
        }
    }
    let mut test_binaries = Vec::new();
    if build_tests {
        let counts = (&mut compiled, &mut cached, &mut early_cutoff, &mut wrapped);
        build_root_tests(
            plan,
            &built_libs,
            &final_st.bs_dirs,
            &deps_dir,
            &ctx,
            lib_only,
            counts,
            &mut test_binaries,
        )?;
    }
    Ok((
        BuildExecSummary {
            total_crates: plan.nodes.len(),
            compiled_crates: compiled,
            skipped_cached: cached,
            early_cutoff_crates: early_cutoff,
            zero_wrapped_crates: wrapped,
            built_binaries,
            test_binaries,
            rustc_version: tc.version_text.clone(),
        },
        lib_digests,
    ))
}

fn compile_lib_pipelined(
    id: &str,
    deps: &[DepExtern],
    build_deps: &[DepExtern],
    host_override: bool,
    ctx: &BuildCtx<'_>,
    sched: &(Mutex<DagSched>, Condvar),
) -> Result<BuiltTarget, String> {
    let node = ctx.plan.nodes.get(id).ok_or_else(|| format!("missing DAG node `{id}`"))?;
    let lib = node.lib.as_ref().ok_or_else(|| format!("missing lib target on `{id}`"))?;
    let dep_link_envs = {
        let g = sched.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        collect_dep_link_envs(ctx.plan, &node.deps, &g.bs_dirs)
    };
    let bs_dirs = ensure_build_script(
        node,
        build_deps,
        &dep_link_envs,
        ctx.deps_dir,
        ctx.tc,
        ctx.profile_dir,
        ctx.cache_dir,
        ctx.release,
        ctx.prof_tag,
    )?;
    if !bs_dirs.metadata.is_empty() || !bs_dirs.link_search.is_empty() {
        let mut g = sched.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        g.bs_dirs.insert(id.to_owned(), bs_dirs.clone());
    }
    let ct = if lib.proc_macro { "proc-macro" } else { "rlib" };
    let tag = format!("lib:{}", lib.name);
    let spec = TargetSpec {
        crate_name: &lib.name,
        crate_type: ct,
        input_rs: &lib.path,
        is_test: false,
        target_tag: &tag,
        out_bin_path: None,
        host_override: host_override && ctx.release,
    };
    let id_owned = id.to_owned();
    let on_rmeta_cb = |rmeta_path: PathBuf,
                       rlib_path: PathBuf,
                       cache_key: String,
                       iface_sha256: String,
                       rmeta_sha256: String| {
        let mut g = sched.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if matches!(g.libs.get(&id_owned), Some(LibState::Running)) {
            g.libs.insert(
                id_owned.clone(),
                LibState::MetaReady {
                    rmeta_path,
                    rlib_path,
                    cache_key,
                    iface_sha256,
                    rmeta_sha256,
                },
            );
            sched.1.notify_all();
        }
    };
    let cbs = CompileCallbacks {
        on_rmeta: (!lib.proc_macro).then_some(&on_rmeta_cb as &super::compile::RmetaReadyFn<'_>),
        before_link: None,
    };
    compile_one_target(node, &spec, deps, &bs_dirs, ctx, &cbs)
}

fn compile_root_bin_pipelined(
    task: &RootBinTask,
    deps: &[DepExtern],
    build_deps: &[DepExtern],
    ctx: &BuildCtx<'_>,
    sched: &(Mutex<DagSched>, Condvar),
) -> Result<BuiltTarget, String> {
    let node = ctx.plan.nodes.get(&task.root_id).ok_or_else(|| format!("missing root node `{}`", task.root_id))?;
    let (dep_link_envs, bs_snapshot) = {
        let g = sched.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        (collect_dep_link_envs(ctx.plan, &node.deps, &g.bs_dirs), g.bs_dirs.clone())
    };
    let mut bs_dirs = ensure_build_script(
        node,
        build_deps,
        &dep_link_envs,
        ctx.deps_dir,
        ctx.tc,
        ctx.profile_dir,
        ctx.cache_dir,
        ctx.release,
        ctx.prof_tag,
    )?;
    merge_transitive_link_search(&mut bs_dirs, &bs_snapshot);
    let cn = task.bin_name.replace('-', "_");
    let out = ctx.profile_dir.join(&task.bin_name);
    let tag = format!("bin:{}", task.bin_name);
    let spec = TargetSpec {
        crate_name: &cn,
        crate_type: "bin",
        input_rs: &task.bin_path,
        is_test: false,
        target_tag: &tag,
        out_bin_path: Some(&out),
        host_override: false,
    };
    let wait_rlibs = || -> Result<(), String> {
        let mut g = sched.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if let Some(err) = &g.first_err {
                return Err(err.clone());
            }
            if g.libs.values().all(LibState::is_done) {
                return Ok(());
            }
            g = sched.1.wait(g).unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    };
    let cbs = CompileCallbacks { on_rmeta: None, before_link: Some(&wait_rlibs) };
    compile_one_target(node, &spec, deps, &bs_dirs, ctx, &cbs)
}
