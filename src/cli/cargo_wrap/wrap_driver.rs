//! End-to-end crate shadow-tree compilation driver for `zero cargo`.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::cli::archive::{emit_unix_ar_archive, verify_unix_ar_archive};
use crate::fe::mir_bridge::parse_mir_crate_text;
use crate::ir::RvsdgModule;
use crate::ir::util::sha256_hex;

use super::args::{RustcInvocation, build_mir_emit_args, build_shadow_rustc_args};
use super::bridge::BridgeFnSpec;
use super::bridge_emit::{
    compile_bridge_rlib, emit_hybrid_body, emit_inline_unsafe_body, emit_safe_bridge_body,
};
use super::depinfo::rewrite_dep_info;
use super::discover::discover_crate_tree;
use super::splice::{BodySplice, write_shadow_tree};
use super::tv_cache::TvReceiptCache;
use super::wrap_compile::{compile_with_spill_rollback, match_discovered_fn, write_manifest};
use super::{bridge_emit, profit};

/// Optional native-build hooks for in-process pipelining (`rmeta` notification and link barrier).
#[derive(Default)]
pub(crate) struct WrapPipelineHooks<'a> {
    pub(crate) extra_envs: &'a [(String, String)],
    pub(crate) mir_extern_overrides: &'a [(String, PathBuf)],
    pub(crate) before_shadow_link: Option<&'a (dyn Fn() -> Result<(), String> + Sync)>,
    pub(crate) on_rmeta: Option<&'a (dyn Fn(PathBuf) + Sync)>,
}

/// Extracts `"artifact":"..."` from a rustc `--json=artifacts` metadata line.
pub(crate) fn parse_rustc_rmeta_artifact(line: &str) -> Option<PathBuf> {
    if !line.contains("\"$message_type\":\"artifact\"") || !line.contains("\"emit\":\"metadata\"") {
        return None;
    }
    let key = "\"artifact\":\"";
    let start = line.find(key)? + key.len();
    let rest = &line[start..];
    let mut path = String::with_capacity(rest.len());
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        if c == '"' {
            break;
        }
        if c == '\\' {
            if let Some(esc) = chars.next() {
                path.push(esc);
            }
        } else {
            path.push(c);
        }
    }
    (!path.is_empty()).then(|| PathBuf::from(path))
}

/// Runs `rustc` streaming JSON stderr lines so `on_rmeta` fires immediately on `.rmeta` emission.
pub(crate) fn run_rustc_streamed(
    rustc_bin: &Path,
    args: &[String],
    envs: &[(String, String)],
    on_rmeta: Option<&(dyn Fn(PathBuf) + Sync)>,
) -> Result<(), String> {
    let mut cmd = Command::new(rustc_bin);
    cmd.args(args).envs(envs.iter().cloned());
    if let Some(cb) = on_rmeta {
        let mut child = cmd
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawn rustc: {e}"))?;
        let mut diag = String::new();
        let mut emitted = false;
        if let Some(stderr) = child.stderr.take() {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                if !emitted
                    && let Some(p) = parse_rustc_rmeta_artifact(&line)
                {
                    emitted = true;
                    cb(p);
                } else if !line.contains("\"$message_type\":\"artifact\"") {
                    if !diag.is_empty() {
                        diag.push('\n');
                    }
                    diag.push_str(&line);
                }
            }
        }
        let status = child.wait().map_err(|e| format!("wait rustc: {e}"))?;
        if !status.success() {
            return Err(format!("rustc exited with {status}:\n{diag}"));
        }
        Ok(())
    } else {
        let out = cmd.output().map_err(|e| format!("spawn rustc: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "rustc exited with {}:\n{}",
                out.status,
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        Ok(())
    }
}

fn has_candidate_kernel_body(tree: &super::discover::CrateTree) -> bool {
    tree.fns
        .iter()
        .any(|f| super::stub_mir::is_candidate_loop_fn(tree, f))
}

fn apply_mir_extern_overrides(mir_args: &mut [String], overrides: &[(String, PathBuf)]) {
    if overrides.is_empty() {
        return;
    }
    let mut i = 0usize;
    while i + 1 < mir_args.len() {
        if mir_args[i] == "--extern"
            && let Some((alias, _)) = mir_args[i + 1].split_once('=')
            && let Some((_, meta_path)) = overrides.iter().find(|(a, _)| a == alias)
        {
            mir_args[i + 1] = format!("{alias}={}", meta_path.display());
            i += 2;
            continue;
        }
        i += 1;
    }
}

pub(crate) fn wrap_and_compile(inv: &RustcInvocation) -> Result<Option<ExitCode>, String> {
    wrap_and_compile_with_hooks(inv, &WrapPipelineHooks::default())
}

pub(crate) fn wrap_and_compile_with_hooks(
    inv: &RustcInvocation,
    hooks: &WrapPipelineHooks<'_>,
) -> Result<Option<ExitCode>, String> {
    let cname = inv.crate_name.as_deref().ok_or("missing crate-name")?;
    let input_rs = inv.input_rs.as_deref().ok_or("missing input rs")?;
    let out_dir = inv
        .out_dir
        .clone()
        .or_else(|| {
            inv.out_file
                .as_ref()
                .and_then(|p| p.parent().map(Path::to_path_buf))
        })
        .ok_or("missing out-dir")?;
    let key_str = format!(
        "{cname}:{}:{}:{}",
        input_rs.display(),
        inv.extra_filename,
        inv.crate_types.join(",")
    );
    let crate_hash16 = sha256_hex(key_str.as_bytes())[..16].to_owned();

    let tree = discover_crate_tree(input_rs)?;
    if tree.fns.iter().all(|f| !f.eligible)
        || (!profit::wrap_all_enabled() && !has_candidate_kernel_body(&tree))
    {
        return Ok(None);
    }

    let shadow_dir = out_dir.join(format!("zero_wrap_{cname}_{crate_hash16}"));
    fs::create_dir_all(&shadow_dir).map_err(|e| format!("mkdir shadow_dir: {e}"))?;

    let (lowered_pairs, stub_name_map) = if !profit::wrap_all_enabled()
        && let Some(fast) = super::stub_mir::try_isolated_stub_mir(inv, &tree, &shadow_dir)
    {
        (fast.0, Some(fast.1))
    } else {
        let mir_path = shadow_dir.join(format!("{cname}.mir"));
        let mut mir_args = build_mir_emit_args(inv, &mir_path);
        apply_mir_extern_overrides(&mut mir_args, hooks.mir_extern_overrides);
        let mir_out = Command::new(&inv.rustc_bin)
            .args(&mir_args)
            .envs(hooks.extra_envs.iter().cloned())
            .output()
            .map_err(|e| format!("spawn rustc --emit=mir: {e}"))?;
        if !mir_out.status.success() {
            return Err(format!(
                "rustc --emit=mir failed: {}",
                String::from_utf8_lossy(&mir_out.stderr)
            ));
        }
        let mir_text = fs::read_to_string(&mir_path)
            .map_err(|e| format!("read MIR {}: {e}", mir_path.display()))?;
        let pairs = parse_mir_crate_text(&mir_text).map_err(|e| format!("MIR parse: {e}"))?;
        (pairs, None)
    };
    let mut rvsdg_fns = Vec::with_capacity(lowered_pairs.len());
    let mut mir_names = Vec::with_capacity(lowered_pairs.len());
    for (mn, f) in lowered_pairs {
        mir_names.push(mn);
        rvsdg_fns.push(f);
    }
    let orig_mod = RvsdgModule {
        name: cname.to_owned(),
        functions: rvsdg_fns,
        entry: 0,
    };

    let mut seen_df = BTreeMap::new();
    let mut work_items: Vec<(usize, usize, String)> = Vec::new();
    let trace = profit::trace_enabled();
    for (fid, mname) in mir_names.iter().enumerate() {
        let df_opt = if let Some(ref sm) = stub_name_map {
            sm.get(mname).copied()
        } else {
            match_discovered_fn(&tree, mname, &orig_mod.functions[fid])
        };
        let Some(df_idx) = df_opt else {
            if trace {
                eprintln!("zero-wrap: skip {mname} (unmatched_fn)");
            }
            continue;
        };
        if !tree.fns[df_idx].eligible || seen_df.contains_key(&df_idx) {
            if trace {
                let why = if !tree.fns[df_idx].eligible {
                    "ineligible_sig"
                } else {
                    "duplicate_df"
                };
                eprintln!("zero-wrap: skip {mname} ({why})");
            }
            continue;
        }
        seen_df.insert(df_idx, ());
        work_items.push((fid, df_idx, mname.clone()));
    }

    // Parallel compilation & Z3 TV (verified schedule-invariant in agda/ZeroCompileQuotient.agda).
    let tv_cache = TvReceiptCache::for_out_dir(&out_dir);
    let max_threads = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(6)
        .min(work_items.len().max(1));
    let next_idx = AtomicUsize::new(0);
    let mut ordered_results: Vec<(usize, Option<super::wrap_compile::CompiledKernel>)> =
        if max_threads <= 1 {
            work_items
                .iter()
                .enumerate()
                .map(|(ord, (fid, df_idx, mname))| {
                    let res = match compile_with_spill_rollback(
                        &tree,
                        &orig_mod,
                        *fid,
                        *df_idx,
                        &tree.fns[*df_idx],
                        &crate_hash16,
                        &tv_cache,
                    ) {
                        Ok(opt) => opt,
                        Err(e) => {
                            if trace {
                                eprintln!("zero-wrap: skipped {mname}: {e}");
                            }
                            None
                        }
                    };
                    (ord, res)
                })
                .collect()
        } else {
            let tree_ref = &tree;
            let mod_ref = &orig_mod;
            let hash_ref = crate_hash16.as_str();
            let cache_ref = &tv_cache;
            let work_ref = &work_items;
            let next_ref = &next_idx;
            thread::scope(|s| {
                let handles: Vec<_> = (0..max_threads)
                    .map(|_| {
                        s.spawn(move || {
                            let mut local = Vec::new();
                            loop {
                                let ord = next_ref.fetch_add(1, Ordering::Relaxed);
                                if ord >= work_ref.len() {
                                    break;
                                }
                                let (fid, df_idx, ref mname) = work_ref[ord];
                                let res = match compile_with_spill_rollback(
                                    tree_ref,
                                    mod_ref,
                                    fid,
                                    df_idx,
                                    &tree_ref.fns[df_idx],
                                    hash_ref,
                                    cache_ref,
                                ) {
                                    Ok(opt) => opt,
                                    Err(e) => {
                                        if trace {
                                            eprintln!("zero-wrap: skipped {mname}: {e}");
                                        }
                                        None
                                    }
                                };
                                local.push((ord, res));
                            }
                            local
                        })
                    })
                    .collect();
                let mut merged = Vec::with_capacity(work_items.len());
                for h in handles {
                    if let Ok(chunk) = h.join() {
                        merged.extend(chunk);
                    }
                }
                merged
            })
        };
    ordered_results.sort_by_key(|(ord, _)| *ord);
    let kernels: Vec<_> = ordered_results.into_iter().filter_map(|(_, k)| k).collect();

    if kernels.is_empty() {
        return Ok(None);
    }

    let ar_members: Vec<(String, &[u8])> = kernels
        .iter()
        .map(|k| (format!("{}.o", k.symbol_name), k.elf_bytes.as_slice()))
        .collect();
    let ar_refs: Vec<(&str, &[u8])> = ar_members.iter().map(|(n, b)| (n.as_str(), *b)).collect();
    let ar_bytes = emit_unix_ar_archive(&ar_refs)?;
    let ar_sha = verify_unix_ar_archive(&ar_bytes)?.archive_sha256;
    let ar_path = shadow_dir.join(format!("libzero_wrap_{crate_hash16}.a"));
    fs::write(&ar_path, &ar_bytes).map_err(|e| format!("write archive: {e}"))?;
    let _ = write_manifest(&shadow_dir, &ar_path, &ar_sha, &kernels)?;

    let forbid_unsafe = tree.forbid_unsafe || inv.has_unsafe_forbid_flag;
    let bridge_crate = format!("__zero_wrap_bridge_{crate_hash16}");
    let bridge_rlib = if forbid_unsafe {
        let specs: Vec<&BridgeFnSpec> = kernels.iter().map(|k| &k.spec).collect();
        Some(compile_bridge_rlib(
            &inv.rustc_bin,
            &inv.edition,
            &shadow_dir,
            &out_dir,
            &crate_hash16,
            &specs,
        )?)
    } else {
        None
    };

    let splices: Vec<BodySplice> = kernels
        .iter()
        .enumerate()
        .map(|(idx, k)| {
            let df = &tree.fns[k.df_idx];
            let file_src = &tree.files[df.file_idx].source;
            let orig_body = &file_src[df.body_start..df.body_end];
            let orig_nl = orig_body.bytes().filter(|&b| b == b'\n').count();
            let bridge_opt = forbid_unsafe.then_some(bridge_crate.as_str());
            let inline_ok =
                bridge_emit::should_inject_inline(df, file_src, orig_body, k.allow_inline_wrap);
            let mask_cutoff = !inline_ok && k.mask_cutoff;
            let (body, preserve_param_mut, inject_inline) = if let Some(hybrid) =
                emit_hybrid_body(bridge_opt, idx, &k.spec, orig_body, mask_cutoff)
            {
                (hybrid, true, inline_ok)
            } else if forbid_unsafe {
                (
                    emit_safe_bridge_body(&bridge_crate, idx, &k.spec, orig_nl),
                    false,
                    false,
                )
            } else {
                (emit_inline_unsafe_body(&k.spec, orig_nl), false, false)
            };
            BodySplice {
                fn_idx: k.df_idx,
                replacement_body: body,
                preserve_param_mut,
                inject_inline,
            }
        })
        .collect();

    let shadow_plan = write_shadow_tree(&tree, &shadow_dir, &splices)?;
    let shadow_args = build_shadow_rustc_args(
        inv,
        &shadow_plan.shadow_root_input,
        &shadow_plan.shadow_src_root,
        &shadow_dir,
        &tree.orig_root_dir,
        &crate_hash16,
        bridge_rlib.as_deref(),
        !forbid_unsafe,
    );
    if let Some(wait_fn) = hooks.before_shadow_link {
        wait_fn()?;
    }
    run_rustc_streamed(
        &inv.rustc_bin,
        &shadow_args,
        hooks.extra_envs,
        hooks.on_rmeta,
    )
    .map_err(|e| format!("shadow {e}"))?;

    if let Some(dep_path) = inv.dep_info_path()
        && let Ok(zero_exe) = env::current_exe()
    {
        rewrite_dep_info(
            &dep_path,
            &shadow_plan.path_pairs,
            &shadow_plan.shadow_src_root,
            &tree.orig_root_dir,
            &zero_exe,
        )?;
    }

    Ok(Some(ExitCode::SUCCESS))
}
