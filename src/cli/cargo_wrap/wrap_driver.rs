//! End-to-end crate shadow-tree compilation driver for `zero cargo`.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process::{Command, ExitCode};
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

pub(crate) fn wrap_and_compile(inv: &RustcInvocation) -> Result<Option<ExitCode>, String> {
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
    let shadow_dir = out_dir.join(format!("zero_wrap_{cname}_{crate_hash16}"));
    fs::create_dir_all(&shadow_dir).map_err(|e| format!("mkdir shadow_dir: {e}"))?;

    let tree = discover_crate_tree(input_rs)?;
    if tree.fns.iter().all(|f| !f.eligible) {
        return Ok(None);
    }

    let mir_path = shadow_dir.join(format!("{cname}.mir"));
    let mir_args = build_mir_emit_args(inv, &mir_path);
    let mir_out = Command::new(&inv.rustc_bin)
        .args(&mir_args)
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
    let lowered_pairs = parse_mir_crate_text(&mir_text).map_err(|e| format!("MIR parse: {e}"))?;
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
        let Some(df_idx) = match_discovered_fn(&tree, mname, &orig_mod.functions[fid]) else {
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
    let status = Command::new(&inv.rustc_bin)
        .args(&shadow_args)
        .status()
        .map_err(|e| format!("spawn shadow rustc: {e}"))?;
    if !status.success() {
        return Err(format!("shadow rustc exited with {}", status));
    }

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
