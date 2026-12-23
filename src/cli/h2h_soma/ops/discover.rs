//! Deterministic whole-crate discovery of unmodified pure `native_elf` functions (`0` `HostEffect`).

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use crate::audit::scanner::{load_crate_sources, scan_module_items};
use crate::fe::{compile_crate_via_rustc_mir, parse_rust_fn_permissive, parse_rust_kernel};
use crate::ir::{
    Function, MODULE_MULTI_VERSION_L1I_CAP_BYTES, Op, RvsdgModule, compute_bottom_up_scc_order,
};
use crate::opt::leaf_inline::{
    MAX_CALLER_INLINED_NODES, inline_module_pure_leaves_scc_budgeted,
};
use crate::opt::monoid_vec::classify_monoid_theta;

use super::super::consts::{DEFAULT_SOMA_DIR, FALLBACK_HERMETIC_DIR};
use super::super::types::SomaReplayCandidate;
use super::replay::has_counterfactual_and_compiles;

/// Resolves the target directory for `--h2h-soma-replay`, falling back to `crates/zero-ir/src`
/// when `/tmp/soma-audit/crates` is absent in hermetic CI environments.
pub fn resolve_replay_dir(dir: Option<&Path>) -> Result<(PathBuf, bool), String> {
    if let Some(d) = dir {
        if !d.exists() {
            return Err(format!("replay directory does not exist: {}", d.display()));
        }
        return Ok((d.to_path_buf(), false));
    }
    let default = Path::new(DEFAULT_SOMA_DIR);
    if default.exists() {
        return Ok((default.to_path_buf(), false));
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let ws_fallback = manifest_dir.join(FALLBACK_HERMETIC_DIR);
    if ws_fallback.exists() {
        return Ok((ws_fallback, true));
    }
    let rel = PathBuf::from(FALLBACK_HERMETIC_DIR);
    if rel.exists() {
        return Ok((rel, true));
    }
    Err(format!(
        "neither {} nor {} exists",
        DEFAULT_SOMA_DIR, FALLBACK_HERMETIC_DIR
    ))
}

fn dir_rs_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if p.file_name().is_some_and(|n| n == "target") {
                    continue;
                }
                stack.push(p);
            } else if p.extension().is_some_and(|e| e == "rs")
                && let Ok(meta) = entry.metadata()
            {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

pub(crate) fn collect_crate_roots(dir: &Path) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let manifest = cur.join("Cargo.toml");
        if manifest.is_file() {
            roots.push(cur);
            continue;
        }
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        let mut subdirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir() && p.file_name().is_some_and(|n| n != "target"))
            .collect();
        subdirs.sort();
        for sub in subdirs {
            stack.push(sub);
        }
    }
    if roots.is_empty() {
        let mut anc = Some(dir);
        while let Some(p) = anc {
            if p.join("Cargo.toml").is_file() {
                roots.push(p.to_path_buf());
                break;
            }
            anc = p.parent();
        }
    }
    roots.sort_by_key(|p| (dir_rs_bytes(p), p.to_string_lossy().into_owned()));
    roots
}

fn is_pure_replayable_ir(func: &Function) -> bool {
    if func.params.is_empty() {
        return false;
    }
    if func
        .nodes
        .iter()
        .any(|n| matches!(n.op, Op::HostEffect { .. }))
    {
        return false;
    }
    let root = &func.regions[func.root_region];
    if root.results.len() != 1 {
        return false;
    }
    let ret_ty = func.nodes[root.results[0]].ty;
    if !ret_ty.is_int() {
        return false;
    }
    for p in &func.params {
        if let Some(bid) = p.buf {
            let Some(b) = func.bufs.get(usize::from(bid)) else {
                return false;
            };
            if !b.elem_ty.is_int() {
                return false;
            }
        } else if !p.ty.is_mem_token() && !p.ty.is_int() {
            return false;
        }
    }
    func.validate().is_ok()
}

fn short_fn_ident(mir_name: &str) -> &str {
    mir_name.rsplit("::").next().unwrap_or(mir_name)
}

fn extract_impl_file_hint(mir_name: &str) -> Option<&str> {
    let at_pos = mir_name.find("<impl at ")?;
    let rest = &mir_name[at_pos + "<impl at ".len()..];
    let colon = rest.find(':')?;
    Some(&rest[..colon])
}

fn resolve_source_location(
    mir_name: &str,
    crate_root: &Path,
    fn_locations: &[(String, String, usize)],
) -> (String, usize) {
    let short = short_fn_ident(mir_name);
    if let Some(hint) = extract_impl_file_hint(mir_name) {
        let mut matched_line = 1usize;
        for (full, file, line) in fn_locations {
            if short_fn_ident(full) == short && file.ends_with(hint) {
                matched_line = *line;
                return (file.clone(), matched_line);
            }
        }
        return (crate_root.join(hint).display().to_string(), matched_line);
    }
    for (full, file, line) in fn_locations {
        if short_fn_ident(full) == short {
            return (file.clone(), *line);
        }
    }
    (crate_root.display().to_string(), 1)
}

fn index_crate_fn_locations(crate_root: &Path) -> Vec<(String, String, usize)> {
    let src_dir = crate_root.join("src");
    let scan_root = if src_dir.is_dir() {
        src_dir.as_path()
    } else {
        crate_root
    };
    let Ok(sources) = load_crate_sources(scan_root, &[], true) else {
        return Vec::new();
    };
    let mut locs = Vec::new();
    for (file, src) in sources {
        let scan = scan_module_items(&src, true);
        for f in scan.fns {
            locs.push((f.full_name, file.clone(), f.line));
        }
    }
    locs
}

fn inline_pure_leaves_before_purity_filter(name: String, functions: &mut [Function]) {
    if functions.len() < 2 {
        return;
    }
    let originals = functions.to_vec();
    let mut module = RvsdgModule {
        name,
        functions: originals.clone(),
        entry: 0,
    };
    let sccs = compute_bottom_up_scc_order(&module);
    inline_module_pure_leaves_scc_budgeted(
        &mut module.functions,
        &sccs,
        MAX_CALLER_INLINED_NODES,
        MODULE_MULTI_VERSION_L1I_CAP_BYTES / 4,
        None,
    );
    for ((dst, orig), cand) in functions
        .iter_mut()
        .zip(originals)
        .zip(module.functions)
    {
        if !is_pure_replayable_ir(&orig)
            && cand.validate().is_ok()
            && is_pure_replayable_ir(&cand)
        {
            *dst = cand;
        }
    }
}

/// Discovers up to `max_fns` unmodified pure `native_elf` functions under `dir`.
pub fn discover_native_elf_candidates(
    dir: &Path,
    max_fns: usize,
) -> Result<Vec<SomaReplayCandidate>, String> {
    let mut out = Vec::new();
    let mut seen_names = BTreeSet::new();

    if let Ok(sources) = load_crate_sources(dir, &[], true) {
        for (file, src) in sources {
            if out.len() >= max_fns {
                return Ok(out);
            }
            let lines: Vec<&str> = src.lines().collect();
            let scan = scan_module_items(&src, true);
            let mut meta = Vec::with_capacity(scan.fns.len());
            let mut funcs = Vec::with_capacity(scan.fns.len());
            for f in scan.fns {
                let start = f.line.saturating_sub(1);
                let end = f.end_line.min(lines.len());
                if start >= end {
                    continue;
                }
                let fn_src = lines[start..end].join("\n");
                if let Ok(func) = parse_rust_kernel(&fn_src) {
                    meta.push((f.full_name, f.line));
                    funcs.push(func);
                }
            }
            inline_pure_leaves_before_purity_filter(file.clone(), &mut funcs);
            for ((fn_name, line), func) in meta.into_iter().zip(funcs) {
                if out.len() >= max_fns {
                    return Ok(out);
                }
                if seen_names.contains(&fn_name) {
                    continue;
                }
                if is_pure_replayable_ir(&func)
                    && has_counterfactual_and_compiles(&func, out.len() as u64)
                {
                    seen_names.insert(fn_name.clone());
                    out.push(SomaReplayCandidate {
                        fn_name,
                        source_file: file.clone(),
                        line,
                        frontend: "kernel_fe",
                        func,
                    });
                }
            }
        }
    }

    for crate_root in collect_crate_roots(dir) {
        if out.len() >= max_fns {
            break;
        }
        let Ok(mir_fns) = compile_crate_via_rustc_mir(&crate_root) else {
            continue;
        };
        let mut mir_names = Vec::with_capacity(mir_fns.len());
        let mut mir_ir = Vec::with_capacity(mir_fns.len());
        for (mir_name, func) in mir_fns {
            mir_names.push(mir_name);
            mir_ir.push(func);
        }
        inline_pure_leaves_before_purity_filter(crate_root.display().to_string(), &mut mir_ir);
        let fn_locs = index_crate_fn_locations(&crate_root);
        for (mir_name, func) in mir_names.into_iter().zip(mir_ir) {
            if out.len() >= max_fns {
                break;
            }
            if mir_name.contains("{closure") || seen_names.contains(&mir_name) {
                continue;
            }
            if !is_pure_replayable_ir(&func) {
                continue;
            }
            let (source_file, line) = resolve_source_location(&mir_name, &crate_root, &fn_locs);
            if !dir_matches_source(dir, &source_file) {
                continue;
            }
            if has_counterfactual_and_compiles(&func, out.len() as u64) {
                seen_names.insert(mir_name.clone());
                out.push(SomaReplayCandidate {
                    fn_name: mir_name,
                    source_file,
                    line,
                    frontend: "rustc_mir",
                    func,
                });
            }
        }
    }

    if out.is_empty() {
        return Err(format!(
            "no replayable pure native_elf functions found under {}",
            dir.display()
        ));
    }
    Ok(out)
}

fn dir_matches_source(dir: &Path, source_file: &str) -> bool {
    let dir_str = dir.to_string_lossy();
    if source_file.contains(dir_str.as_ref()) {
        return true;
    }
    let Ok(cd) = fs::canonicalize(dir) else {
        return true;
    };
    let Ok(cs) = fs::canonicalize(source_file) else {
        return true;
    };
    cs.starts_with(cd)
}

/// Counts full-corpus `(total_fns_scanned, total_loop_fns, monoid_hits)` under `dir`
/// without early truncation at `max_fns`.
pub(crate) fn scan_soma_denominator_stats(dir: &Path) -> (usize, usize, usize) {
    let mut total_fns_scanned = 0usize;
    let mut total_loop_fns = 0usize;
    let mut monoid_hits = 0usize;
    let mut seen_loops = BTreeSet::new();

    if let Ok(sources) = load_crate_sources(dir, &[], true) {
        for (file, src) in &sources {
            let lines: Vec<&str> = src.lines().collect();
            let scan = scan_module_items(src, true);
            for f in scan.fns {
                total_fns_scanned += 1;
                let start = f.doc_start_line.saturating_sub(1).min(lines.len());
                let end = f.end_line.min(lines.len());
                if start >= end {
                    continue;
                }
                let fn_src = lines[start..end].join("\n");
                let lowered = parse_rust_kernel(&fn_src)
                    .ok()
                    .filter(|ir| ir.validate().is_ok())
                    .or_else(|| {
                        parse_rust_fn_permissive(&fn_src)
                            .ok()
                            .filter(|ir| ir.validate().is_ok())
                    });
                if let Some(ir) = lowered
                    && ir.nodes.iter().any(|n| matches!(n.op, Op::Theta { .. }))
                {
                    seen_loops.insert(format!("{file}:{}:{}", f.line, f.full_name));
                    total_loop_fns += 1;
                    if classify_monoid_theta(&ir).is_some() {
                        monoid_hits += 1;
                    }
                }
            }
        }
    }

    for crate_root in collect_crate_roots(dir) {
        let Ok(mir_fns) = compile_crate_via_rustc_mir(&crate_root) else {
            continue;
        };
        let fn_locs = index_crate_fn_locations(&crate_root);
        for (mir_name, func) in mir_fns {
            if mir_name.contains("{closure") || mir_name.contains("{constant") {
                continue;
            }
            if !func.nodes.iter().any(|n| matches!(n.op, Op::Theta { .. })) {
                continue;
            }
            let (source_file, line) = resolve_source_location(&mir_name, &crate_root, &fn_locs);
            if !dir_matches_source(dir, &source_file) {
                continue;
            }
            let short = short_fn_ident(&mir_name);
            let already_counted = seen_loops.iter().any(|k| {
                k.starts_with(&format!("{source_file}:{line}:"))
                    || k.ends_with(&format!(":{short}"))
            });
            if already_counted {
                continue;
            }
            total_loop_fns += 1;
            if classify_monoid_theta(&func).is_some() {
                monoid_hits += 1;
            }
        }
    }
    total_fns_scanned = total_fns_scanned.max(total_loop_fns);
    (total_fns_scanned, total_loop_fns, monoid_hits)
}
