//! Fast isolated-stub MIR emission for self-contained candidate kernels (`~35 ms` vs full-crate MIR).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::Command;

use crate::fe::mir_bridge::parse_mir_crate_text;
use crate::ir::Function;

use super::args::{RustcInvocation, should_emit_overflow_checks_off};
use super::discover::{CrateTree, DiscoveredFn};

const LOOP_TOKENS: &[&str] = &[
    "for ",
    "while ",
    "loop",
    ".iter",
    ".chunks",
    ".windows",
    ".bytes",
    ".chars",
    ".zip",
    ".fold",
    ".sum",
    ".all",
    ".any",
    ".position",
    ".find",
    ".rposition",
    "count_ones",
    "leading_zeros",
    "trailing_zeros",
];

/// Returns `true` when `f` is an eligible non-entry function whose body has a loop/iterator candidate.
#[must_use]
pub(super) fn is_candidate_loop_fn(tree: &CrateTree, f: &DiscoveredFn) -> bool {
    if !f.eligible || f.params.is_empty() || f.fn_name == "main" {
        return false;
    }
    let body = &tree.files[f.file_idx].source[f.body_start..f.body_end];
    LOOP_TOKENS.iter().any(|t| body.contains(t))
}

fn is_stub_safe_fn(tree: &CrateTree, f: &DiscoveredFn) -> bool {
    if f.params.iter().any(|p| p.name == "self" || p.ty.contains("Self"))
        || f.ret_ty.contains("Self")
    {
        return false;
    }
    let body = &tree.files[f.file_idx].source[f.body_start..f.body_end];
    !body.contains("crate::")
        && !body.contains("super::")
        && !body.contains("self.")
        && !body.contains("Self::")
        && !body.contains("unsafe")
        && !body.contains("std::fs")
        && !body.contains("std::io")
        && !body.contains("println!")
        && !body.contains("eprintln!")
        && !body.contains("format!")
        && !body.contains("log::")
}

fn collect_simple_file_consts(src: &str) -> String {
    let mut out = String::new();
    for raw in src.lines() {
        let t = raw.trim();
        let is_const = t.starts_with("const ")
            || t.starts_with("pub const ")
            || t.starts_with("pub(crate) const ");
        let is_static = (t.starts_with("static ")
            || t.starts_with("pub static ")
            || t.starts_with("pub(crate) static "))
            && !t.contains("static mut ");
        let is_type = t.starts_with("type ")
            || t.starts_with("pub type ")
            || t.starts_with("pub(crate) type ");
        if (is_const || is_static || is_type)
            && t.ends_with(';')
            && !t.contains("crate::")
            && !t.contains("super::")
            && !t.contains("Self")
            && !t.contains('<')
        {
            let _ = writeln!(out, "    {t}");
        }
    }
    out
}

/// Attempts fast zero-dependency MIR emission for self-contained candidate kernels.
///
/// Returns `Some((lowered_pairs, mir_name_to_df_idx))` only when every candidate loop
/// function in `tree` is included and compiles cleanly under `rustc --emit=mir`; otherwise
/// returns `None` so the caller falls back transparently to full-crate `rustc --emit=mir`.
pub(super) fn try_isolated_stub_mir(
    inv: &RustcInvocation,
    tree: &CrateTree,
    shadow_dir: &Path,
) -> Option<(Vec<(String, Function)>, BTreeMap<String, usize>)> {
    let mut loop_names_by_file: BTreeMap<usize, BTreeSet<&str>> = BTreeMap::new();
    for f in &tree.fns {
        if is_candidate_loop_fn(tree, f) {
            if !is_stub_safe_fn(tree, f) {
                return None;
            }
            loop_names_by_file
                .entry(f.file_idx)
                .or_default()
                .insert(f.fn_name.as_str());
        }
    }
    if loop_names_by_file.is_empty() {
        return None;
    }

    let mut by_file: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (df_idx, f) in tree.fns.iter().enumerate() {
        if !f.eligible || f.params.is_empty() || f.fn_name == "main" {
            continue;
        }
        let is_loop = is_candidate_loop_fn(tree, f);
        let calls_loop = !is_loop
            && is_stub_safe_fn(tree, f)
            && loop_names_by_file.get(&f.file_idx).is_some_and(|names| {
                let body = &tree.files[f.file_idx].source[f.body_start..f.body_end];
                names.iter().any(|n| body.contains(n))
            });
        if is_loop || calls_loop {
            by_file.entry(f.file_idx).or_default().push(df_idx);
        }
    }

    let mut stub_src = String::new();
    let mut name_map: BTreeMap<String, usize> = BTreeMap::new();
    let mut global_names = BTreeSet::new();
    for (file_idx, idxs) in &by_file {
        let file = &tree.files[*file_idx];
        let _ = writeln!(stub_src, "pub mod __zf_{file_idx} {{");
        stub_src.push_str(&collect_simple_file_consts(&file.source));
        for &df_idx in idxs {
            let f = &tree.fns[df_idx];
            if !global_names.insert(f.fn_name.as_str()) {
                return None;
            }
            let body = &file.source[f.body_start..f.body_end];
            let mut params_str = String::new();
            for (pi, p) in f.params.iter().enumerate() {
                if pi > 0 {
                    params_str.push_str(", ");
                }
                if p.mut_kw_span.is_some() {
                    params_str.push_str("mut ");
                }
                let _ = write!(params_str, "{}: {}", p.name, p.ty);
            }
            let ret_clause = if f.ret_ty.trim().is_empty() || f.ret_ty.trim() == "()" {
                String::new()
            } else {
                format!(" -> {}", f.ret_ty)
            };
            let _ = writeln!(stub_src, "    pub fn {}({params_str}){ret_clause} {body}", f.fn_name);
            name_map.insert(f.fn_name.clone(), df_idx);
            name_map.insert(format!("__zf_{file_idx}::{}", f.fn_name), df_idx);
        }
        stub_src.push_str("}\n");
    }

    let stub_rs = shadow_dir.join("zero_stub.rs");
    let stub_mir = shadow_dir.join("zero_stub.mir");
    fs::write(&stub_rs, &stub_src).ok()?;
    let mut args = vec![
        "--crate-type=lib".to_owned(),
        "--crate-name".to_owned(),
        "zero_stub".to_owned(),
        "--edition".to_owned(),
        inv.edition.clone(),
        "--emit=mir".to_owned(),
        "-C".to_owned(),
        "opt-level=0".to_owned(),
        "-A".to_owned(),
        "warnings".to_owned(),
    ];
    if should_emit_overflow_checks_off(&inv.raw_args) {
        args.extend(["-C".to_owned(), "overflow-checks=off".to_owned()]);
    }
    args.extend([
        "-o".to_owned(),
        stub_mir.to_string_lossy().into_owned(),
        stub_rs.to_string_lossy().into_owned(),
    ]);
    let out = Command::new(&inv.rustc_bin).args(&args).output().ok()?;
    if !out.status.success() {
        if super::profit::trace_enabled() {
            eprintln!(
                "zero-wrap: stub_mir fallback ({}): {}",
                inv.crate_name.as_deref().unwrap_or("?"),
                String::from_utf8_lossy(&out.stderr).lines().next().unwrap_or("")
            );
        }
        return None;
    }
    if super::profit::trace_enabled() {
        eprintln!(
            "zero-wrap: stub_mir hit ({}, fns={})",
            inv.crate_name.as_deref().unwrap_or("?"),
            global_names.len()
        );
    }
    let mir_text = fs::read_to_string(&stub_mir).ok()?;
    let lowered = parse_mir_crate_text(&mir_text).ok()?;
    Some((lowered, name_map))
}
