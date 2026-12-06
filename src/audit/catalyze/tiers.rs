//! Three-tier universal frontend intake (`kernel_fe` -> batch `rustc` MIR -> permissive
//! source fallback) feeding every lowered RVSDG through the single real
//! `zero-opt -> zero-asm -> zero-tcb::verify_all` pipeline.
//!
//! Fail-closed law: the first frontend tier that produces an RVSDG `Function` decides the
//! verdict. If `zero-opt`, `zero-asm`, or `zero-tcb` rejects it, the function is censored;
//! neither another frontend tier nor the lexical fallback prover may rescue it.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::asm::{compile_aarch64_object, compile_wasm32, compile_x86_64_object, select_function};
use crate::fe::{compile_crate_via_rustc_mir, parse_rust_fn_permissive, parse_rust_kernel};
use crate::ir::{ArchProfile, DangerSignal, Function, RvsdgModule};
use crate::opt::fixpoint::audit_fast::prove_audit_fast;
use crate::opt::prove_and_optimize;
use crate::tcb::verify_all;

use super::effects::AuditEffectSummary;
use super::{BlockerKind, CompiledKernelCert};
use crate::audit::scanner::{ScannedFn, parallel_map_indexed};
use crate::audit::tissue::TissueKind;

/// Frontend tier that produced the RVSDG certified (or censored) by `zero-tcb`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FrontendTier {
    /// Strict standalone `kernel_fe` numeric-kernel grammar.
    KernelFe,
    /// Compiler-resolved batch `rustc --emit=mir` lowering.
    RustcMir,
    /// Unexpanded-source permissive fallback (`parse_rust_fn_permissive`).
    PermissiveSource,
}

impl FrontendTier {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KernelFe => "kernel_fe",
            Self::RustcMir => "rustc_mir",
            Self::PermissiveSource => "permissive_source",
        }
    }
}

/// Pipeline rejection: blocker kind, hot spills, and human-readable detail.
pub(crate) type Rejection = (BlockerKind, usize, String);

/// Maps a `zero-opt` / `zero-asm` / `zero-tcb` danger signal onto a censoring blocker.
#[must_use]
pub(crate) fn blocker_for_signal(sig: &DangerSignal) -> BlockerKind {
    match sig {
        DangerSignal::FaultOob { .. } => BlockerKind::UnguardedIndex,
        DangerSignal::FaultDiv0 { .. } => BlockerKind::UnguardedDiv,
        DangerSignal::FaultShift { .. } => BlockerKind::UnguardedShift,
        DangerSignal::RegisterSpill { .. } => BlockerKind::RegisterSpill,
        _ => BlockerKind::PipelineRejected,
    }
}

fn reject(stage: &str, fn_name: &str, sig: &DangerSignal) -> Rejection {
    (
        blocker_for_signal(sig),
        0,
        format!("{stage} rejected {fn_name}: {sig}"),
    )
}

/// Shared per-function context for the real pipeline.
pub(crate) struct PipelineCtx<'a> {
    pub file: &'a str,
    pub fn_name: &'a str,
    pub line: usize,
    pub tissue: TissueKind,
    pub arch: ArchProfile,
}

/// Threshold above which `prove_audit_fast` (sub-O(N^2) 0D fixpoint without `aegraph`)
/// replaces full e-graph saturation.
const COMPACT_KERNEL_NODES: usize = 160;
const COMPACT_KERNEL_REGIONS: usize = 20;

/// Runs `ir_func` through `zero-opt -> zero-asm -> zero-tcb::verify_all`.
pub(crate) fn run_real_pipeline(
    ctx: &PipelineCtx<'_>,
    ir_func: Function,
    tier: FrontendTier,
) -> Result<CompiledKernelCert, Rejection> {
    let fn_name = ctx.fn_name;
    let arch = ctx.arch;
    let effects = AuditEffectSummary::from_function(&ir_func);
    let host_effects = effects.host_effect_ops();
    let total_nodes = effects.total_ops();
    let effect_density_permille = if total_nodes > 0 {
        ((host_effects as u128 * 1000) / total_nodes as u128) as u32
    } else {
        0
    };
    let opt = if ir_func.nodes.len() > COMPACT_KERNEL_NODES
        || ir_func.regions.len() > COMPACT_KERNEL_REGIONS
    {
        prove_audit_fast(&ir_func, arch)
    } else {
        prove_and_optimize(&ir_func, arch)
    }
    .map_err(|s| reject("zero-opt", fn_name, &s))?;
    let hot = opt.reg_map.hot_spills;
    if hot > 0 {
        return Err((
            BlockerKind::RegisterSpill,
            hot,
            format!("chordal RA spilled {hot} hot-loop values on {fn_name}"),
        ));
    }
    let lowered = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        arch,
    )
    .map_err(|s| reject("zero-asm select_function", fn_name, &s))?;
    let (code_bytes, equiv) = match arch {
        ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512 => {
            let c = compile_x86_64_object(&lowered)
                .map_err(|s| reject("zero-asm x86_64 emit", fn_name, &s))?;
            (c.code_bytes.len(), c.witness)
        }
        ArchProfile::Aarch64Neon => {
            let c = compile_aarch64_object(&lowered)
                .map_err(|s| reject("zero-asm aarch64 emit", fn_name, &s))?;
            (c.code_bytes.len(), c.witness)
        }
        ArchProfile::Wasm32Simd128 => {
            let c = compile_wasm32(&lowered)
                .map_err(|s| reject("zero-asm wasm32 emit", fn_name, &s))?;
            (c.wasm_bytes.len(), c.witness)
        }
    };
    let cold_spills = opt.reg_map.stack_slots.len().max(opt.reg_map.spills);
    let in_mod = RvsdgModule::single(ir_func);
    let opt_mod = RvsdgModule::single(opt.optimized.func);
    let proof = verify_all(
        &in_mod,
        &opt_mod,
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &equiv,
    )
    .map_err(|s| reject("zero-tcb verify_all", fn_name, &s))?;
    Ok(CompiledKernelCert {
        file: ctx.file.to_owned(),
        fn_name: fn_name.to_owned(),
        line: ctx.line,
        tissue: ctx.tissue,
        arch,
        code_bytes,
        obligations_checked: proof.obligations_checked,
        rewrite_steps_checked: proof.rewrite_steps_checked,
        spill_count: hot,
        hot_spills: hot,
        cold_spills,
        frontend: tier,
        host_effects,
        total_nodes,
        effect_density_permille,
        effects,
        proof_tier: proof.trust_boundary.proof_tier,
        trust_boundary: proof.trust_boundary,
    })
}

/// Selects the first frontend tier that lowers `fn_src` (or the matched MIR body) to RVSDG.
/// Returns `None` only when no tier produces a `Function`.
#[must_use]
pub(crate) fn lower_with_tiers(
    fn_src: &str,
    mir_fn: Option<&Function>,
) -> Option<(Function, FrontendTier)> {
    if let Ok(f) = parse_rust_kernel(fn_src)
        && f.validate().is_ok()
    {
        return Some((f, FrontendTier::KernelFe));
    }
    if let Some(f) = mir_fn.filter(|f| f.validate().is_ok()) {
        return Some((f.clone(), FrontendTier::RustcMir));
    }
    parse_rust_fn_permissive(fn_src)
        .ok()
        .filter(|f| f.validate().is_ok())
        .map(|f| (f, FrontendTier::PermissiveSource))
}

/// Per-crate index of batch-lowered MIR functions keyed by source location.
#[derive(Debug, Default)]
pub(crate) struct MirIndex {
    crate_root: PathBuf,
    funcs: Vec<Function>,
    /// `(path suffix, impl line, method name) -> funcs index`.
    impls: BTreeMap<(String, usize, String), usize>,
    /// `(path suffix, method name) -> Vec<(impl line, funcs index)>`.
    impls_by_path_method: BTreeMap<(String, String), Vec<(usize, usize)>>,
    /// `(mir module segs, type name, method name) -> funcs index` (`None` when ambiguous).
    trait_impls_scoped: BTreeMap<(Vec<String>, String, String), Option<usize>>,
    /// `(type name, method name) -> funcs index` (`None` when ambiguous).
    trait_impls: BTreeMap<(String, String), Option<usize>>,
    /// `fn short_name -> Vec<(mir module segs, Option<funcs index>)>`.
    frees_by_name: BTreeMap<String, Vec<(Vec<String>, Option<usize>)>>,
    /// `short_name -> Vec<(full_mir_name, funcs index)>` for controlled fallback.
    by_short_name: BTreeMap<String, Vec<(String, usize)>>,
    /// Number of files in this crate declaring a free function with `short_name`.
    free_fn_file_counts: BTreeMap<String, usize>,
}

fn crate_rel_mod_segs(crate_root: &Path, canon_file: &Path) -> Vec<String> {
    let rel = canon_file.strip_prefix(crate_root).unwrap_or(canon_file);
    let mut comps: Vec<String> = rel
        .components()
        .filter_map(|c| match c {
            std::path::Component::Normal(s) => s.to_str().map(str::to_owned),
            _ => None,
        })
        .collect();
    if let Some(src_pos) = comps.iter().rposition(|s| s == "src") {
        if crate_root.as_os_str().is_empty() || src_pos == 0 {
            comps.drain(..=src_pos);
        }
    }
    if let Some(last) = comps.last_mut() {
        if let Some(stem) = last.strip_suffix(".rs") {
            *last = stem.to_owned();
        }
        if matches!(last.as_str(), "lib" | "main" | "mod") {
            comps.pop();
        }
    }
    comps
}

fn strip_type_modifiers(mut lhs: &str) -> &str {
    loop {
        lhs = lhs.trim();
        if let Some(rest) = lhs.strip_prefix('&') {
            lhs = rest.trim_start();
            if let Some(after_lt) = lhs.strip_prefix('\'') {
                lhs = after_lt
                    .split_once(char::is_whitespace)
                    .map_or("", |(_, r)| r)
                    .trim_start();
            }
            lhs = lhs.strip_prefix("mut ").unwrap_or(lhs);
            continue;
        }
        if let Some(rest) = lhs
            .strip_prefix("*const ")
            .or_else(|| lhs.strip_prefix("*mut "))
            .or_else(|| lhs.strip_prefix("impl "))
        {
            lhs = rest;
            continue;
        }
        break;
    }
    lhs
}

fn extract_trait_impl_key(name: &str) -> Option<(Vec<String>, String, String)> {
    let start = name.find('<')?;
    let mod_prefix = name[..start].trim_end_matches("::");
    let mod_segs: Vec<String> = if mod_prefix.is_empty() {
        Vec::new()
    } else {
        mod_prefix.split("::").map(str::to_owned).collect()
    };
    let mut depth = 0usize;
    let mut close = None;
    for (off, ch) in name[start..].char_indices() {
        match ch {
            '<' => depth += 1,
            '>' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    close = Some(start + off);
                    break;
                }
            }
            _ => {}
        }
    }
    let close_idx = close?;
    let inside = &name[start + 1..close_idx];
    let tail = name[close_idx + 1..].strip_prefix("::")?;
    if tail.contains("::") {
        return None;
    }
    let lhs = strip_type_modifiers(inside.split(" as ").next()?.trim());
    let stripped = lhs.split('<').next().unwrap_or(lhs).trim();
    let ty_ident = stripped.rsplit("::").next()?.trim();
    if ty_ident.is_empty() {
        return None;
    }
    Some((mod_segs, ty_ident.to_owned(), tail.to_owned()))
}

fn insert_scoped_slot(
    map: &mut BTreeMap<(Vec<String>, String, String), Option<usize>>,
    key: (Vec<String>, String, String),
    slot: usize,
) {
    map.entry(key)
        .and_modify(|v| *v = None)
        .or_insert(Some(slot));
}

fn match_mod_suffix<'a, T>(
    expected_mod: &[String],
    candidates: impl Iterator<Item = (&'a [String], Option<T>)>,
) -> Option<T>
where
    T: Copy,
{
    let items: Vec<(&[String], Option<T>)> = candidates.collect();
    let exact: Vec<Option<T>> = items
        .iter()
        .filter(|(segs, _)| *segs == expected_mod)
        .map(|(_, v)| *v)
        .collect();
    if exact.len() == 1 {
        return exact[0];
    }
    let mut best_len = 0usize;
    let mut suffix_hits: Vec<Option<T>> = Vec::new();
    for &(segs, v) in &items {
        if !segs.is_empty() && expected_mod.ends_with(segs) {
            if segs.len() > best_len {
                best_len = segs.len();
                suffix_hits.clear();
                suffix_hits.push(v);
            } else if segs.len() == best_len {
                suffix_hits.push(v);
            }
        }
    }
    if suffix_hits.len() == 1 {
        return suffix_hits[0];
    }
    None
}

fn short_mir_ident(name: &str) -> &str {
    name.rsplit("::").next().unwrap_or(name)
}

fn mir_name_matches_file(mir_name: &str, canon_file: &Path, file_mod: &[String]) -> bool {
    if let Some(rest) = mir_name.split("<impl at ").nth(1)
        && let Some((loc, _)) = rest.split_once('>')
        && let Some((path, _)) = loc.split_once(':')
    {
        return canon_file.ends_with(path);
    }
    let prefix = mir_name.split('<').next().unwrap_or(mir_name);
    let mut segs: Vec<&str> = prefix.split("::").filter(|s| !s.is_empty()).collect();
    if !mir_name.contains('<') && !segs.is_empty() {
        segs.pop();
    }
    if segs.is_empty() || segs.len() > file_mod.len() {
        return false;
    }
    let tail = &file_mod[file_mod.len() - segs.len()..];
    segs.iter().zip(tail.iter()).all(|(a, b)| *a == b.as_str())
}

impl MirIndex {
    fn build(
        crate_root: PathBuf,
        lowered: Vec<(String, Function)>,
        free_fn_file_counts: BTreeMap<String, usize>,
    ) -> Self {
        let mut idx = Self {
            crate_root,
            free_fn_file_counts,
            ..Self::default()
        };
        for (name, func) in lowered {
            if name.contains("{closure") || name.contains("{constant") {
                continue;
            }
            let slot = idx.funcs.len();
            if let Some(rest) = name.split("<impl at ").nth(1) {
                let Some((loc, tail)) = rest.split_once('>') else {
                    continue;
                };
                let Some(method) = tail.strip_prefix("::").filter(|m| !m.contains("::")) else {
                    continue;
                };
                let mut parts = loc.split(':');
                let (Some(path), Some(line)) = (parts.next(), parts.next()) else {
                    continue;
                };
                let Ok(line) = line.trim().parse::<usize>() else {
                    continue;
                };
                idx.impls
                    .insert((path.to_owned(), line, method.to_owned()), slot);
                idx.impls_by_path_method
                    .entry((path.to_owned(), method.to_owned()))
                    .or_default()
                    .push((line, slot));
            } else if let Some((mod_segs, ty_ident, method)) = extract_trait_impl_key(&name) {
                let unscoped = mod_segs.is_empty();
                insert_scoped_slot(
                    &mut idx.trait_impls_scoped,
                    (mod_segs, ty_ident.clone(), method.clone()),
                    slot,
                );
                if unscoped {
                    idx.trait_impls
                        .entry((ty_ident, method))
                        .and_modify(|v| *v = None)
                        .or_insert(Some(slot));
                }
            } else {
                let mut segs: Vec<&str> = name.split("::").collect();
                let Some(fname) = segs.pop() else {
                    continue;
                };
                let prefix: Vec<String> = segs.into_iter().map(str::to_owned).collect();
                let list = idx.frees_by_name.entry(fname.to_owned()).or_default();
                if let Some((_, existing)) = list.iter_mut().find(|(p, _)| *p == prefix) {
                    *existing = None;
                } else {
                    list.push((prefix, Some(slot)));
                }
            }
            let short = short_mir_ident(&name);
            idx.by_short_name
                .entry(short.to_owned())
                .or_default()
                .push((name, slot));
            idx.funcs.push(func);
        }
        idx
    }

    fn lookup_free(&self, expected_mod: &[String], short_name: &str) -> Option<&Function> {
        let candidates = self.frees_by_name.get(short_name)?;
        if let Some(slot) = match_mod_suffix(
            expected_mod,
            candidates.iter().map(|(segs, v)| (segs.as_slice(), *v)),
        ) {
            return self.funcs.get(slot);
        }
        let file_count = self
            .free_fn_file_counts
            .get(short_name)
            .copied()
            .unwrap_or(0);
        if file_count <= 1 {
            let empty_hits: Vec<Option<usize>> = candidates
                .iter()
                .filter(|(segs, _)| segs.is_empty())
                .map(|(_, v)| *v)
                .collect();
            if empty_hits.len() == 1 {
                return empty_hits[0].and_then(|i| self.funcs.get(i));
            }
        }
        None
    }

    fn lookup_short_fallback(
        &self,
        canon_file: &Path,
        file_mod: &[String],
        func: &ScannedFn,
    ) -> Option<&Function> {
        let candidates = self.by_short_name.get(&func.short_name)?;
        let file_count = self
            .free_fn_file_counts
            .get(&func.short_name)
            .copied()
            .unwrap_or(0);
        if let Some((_, slot)) = candidates.iter().find(|(nm, _)| {
            nm == &func.full_name
                && (mir_name_matches_file(nm, canon_file, file_mod)
                    || (!nm.contains("<impl at ")
                        && !nm.contains("::")
                        && (file_mod.is_empty() || file_count <= 1)))
        }) {
            return self.funcs.get(*slot);
        }
        if let Some((_, slot)) = candidates
            .iter()
            .find(|(nm, _)| mir_name_matches_file(nm, canon_file, file_mod))
        {
            return self.funcs.get(*slot);
        }
        if candidates.len() == 1
            && file_count <= 1
            && !candidates[0].0.contains("<impl at ")
            && !candidates[0].0.contains("::")
        {
            return self.funcs.get(candidates[0].1);
        }
        None
    }

    /// Finds the MIR body for `func` declared in `canon_file` using `masked_lines`.
    #[must_use]
    pub(crate) fn lookup_masked(
        &self,
        canon_file: &Path,
        masked_lines: &[&str],
        func: &ScannedFn,
    ) -> Option<&Function> {
        let file_mod = crate_rel_mod_segs(&self.crate_root, canon_file);
        if func.full_name == func.short_name {
            return self
                .lookup_free(&file_mod, &func.short_name)
                .or_else(|| self.lookup_short_fallback(canon_file, &file_mod, func));
        }

        let parent_path = func
            .full_name
            .strip_suffix(&format!("::{}", func.short_name))
            .unwrap_or("");
        let impl_line = enclosing_impl_line(masked_lines, func.line);
        if let Some(impl_line) = impl_line {
            if let Some(hit) = self
                .impls
                .iter()
                .find(|((path, line, name), _)| {
                    *line == impl_line && *name == func.short_name && canon_file.ends_with(path)
                })
                .and_then(|(_, &i)| self.funcs.get(i))
            {
                return Some(hit);
            }
            for ((path, method), entries) in &self.impls_by_path_method {
                if *method == func.short_name && canon_file.ends_with(path) {
                    let near: Vec<usize> = entries
                        .iter()
                        .filter(|(line, _)| *line <= func.line && line.abs_diff(impl_line) <= 12)
                        .map(|(_, slot)| *slot)
                        .collect();
                    if near.len() == 1 {
                        return self.funcs.get(near[0]);
                    }
                    if entries.len() == 1 {
                        return self.funcs.get(entries[0].1);
                    }
                }
            }
        }

        let parent = parent_path.rsplit("::").next().unwrap_or("");
        if !parent.is_empty() {
            let scoped_hits = self
                .trait_impls_scoped
                .iter()
                .filter(|((_, ty, method), _)| ty == parent && method == &func.short_name)
                .map(|((segs, _, _), v)| (segs.as_slice(), *v));
            if let Some(slot) = match_mod_suffix(&file_mod, scoped_hits) {
                return self.funcs.get(slot);
            }
            if let Some(Some(i)) = self
                .trait_impls
                .get(&(parent.to_owned(), func.short_name.clone()))
            {
                return self.funcs.get(*i);
            }
            let mut mod_plus_parent = file_mod.clone();
            for seg in parent_path.split("::").filter(|s| !s.is_empty()) {
                mod_plus_parent.push(seg.to_owned());
            }
            if let Some(hit) = self.lookup_free(&mod_plus_parent, &func.short_name) {
                return Some(hit);
            }
            if let Some(candidates) = self.frees_by_name.get(&func.short_name) {
                let parent_hits: Vec<Option<usize>> = candidates
                    .iter()
                    .filter(|(segs, _)| {
                        segs.last().is_some_and(|s| s == parent)
                            && (segs.len() <= 1 || file_mod.ends_with(&segs[..segs.len() - 1]))
                    })
                    .map(|(_, v)| *v)
                    .collect();
                if parent_hits.len() == 1 {
                    return parent_hits[0].and_then(|i| self.funcs.get(i));
                }
            }
        }
        if impl_line.is_none()
            && let Some(hit) = self.lookup_free(&file_mod, &func.short_name)
        {
            return Some(hit);
        }
        self.lookup_short_fallback(canon_file, &file_mod, func)
    }

    /// Finds the MIR body for `func` declared in `canon_file` (masks raw source lines once).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn lookup(
        &self,
        canon_file: &Path,
        lines: &[&str],
        func: &ScannedFn,
    ) -> Option<&Function> {
        let joined = lines.join("\n");
        let masked_bytes = crate::audit::scanner::mask_rust_source(joined.as_bytes());
        let masked_str = String::from_utf8_lossy(&masked_bytes);
        let masked_lines: Vec<&str> = masked_str.lines().collect();
        self.lookup_masked(canon_file, &masked_lines, func)
    }
}

fn is_impl_header_line(trimmed: &str) -> bool {
    trimmed == "impl"
        || trimmed.starts_with("impl ")
        || trimmed.starts_with("impl<")
        || trimmed.starts_with("impl/*")
        || trimmed.starts_with("unsafe impl")
        || trimmed == "unsafe"
}

fn is_non_impl_boundary(trimmed: &str) -> bool {
    trimmed.starts_with("trait ")
        || trimmed.starts_with("pub trait ")
        || trimmed.starts_with("pub(") && trimmed.contains(" trait ")
        || trimmed.starts_with("mod ")
        || trimmed.starts_with("pub mod ")
}

fn enclosing_impl_line(lines: &[&str], fn_line: usize) -> Option<usize> {
    let mut l = fn_line.saturating_sub(1).min(lines.len());
    let mut brace_balance = 0isize;
    while l > 0 {
        let raw = lines[l - 1];
        let t = raw.trim_start();
        if !t.starts_with("//") {
            for ch in raw.bytes() {
                if ch == b'}' {
                    brace_balance += 1;
                } else if ch == b'{' {
                    brace_balance -= 1;
                }
            }
        }
        if brace_balance < 0 {
            if is_impl_header_line(t) {
                return Some(l);
            }
            if is_non_impl_boundary(t) {
                return None;
            }
        } else if is_impl_header_line(t) && !raw.contains('}') {
            // Multi-line impl header where `{` sits on a later line before `fn_line`.
            let mut k = l;
            let mut saw_lbrace = false;
            while k < fn_line.min(lines.len()) {
                if lines[k - 1].contains('{') {
                    saw_lbrace = true;
                    break;
                }
                k += 1;
            }
            if saw_lbrace && brace_balance <= 0 {
                return Some(l);
            }
        } else if is_non_impl_boundary(t) && brace_balance <= 0 {
            return None;
        }
        l -= 1;
    }
    None
}

/// Batch MIR indices keyed by Cargo crate root.
#[derive(Debug, Default)]
pub(crate) struct CrateMirMap {
    roots: Vec<(PathBuf, MirIndex)>,
}

impl CrateMirMap {
    /// Returns the MIR index for the crate owning `canon_file`.
    #[must_use]
    pub(crate) fn for_file(&self, canon_file: &Path) -> Option<&MirIndex> {
        self.roots
            .iter()
            .filter(|(root, _)| canon_file.starts_with(root))
            .max_by_key(|(root, _)| root.components().count())
            .map(|(_, idx)| idx)
    }

    #[must_use]
    pub(crate) fn mir_fn_count(&self) -> usize {
        self.roots.iter().map(|(_, idx)| idx.funcs.len()).sum()
    }

    #[must_use]
    pub(crate) fn file_context<'a>(
        &'a self,
        file: &str,
        src: &str,
    ) -> (PathBuf, Option<&'a MirIndex>, String) {
        let canon = fs::canonicalize(file).unwrap_or_else(|_| PathBuf::from(file));
        let mir = self.for_file(&canon);
        let masked = if mir.is_some() {
            let bytes = crate::audit::scanner::mask_rust_source(src.as_bytes());
            String::from_utf8_lossy(&bytes).into_owned()
        } else {
            String::new()
        };
        (canon, mir, masked)
    }
}

fn is_package_manifest(dir: &Path) -> bool {
    fs::read_to_string(dir.join("Cargo.toml")).is_ok_and(|t| t.contains("[package]"))
}

fn crate_root_of(file: &Path) -> Option<PathBuf> {
    file.ancestors()
        .skip(1)
        .take(8)
        .find(|d| is_package_manifest(d))
        .map(Path::to_path_buf)
}

fn collect_free_fn_names(src: &str) -> Vec<String> {
    let scan = crate::audit::scanner::scan_module_items(src, true);
    let mut names: Vec<String> = scan
        .fns
        .into_iter()
        .filter(|f| f.full_name == f.short_name)
        .map(|f| f.short_name)
        .collect();
    names.sort();
    names.dedup();
    names
}

/// Discovers Cargo crate roots for `files`, runs ONE batch cached
/// `compile_crate_via_rustc_mir` per crate root, and indexes the lowered MIR.
#[must_use]
pub(crate) fn build_crate_mir_map_verbose(
    files: &[(String, String)],
    verbose: bool,
) -> CrateMirMap {
    let mut groups: BTreeMap<PathBuf, BTreeMap<String, usize>> = BTreeMap::new();
    for (path, src) in files {
        let Ok(canon) = fs::canonicalize(path) else {
            continue;
        };
        if let Some(root) = crate_root_of(&canon) {
            let counts = groups.entry(root).or_default();
            for fname in collect_free_fn_names(src) {
                *counts.entry(fname).or_insert(0) += 1;
            }
        }
    }
    let roots: Vec<(PathBuf, BTreeMap<String, usize>)> = groups.into_iter().collect();
    let total_roots = roots.len();
    let built = parallel_map_indexed(&roots, |idx, (root, fn_counts)| {
        if verbose {
            let name = root.file_name().and_then(|s| s.to_str()).unwrap_or("crate");
            eprintln!("[soma-exec] mir {}/{} crate={name}", idx + 1, total_roots);
        }
        let lowered = compile_crate_via_rustc_mir(root).ok()?;
        Some((
            root.clone(),
            MirIndex::build(root.clone(), lowered, fn_counts.clone()),
        ))
    });
    CrateMirMap {
        roots: built.into_iter().flatten().collect(),
    }
}

/// Discovers Cargo crate roots for `files`, runs ONE batch cached
/// `compile_crate_via_rustc_mir` per crate root, and indexes the lowered MIR.
#[must_use]
pub(crate) fn build_crate_mir_map(files: &[(String, String)]) -> CrateMirMap {
    build_crate_mir_map_verbose(files, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_fn(name: &str) -> Function {
        Function::new(name)
    }

    fn scanned(short: &str, full: &str, line: usize) -> ScannedFn {
        ScannedFn {
            short_name: short.to_owned(),
            full_name: full.to_owned(),
            line,
            end_line: line + 3,
            doc_start_line: line,
            is_async: false,
            is_unsafe: false,
            is_const: false,
            is_pub: true,
            has_self: true,
            sig_range: (0, 0),
            params_range: (0, 0),
            ret_range: (0, 0),
            body_range: (0, 0),
        }
    }

    fn assert_mir_case(
        mir_entries: &[(&str, &str)],
        counts: &[(&str, usize)],
        lookups: &[(&str, &str, &str, &str)],
    ) {
        let idx = MirIndex::build(
            PathBuf::from("/crate"),
            mir_entries
                .iter()
                .map(|&(k, v)| (k.to_owned(), dummy_fn(v)))
                .collect(),
            counts.iter().map(|&(k, v)| (k.to_owned(), v)).collect(),
        );
        for &(rel_path, short, full, expected) in lookups {
            let func = scanned(short, full, 10);
            let got = idx
                .lookup(Path::new(rel_path), &[], &func)
                .map(|fn_ir| fn_ir.name.as_str());
            assert_eq!(got, Some(expected), "{rel_path}::{full}");
        }
    }

    #[test]
    fn mir_index_trait_impl_keys_and_same_stem_disambiguation() {
        assert_mir_case(
            &[
                ("<impl MyType>::method", "m1"),
                ("<impl &mut RefType>::touch", "m2"),
                ("sub::mod_a::<&'a mut ScopedType<T> as Trait>::act", "m3"),
            ],
            &[],
            &[
                ("/crate/src/lib.rs", "method", "MyType::method", "m1"),
                ("/crate/src/lib.rs", "touch", "RefType::touch", "m2"),
                ("/crate/src/sub/mod_a.rs", "act", "ScopedType::act", "m3"),
            ],
        );
        assert_mir_case(
            &[
                ("x86::scalar::step", "x86_step"),
                ("arm::scalar::step", "arm_step"),
                ("a::mod_only_in_a", "a_only"),
                ("unique_private", "uniq"),
            ],
            &[("step", 2)],
            &[
                ("/crate/src/x86/scalar.rs", "step", "step", "x86_step"),
                ("/crate/src/arm/scalar.rs", "step", "step", "arm_step"),
                (
                    "/crate/src/deep/eval.rs",
                    "unique_private",
                    "unique_private",
                    "uniq",
                ),
            ],
        );
    }

    #[test]
    fn mir_index_matches_multiline_impl_headers_and_scoped_fallback() {
        let src = [
            "impl<",
            "    T: Clone,",
            "    U: Copy,",
            "> Pair<T, U>",
            "where",
            "    T: Default,",
            "{",
            "    pub fn combine(&self) -> u64 {",
            "        1",
            "    }",
            "}",
        ];
        assert_eq!(enclosing_impl_line(&src, 8), Some(1));
        let idx = MirIndex::build(
            PathBuf::from("/crate"),
            vec![(
                "pair::<impl at src/pair/mod.rs:1:1: 6:15>::combine".to_owned(),
                dummy_fn("pair_combine"),
            )],
            BTreeMap::new(),
        );
        let f = scanned("combine", "Pair::combine", 8);
        assert_eq!(
            idx.lookup(Path::new("/crate/src/pair/mod.rs"), &src, &f)
                .map(|fn_ir| fn_ir.name.as_str()),
            Some("pair_combine")
        );

        let noisy_src = [
            "impl Widget {",
            "    pub fn fmt_brace(&self) -> &'static str {",
            "        /* } } } fake closing braces in comment */",
            "        \"}}} fake closing braces in string\"",
            "    }",
            "    pub fn compute(&self) -> u64 {",
            "        42",
            "    }",
            "}",
        ];
        assert_eq!(enclosing_impl_line(&noisy_src, 6), None);
        let joined = noisy_src.join("\n");
        let masked = crate::audit::scanner::mask_rust_source(joined.as_bytes());
        let masked_str = String::from_utf8_lossy(&masked);
        let masked_lines: Vec<&str> = masked_str.lines().collect();
        assert_eq!(enclosing_impl_line(&masked_lines, 6), Some(1));
    }
}
