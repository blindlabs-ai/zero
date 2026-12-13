//! Whole-module interprocedural SCC archive bundling (`--whole-module`, `+0` TCB LOC).
//!
//! Composes `scc_inline::inline_pure_dag`, `struct_soa`, `adt_pack`, and
//! `aegraph_elab::elaborate_function_with_config` with unified pre/post
//! `tcb::verify_all` certification and fail-closed `alive_slice` TV.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::asm::{compile_x86_64_object, select_function};
use crate::audit::scanner::collect_rust_files;
use crate::cli::closed_loop::whole_module::{FnPurity, classify_module_fn_purity};
use crate::cli::offload_tier::function_has_host_effects;
use crate::cli::scorecard::verify_workspace_lean_digests;
use crate::fe::{
    compile_source_via_rustc_mir_permissive, parse_domain_annotations, parse_mir_module_permissive,
    parse_rust_module,
};
use crate::ir::closed_loop::MODULE_MULTI_VERSION_L1I_CAP_BYTES;
use crate::ir::{ArchProfile, DangerSignal, ElemTy, Function, Op, RvsdgModule};
use crate::monoid::{const_eval_i64, extract_iv_and_bounds, locate_theta_site};
use crate::opt::adt_pack::{
    AdtSchema, FieldSchema, MAX_ADT_VARIANTS, MAX_SCALAR_BITS, MAX_VARIANT_FIELDS, VariantSchema,
    solve_adt_packing, validate_plan,
};
use crate::opt::aegraph_elab::{ElabConfig, elaborate_function_with_config};
use crate::opt::scc_inline::{InlineBudget, inline_pure_dag};
use crate::opt::struct_soa::{collapse_pure_gammas_and_hoist_bounds, detect_strided_aos};
use crate::opt::{chordal_ra, verify_function};
use crate::tcb::{check_rewrites, check_safety, verify_all};
use crate::tv::alive_slice::{AliveSliceConfig, SliceOutcome, verify_pass_boundary};
use crate::tv::rvsdg_bv::DEFAULT_MAX_THETA_UNROLL;
use crate::tv::smt2::TvError;

use super::{
    EmitArchiveConfig, EmitArchiveResult, build_verified_ar_bytes, check_ident,
    compile_kernel_entry, ensure, prune_unscheduled_nodes, scan_filtered_sources,
    write_archive_outputs,
};

/// Configuration for `--whole-module` interprocedural archive bundling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WholeModuleArchiveConfig {
    pub base: EmitArchiveConfig,
    pub interproc_inline: bool,
    pub l1i_cap_bytes: usize,
    pub max_inline_depth: usize,
    pub max_callee_nodes: usize,
    pub enable_struct_soa: bool,
    pub enable_adt_pack: bool,
    pub enable_aegraph_elab: bool,
}

impl WholeModuleArchiveConfig {
    /// Constructs a default `--whole-module` configuration from `base`.
    #[must_use]
    pub fn from_base(base: EmitArchiveConfig) -> Self {
        Self {
            base,
            interproc_inline: true,
            l1i_cap_bytes: MODULE_MULTI_VERSION_L1I_CAP_BYTES,
            max_inline_depth: 4,
            max_callee_nodes: 256,
            enable_struct_soa: true,
            enable_adt_pack: true,
            enable_aegraph_elab: true,
        }
    }

    /// Toggles interprocedural pure-DAG SCC inlining (`Ablation(interproc_inline = false vs true)`).
    #[must_use]
    pub fn with_interproc_inline(mut self, interproc_inline: bool) -> Self {
        self.interproc_inline = interproc_inline;
        self
    }

    /// Sets the module L1i code-size cap in bytes.
    #[must_use]
    pub fn with_l1i_cap_bytes(mut self, l1i_cap_bytes: usize) -> Self {
        self.l1i_cap_bytes = l1i_cap_bytes;
        self
    }
}

/// Telemetry and verification summary emitted by whole-module archive bundling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArchiveEmitReport {
    pub bundle: EmitArchiveResult,
    pub interproc_inline: bool,
    pub calls_eliminated: usize,
    pub host_effects_dissolved: usize,
    pub fused_functions: usize,
    pub archive_bytes: usize,
    pub total_code_bytes: usize,
    pub l1i_cap_bytes: usize,
    pub l1i_cap_respected: bool,
    pub elab_cost_before: u64,
    pub elab_cost_after: u64,
    pub soa_detected_thetas: usize,
    pub adt_packed_bits: u8,
    pub tcb_verified: bool,
    pub alive_slice_verified: bool,
}

fn fn_has_float(f: &Function) -> bool {
    f.params.iter().any(|p| p.ty == ElemTy::F32)
        || f.bufs.iter().any(|b| b.elem_ty == ElemTy::F32)
        || f.return_tys.contains(&ElemTy::F32)
        || f.nodes.iter().any(|n| {
            n.ty == ElemTy::F32 || matches!(n.op, Op::ConstF32(_) | Op::Fma(..) | Op::FSqrt(_))
        })
}

fn static_theta_trip_count(func: &Function) -> Option<usize> {
    let loc = locate_theta_site(func)?;
    let iv = extract_iv_and_bounds(func, &loc)?;
    let stride = i128::from(iv.iv_stride.max(1));
    let init = i128::from(iv.init_val);
    iv.bound_nodes
        .iter()
        .filter_map(|&bn| const_eval_i64(func, bn))
        .map(|bound| {
            let span = (i128::from(bound) - init).max(1);
            usize::try_from((span + stride - 1) / stride).unwrap_or(usize::MAX)
        })
        .min()
}

fn verify_elab_with_alive_slice(before: &Function, after: &Function) -> Result<bool, String> {
    if fn_has_float(before)
        || fn_has_float(after)
        || function_has_host_effects(before)
        || function_has_host_effects(after)
    {
        return Ok(false);
    }
    let has_theta = before
        .nodes
        .iter()
        .chain(&after.nodes)
        .any(|n| matches!(n.op, Op::Theta { .. }));
    let mut cfg = AliveSliceConfig {
        prefilter_timeout_ms: 25,
        full_timeout_ms: 2_000,
        ..AliveSliceConfig::default()
    };
    if has_theta {
        // Infer static constant-trip bounds so `alive_slice` never asserts a vacuous unroll cap.
        let mut required_unroll = 1usize;
        for f in [before, after] {
            if let Some(k) = static_theta_trip_count(f) {
                if k > DEFAULT_MAX_THETA_UNROLL {
                    return Ok(false);
                }
                required_unroll = required_unroll.max(k);
            }
        }
        cfg.max_unroll = required_unroll;
    }
    if crate::cli::cargo_wrap::tv_cache::lookup_alive_slice_cache(before, after, cfg.max_unroll)
        == Some(true)
    {
        return Ok(true);
    }
    match verify_pass_boundary(before, after, &cfg) {
        Ok(SliceOutcome::ProvenEquivalent { .. }) => {
            crate::cli::cargo_wrap::tv_cache::store_alive_slice_cache(
                before,
                after,
                cfg.max_unroll,
                true,
            );
            Ok(true)
        }
        Ok(SliceOutcome::Counterexample {
            slice,
            stage,
            model,
        }) => Err(format!(
            "alive_slice counterexample ({}/{}): {model}",
            stage.name(),
            slice.name()
        )),
        Err(TvError::UnsupportedIr(_)) => Ok(false),
        Err(err) => Err(format!("alive_slice fail-closed: {err}")),
    }
}

fn certify_adt_pack_width(func: &Function) -> Result<u8, String> {
    let n_br = func
        .nodes
        .iter()
        .filter_map(|n| match &n.op {
            Op::Gamma { branches, .. } => Some(branches.len()),
            _ => None,
        })
        .max()
        .unwrap_or(1);
    if !(2..=MAX_ADT_VARIANTS).contains(&n_br) {
        return Ok(0);
    }
    let fields: Vec<FieldSchema> = func
        .return_tys
        .iter()
        .filter(|ty| !ty.is_mem_token() && !ty.is_float() && **ty != ElemTy::Ptr)
        .filter_map(|ty| {
            let w = u8::try_from(ty.bits()).ok()?;
            (w > 0 && w <= MAX_SCALAR_BITS).then_some(FieldSchema::unsigned(w))
        })
        .take(MAX_VARIANT_FIELDS)
        .collect();
    if fields.is_empty() {
        return Ok(0);
    }
    let variants = (0..n_br)
        .map(|d| VariantSchema::from_slice(d, &fields))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("adt_pack variant `{}`: {e:?}", func.name))?;
    let schema = AdtSchema::from_variants(&variants)
        .map_err(|e| format!("adt_pack schema `{}`: {e:?}", func.name))?;
    let Ok(plan) = solve_adt_packing(&schema) else {
        return Ok(0);
    };
    validate_plan(&plan).map_err(|e| format!("adt_pack validate `{}`: {e:?}", func.name))?;
    Ok(plan.total_bits)
}

fn collect_inline_protected(
    func: &Function,
    trace: &crate::ir::RewriteTrace,
) -> (Vec<bool>, Vec<bool>) {
    let mut pn = vec![false; func.nodes.len()];
    let mut pr = vec![false; func.regions.len()];
    for step in &trace.steps {
        if step.after_node < pn.len() {
            pn[step.after_node] = true;
        }
        for sc in &step.side_conditions {
            if let Some(site) = sc.as_pure_callee_site() {
                if site.target_region < pr.len() {
                    pr[site.target_region] = true;
                }
                for &(_, an) in site.node_map {
                    if an < pn.len() {
                        pn[an] = true;
                        let r = func.nodes[an].region;
                        if r < pr.len() && r != site.target_region {
                            pr[r] = true;
                        }
                    }
                }
            }
        }
    }
    (pn, pr)
}

fn verify_inline_tcb_boundary(
    orig: &RvsdgModule,
    inlined: &RvsdgModule,
    fid: usize,
    trace: &crate::ir::RewriteTrace,
) -> Result<(), String> {
    let (mut o_mod, mut opt_mod) = (orig.clone(), inlined.clone());
    (o_mod.entry, opt_mod.entry) = (fid, fid);
    let o_fix = verify_function(&o_mod.functions[fid])
        .map_err(|s| format!("pre-inline verify_function: {s}"))?;
    let f = &opt_mod.functions[fid];
    let f_fix = verify_function(f).map_err(|s| format!("post-inline verify_function: {s}"))?;
    match chordal_ra::allocate_registers(f, ArchProfile::X86_64Avx2) {
        Ok(ra) => {
            let lowered =
                select_function(f, Some(&f_fix.witness), Some(&ra), ArchProfile::X86_64Avx2)
                    .map_err(|s| format!("post-inline select_function: {s}"))?;
            let obj = compile_x86_64_object(&lowered)
                .map_err(|s| format!("post-inline compile_x86_64_object: {s}"))?;
            verify_all(&o_mod, &opt_mod, &o_fix.witness, trace, &obj.witness)
                .map(|_| ())
                .map_err(|s| format!("unified TCB verify_all failed on PureDagInline: {s}"))
        }
        Err(DangerSignal::RegisterSpill { .. }) => {
            check_safety(&o_mod, &o_fix.witness)
                .map_err(|s| format!("post-inline check_safety: {s}"))?;
            check_rewrites(&o_mod, &opt_mod, &o_fix.witness, trace)
                .map_err(|s| format!("post-inline check_rewrites: {s}"))?;
            Ok(())
        }
        Err(s) => Err(format!("post-inline allocate_registers: {s}")),
    }
}

fn split_mir_chunks(mir_text: &str) -> Vec<String> {
    let lines: Vec<&str> = mir_text.lines().collect();
    let (mut chunks, mut allocs, mut i, mut skip_ctfe) = (Vec::new(), String::new(), 0, false);
    let brace_end = |start: usize| -> usize {
        let (mut depth, mut seen, mut k) = (0isize, false, start);
        while k < lines.len() {
            let (mut in_s, mut esc) = (false, false);
            for &b in lines[k].as_bytes() {
                if in_s {
                    esc = !esc && b == b'\\';
                    in_s = esc || b != b'"';
                } else if b == b'"' {
                    in_s = true;
                } else if b == b'{' || b == b'}' {
                    depth += if b == b'{' { 1 } else { -1 };
                    seen |= b == b'{';
                }
            }
            k += 1;
            if seen && depth <= 0 {
                break;
            }
        }
        k
    };
    while i < lines.len() {
        let t = lines[i].trim();
        if t == "// MIR FOR CTFE" {
            skip_ctfe = true;
            i += 1;
        } else if lines[i].starts_with("const ") && t.ends_with('{') {
            skip_ctfe = false;
            i = brace_end(i);
        } else if t.starts_with("fn ") {
            let ed = brace_end(i);
            if !skip_ctfe {
                chunks.push(lines[i..ed].join("\n"));
            }
            skip_ctfe = false;
            i = ed;
        } else if t.starts_with("alloc") {
            let mut j = i + 1;
            while j < lines.len() && lines[j].starts_with([' ', '\t']) {
                j += 1;
            }
            for l in &lines[i..j] {
                allocs.push_str(l);
                allocs.push('\n');
            }
            skip_ctfe = false;
            i = j;
        } else {
            if !t.is_empty() && !t.starts_with("//") {
                skip_ctfe = false;
            }
            i += 1;
        }
    }
    if !allocs.is_empty() {
        for c in &mut chunks {
            c.push('\n');
            c.push_str(&allocs);
        }
    }
    chunks
}

fn compile_whole_module_mir(stem: &str, src: &str) -> Result<RvsdgModule, String> {
    static WM_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = WM_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir();
    let base = format!("zero_wm_{}_{}_{seq}", std::process::id(), stem);
    let (rs_p, mir_p) = (
        dir.join(format!("{base}.rs")),
        dir.join(format!("{base}.mir")),
    );
    fs::write(&rs_p, src).map_err(|e| format!("write MIR tmp: {e}"))?;
    let out = std::process::Command::new("rustc")
        .args([
            "--crate-type",
            "lib",
            "--crate-name",
            &format!("zero_wm_{stem}_{seq}"),
            "--edition",
            "2024",
            "--emit=mir",
            "-C",
            "opt-level=0",
            "-A",
            "warnings",
        ])
        .arg("-o")
        .arg(&mir_p)
        .arg(&rs_p)
        .output()
        .map_err(|e| format!("spawn rustc: {e}"));
    let mir_text = out.and_then(|o| {
        if o.status.success() {
            fs::read_to_string(&mir_p).map_err(|e| format!("read MIR: {e}"))
        } else {
            Err(format!(
                "rustc --emit=mir failed: {}",
                String::from_utf8_lossy(&o.stderr)
            ))
        }
    });
    let _ = fs::remove_file(&rs_p);
    let _ = fs::remove_file(&mir_p);
    let mir_text = mir_text?;
    let domains = parse_domain_annotations(src);
    let chunks = split_mir_chunks(&mir_text);
    let mut fns = Vec::new();
    for chunk in &chunks {
        let sig = chunk.lines().next().unwrap_or("<mir>").trim();
        let m = parse_mir_module_permissive(chunk)
            .map_err(|e| format!("MIR chunk parse failed ({sig}): {e}"))?;
        for mut f in m.functions {
            if let Some(dmap) = domains.get(&f.name) {
                for p in &mut f.params {
                    if let Some(dom) = dmap.get(&p.name) {
                        p.domain = p.ty.natural_domain().meet(*dom);
                    }
                }
            }
            fns.push(f);
        }
    }
    if fns.is_empty() {
        return compile_source_via_rustc_mir_permissive(stem, src)
            .map_err(|e| format!("MIR parse failed: {e}"));
    }
    let entry = fns.len().saturating_sub(1);
    let m = RvsdgModule {
        name: fns[entry].name.clone(),
        functions: fns,
        entry,
    };
    m.validate()
        .map_err(|e| format!("invalid MIR module: {e}"))?;
    Ok(m)
}

type LoadedModule = (
    RvsdgModule,
    BTreeMap<String, String>,
    Vec<String>,
    String,
    Vec<String>,
);

fn load_module_from_files(files: &[PathBuf], fn_filter: &[String]) -> Result<LoadedModule, String> {
    let (scanned, helper_fallbacks, any_tag) = scan_filtered_sources(files, fn_filter)?;
    let (mut fallback_map, mut all_consts, mut selected_names, mut functions) =
        (BTreeMap::new(), String::new(), Vec::new(), Vec::new());

    for (idx, file) in scanned.into_iter().enumerate() {
        all_consts.push_str(&file.consts);
        if file.items.is_empty() {
            parse_rust_module(&file.src).map_err(|e| format!("parse failed: {e}"))?;
            continue;
        }
        let mut pure_src = file.consts;
        for item in file.items {
            if item.selected {
                fallback_map.insert(item.sf.short_name.clone(), item.fb.clone());
                selected_names.push(item.sf.short_name);
            }
            if !any_tag || item.tagged || !item.fb.contains("println!") {
                pure_src.push_str(&item.fb);
            }
        }
        let mut mod_ir = compile_whole_module_mir(&format!("wm_{idx}"), &pure_src)
            .or_else(|_| parse_rust_module(&pure_src))
            .map_err(|e| format!("whole-module parse failed: {e}"))?;
        mod_ir
            .functions
            .iter_mut()
            .for_each(prune_unscheduled_nodes);
        functions.extend(mod_ir.functions);
    }

    ensure!(!functions.is_empty(), "no matching functions to compile");
    let entry = functions.len() - 1;
    let mod_ir = RvsdgModule {
        name: functions[entry].name.clone(),
        functions,
        entry,
    };
    mod_ir
        .validate()
        .map_err(|e| format!("invalid RVSDG module: {e}"))?;
    Ok((
        mod_ir,
        fallback_map,
        helper_fallbacks,
        all_consts,
        selected_names,
    ))
}

fn resolve_target_indices(
    orig_mod: &RvsdgModule,
    fn_filter: &[String],
    selected_names: &[String],
) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    let targets: Vec<String> = if !fn_filter.is_empty() {
        fn_filter.to_vec()
    } else if !selected_names.is_empty() {
        selected_names.to_vec()
    } else {
        orig_mod.functions.iter().map(|f| f.name.clone()).collect()
    };
    for req in &targets {
        let short = req.rsplit("::").next().unwrap_or(req.as_str());
        let pos = orig_mod
            .functions
            .iter()
            .position(|f| {
                f.name == *req || f.name == short || f.name.ends_with(&format!("::{short}"))
            })
            .ok_or_else(|| format!("requested kernel `{req}` not found in module"))?;
        if !out.contains(&pos) {
            out.push(pos);
        }
    }
    Ok(out)
}

/// Emits a `--whole-module` pure-Rust `.a` archive and FFI wrapper from Rust source path(s).
pub fn emit_whole_module_archive(
    cfg: &WholeModuleArchiveConfig,
) -> Result<ArchiveEmitReport, String> {
    check_ident(&cfg.base.lib_name)?;
    ensure!(cfg.base.src.exists(), "missing source");
    verify_workspace_lean_digests(Path::new(env!("CARGO_MANIFEST_DIR")))?;
    let files = collect_rust_files(&cfg.base.src, &[], true)?;
    ensure!(!files.is_empty(), "no Rust files under src");
    let (orig_mod, fallbacks, helper_fallbacks, consts, selected_names) =
        load_module_from_files(&files, &cfg.base.fn_filter)?;
    emit_whole_module_inner(
        cfg,
        &orig_mod,
        &fallbacks,
        &helper_fallbacks,
        &consts,
        &selected_names,
    )
}

/// Emits a `--whole-module` pure-Rust `.a` archive and FFI wrapper from an `RvsdgModule`.
pub fn emit_whole_module_archive_from_ir(
    cfg: &WholeModuleArchiveConfig,
    orig_mod: &RvsdgModule,
    fallbacks: &BTreeMap<String, String>,
    consts: &str,
) -> Result<ArchiveEmitReport, String> {
    check_ident(&cfg.base.lib_name)?;
    verify_workspace_lean_digests(Path::new(env!("CARGO_MANIFEST_DIR")))?;
    orig_mod
        .validate()
        .map_err(|e| format!("invalid input RvsdgModule: {e}"))?;
    emit_whole_module_inner(cfg, orig_mod, fallbacks, &[], consts, &[])
}

type CompiledEntry = (
    super::KernelEntry,
    crate::opt::scc_inline::InlineWitness,
    u64,
    u64,
    usize,
    u8,
);

pub(crate) fn is_spill_err(err: &str) -> bool {
    err.contains("register spill") || err.contains("spilled hot registers")
}

fn surviving_host_tags(func: &Function) -> String {
    let tags: BTreeSet<u16> = func
        .nodes
        .iter()
        .filter_map(|n| match n.op {
            Op::HostEffect { op_tag, .. }
                if crate::ir::host_effect::classify_rvsdg_op(&n.op)
                    != crate::ir::host_effect::EffectClass::NativePure =>
            {
                Some(op_tag)
            }
            _ => None,
        })
        .collect();
    tags.into_iter()
        .map(|t| format!("0x{t:04x}"))
        .collect::<Vec<_>>()
        .join(",")
}

pub(crate) struct PreparedFn {
    pub(crate) func: Function,
    pub(crate) witness: crate::opt::scc_inline::InlineWitness,
    pub(crate) cb: u64,
    pub(crate) ca: u64,
    pub(crate) soa: usize,
    pub(crate) adt: u8,
    pub(crate) alive_ok: bool,
}

fn selects_structured_after_gamma_collapse(func: &Function) -> bool {
    if crate::asm::isle::selects_structured_vec_or_gemm(func, None, ArchProfile::X86_64Avx2) {
        return true;
    }
    if !func.nodes.iter().any(|n| matches!(n.op, Op::Gamma { .. })) {
        return false;
    }
    let mut scratch = func.clone();
    collapse_pure_gammas_and_hoist_bounds(&mut scratch);
    if crate::asm::isle::selects_structured_vec_or_gemm(&scratch, None, ArchProfile::X86_64Avx2) {
        return true;
    }
    if let Ok(fix) = crate::opt::fixpoint::analyze_function(&scratch)
        && let Ok(opt) =
            crate::opt::aegraph::optimize_function_with_map_prevalidated(&scratch, &fix)
    {
        return crate::asm::isle::selects_structured_vec_or_gemm(
            &opt.func,
            None,
            ArchProfile::X86_64Avx2,
        );
    }
    false
}

/// Runs scalar spill-collapse and optional theta-boundary splitting ONLY when structured
/// vector/GEMM/monoid selection declines, enforcing `[T_preRA, T_vec_sel] == 0`.
fn run_scalar_fallback_collapse(
    func: &mut Function,
    protected: Option<(&[bool], &[bool])>,
    allow_theta_split: bool,
) {
    if selects_structured_after_gamma_collapse(func) {
        return;
    }
    match protected {
        Some((pn, pr)) => chordal_ra::apply_pre_ra_collapse(func, Some(pn), Some(pr)),
        None => chordal_ra::apply_pre_ra_collapse(func, None, None),
    }
    if allow_theta_split && chordal_ra::allocate_registers(func, ArchProfile::X86_64Avx2).is_err() {
        let mut split_fn = func.clone();
        let _ =
            chordal_ra::split_theta_boundary_live_ranges(&mut split_fn, ArchProfile::X86_64Avx2);
        let theta_ids: Vec<usize> = split_fn
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Op::Theta { .. }))
            .map(|n| n.id)
            .collect();
        for tid in theta_ids {
            let _ = chordal_ra::pack_theta_u32_invariants(&mut split_fn, tid, None);
        }
        chordal_ra::apply_pre_ra_collapse(&mut split_fn, None, None);
        if chordal_ra::allocate_registers(&split_fn, ArchProfile::X86_64Avx2).is_ok() {
            *func = split_fn;
        }
    }
}

/// SSOT pre-RA stage shared by `--whole-module` and `zero cargo`: inline, protected
/// collapse, SoA/ADT, aegraph elaboration and RA retry (`+0` TCB).
pub(crate) fn prepare_whole_module_fn(
    cfg: &WholeModuleArchiveConfig,
    orig_mod: &RvsdgModule,
    fid: usize,
    depth: usize,
    explicit_filter: bool,
) -> Result<Option<PreparedFn>, String> {
    let budget = InlineBudget {
        max_callee_nodes: cfg.max_callee_nodes,
        max_depth: depth,
        max_module_growth: cfg.l1i_cap_bytes / 16,
        ..InlineBudget::default()
    };
    let mut work_mod = orig_mod.clone();
    work_mod.entry = fid;
    let witness = inline_pure_dag(&mut work_mod, fid, budget).map_err(|s| {
        format!(
            "scc_inline failed for `{}`: {s}",
            orig_mod.functions[fid].name
        )
    })?;
    if !witness.trace.steps.is_empty() {
        let (pn, pr) = collect_inline_protected(&work_mod.functions[fid], &witness.trace);
        run_scalar_fallback_collapse(&mut work_mod.functions[fid], Some((&pn, &pr)), false);
        verify_inline_tcb_boundary(orig_mod, &work_mod, fid, &witness.trace)?;
    }
    let mut cur_fn = work_mod.functions[fid].clone();
    if function_has_host_effects(&cur_fn) {
        if explicit_filter {
            let tags = surviving_host_tags(&cur_fn);
            return Err(format!(
                "{} contains HostEffect barriers (tags=[{tags}])",
                cur_fn.name
            ));
        }
        return Ok(None);
    }
    let soa = if cfg.enable_struct_soa {
        collapse_pure_gammas_and_hoist_bounds(&mut cur_fn);
        detect_strided_aos(&cur_fn, None).thetas.len()
    } else {
        0
    };
    let adt = if cfg.enable_adt_pack {
        certify_adt_pack_width(&cur_fn)?
    } else {
        0
    };
    let (mut cb, mut ca, mut alive_ok) = (0u64, 0u64, false);
    if cfg.enable_aegraph_elab {
        let elab = elaborate_function_with_config(&cur_fn, ElabConfig::default())
            .map_err(|s| format!("aegraph_elab failed for `{}`: {s}", cur_fn.name))?;
        (cb, ca) = (elab.orig_cost, elab.elab_cost);
        if elab.func != cur_fn {
            if cfg.base.verify_tv {
                alive_ok = verify_elab_with_alive_slice(&cur_fn, &elab.func)?;
            }
            cur_fn = elab.func;
        }
    }
    run_scalar_fallback_collapse(&mut cur_fn, None, true);
    Ok(Some(PreparedFn {
        func: cur_fn,
        witness,
        cb,
        ca,
        soa,
        adt,
        alive_ok,
    }))
}

fn try_compile_at_depth(
    cfg: &WholeModuleArchiveConfig,
    orig_mod: &RvsdgModule,
    fallbacks: &BTreeMap<String, String>,
    consts: &str,
    fid: usize,
    depth: usize,
    explicit_filter: bool,
) -> Result<Option<CompiledEntry>, String> {
    let Some(p) = prepare_whole_module_fn(cfg, orig_mod, fid, depth, explicit_filter)? else {
        return Ok(None);
    };
    let fb = fallbacks.get(&p.func.name).cloned().unwrap_or_default();
    let entry = compile_kernel_entry(
        p.func,
        fb,
        consts.to_owned(),
        cfg.base.verify_tv,
        true,
        p.witness.calls_eliminated,
        p.alive_ok,
    )?;
    Ok(Some((entry, p.witness, p.cb, p.ca, p.soa, p.adt)))
}

fn compile_fid_with_spill_rollback(
    cfg: &WholeModuleArchiveConfig,
    orig_mod: &RvsdgModule,
    fallbacks: &BTreeMap<String, String>,
    consts: &str,
    fid: usize,
    explicit_filter: bool,
    is_pure_fid: bool,
    first_pure_spill: &mut Option<String>,
) -> Result<Option<CompiledEntry>, String> {
    let start_depth = if cfg.interproc_inline {
        cfg.max_inline_depth
    } else {
        0
    };
    let mut last_spill: Option<String> = None;
    for depth in (0..=start_depth).rev() {
        match try_compile_at_depth(
            cfg,
            orig_mod,
            fallbacks,
            consts,
            fid,
            depth,
            explicit_filter,
        ) {
            Ok(Some(res)) => return Ok(Some(res)),
            Ok(None) => {
                if let Some(spill) = last_spill.take() {
                    if first_pure_spill.is_none() {
                        *first_pure_spill = Some(spill);
                    }
                    return Ok(None);
                }
                return Ok(None);
            }
            Err(err) if depth > 0 && is_spill_err(&err) => {
                last_spill = Some(err);
                continue;
            }
            Err(err) => {
                return Err(match last_spill {
                    Some(spill) if is_pure_fid => spill,
                    Some(spill) => format!("{spill}; depth=0 fallback failed: {err}"),
                    None => err,
                });
            }
        }
    }
    if let Some(spill) = last_spill {
        if explicit_filter {
            return Err(spill);
        }
        if first_pure_spill.is_none() {
            *first_pure_spill = Some(spill);
        }
    }
    Ok(None)
}

fn emit_whole_module_inner(
    cfg: &WholeModuleArchiveConfig,
    orig_mod: &RvsdgModule,
    fallbacks: &BTreeMap<String, String>,
    helper_fallbacks: &[String],
    consts: &str,
    selected_names: &[String],
) -> Result<ArchiveEmitReport, String> {
    let target_indices = resolve_target_indices(orig_mod, &cfg.base.fn_filter, selected_names)?;
    ensure!(!target_indices.is_empty(), "no matching kernels to emit");

    let purities = classify_module_fn_purity(orig_mod);
    let explicit_filter = !cfg.base.fn_filter.is_empty();
    let (mut entries, mut calls_elim, mut host_dissolved, mut fused) =
        (Vec::new(), 0usize, 0usize, 0usize);
    let (mut cb_sum, mut ca_sum, mut soa_sum, mut adt_max) = (0u64, 0u64, 0usize, 0u8);
    let (mut any_alive, mut all_tcb) = (false, true);
    let mut first_pure_spill: Option<String> = None;

    for fid in target_indices {
        let is_pure_fid = purities.get(fid).copied() == Some(FnPurity::Pure);
        let Some((mut entry, witness, cb, ca, soa, adt)) = compile_fid_with_spill_rollback(
            cfg,
            orig_mod,
            fallbacks,
            consts,
            fid,
            explicit_filter,
            is_pure_fid,
            &mut first_pure_spill,
        )?
        else {
            continue;
        };
        if !witness.trace.steps.is_empty() {
            fused += 1;
        }
        calls_elim += witness.calls_eliminated;
        host_dissolved += witness.host_effects_dissolved;
        cb_sum = cb_sum.saturating_add(cb);
        ca_sum = ca_sum.saturating_add(ca);
        soa_sum += soa;
        adt_max = adt_max.max(adt);
        any_alive |= entry.meta.alive_slice_verified;
        all_tcb &= entry.meta.tcb_check_ns > 0;
        if entries.is_empty() && !helper_fallbacks.is_empty() {
            entry.helper_fallbacks = helper_fallbacks.to_vec();
        }
        entries.push(entry);
    }

    if entries.is_empty() {
        if let Some(spill) = first_pure_spill {
            return Err(spill);
        }
        return Err("no pure native kernels to emit (unresolved HostEffect barriers)".to_owned());
    }

    let total_code_bytes: usize = entries
        .iter()
        .map(|e| e.meta.code_len + e.meta.const_pool_len)
        .sum();
    let (ar_bytes, sha) = build_verified_ar_bytes(&entries)?;
    let archive_bytes = ar_bytes.len();
    let l1i_cap_respected =
        total_code_bytes <= cfg.l1i_cap_bytes && archive_bytes <= cfg.l1i_cap_bytes;
    ensure!(
        l1i_cap_respected,
        format!(
            "whole-module archive exceeds l1i_cap_bytes (code={total_code_bytes}, archive={archive_bytes}, cap={})",
            cfg.l1i_cap_bytes
        )
    );

    let bundle = write_archive_outputs(&cfg.base, &ar_bytes, sha, entries)?;
    Ok(ArchiveEmitReport {
        bundle,
        interproc_inline: cfg.interproc_inline,
        calls_eliminated: calls_elim,
        host_effects_dissolved: host_dissolved,
        fused_functions: fused,
        archive_bytes,
        total_code_bytes,
        l1i_cap_bytes: cfg.l1i_cap_bytes,
        l1i_cap_respected,
        elab_cost_before: cb_sum,
        elab_cost_after: ca_sum,
        soa_detected_thetas: soa_sum,
        adt_packed_bits: adt_max,
        tcb_verified: all_tcb,
        alive_slice_verified: any_alive,
    })
}
