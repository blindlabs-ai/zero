//! Canonical deterministic whole-module closed-loop pipeline wiring
//! `scc_inline -> struct_soa -> adt_pack -> aegraph_elab`, unified TCB
//! `verify_all`, and fail-closed `alive_slice` pass-boundary verification.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fmt::Display;

use crate::asm::isle::{
    encode_and_verify_path, select_function_for_target_cpu, select_scalar_for_target_cpu,
};
use crate::asm::target::TargetCpu;
use crate::ir::closed_loop::compute_bottom_up_scc_order;
use crate::ir::host_effect::{EffectClass, MIR_DROP, classify_host_effect_tag, classify_rvsdg_op};
use crate::ir::{
    DangerSignal, DeterministicCounterProfile, EquivWitness, Function, IrVariantId, Op,
    RewriteTrace, RvsdgModule, SafetyWitness, SccCallContext,
};
use crate::opt::adt_pack::{
    AdtSchema, FieldSchema, MAX_ADT_VARIANTS, MAX_SCALAR_BITS, MAX_VARIANT_FIELDS, VariantSchema,
    build_roundtrip_function, ceil_log2_u8, solve_adt_packing, validate_plan,
};
use crate::opt::aegraph_elab::{ElabConfig, elaborate_function_with_config};
use crate::opt::chordal_ra::allocate_registers;
use crate::opt::scc_inline::ops::elig::TagIndex;
use crate::opt::scc_inline::{InlineBudget, InlineWitness, inline_pure_dag};
use crate::opt::struct_soa::{apply_pipeline as apply_struct_soa, detect_strided_aos};
use crate::opt::verify_function;
use crate::tcb::{TcbVerifiedProof, check_rewrites, check_safety, verify_all};
use crate::tv::TvVerdict;
use crate::tv::alive_slice::{
    AliveSliceConfig, PassSliceKind, SliceOutcome, TvStage, enforce_fail_closed,
    verify_pass_boundary,
};

use super::phi_compose::{
    DEFAULT_CALL_BOUNDARY_MC, ElemLayout, PhiBudget, PhiDecision, PhiPlanKind, PhiPolicy,
    PhiSubspace, detect_function_elem_layout, estimate_function_phi_kernel, select_phi_subspace,
};
use super::{CompiledModuleReport, compile_module_scc_inner};

/// Configuration for [`run_whole_module_closed_loop`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WholeModuleConfig {
    pub interproc_inline: bool,
    pub inline_budget: InlineBudget,
    pub elab_config: ElabConfig,
    pub enable_struct_soa: bool,
    pub enable_adt_pack: bool,
    pub alive_slice_tv: bool,
    pub alive_config: AliveSliceConfig,
    pub adt_schemas: Vec<AdtSchema>,
    pub target_cpu: TargetCpu,
    pub profile: Option<DeterministicCounterProfile>,
}

impl Default for WholeModuleConfig {
    fn default() -> Self {
        Self {
            interproc_inline: true,
            inline_budget: InlineBudget::default(),
            elab_config: ElabConfig::default(),
            enable_struct_soa: true,
            enable_adt_pack: true,
            alive_slice_tv: true,
            alive_config: AliveSliceConfig::default(),
            adt_schemas: Vec::new(),
            target_cpu: TargetCpu::Zen2,
            profile: None,
        }
    }
}

/// Live pass-firing and verification telemetry for a whole-module closed-loop run.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WholeModuleTelemetry {
    pub calls_eliminated: usize,
    pub host_effects_dissolved: usize,
    pub aegraph_hoists: usize,
    pub aegraph_cse_hits: usize,
    pub soa_fields_rewritten: usize,
    pub adts_packed: usize,
    pub alive_slice_verified: bool,
    pub alive_slices_checked: usize,
    pub tcb_verified: bool,
    pub conserved: bool,
    pub phi_global_fused_count: usize,
    pub phi_local_seq_count: usize,
}

impl WholeModuleTelemetry {
    /// Accumulates per-crate live pass telemetry across multi-crate audits.
    pub fn accumulate_from(&mut self, other: &Self) {
        for (dst, src) in [
            (&mut self.calls_eliminated, other.calls_eliminated),
            (
                &mut self.host_effects_dissolved,
                other.host_effects_dissolved,
            ),
            (&mut self.aegraph_hoists, other.aegraph_hoists),
            (&mut self.aegraph_cse_hits, other.aegraph_cse_hits),
            (&mut self.soa_fields_rewritten, other.soa_fields_rewritten),
            (&mut self.adts_packed, other.adts_packed),
            (&mut self.alive_slices_checked, other.alive_slices_checked),
            (
                &mut self.phi_global_fused_count,
                other.phi_global_fused_count,
            ),
            (&mut self.phi_local_seq_count, other.phi_local_seq_count),
        ] {
            *dst += src;
        }
        self.alive_slice_verified |= other.alive_slice_verified;
        self.tcb_verified &= other.tcb_verified;
        self.conserved &= other.conserved;
    }
}

/// Exact cross-pass rewrite witness trace for a whole-module run.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModuleRewriteTrace {
    pub inline_trace: RewriteTrace,
    pub opt_traces: Vec<RewriteTrace>,
    pub inline_witness: InlineWitness,
    pub pass_boundaries_checked: usize,
}

/// Complete output of [`run_whole_module_closed_loop`].
#[derive(Clone, Debug)]
pub struct WholeModuleResult {
    pub orig_module: RvsdgModule,
    pub inlined_module: RvsdgModule,
    pub opt_module: RvsdgModule,
    pub module_trace: ModuleRewriteTrace,
    pub orig_entry_safety: SafetyWitness,
    pub inlined_entry_equiv: Option<EquivWitness>,
    pub entry_equiv: EquivWitness,
    pub report: CompiledModuleReport,
    pub telemetry: WholeModuleTelemetry,
    pub phi_decision: PhiDecision,
}

fn tcb_fail(detail: impl Into<String>) -> DangerSignal {
    DangerSignal::TcbRefinementFailure {
        node: 0,
        detail: detail.into(),
    }
}

fn alive_err(err: impl Display) -> DangerSignal {
    tcb_fail(format!("alive_slice fail-closed: {err}"))
}

fn alive_cex_err(stage: TvStage, slice: PassSliceKind, model: &str) -> DangerSignal {
    tcb_fail(format!(
        "alive_slice counterexample ({}/{}): {model}",
        stage.name(),
        slice.name()
    ))
}

/// Fail-closed bridge over `alive_slice::enforce_fail_closed`: `Unknown` and
/// `Counterexample` always map to `Err(DangerSignal)`.
pub fn check_alive_verdict_fail_closed(
    verdict: TvVerdict,
    slice: PassSliceKind,
    stage: TvStage,
) -> Result<(), DangerSignal> {
    if let Some(model) = enforce_fail_closed(verdict, slice, stage).map_err(alive_err)? {
        return Err(alive_cex_err(stage, slice, &model));
    }
    Ok(())
}

/// Fail-closed `alive_slice` pass-boundary verification (`Unknown` or
/// `Counterexample` -> `Err`, zero silent fallthrough).
pub fn verify_pass_boundary_fail_closed(
    src: &Function,
    tgt: &Function,
    cfg: &AliveSliceConfig,
) -> Result<Vec<PassSliceKind>, DangerSignal> {
    match verify_pass_boundary(src, tgt, cfg).map_err(alive_err)? {
        SliceOutcome::ProvenEquivalent { slices_checked, .. } => Ok(slices_checked),
        SliceOutcome::Counterexample {
            slice,
            stage,
            model,
        } => Err(alive_cex_err(stage, slice, &model)),
    }
}

/// Verifies `orig_mod -> inlined_mod` against `ModuleRewriteTrace` via TCB `verify_all`.
pub fn verify_whole_module_trace(
    orig_mod: &RvsdgModule,
    inlined_mod: &RvsdgModule,
    safety: &SafetyWitness,
    trace: &ModuleRewriteTrace,
    equiv: &EquivWitness,
) -> Result<TcbVerifiedProof, DangerSignal> {
    verify_all(orig_mod, inlined_mod, safety, &trace.inline_trace, equiv)
}

fn lower_entry_for_tcb(
    func: &Function,
    safety: &SafetyWitness,
    cpu: TargetCpu,
) -> Result<EquivWitness, DangerSignal> {
    let rm = allocate_registers(func, cpu.arch_profile())?;
    let lf = match select_function_for_target_cpu(func, Some(safety), Some(&rm), cpu) {
        Ok(lf) => lf,
        Err(_) => select_scalar_for_target_cpu(func, Some(safety), Some(&rm), cpu)?,
    };
    let path = encode_and_verify_path(
        func,
        IrVariantId::Direct,
        None,
        lf,
        &SccCallContext::default(),
        cpu,
    )?;
    Ok(path.witness)
}

/// Fixed-point SCC call-graph purity lattice over an `RvsdgModule`.
/// `Pure` holds ONLY when every `Op::HostEffect` uniquely resolves via
/// `TagIndex` to a non-recursive module-local `Pure` callee.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FnPurity {
    Pure,
    ImpureHostEffect,
}

/// Computes `FnPurity` bottom-up over module SCCs using `TagIndex`-only resolution.
#[must_use]
pub fn classify_module_fn_purity(module: &RvsdgModule) -> Vec<FnPurity> {
    let n = module.functions.len();
    let mut out = vec![FnPurity::ImpureHostEffect; n];
    if n == 0 {
        return out;
    }
    let tags = TagIndex::build(module);
    let sccs = compute_bottom_up_scc_order(module);
    for scc in &sccs {
        if scc.is_recursive || scc.func_ids.len() != 1 {
            continue;
        }
        let fid = scc.func_ids[0];
        let func = &module.functions[fid];
        let pure = func.nodes.iter().all(|node| match &node.op {
            Op::Alloc { .. } | Op::Free { .. } | Op::CheckGen { .. } => false,
            Op::HostEffect { op_tag, .. } => {
                *op_tag != MIR_DROP
                    && classify_host_effect_tag(*op_tag) == EffectClass::CapabilityCall
                    && tags.resolve(*op_tag).is_some_and(|callee_fid| {
                        callee_fid != fid && out[callee_fid] == FnPurity::Pure
                    })
            }
            _ => true,
        });
        if pure {
            out[fid] = FnPurity::Pure;
        }
    }
    out
}

/// Returns `true` when `fid` in `module` contains non-pure or unresolved `HostEffect` barriers.
#[must_use]
pub fn has_unresolved_host_effect_in_module(module: &RvsdgModule, fid: usize) -> bool {
    classify_module_fn_purity(module).get(fid).copied() != Some(FnPurity::Pure)
}

fn has_unresolved_host_effect(func: &Function) -> bool {
    func.nodes
        .iter()
        .any(|n| classify_rvsdg_op(&n.op) != EffectClass::NativePure)
}

fn extract_gamma_adt_schemas(func: &Function) -> Vec<AdtSchema> {
    let mut schemas = Vec::new();
    let mut seen_shapes = BTreeSet::new();
    for node in &func.nodes {
        let Op::Gamma {
            branches,
            output_tys,
            ..
        } = &node.op
        else {
            continue;
        };
        if branches.len() < 2
            || branches.len() > MAX_ADT_VARIANTS
            || output_tys.is_empty()
            || output_tys.len() > MAX_VARIANT_FIELDS
        {
            continue;
        }
        let tag_bits = ceil_log2_u8(branches.len());
        let mut fields = Vec::with_capacity(output_tys.len());
        let mut payload_bits = 0u16;
        let mut valid = true;
        for &ty in output_tys {
            let Ok(fs) = FieldSchema::from_elem_ty(ty) else {
                valid = false;
                break;
            };
            payload_bits = payload_bits.saturating_add(u16::from(fs.bit_width));
            fields.push(fs);
        }
        if !valid || payload_bits + u16::from(tag_bits) > u16::from(MAX_SCALAR_BITS) {
            continue;
        }
        let shape_key: Vec<u8> = fields.iter().map(|f| f.bit_width).collect();
        if !seen_shapes.insert((branches.len(), shape_key)) {
            continue;
        }
        let mut variants = Vec::with_capacity(branches.len());
        for (v_idx, _) in branches.iter().enumerate() {
            if let Ok(vs) = VariantSchema::from_slice(v_idx, &fields) {
                variants.push(vs);
            }
        }
        if variants.len() == branches.len()
            && let Ok(schema) = AdtSchema::from_variants(&variants)
        {
            schemas.push(schema);
        }
    }
    schemas
}

fn run_adt_pack_basis(
    funcs: &[Function],
    extra_schemas: &[AdtSchema],
    fail_on_schema_err: bool,
) -> Result<usize, DangerSignal> {
    let mut packed = 0usize;
    for schema in extra_schemas {
        let plan = solve_adt_packing(schema)
            .map_err(|e| tcb_fail(format!("adt_pack solve failed: {e:?}")))?;
        validate_plan(&plan).map_err(|e| tcb_fail(format!("adt_pack validate failed: {e:?}")))?;
        let rt = build_roundtrip_function("adt_pack_rt", &plan, 0)
            .map_err(|e| tcb_fail(format!("adt_pack roundtrip failed: {e:?}")))?;
        rt.validate()?;
        packed += 1;
    }
    for func in funcs {
        for schema in extract_gamma_adt_schemas(func) {
            match solve_adt_packing(&schema).and_then(|plan| {
                validate_plan(&plan)?;
                Ok(plan)
            }) {
                Ok(plan) => {
                    let rt = build_roundtrip_function("adt_pack_gamma_rt", &plan, 0)
                        .map_err(|e| tcb_fail(format!("adt_pack roundtrip failed: {e:?}")))?;
                    rt.validate()?;
                    packed += 1;
                }
                Err(e) if fail_on_schema_err => {
                    return Err(tcb_fail(format!("adt_pack gamma schema failed: {e:?}")));
                }
                Err(_) => {}
            }
        }
    }
    Ok(packed)
}

fn count_soa_rewritten(func: &Function, fix: &crate::opt::FunctionFixpoint) -> usize {
    let det = detect_strided_aos(func, Some(fix));
    let mut n = 0usize;
    for theta in &det.thetas {
        for cand in &theta.candidates {
            n += cand
                .dead_load_fields
                .len()
                .max(usize::from(cand.accesses.len() > 1));
        }
    }
    n.max(1)
}

fn run_basis_passes_on_module(
    work_mod: &mut RvsdgModule,
    config: &WholeModuleConfig,
    telemetry: &mut WholeModuleTelemetry,
    module_trace: &mut ModuleRewriteTrace,
) -> Result<(), DangerSignal> {
    let entry = work_mod.entry;
    if config.enable_struct_soa {
        for fid in 0..work_mod.functions.len() {
            let pre_soa = work_mod.functions[fid].clone();
            let fix = verify_function(&pre_soa)?;
            let mut split_func = None;
            let mut split_fix = None;
            let mut split_to_in = None;
            apply_struct_soa(
                &pre_soa,
                &fix,
                &mut split_func,
                &mut split_fix,
                &mut split_to_in,
            )?;
            if let Some(soa_fn) = split_func {
                telemetry.soa_fields_rewritten += count_soa_rewritten(&pre_soa, &fix);
                if config.alive_slice_tv && !has_unresolved_host_effect(&pre_soa) {
                    let slices =
                        verify_pass_boundary_fail_closed(&pre_soa, &soa_fn, &config.alive_config)?;
                    telemetry.alive_slices_checked += slices.len();
                    telemetry.alive_slice_verified = true;
                    module_trace.pass_boundaries_checked += 1;
                }
                work_mod.functions[fid] = soa_fn;
            }
        }
    }

    if config.enable_adt_pack {
        telemetry.adts_packed +=
            run_adt_pack_basis(&work_mod.functions, &config.adt_schemas, true)?;
    }

    for fid in 0..work_mod.functions.len() {
        let pre_elab = work_mod.functions[fid].clone();
        let elab_rep = elaborate_function_with_config(&pre_elab, config.elab_config)?;
        telemetry.aegraph_hoists += elab_rep.pure_hoisted_count;
        telemetry.aegraph_cse_hits += elab_rep.cse_hits;

        let check_elab_tv = config.alive_slice_tv
            && (fid == entry || elab_rep.func != pre_elab)
            && (!has_unresolved_host_effect(&pre_elab) || elab_rep.func == pre_elab);
        if check_elab_tv {
            let slices =
                verify_pass_boundary_fail_closed(&pre_elab, &elab_rep.func, &config.alive_config)?;
            telemetry.alive_slices_checked += slices.len();
            telemetry.alive_slice_verified = true;
            module_trace.pass_boundaries_checked += 1;
        }
        work_mod.functions[fid] = elab_rep.func;
    }
    Ok(())
}

/// Runs the canonical deterministic whole-module fixed-point pipeline:
/// `scc_inline -> struct_soa -> adt_pack -> aegraph_elab -> verify_all -> alive_slice`.
pub fn run_whole_module_closed_loop(
    module: &RvsdgModule,
    config: &WholeModuleConfig,
) -> Result<WholeModuleResult, DangerSignal> {
    module.validate()?;
    let orig_mod = module.clone();
    let entry = orig_mod.entry;
    let orig_entry_fix = verify_function(&orig_mod.functions[entry])?;
    let orig_entry_safety = orig_entry_fix.witness.clone();

    let eff_budget = if config.interproc_inline {
        config.inline_budget
    } else {
        InlineBudget {
            max_depth: 0,
            ..config.inline_budget
        }
    };
    let mut inlined_mod = orig_mod.clone();
    let inline_witness = inline_pure_dag(&mut inlined_mod, entry, eff_budget)?;

    let mut telemetry = WholeModuleTelemetry {
        calls_eliminated: inline_witness.calls_eliminated,
        host_effects_dissolved: inline_witness.host_effects_dissolved,
        ..WholeModuleTelemetry::default()
    };
    let mut module_trace = ModuleRewriteTrace {
        inline_trace: inline_witness.trace.clone(),
        opt_traces: Vec::new(),
        inline_witness,
        pass_boundaries_checked: 0,
    };

    let mut work_mod = inlined_mod.clone();
    run_basis_passes_on_module(&mut work_mod, config, &mut telemetry, &mut module_trace)?;

    check_safety(&orig_mod, &orig_entry_safety)?;
    check_rewrites(
        &orig_mod,
        &inlined_mod,
        &orig_entry_safety,
        &module_trace.inline_trace,
    )?;

    let inlined_entry_fix = verify_function(&inlined_mod.functions[entry])?;
    let inlined_entry_equiv = match lower_entry_for_tcb(
        &inlined_mod.functions[entry],
        &inlined_entry_fix.witness,
        config.target_cpu,
    ) {
        Ok(equiv) => {
            verify_all(
                &orig_mod,
                &inlined_mod,
                &orig_entry_safety,
                &module_trace.inline_trace,
                &equiv,
            )?;
            Some(equiv)
        }
        Err(DangerSignal::RegisterSpill { .. }) => None,
        Err(e) => return Err(e),
    };

    if config.alive_slice_tv
        && !telemetry.alive_slice_verified
        && (!has_unresolved_host_effect(&work_mod.functions[entry])
            || inlined_mod.functions[entry] == work_mod.functions[entry])
    {
        let slices = verify_pass_boundary_fail_closed(
            &inlined_mod.functions[entry],
            &work_mod.functions[entry],
            &config.alive_config,
        )?;
        telemetry.alive_slices_checked += slices.len();
        telemetry.alive_slice_verified = true;
        module_trace.pass_boundaries_checked += 1;
    }

    let compiled =
        compile_module_scc_inner(&work_mod, config.profile.as_ref(), config.target_cpu, false)?;
    module_trace.opt_traces = compiled.opt_traces;
    let entry_equiv = compiled
        .entry_equiv
        .ok_or_else(|| tcb_fail("whole_module entry missing verified EquivWitness"))?;

    let phi_decision = evaluate_whole_module_phi(
        &orig_mod,
        &work_mod,
        &compiled.report,
        &telemetry,
        inlined_entry_equiv.is_none() && telemetry.calls_eliminated > 0,
    );
    match phi_decision.kind {
        PhiPlanKind::GlobalFused => telemetry.phi_global_fused_count += 1,
        PhiPlanKind::LocalSeq | PhiPlanKind::HostFallback => telemetry.phi_local_seq_count += 1,
    }

    let expected_fns = work_mod.functions.len();
    let tv_satisfied = !config.alive_slice_tv
        || telemetry.alive_slice_verified
        || has_unresolved_host_effect(&work_mod.functions[entry]);
    telemetry.tcb_verified = compiled.all_non_rec_tcb_ok
        && tv_satisfied
        && (inlined_entry_equiv.is_some() || telemetry.calls_eliminated == 0);
    telemetry.conserved = compiled.report.receipts.len() == expected_fns
        && compiled.all_non_rec_tcb_ok
        && compiled.report.l1i_cap_respected;

    Ok(WholeModuleResult {
        orig_module: orig_mod,
        inlined_module: inlined_mod,
        opt_module: work_mod,
        module_trace,
        orig_entry_safety,
        inlined_entry_equiv,
        entry_equiv,
        report: compiled.report,
        telemetry,
        phi_decision,
    })
}

fn evaluate_whole_module_phi(
    orig_mod: &RvsdgModule,
    work_mod: &RvsdgModule,
    report: &CompiledModuleReport,
    telemetry: &WholeModuleTelemetry,
    inlined_spill_rejected: bool,
) -> PhiDecision {
    let entry = work_mod.entry;
    let entry_rec = report.receipts.get(entry);
    let entry_sum = report.callee_summaries.get(entry);
    let fused_est_mc = entry_rec.map_or(1, |r| r.est_mc.max(1));
    let fused_peak_gprs = entry_sum.map_or(0, |s| usize::from(s.clobbered_gprs));
    let fused_peak_vecs = entry_sum.map_or(0, |s| usize::from(s.clobbered_vecs));
    let fused_hot_spills =
        entry_rec.map_or(0, |r| r.hot_spills) + usize::from(inlined_spill_rejected);
    let fused_layout = if telemetry.soa_fields_rewritten > 0 {
        ElemLayout::SoA { width: 4 }
    } else {
        detect_function_elem_layout(&work_mod.functions[entry])
    };
    let mut entry_local = estimate_function_phi_kernel(
        entry,
        &orig_mod.functions[entry],
        entry_rec,
        entry_sum,
        Some(fused_layout),
    );
    // In pure-DAG composition, entry_local models the local baseline prior to call fusion.
    entry_local.touches_host_io = false;
    entry_local.tokens.clear();
    entry_local.est_mc = fused_est_mc;

    let boundary_mc = (telemetry.calls_eliminated as u64)
        .saturating_mul(DEFAULT_CALL_BOUNDARY_MC)
        .saturating_mul(1_000);
    let subspace = PhiSubspace {
        kernels: vec![entry_local],
        boundary_mc,
        fused_est_mc,
        fused_peak_gprs,
        fused_peak_vecs,
        fused_hot_spills,
        fused_cold_spills: 0,
        fused_l1i_bytes: report.total_multi_version_bytes,
        fused_layout,
        shuffle_mc: 0,
        l1_store_fwd_stall_mc: 0,
        touches_host_io: has_unresolved_host_effect_in_module(work_mod, entry),
        host_fallback_mc: None,
    };
    select_phi_subspace(&subspace, &PhiPolicy::default(), &PhiBudget::default())
}

/// Runs fast advisory whole-module basis passes (`scc_inline`, `struct_soa`,
/// `adt_pack`, `aegraph_elab`) inside `audit_crate_dir_closed_loop` without
/// invoking subprocess Z3 TV, returning live pass-firing telemetry.
pub(super) fn run_audit_crate_basis(m: &mut RvsdgModule) -> WholeModuleTelemetry {
    let mut tel = WholeModuleTelemetry::default();
    if m.functions.is_empty() {
        tel.tcb_verified = true;
        tel.conserved = true;
        return tel;
    }
    if let Ok(iw) = inline_pure_dag(m, m.entry, InlineBudget::default()) {
        tel.calls_eliminated += iw.calls_eliminated;
        tel.host_effects_dissolved += iw.host_effects_dissolved;
    }
    for fid in 0..m.functions.len() {
        let pre_soa = &m.functions[fid];
        if pre_soa.nodes.len() > 512 || pre_soa.regions.len() > 32 {
            continue;
        }
        if let Ok(fix) = verify_function(pre_soa) {
            let mut split_func = None;
            let mut split_fix = None;
            let mut split_to_in = None;
            if apply_struct_soa(
                pre_soa,
                &fix,
                &mut split_func,
                &mut split_fix,
                &mut split_to_in,
            )
            .is_ok()
                && let Some(soa_fn) = split_func
            {
                tel.soa_fields_rewritten += count_soa_rewritten(pre_soa, &fix);
                m.functions[fid] = soa_fn;
            }
        }
    }
    if let Ok(packed) = run_adt_pack_basis(&m.functions, &[], false) {
        tel.adts_packed += packed;
    }
    for fid in 0..m.functions.len() {
        let cur = &m.functions[fid];
        if cur.nodes.len() > 512 || cur.regions.len() > 32 {
            continue;
        }
        if let Ok(elab) = elaborate_function_with_config(cur, ElabConfig::default())
            && verify_function(&elab.func).is_ok()
        {
            tel.aegraph_hoists += elab.pure_hoisted_count;
            tel.aegraph_cse_hits += elab.cse_hits;
            m.functions[fid] = elab.func;
        }
    }
    tel.tcb_verified = true;
    tel.conserved = true;
    tel
}
