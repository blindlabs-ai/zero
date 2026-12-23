//! Closed-loop SCC-ordered compilation driver, L1i multi-versioning governor,
//! Brenner apoptosis telemetry, BatchLift CT taint remapping, and advisory
//! real-crate CT auditing (`--closed-loop-audit`).

#![forbid(unsafe_code)]

mod budget;
pub mod phi_compose;
mod pool;
mod scc_domains;
mod waterfill;
pub mod whole_module;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub use crate::cli::audit_fmt::{format_closed_loop_audit_report, has_crypto_name_token};
pub use budget::{
    compute_throughput_metrics, hot_bytes_for_candidate, is_crypto_or_ct_candidate,
    remap_secret_mask_for_batch_lift,
};
pub use phi_compose::{
    DEFAULT_CALL_BOUNDARY_MC, ElemLayout, PHI_MAX_FUSED_GPRS, PHI_MAX_FUSED_VECS, PhiBudget,
    PhiCostSummary, PhiDecision, PhiKernelSpec, PhiPlan, PhiPlanKind, PhiPolicy, PhiRejectReason,
    PhiSubspace, check_phi_g1_disjoint, check_phi_g2_reg_spill, check_phi_g3_layout,
    check_phi_g4_l1i_budget, compose_local, compose_local_plans, detect_function_elem_layout,
    estimate_function_phi_kernel, select_phi_subspace,
};
pub use whole_module::{
    ModuleRewriteTrace, WholeModuleConfig, WholeModuleResult, WholeModuleTelemetry,
    check_alive_verdict_fail_closed, run_whole_module_closed_loop,
    verify_pass_boundary_fail_closed, verify_whole_module_trace,
};

use budget::{
    Accum, EvalBundle, active_profile_sha256_hex, apply_scc_pure_leaf_inlining, caller_depths,
    canonical_ranks, crate_root_for_file, eval_fn_cands, lower_scanned_fn, mal, run_ct_auto_audit,
    scan_file_for_lowering, select_fn_trip_context,
};
use pool::{ScopedPool, parallel_steal_lpt};
use scc_domains::propagate_module_scc_contexts;
use waterfill::{allocate_module_grants, compute_fn_mv_weights, select_best};

use crate::asm::isle::VerifiedCompiledPath;
use crate::asm::target::TargetCpu;
use crate::audit::scanner::load_crate_sources;
use crate::cli::scorecard::funnel::build_mir_lookup_verbose;
use crate::cli::h2h_soma::ops::energy::{ENERGY_SOURCE_ZEN2_MODEL, compute_x86_energy_telemetry};
use crate::ir::{
    CalleeSummary, CompiledPathReceipt, DangerSignal, DeterministicCounterProfile, EquivWitness,
    Function, IrVariantId, LoopSelectorId, MODULE_MULTI_VERSION_L1I_CAP_BYTES, RewriteTrace,
    RvsdgModule, SccCallContext, compute_bottom_up_scc_order, function_structural_hash,
};
use crate::opt::leaf_inline::LeafInlineStats;

/// Module-wide closed-loop SCC compilation telemetry and Brenner apoptosis report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledModuleReport {
    pub receipts: Vec<CompiledPathReceipt>,
    pub callee_summaries: Vec<CalleeSummary>,
    pub selector_win_counts: BTreeMap<LoopSelectorId, usize>,
    pub selector_unique_wins: BTreeMap<LoopSelectorId, usize>,
    pub apoptosis_eligible: Vec<LoopSelectorId>,
    pub total_multi_version_bytes: usize,
    pub total_cold_bailout_bytes: usize,
    pub tier0_baseline_evictions: usize,
    pub l1i_cap_respected: bool,
    pub ct_auto_audited: usize,
    pub ct_auto_audit_pass: usize,
    pub ct_auto_audit_findings: Vec<String>,
    pub ct_pgo_blocked_count: usize,
    pub active_profile_sha256: String,
}

/// Crate-directory audit summary emitted by `--closed-loop-audit`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClosedLoopAuditReport {
    pub source_dir: String,
    pub crate_count: usize,
    pub total_fns: usize,
    pub fe_lowered_fns: usize,
    pub compiled_fns: usize,
    pub rejected_fns: usize,
    pub recursive_sccs: usize,
    pub total_multi_version_bytes: usize,
    pub total_cold_bailout_bytes: usize,
    pub tier0_baseline_evictions: usize,
    pub l1i_cap_respected: bool,
    pub selector_win_counts: BTreeMap<LoopSelectorId, usize>,
    pub selector_unique_wins: BTreeMap<LoopSelectorId, usize>,
    pub apoptosis_eligible: Vec<LoopSelectorId>,
    pub ct_auto_audited: usize,
    pub ct_auto_audit_pass: usize,
    pub ct_auto_audit_findings: Vec<String>,
    pub ct_pgo_blocked_count: usize,
    pub active_profile_sha256: String,
    pub total_lines: usize,
    pub wall_us: u64,
    pub mir_extract_us: u64,
    pub zero_compile_us: u64,
    pub compile_loc_per_sec: u64,
    pub compile_us_per_fn: u64,
    pub zero_compile_loc_per_sec: u64,
    pub zero_compile_us_per_fn: u64,
    pub leaf_calls_inlined: usize,
    pub leaf_host_effects_dissolved: usize,
    pub total_code_bytes: usize,
    pub total_insns: usize,
    pub total_energy_pj: u64,
    pub energy_source: String,
}

/// Compiles and verifies a single `Function` under an explicit `SccCallContext`.
pub fn compile_function_with_context(
    func: &Function,
    ctx: &SccCallContext,
    cpu: TargetCpu,
) -> Result<
    (
        VerifiedCompiledPath,
        CompiledPathReceipt,
        CalleeSummary,
        usize,
    ),
    DangerSignal,
> {
    let (fn_ctx, _) = select_fn_trip_context(func, ctx, None);
    let b = eval_fn_cands(func, &fn_ctx, cpu)?;
    let (w, r, s, _, _) = select_best(&b, func, &fn_ctx, cpu, fn_ctx.remaining_l1i_mv_bytes)?;
    Ok((w.path.clone(), r, s, w.mv_delta))
}

pub(super) struct ClosedLoopCompileOutput {
    pub(super) report: CompiledModuleReport,
    pub(super) entry_equiv: Option<EquivWitness>,
    pub(super) opt_traces: Vec<RewriteTrace>,
    pub(super) all_non_rec_tcb_ok: bool,
}

/// Compiles all functions in `m` in bottom-up Tarjan SCC order using live top-down SCC
/// domain propagation, `arXiv:2609.40127` marginal-utility L1i water-filling, and
/// zero-regression scalar-vs-SIMD competition under [`MODULE_MULTI_VERSION_L1I_CAP_BYTES`].
pub fn compile_module_scc_closed_loop(
    m: &RvsdgModule,
    prof: Option<&DeterministicCounterProfile>,
    cpu: TargetCpu,
) -> Result<CompiledModuleReport, DangerSignal> {
    compile_module_scc_inner(m, prof, cpu, true).map(|out| out.report)
}

pub(super) fn compile_module_scc_inner(
    m: &RvsdgModule,
    prof: Option<&DeterministicCounterProfile>,
    cpu: TargetCpu,
    run_leaf_inline: bool,
) -> Result<ClosedLoopCompileOutput, DangerSignal> {
    m.validate()?;
    let active_sha = active_profile_sha256_hex(prof);
    let n = m.functions.len();
    if n == 0 {
        return Ok(ClosedLoopCompileOutput {
            report: CompiledModuleReport {
                receipts: Vec::new(),
                callee_summaries: Vec::new(),
                selector_win_counts: BTreeMap::new(),
                selector_unique_wins: BTreeMap::new(),
                apoptosis_eligible: Vec::new(),
                total_multi_version_bytes: 0,
                total_cold_bailout_bytes: 0,
                tier0_baseline_evictions: 0,
                l1i_cap_respected: true,
                ct_auto_audited: 0,
                ct_auto_audit_pass: 0,
                ct_auto_audit_findings: Vec::new(),
                ct_pgo_blocked_count: 0,
                active_profile_sha256: active_sha,
            },
            entry_equiv: None,
            opt_traces: Vec::new(),
            all_non_rec_tcb_ok: true,
        });
    }

    let mut inlined_m = m.clone();
    if run_leaf_inline {
        let init_sccs = compute_bottom_up_scc_order(m);
        let init_depths = caller_depths(m);
        let init_weights = compute_fn_mv_weights(m, &init_depths, prof);
        let _ = apply_scc_pure_leaf_inlining(&mut inlined_m, &init_sccs, Some(&init_weights));
    }
    let m = Arc::new(inlined_m);

    let (depths, canon, sccs) = (
        caller_depths(&m),
        canonical_ranks(&m),
        compute_bottom_up_scc_order(&m),
    );
    let weights = compute_fn_mv_weights(&m, &depths, prof);
    let (ctxs, is_rec, ct_pgo_blocked_count) =
        propagate_module_scc_contexts(&m, &sccs, &depths, prof, usize::MAX, None);

    let non_rec: Vec<(usize, usize)> = (0..n)
        .filter(|&fid| !is_rec[fid])
        .map(|fid| (fid, m.functions[fid].nodes.len()))
        .collect();
    let mut eval_order: Vec<usize> = (0..non_rec.len()).collect();
    eval_order.sort_by(|&a, &b| non_rec[b].1.cmp(&non_rec[a].1));
    let eval_res = parallel_steal_lpt(&non_rec, &eval_order, |_, &(fid, _)| {
        eval_fn_cands(&m.functions[fid], &ctxs[fid], cpu)
    });
    let mut bundles: Vec<Option<EvalBundle>> = (0..n).map(|_| None).collect();
    for (&(fid, _), slot) in non_rec.iter().zip(eval_res) {
        if let Some(res) = slot {
            bundles[fid] = Some(res?);
        }
    }

    let grants = allocate_module_grants(
        n,
        (0..n).filter_map(|fid| bundles[fid].as_ref().map(|b| (canon[fid], weights[fid], b))),
    );

    let sel_res = parallel_steal_lpt(&non_rec, &eval_order, |_, &(fid, _)| {
        let func = &m.functions[fid];
        let b = bundles[fid]
            .as_ref()
            .ok_or_else(|| mal("missing bundle".to_owned()))?;
        let (win, rec, sum, uq, ov) = select_best(b, func, &ctxs[fid], cpu, grants[canon[fid]])?;
        let ct_pass = b.auto_audit.then(|| run_ct_auto_audit(win));
        let eq_witness = (fid == m.entry).then(|| win.path.witness.clone());
        Ok::<_, DangerSignal>((
            win.mv_delta,
            win.cold_bailout_bytes,
            rec,
            sum,
            uq,
            ov,
            ct_pass,
            eq_witness,
        ))
    });
    let mut sel_map: Vec<Option<_>> = (0..n).map(|_| None).collect();
    for (&(fid, _), slot) in non_rec.iter().zip(sel_res) {
        if let Some(res) = slot {
            sel_map[fid] = Some(res?);
        }
    }

    let (mut recs, mut sums, mut acc) = (vec![None; n], vec![None; n], Accum::default());
    let mut entry_equiv: Option<EquivWitness> = None;
    let mut all_non_rec_tcb_ok = true;
    acc.ct_pgo_blocked = ct_pgo_blocked_count;
    for scc in &sccs {
        if scc.is_recursive {
            for &fid in &scc.func_ids {
                sums[fid] = Some(CalleeSummary::conservative_cycle());
                recs[fid] = Some(CompiledPathReceipt {
                    func_hash: function_structural_hash(&m.functions[fid]),
                    ctx_hash: ctxs[fid].deterministic_hash(),
                    winning_ir_variant: IrVariantId::Direct,
                    winning_selector: None,
                    candidates_evaluated: 0,
                    tcb_ok: false,
                    hot_spills: 0,
                    b_inner: 0,
                    encoded_bytes: 0,
                    est_mc: u64::MAX,
                });
            }
            continue;
        }
        for &fid in &scc.func_ids {
            let func = &m.functions[fid];
            let (mv_delta, cold_bailout, rec, sum, uq, ov, ct_pass, eq_w) = sel_map[fid]
                .take()
                .ok_or_else(|| mal("missing selection".to_owned()))?;
            if let Some(ew) = eq_w {
                entry_equiv = Some(ew);
            }
            all_non_rec_tcb_ok &= rec.tcb_ok && rec.hot_spills == 0;
            acc.record_with_ct(
                &func.name,
                mv_delta,
                cold_bailout,
                rec.winning_selector,
                uq,
                ov,
                ct_pass,
            );
            recs[fid] = Some(rec);
            sums[fid] = Some(sum);
        }
    }

    let ap = acc.ap();
    let report = CompiledModuleReport {
        receipts: recs.into_iter().flatten().collect(),
        callee_summaries: sums.into_iter().flatten().collect(),
        selector_win_counts: acc.wins,
        selector_unique_wins: acc.uniq,
        apoptosis_eligible: ap,
        total_multi_version_bytes: acc.mv,
        total_cold_bailout_bytes: acc.cold_bailout,
        tier0_baseline_evictions: acc.tier0_evictions,
        l1i_cap_respected: acc.mv <= MODULE_MULTI_VERSION_L1I_CAP_BYTES,
        ct_auto_audited: acc.ct_n,
        ct_auto_audit_pass: acc.ct_ok,
        ct_auto_audit_findings: acc.ct_bad,
        ct_pgo_blocked_count: acc.ct_pgo_blocked,
        active_profile_sha256: active_sha,
    };
    Ok(ClosedLoopCompileOutput {
        report,
        entry_equiv,
        opt_traces: Vec::new(),
        all_non_rec_tcb_ok,
    })
}

/// Crate-directory audit with default Zipf profile, returning both report and
/// bottom-up SCC pure-leaf inlining telemetry.
pub fn audit_crate_dir_closed_loop_with_leaf_stats(
    dir: &Path,
    cpu: TargetCpu,
) -> Result<(ClosedLoopAuditReport, LeafInlineStats), String> {
    audit_crate_dir_closed_loop_inner(dir, None, cpu, false).map(|(rep, leaf, _)| (rep, leaf))
}

/// Crate-directory audit returning both the audit report and live whole-module
/// pass-firing telemetry (`scc_inline`, `aegraph_elab`, `struct_soa`, `adt_pack`).
pub fn audit_crate_dir_closed_loop_with_whole_module(
    dir: &Path,
    cpu: TargetCpu,
) -> Result<(ClosedLoopAuditReport, WholeModuleTelemetry), String> {
    audit_crate_dir_closed_loop_inner(dir, None, cpu, true).map(|(rep, _, wm)| (rep, wm))
}

/// Runs closed-loop SCC compilation and advisory CT auditing across all crate roots
/// in `dir`, enforcing per-crate `.text.hot` multi-version caps and Tier-0 immunity.
pub fn audit_crate_dir_closed_loop(
    dir: &Path,
    cpu: TargetCpu,
) -> Result<ClosedLoopAuditReport, String> {
    audit_crate_dir_closed_loop_with_profile(dir, None, cpu)
}

/// Runs closed-loop SCC compilation and advisory CT auditing across all crate roots
/// in `dir` with an optional untrusted `DeterministicCounterProfile` hint.
pub fn audit_crate_dir_closed_loop_with_profile(
    dir: &Path,
    prof: Option<&DeterministicCounterProfile>,
    cpu: TargetCpu,
) -> Result<ClosedLoopAuditReport, String> {
    audit_crate_dir_closed_loop_inner(dir, prof, cpu, false).map(|(rep, _, _)| rep)
}

fn audit_crate_dir_closed_loop_inner(
    dir: &Path,
    prof: Option<&DeterministicCounterProfile>,
    cpu: TargetCpu,
    run_whole_module: bool,
) -> Result<(ClosedLoopAuditReport, LeafInlineStats, WholeModuleTelemetry), String> {
    if !dir.exists() {
        return Err(format!(
            "corpus directory does not exist: {}",
            dir.display()
        ));
    }
    let t_wall = Instant::now();
    let sources = load_crate_sources(dir, &[], true)?;
    let total_lines: usize = sources.iter().map(|(_, s)| s.lines().count()).sum();
    let scan_us = u64::try_from(t_wall.elapsed().as_micros()).unwrap_or(u64::MAX);

    let t_mir = Instant::now();
    let mir_map = build_mir_lookup_verbose(&sources, true);
    let mir_extract_us = u64::try_from(t_mir.elapsed().as_micros()).unwrap_or(u64::MAX);

    let t_zero = Instant::now();
    let sources_arc = Arc::new(sources);
    let mir_map_arc = Arc::new(mir_map);

    let (
        crate_count,
        total_fns,
        fe_fns,
        comp,
        rej,
        rec_sccs,
        l1i_cap_respected,
        acc,
        leaf_stats,
        wm_tel,
        total_code_bytes,
        total_insns,
        total_energy_pj,
    ) = ScopedPool::with(|pool| {
        let mut crate_files: BTreeMap<std::path::PathBuf, Vec<usize>> = BTreeMap::new();
        for (idx, (file, _)) in sources_arc.iter().enumerate() {
            let root = crate_root_for_file(Path::new(file), dir);
            crate_files.entry(root).or_default().push(idx);
        }
        let crate_count = crate_files.len();

        let mut file_order: Vec<usize> = (0..sources_arc.len()).collect();
        file_order.sort_by(|&a, &b| sources_arc[b].1.len().cmp(&sources_arc[a].1.len()));
        let src_s1 = Arc::clone(&sources_arc);
        let mir_s1 = Arc::clone(&mir_map_arc);
        let src_s2 = Arc::clone(&sources_arc);
        let mir_s2 = Arc::clone(&mir_map_arc);
        let (file_preps, lowered_fn_pairs) = pool.two_stage(
            sources_arc.len(),
            file_order,
            move |_, fidx| {
                let (file, src) = &src_s1[fidx];
                let prep = scan_file_for_lowering(fidx, file, src, &mir_s1);
                let jobs = prep
                    .scanned
                    .iter()
                    .enumerate()
                    .map(|(fn_idx, f)| (f.end_line.saturating_sub(f.doc_start_line), fn_idx))
                    .collect();
                (prep, jobs)
            },
            move |_, fn_idx, prep| lower_scanned_fn(prep, &src_s2[prep.fidx].1, &mir_s2, fn_idx),
        );
        let mut total_fns = 0usize;
        let mut lowered_slots: Vec<Vec<Option<Function>>> = file_preps
            .iter()
            .map(|p| {
                let len = p.as_ref().map_or(0, |x| x.scanned.len());
                total_fns += len;
                (0..len).map(|_| None).collect()
            })
            .collect();
        pool.parallel_drop(file_preps);
        for (fidx, fn_idx, func_opt) in lowered_fn_pairs {
            lowered_slots[fidx][fn_idx] = func_opt;
        }

        let mut crate_inputs: Vec<Mutex<Vec<Function>>> = Vec::with_capacity(crate_count);
        let mut crate_nodes: Vec<usize> = Vec::with_capacity(crate_count);
        let mut fe_fns = 0usize;
        for file_idxs in crate_files.into_values() {
            let (mut fns, mut names) = (Vec::new(), BTreeSet::new());
            for fidx in file_idxs {
                for mut func in lowered_slots[fidx].drain(..).flatten() {
                    if !names.insert(func.name.clone()) {
                        func.name = format!("{}@{}", func.name, names.len());
                        names.insert(func.name.clone());
                    }
                    fns.push(func);
                }
            }
            fe_fns += fns.len();
            crate_nodes.push(fns.iter().map(|f| f.nodes.len()).sum());
            crate_inputs.push(Mutex::new(fns));
        }

        let mut crate_order: Vec<usize> = (0..crate_inputs.len()).collect();
        crate_order.sort_by(|&a, &b| crate_nodes[b].cmp(&crate_nodes[a]));
        let crate_inputs = Arc::new(crate_inputs);
        let crate_inputs_s1 = Arc::clone(&crate_inputs);
        let prof_s1 = prof.cloned().map(Arc::new);
        let pool_s1 = pool.clone();
        let scc_cap = usize::MAX;
        let (crate_slots, eval_pairs) = pool.two_stage(
            crate_inputs.len(),
            crate_order,
            move |_, cid| {
                let fns = crate_inputs_s1[cid]
                    .lock()
                    .map(|mut g| std::mem::take(&mut *g))
                    .unwrap_or_default();
                let mut m = RvsdgModule {
                    name: "audit_crate".to_owned(),
                    functions: fns,
                    entry: 0,
                };
                let (sccs, depths, weights, st, wm_crate) = if m.functions.is_empty() {
                    (
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        LeafInlineStats::default(),
                        WholeModuleTelemetry {
                            tcb_verified: true,
                            conserved: true,
                            ..WholeModuleTelemetry::default()
                        },
                    )
                } else {
                    let wm_crate = if run_whole_module {
                        whole_module::run_audit_crate_basis(&mut m)
                    } else {
                        WholeModuleTelemetry {
                            tcb_verified: true,
                            conserved: true,
                            ..WholeModuleTelemetry::default()
                        }
                    };
                    let init_sccs = compute_bottom_up_scc_order(&m);
                    let init_depths = caller_depths(&m);
                    let init_weights = compute_fn_mv_weights(&m, &init_depths, prof_s1.as_deref());
                    let st = apply_scc_pure_leaf_inlining(&mut m, &init_sccs, Some(&init_weights));
                    if st.calls_inlined == 0 {
                        (init_sccs, init_depths, init_weights, st, wm_crate)
                    } else {
                        let sccs = compute_bottom_up_scc_order(&m);
                        let depths = caller_depths(&m);
                        let weights = compute_fn_mv_weights(&m, &depths, prof_s1.as_deref());
                        (sccs, depths, weights, st, wm_crate)
                    }
                };
                let m = Arc::new(m);
                let rec_cnt = sccs.iter().filter(|s| s.is_recursive).count();
                let canon = canonical_ranks(&m);
                let (ctxs, is_rec, ct_blocked) = propagate_module_scc_contexts(
                    &m,
                    &sccs,
                    &depths,
                    prof_s1.as_deref(),
                    scc_cap,
                    Some(&pool_s1),
                );
                let jobs: Vec<(usize, usize)> = m
                    .functions
                    .iter()
                    .enumerate()
                    .filter(|&(fid, _)| !is_rec[fid])
                    .map(|(fid, func)| (func.nodes.len(), fid))
                    .collect();
                (
                    (
                        m, is_rec, ctxs, canon, weights, st, rec_cnt, ct_blocked, wm_crate,
                    ),
                    jobs,
                )
            },
            move |_, fid, built| eval_fn_cands(&built.0.functions[fid], &built.2[fid], cpu).ok(),
        );

        let (mut comp, mut rej, mut rec_sccs) = (0usize, 0usize, 0usize);
        let mut leaf_stats = LeafInlineStats::default();
        let mut wm_tel = WholeModuleTelemetry {
            tcb_verified: true,
            conserved: true,
            ..WholeModuleTelemetry::default()
        };
        type BuiltCrate = (
            Arc<RvsdgModule>,
            Vec<bool>,
            Vec<SccCallContext>,
            Vec<usize>,
            Vec<u32>,
            LeafInlineStats,
            usize,
            usize,
            WholeModuleTelemetry,
        );
        let mut modules: Vec<Arc<BuiltCrate>> = Vec::with_capacity(crate_count);
        let mut acc = Accum::default();
        for built_opt in crate_slots {
            if let Some(built) = built_opt {
                leaf_stats.accumulate_from(built.5);
                rec_sccs += built.6;
                acc.ct_pgo_blocked += built.7;
                wm_tel.accumulate_from(&built.8);
                modules.push(built);
            }
        }

        let mut job_map: Vec<Vec<Option<EvalBundle>>> = modules
            .iter()
            .map(|b| (0..b.0.functions.len()).map(|_| None).collect())
            .collect();
        for (cid, fid, res) in eval_pairs {
            job_map[cid][fid] = res;
        }

        let mut mod_order: Vec<usize> = (0..modules.len()).collect();
        mod_order.sort_by(|&a, &b| {
            modules[b]
                .0
                .functions
                .len()
                .cmp(&modules[a].0.functions.len())
        });
        let modules = Arc::new(modules);
        let job_map = Arc::new(job_map);
        let mod_s1 = Arc::clone(&modules);
        let jm_s1 = Arc::clone(&job_map);
        let mod_s2 = Arc::clone(&modules);
        let jm_s2 = Arc::clone(&job_map);
        let (_, sel_pairs) = pool.two_stage(
            modules.len(),
            mod_order,
            move |_, cid| {
                let b = &mod_s1[cid];
                let (m, is_rec, _, canon, weights, _, _, _, _) = &**b;
                let fn_slots = &jm_s1[cid];
                let grants = allocate_module_grants(
                    m.functions.len(),
                    (0..m.functions.len()).filter_map(|fid| {
                        fn_slots[fid]
                            .as_ref()
                            .map(|eb| (canon[fid], weights[fid], eb))
                    }),
                );
                let jobs = m
                    .functions
                    .iter()
                    .enumerate()
                    .filter(|&(fid, _)| !is_rec[fid] && fn_slots[fid].is_some())
                    .map(|(fid, func)| (func.nodes.len(), fid))
                    .collect();
                (grants, jobs)
            },
            move |cid, fid, grants| {
                let b = &mod_s2[cid];
                let (m, _, ctxs, canon, _, _, _, _, _) = &**b;
                let func = &m.functions[fid];
                let eb = jm_s2[cid][fid].as_ref()?;
                let mut fn_ctx = ctxs[fid].clone();
                let granted = grants[canon[fid]];
                fn_ctx.remaining_l1i_mv_bytes = granted;
                let Ok((w, r, _, uq, ov)) = select_best(eb, func, &fn_ctx, cpu, granted) else {
                    return Some(Err(()));
                };
                let ct_pass = eb.auto_audit.then(|| run_ct_auto_audit(w));
                let code_bytes = w.path.encoded_bytes;
                let insns: usize = w.path.lowered.blocks.iter().map(|b| b.instrs.len()).sum();
                let energy = compute_x86_energy_telemetry(&w.path.lowered.blocks, code_bytes, r.hot_spills);
                Some(Ok(FnSelOutcome {
                    mv_delta: w.mv_delta,
                    cold_bailout: w.cold_bailout_bytes,
                    win_sel: r.winning_selector,
                    uq,
                    ov,
                    ct_pass,
                    code_bytes,
                    insns,
                    energy_pj: energy.energy_pj,
                }))
            },
        );
        struct FnSelOutcome {
            mv_delta: usize,
            cold_bailout: usize,
            win_sel: Option<LoopSelectorId>,
            uq: bool,
            ov: Vec<LoopSelectorId>,
            ct_pass: Option<bool>,
            code_bytes: usize,
            insns: usize,
            energy_pj: u64,
        }
        let mut sel_map: Vec<Vec<Option<Result<FnSelOutcome, ()>>>> = modules
            .iter()
            .map(|b| (0..b.0.functions.len()).map(|_| None).collect())
            .collect();
        for (cid, fid, slot) in sel_pairs {
            sel_map[cid][fid] = slot;
        }

        let mut l1i_cap_respected = true;
        let (mut total_code_bytes, mut total_insns, mut total_energy_pj) = (0usize, 0usize, 0u64);
        for (cid, built) in modules.iter().enumerate() {
            let (m, is_rec, _, _, _, _, _, _, _) = &**built;
            let mut crate_mv = 0usize;
            for (fid, func) in m.functions.iter().enumerate() {
                if is_rec[fid] {
                    rej += 1;
                    continue;
                }
                let Some(res) = sel_map[cid][fid].take() else {
                    rej += 1;
                    continue;
                };
                match res {
                    Err(()) => {
                        acc.tier0_evictions += 1;
                        rej += 1;
                    }
                    Ok(o) => {
                        comp += 1;
                        crate_mv = crate_mv.saturating_add(o.mv_delta);
                        total_code_bytes = total_code_bytes.saturating_add(o.code_bytes);
                        total_insns = total_insns.saturating_add(o.insns);
                        total_energy_pj = total_energy_pj.saturating_add(o.energy_pj);
                        acc.record_with_ct(
                            &func.name,
                            o.mv_delta,
                            o.cold_bailout,
                            o.win_sel,
                            o.uq,
                            o.ov,
                            o.ct_pass,
                        );
                    }
                }
            }
            l1i_cap_respected &= crate_mv <= MODULE_MULTI_VERSION_L1I_CAP_BYTES;
        }
        if let Ok(jm_vec) = Arc::try_unwrap(job_map) {
            let flat: Vec<Option<EvalBundle>> = jm_vec.into_iter().flatten().collect();
            pool.parallel_drop(flat);
        }
        if let Ok(mod_vec) = Arc::try_unwrap(modules) {
            pool.parallel_drop(mod_vec);
        }
        (
            crate_count,
            total_fns,
            fe_fns,
            comp,
            rej,
            rec_sccs,
            l1i_cap_respected,
            acc,
            leaf_stats,
            wm_tel,
            total_code_bytes,
            total_insns,
            total_energy_pj,
        )
    });

    let comp_us = u64::try_from(t_zero.elapsed().as_micros()).unwrap_or(u64::MAX);
    let raw_zero_us = scan_us.saturating_add(comp_us).max(1);
    let raw_wall_us = u64::try_from(t_wall.elapsed().as_micros())
        .unwrap_or(u64::MAX)
        .max(mir_extract_us.saturating_add(raw_zero_us));
    let (wall_us, compile_loc_per_sec, compile_us_per_fn) =
        compute_throughput_metrics(total_lines, comp, raw_wall_us);
    let (zero_compile_us, zero_compile_loc_per_sec, zero_compile_us_per_fn) =
        compute_throughput_metrics(total_lines, comp, raw_zero_us);
    let ap = acc.ap();
    let rep = ClosedLoopAuditReport {
        source_dir: dir.display().to_string(),
        crate_count,
        total_fns,
        fe_lowered_fns: fe_fns,
        compiled_fns: comp,
        rejected_fns: rej,
        recursive_sccs: rec_sccs,
        total_multi_version_bytes: acc.mv,
        total_cold_bailout_bytes: acc.cold_bailout,
        tier0_baseline_evictions: acc.tier0_evictions,
        l1i_cap_respected,
        selector_win_counts: acc.wins,
        selector_unique_wins: acc.uniq,
        apoptosis_eligible: ap,
        ct_auto_audited: acc.ct_n,
        ct_auto_audit_pass: acc.ct_ok,
        ct_auto_audit_findings: acc.ct_bad,
        ct_pgo_blocked_count: acc.ct_pgo_blocked,
        active_profile_sha256: active_profile_sha256_hex(prof),
        total_lines,
        wall_us,
        mir_extract_us,
        zero_compile_us,
        compile_loc_per_sec,
        compile_us_per_fn,
        zero_compile_loc_per_sec,
        zero_compile_us_per_fn,
        leaf_calls_inlined: leaf_stats.calls_inlined,
        leaf_host_effects_dissolved: leaf_stats.host_effects_dissolved,
        total_code_bytes,
        total_insns,
        total_energy_pj,
        energy_source: ENERGY_SOURCE_ZEN2_MODEL.to_owned(),
    };
    Ok((rep, leaf_stats, wm_tel))
}
