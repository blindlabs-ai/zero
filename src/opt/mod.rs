//! `zero-opt`: Proof-carrying optimizer, sparse reduced-product abstract
//! interpreter, aegraph saturation engine, chordal SSA register allocator, and
//! deterministic counterexample PoC synthesizer over `zero-ir::RvsdgModule`.

#![forbid(unsafe_code)]

pub mod adt_pack;
pub mod aegraph;
pub mod aegraph_elab;
pub mod batch_lift;
pub mod chordal_ra;
mod cold_spill;
pub mod commutator;
pub mod delta_transport;
pub mod effect_relax;
pub mod egraph;
pub mod fixpoint;
pub mod frontier;
pub mod guarded_bailout;
pub mod hot_path_split;
pub(crate) mod ir_util;
pub mod leaf_inline;
pub mod monoid_vec;
pub mod nd_tile;
pub mod nibble_lut_transport;
mod opt_hint_policy;
pub mod poc_synth;
pub mod scc_inline;
pub mod storage_lattice;
pub mod struct_soa;
pub mod symplectic_color;
pub mod tropical_transport;
pub mod unroll;

pub use aegraph::{
    OptimizedFunction, OptimizedModule, count_bounds_checks, count_divs_rems, optimize_function,
    optimize_module, region_count,
};
pub use batch_lift::batch_lift_0d_to_1d;
pub use chordal_ra::{allocate_module_registers, allocate_registers};
pub use commutator::{CommutatorAuditReport, run_commutator_audit};
pub use effect_relax::{
    extract_callee_effect_summary, make_pure_read, remove_write_effect_disjoint,
    split_alias_mem_chains,
};
pub use egraph::{
    CubicalEGraphConfig, CubicalOptReceipt, CubicalRegionOptResult, EGraph, ENode, EPat,
    RewriteRule, agda_laws_to_rewrite_rules, builtin_cubical_laws, enode_hw_cost,
    from_agda_path_law, optimize_function_with_agda_file, optimize_function_with_cubical_egraph,
    optimize_regions_with_cubical_egraph, rvsdg_dag_cost, rvsdg_tree_cost,
};
pub use fixpoint::{FunctionFixpoint, analyze_function, analyze_module};
pub use frontier::*;
pub use guarded_bailout::{
    GUARDED_BAILOUT_HOST_TAG, GuardedBailoutReport, LEAN_GUARDED_BAILOUT_SHA256,
    VerificationRegime, synthesize_guarded_bailout,
};
pub use hot_path_split::{
    HotPathSplitReport, ThetaHotPathClass, classify_theta_hot_path,
    split_pure_hot_path_cold_exit_thetas,
};
pub use monoid_vec::*;
pub use nd_tile::{
    EqScanWidth, NdKernelKind, NdLiftReport, NdLoweredPlan, NdWidthPlan, RegPressure,
    emit_with_nd_lift, lift_nd_kernels_and_eq_scan, select_nd_width,
};
pub use poc_synth::{SynthesizedPoc, synthesize_poc};
pub use struct_soa::{detect_strided_aos, rewrite_aos_to_soa};
pub use unroll::{strip_mine_function, unroll_function};

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    ArchProfile, AxiomId, BufAccess, CmpKind, DangerSignal, Function, NodeId, Op, OptHint,
    ProofHint, RegMap, RegionId, RewriteStep, RewriteTrace, SafetyWitness, SideCondition,
};

/// Complete verified optimization and register-allocation bundle for one `Function`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedOptResult {
    pub pre_fixpoint: FunctionFixpoint,
    pub optimized: OptimizedFunction,
    pub post_fixpoint: FunctionFixpoint,
    pub reg_map: RegMap,
    pub witness: SafetyWitness,
    pub trace: RewriteTrace,
}

/// Runs sparse reduced-product abstract interpretation on `func`.
pub fn verify_function(func: &Function) -> Result<FunctionFixpoint, DangerSignal> {
    fixpoint::analyze_function(func)
}

/// Verifies `func`, saturates via the aegraph, flattens/unrolls certified
/// control flow, re-saturates when changed, re-verifies the optimized RVSDG,
/// and allocates chordal SSA registers for `profile`.
pub fn prove_and_optimize(
    func: &Function,
    profile: ArchProfile,
) -> Result<VerifiedOptResult, DangerSignal> {
    optimize_verified_pipeline(func, profile, true)
}

/// Runs [`prove_and_optimize`] with explicit Cubical Path-Law E-Graph mode toggle.
pub fn prove_and_optimize_with_cubical(
    func: &Function,
    profile: ArchProfile,
    enable_cubical: bool,
) -> Result<VerifiedOptResult, DangerSignal> {
    optimize_verified_pipeline_with_cubical_mode(func, profile, true, None, enable_cubical)
}

/// Runs the live color-waist pass before [`prove_and_optimize`].
pub fn prove_and_optimize_color_waist(
    func: &Function,
    profile: ArchProfile,
    allow_fp_fma: bool,
) -> Result<(VerifiedOptResult, symplectic_color::ColorWaistPlan), DangerSignal> {
    let isa = symplectic_color::isa_for_arch_profile(profile);
    let plan = symplectic_color::optimize_function_via_color_waist(func, isa, allow_fp_fma).map_err(|detail| DangerSignal::MalformedBinary { detail })?;
    Ok((prove_and_optimize(&plan.opt_func, profile)?, plan))
}

pub(crate) fn optimize_verified_pipeline(
    func: &Function,
    profile: ArchProfile,
    run_hot_split: bool,
) -> Result<VerifiedOptResult, DangerSignal> {
    optimize_verified_pipeline_with_pre(func, profile, run_hot_split, None)
}

pub(crate) fn optimize_verified_pipeline_with_pre(
    func: &Function,
    profile: ArchProfile,
    run_hot_split: bool,
    pre_fix: Option<FunctionFixpoint>,
) -> Result<VerifiedOptResult, DangerSignal> {
    optimize_verified_pipeline_with_cubical_mode(func, profile, run_hot_split, pre_fix, true)
}

pub(crate) fn optimize_verified_pipeline_with_cubical_mode(
    func: &Function,
    profile: ArchProfile,
    run_hot_split: bool,
    pre_fix: Option<FunctionFixpoint>,
    enable_cubical: bool,
) -> Result<VerifiedOptResult, DangerSignal> {
    if func.opt_hint == OptHint::None {
        return opt_hint_policy::optimize_none_direct(func, profile, pre_fix);
    }
    let is_size_opt = func.opt_hint == OptHint::Size;
    let mut pre_fixpoint = match pre_fix {
        Some(pf) => pf,
        None => fixpoint::analyze_function(func)?,
    };
    rebase_local_dbm_hints(func, &mut pre_fixpoint.witness);
    let split = if run_hot_split && !is_size_opt {
        hot_path_split::try_split_for_opt_prevalidated(func)?
    } else {
        None
    };
    let (mut split_func, mut split_fix, mut split_to_in) = match split {
        Some((s_fn, s_map)) => {
            let mut s_fix = fixpoint::analyze_function_prevalidated(&s_fn)?;
            rebase_local_dbm_hints(&s_fn, &mut s_fix.witness);
            (Some(s_fn), Some(s_fix), Some(s_map))
        }
        None => (None, None, None),
    };
    struct_soa::apply_pipeline(
        func,
        &pre_fixpoint,
        &mut split_func,
        &mut split_fix,
        &mut split_to_in,
    )?;
    let work_func = split_func.as_ref().unwrap_or(func);
    let work_fix = split_fix.as_ref().unwrap_or(&pre_fixpoint);
    let (cw_fn, cw_fx) = match symplectic_color::optimize_function_via_color_waist(
        work_func,
        symplectic_color::isa_for_arch_profile(profile),
        false,
    ) {
        Ok(p) if p.dce_pruned > 0 || p.effect_reorders > 0 => {
            let mut fx = fixpoint::analyze_function_prevalidated(&p.opt_func)?;
            rebase_local_dbm_hints(&p.opt_func, &mut fx.witness);
            (Some(p.opt_func), Some(fx))
        }
        _ => (None, None),
    };
    let work_func = cw_fn.as_ref().unwrap_or(work_func);
    let work_fix = cw_fx.as_ref().unwrap_or(work_fix);
    let (opt1, cub1_changed) =
        egraph::region_pass::run_cubical_then_aegraph(work_func, work_fix, enable_cubical)?;
    let mid1_fix = if !cub1_changed
        && opt1.trace.steps.is_empty()
        && opt1.func.nodes.len() == work_func.nodes.len()
        && opt1.func == *work_func
    {
        work_fix.clone()
    } else {
        fixpoint::analyze_function_prevalidated(&opt1.func)?
    };
    let has_cf = opt1.func.nodes.iter().any(|n| {
        matches!(
            n.op,
            Op::Gamma { .. } | Op::Select { .. } | Op::Theta { .. }
        )
    });
    if !has_cf || is_size_opt {
        let trace = match split_to_in.as_ref() {
            Some(s_map) => remap_trace_to_input(func, &opt1.func, &opt1.trace, s_map),
            None => opt1.trace,
        };
        let mut out_func = opt1.func;
        let collapsed = pre_ra_collapse_for_trace(&mut out_func, &trace);
        let mut optimized = OptimizedFunction {
            func: out_func,
            trace,
        };
        let post_fixpoint = if collapsed {
            fixpoint::analyze_function_prevalidated(&optimized.func)?
        } else {
            mid1_fix
        };
        let (reg_map, rescued) = allocate_or_rescue_base_map(&mut optimized.func, profile)?;
        let post_fixpoint = if rescued {
            fixpoint::analyze_function_prevalidated(&optimized.func)?
        } else {
            post_fixpoint
        };
        let witness = post_fixpoint.witness.clone();
        let trace = optimized.trace.clone();
        return Ok(VerifiedOptResult {
            pre_fixpoint,
            optimized,
            post_fixpoint,
            reg_map,
            witness,
            trace,
        });
    }
    let unrolled = unroll::unroll_function_with_map_prevalidated(&opt1.func, &mid1_fix)?;

    if !unrolled.changed || unrolled.func == opt1.func {
        let (mut out_func, out_trace) = (opt1.func, opt1.trace);
        let trace = match split_to_in.as_ref() {
            Some(s_map) => remap_trace_to_input(func, &out_func, &out_trace, s_map),
            None => out_trace,
        };
        let collapsed = pre_ra_collapse_for_trace(&mut out_func, &trace);
        let post_fixpoint = if collapsed {
            fixpoint::analyze_function_prevalidated(&out_func)?
        } else {
            mid1_fix
        };
        let mut optimized = OptimizedFunction {
            func: out_func,
            trace,
        };
        let (reg_map, rescued) = allocate_or_rescue_base_map(&mut optimized.func, profile)?;
        let post_fixpoint = if rescued {
            fixpoint::analyze_function_prevalidated(&optimized.func)?
        } else {
            post_fixpoint
        };
        let witness = post_fixpoint.witness.clone();
        let trace = optimized.trace.clone();
        return Ok(VerifiedOptResult {
            pre_fixpoint,
            optimized,
            post_fixpoint,
            reg_map,
            witness,
            trace,
        });
    }

    let mid2_fix = if unrolled.trace.steps.is_empty() && unrolled.func == opt1.func {
        mid1_fix
    } else {
        fixpoint::analyze_function_prevalidated(&unrolled.func)?
    };
    let (opt2, cub2_changed) =
        egraph::region_pass::run_cubical_then_aegraph(&unrolled.func, &mid2_fix, enable_cubical)?;
    let raw_composed = compose_traces(
        work_func,
        &unrolled.func,
        &opt2.func,
        &opt1.trace,
        &unrolled.trace,
        &opt2.trace,
        &opt1.out_to_in_node,
        &unrolled.in_to_out_node,
        &unrolled.out_to_in_node,
        &opt2.in_to_out_node,
    );
    let composed_trace = match split_to_in.as_ref() {
        Some(s_map) => remap_trace_to_input(func, &opt2.func, &raw_composed, s_map),
        None => raw_composed,
    };
    let mut opt2_func = opt2.func;
    let opt2_unchanged = !cub2_changed
        && opt2.trace.steps.is_empty()
        && opt2_func.nodes.len() == unrolled.func.nodes.len()
        && opt2_func == unrolled.func;
    let collapsed = pre_ra_collapse_for_trace(&mut opt2_func, &composed_trace);
    let mut optimized = OptimizedFunction {
        func: opt2_func,
        trace: composed_trace,
    };
    let post_fixpoint = if opt2_unchanged && !collapsed {
        mid2_fix
    } else {
        fixpoint::analyze_function_prevalidated(&optimized.func)?
    };
    let (reg_map, rescued) = allocate_or_rescue_base_map(&mut optimized.func, profile)?;
    let post_fixpoint = if rescued {
        fixpoint::analyze_function_prevalidated(&optimized.func)?
    } else {
        post_fixpoint
    };
    let witness = post_fixpoint.witness.clone();
    let trace = optimized.trace.clone();
    Ok(VerifiedOptResult {
        pre_fixpoint,
        optimized,
        post_fixpoint,
        reg_map,
        witness,
        trace,
    })
}

/// Shared trimmed-direct optimization finisher for `optimize_large_direct_with_pre`
/// and `fixpoint::audit_fast::prove_audit_fast`.
pub(crate) fn finish_trimmed_direct_with(
    func: &Function,
    pre_fixpoint: FunctionFixpoint,
    profile: ArchProfile,
    analyze_post: impl FnOnce(&Function) -> Result<FunctionFixpoint, DangerSignal>,
    alloc_regs: impl FnOnce(&Function, ArchProfile) -> Result<RegMap, DangerSignal>,
) -> Result<VerifiedOptResult, DangerSignal> {
    let mut opt_func = func.clone();
    let mut dummy_trace = RewriteTrace::default();
    let (_, changed) = aegraph::trim_and_compact_status(&mut opt_func, &mut dummy_trace);
    let collapsed = chordal_ra::apply_pre_ra_collapse_status(&mut opt_func, None, None);
    let reg_map = match alloc_regs(&opt_func, profile) {
        Ok(rm) => rm,
        Err(err @ DangerSignal::RegisterSpill { .. }) if profile == ArchProfile::X86_64Avx2 => {
            match chordal_ra::allocate_registers_with_idle_vec_rescue(&mut opt_func, profile) {
                Ok((rm, _, _)) => rm,
                Err(_) => return Err(err),
            }
        }
        Err(err) => return Err(err),
    };
    let post_fixpoint = if changed || collapsed || opt_func != *func {
        analyze_post(&opt_func)?
    } else {
        pre_fixpoint.clone()
    };
    let trace = RewriteTrace::default();
    let witness = post_fixpoint.witness.clone();
    Ok(VerifiedOptResult {
        pre_fixpoint,
        optimized: OptimizedFunction {
            func: opt_func,
            trace: trace.clone(),
        },
        post_fixpoint,
        reg_map,
        witness,
        trace,
    })
}

/// Fast verified direct pipeline for large non-compact functions (`nodes > 512 || regions > 32`):
/// skips speculative `aegraph`/`unroll` while keeping full `fixpoint` + `chordal_ra`.
pub(crate) fn optimize_large_direct_with_pre(
    func: &Function,
    profile: ArchProfile,
    pre_fix: Option<FunctionFixpoint>,
) -> Result<VerifiedOptResult, DangerSignal> {
    let mut pre_fixpoint = match pre_fix {
        Some(pf) => pf,
        None => fixpoint::analyze_function(func)?,
    };
    rebase_local_dbm_hints(func, &mut pre_fixpoint.witness);
    finish_trimmed_direct_with(
        func,
        pre_fixpoint,
        profile,
        fixpoint::analyze_function_prevalidated,
        chordal_ra::allocate_registers_prevalidated,
    )
}

/// Runs `prove_and_optimize` and additionally applies certified Zen 2 AVX2
/// strip-mining (`AxiomId::StripMineLoop`) over counted slice `Op::Theta` loops.
pub fn prove_and_optimize_strip_mined(
    func: &Function,
    profile: ArchProfile,
    vec_lanes: usize,
) -> Result<VerifiedOptResult, DangerSignal> {
    prove_and_optimize_strip_mined_with_pre(func, profile, vec_lanes, None, false)
}

pub(crate) fn prove_and_optimize_strip_mined_with_pre(
    func: &Function,
    profile: ArchProfile,
    vec_lanes: usize,
    pre_fix: Option<FunctionFixpoint>,
    require_strip_changed: bool,
) -> Result<VerifiedOptResult, DangerSignal> {
    if func.opt_hint == OptHint::None {
        if require_strip_changed {
            return Err(DangerSignal::MalformedBinary {
                detail: "strip-mining disabled by #[optimize(none)]".to_owned(),
            });
        }
        return opt_hint_policy::optimize_none_direct(func, profile, pre_fix);
    }
    if func.opt_hint == OptHint::Size {
        if require_strip_changed {
            return Err(DangerSignal::MalformedBinary {
                detail: "strip-mining disabled by #[optimize(size)]".to_owned(),
            });
        }
        return optimize_verified_pipeline_with_cubical_mode(func, profile, false, pre_fix, true);
    }
    let mut pre_fixpoint = match pre_fix {
        Some(pf) => pf,
        None => fixpoint::analyze_function(func)?,
    };
    rebase_local_dbm_hints(func, &mut pre_fixpoint.witness);
    let (opt1, cub1_changed) =
        egraph::region_pass::run_cubical_then_aegraph(func, &pre_fixpoint, true)?;
    let mid1_fix = if !cub1_changed && opt1.trace.steps.is_empty() && opt1.func == *func {
        pre_fixpoint.clone()
    } else {
        fixpoint::analyze_function_prevalidated(&opt1.func)?
    };
    let unrolled = unroll::unroll_function_with_map_prevalidated(&opt1.func, &mid1_fix)?;

    let (mid_after_unroll_func, mid_after_unroll_trace, u_in_to_out, u_out_to_in) =
        if unrolled.changed {
            let unrolled_trace = compose_traces(
                func,
                &opt1.func,
                &unrolled.func,
                &opt1.trace,
                &unrolled.trace,
                &RewriteTrace::default(),
                &opt1.out_to_in_node,
                &unrolled.in_to_out_node,
                &unrolled.out_to_in_node,
                &BTreeMap::new(),
            );
            (
                unrolled.func,
                unrolled_trace,
                unrolled.in_to_out_node,
                unrolled.out_to_in_node,
            )
        } else {
            (
                opt1.func.clone(),
                opt1.trace.clone(),
                (0..opt1.func.nodes.len()).map(|i| (i, i)).collect(),
                (0..opt1.func.nodes.len()).map(|i| (i, i)).collect(),
            )
        };

    let mid_fix = if !unrolled.changed {
        mid1_fix
    } else {
        fixpoint::analyze_function_prevalidated(&mid_after_unroll_func)?
    };
    let stripped = unroll::strip_mine::strip_mine_function_with_map_prevalidated(
        &mid_after_unroll_func,
        &mid_fix,
        vec_lanes,
    )?;

    if !stripped.changed {
        if require_strip_changed {
            return Err(DangerSignal::MalformedBinary {
                detail: "strip-mining unchanged".to_owned(),
            });
        }
        let mid_to_in: BTreeMap<NodeId, NodeId> = u_out_to_in
            .iter()
            .filter_map(|(&mid_id, &u_in_id)| {
                opt1.out_to_in_node
                    .get(&u_in_id)
                    .map(|&in_id| (mid_id, in_id))
            })
            .collect();
        let _ = (mid_to_in, u_in_to_out);
        let mut optimized = OptimizedFunction {
            func: mid_after_unroll_func,
            trace: mid_after_unroll_trace,
        };
        let (reg_map, rescued) = allocate_or_rescue_base_map(&mut optimized.func, profile)?;
        let post_fixpoint = if rescued {
            fixpoint::analyze_function_prevalidated(&optimized.func)?
        } else {
            mid_fix
        };
        let witness = post_fixpoint.witness.clone();
        let trace = optimized.trace.clone();
        return Ok(VerifiedOptResult {
            pre_fixpoint,
            optimized,
            post_fixpoint,
            reg_map,
            witness,
            trace,
        });
    }

    let post_strip_fix = fixpoint::analyze_function_prevalidated(&stripped.func)?;
    let (opt2, _) =
        egraph::region_pass::run_cubical_then_aegraph(&stripped.func, &post_strip_fix, true)?;
    let mid_to_orig: BTreeMap<NodeId, NodeId> = (0..mid_after_unroll_func.nodes.len())
        .filter_map(|mid_id| {
            let pre_u = u_out_to_in.get(&mid_id).copied().unwrap_or(mid_id);
            let orig = opt1.out_to_in_node.get(&pre_u).copied()?;
            Some((mid_id, orig))
        })
        .collect();
    let composed_trace = compose_traces(
        func,
        &stripped.func,
        &opt2.func,
        &mid_after_unroll_trace,
        &stripped.trace,
        &opt2.trace,
        &mid_to_orig,
        &stripped.in_to_out_node,
        &stripped.out_to_in_node,
        &opt2.in_to_out_node,
    );
    let mut optimized = OptimizedFunction {
        func: opt2.func,
        trace: composed_trace,
    };
    let post_fixpoint = fixpoint::analyze_function_prevalidated(&optimized.func)?;
    let (reg_map, rescued) = allocate_or_rescue_base_map(&mut optimized.func, profile)?;
    let post_fixpoint = if rescued {
        fixpoint::analyze_function_prevalidated(&optimized.func)?
    } else {
        post_fixpoint
    };
    let witness = post_fixpoint.witness.clone();
    let trace = optimized.trace.clone();
    Ok(VerifiedOptResult {
        pre_fixpoint,
        optimized,
        post_fixpoint,
        reg_map,
        witness,
        trace,
    })
}

pub(crate) fn compose_traces(
    in_func: &Function,
    mid2_func: &Function,
    opt_func: &Function,
    trace1: &RewriteTrace,
    trace_unroll: &RewriteTrace,
    trace2: &RewriteTrace,
    mid1_to_in: &BTreeMap<NodeId, NodeId>,
    mid1_to_mid2: &BTreeMap<NodeId, NodeId>,
    mid2_to_mid1: &BTreeMap<NodeId, NodeId>,
    mid2_to_opt: &BTreeMap<NodeId, NodeId>,
) -> RewriteTrace {
    let mut out = RewriteTrace::default();
    let mut seen: BTreeSet<(NodeId, AxiomId)> = BTreeSet::new();

    for step in &trace1.steps {
        let Some(a2) = mid1_to_mid2.get(&step.after_node).copied() else {
            continue;
        };
        let Some(a_opt) = mid2_to_opt.get(&a2).copied() else {
            continue;
        };
        if step_provenance_valid(
            in_func,
            opt_func,
            step.axiom,
            step.region,
            step.before_node,
            a_opt,
        ) && seen.insert((step.before_node, step.axiom))
        {
            out.steps.push(RewriteStep {
                region: step.region,
                before_node: step.before_node,
                after_node: a_opt,
                axiom: step.axiom,
                side_conditions: step.side_conditions.clone(),
            });
        }
    }

    for step in &trace_unroll.steps {
        let Some(&b_in) = mid1_to_in.get(&step.before_node) else {
            continue;
        };
        let Some(&a_opt) = mid2_to_opt.get(&step.after_node) else {
            continue;
        };
        let Some(in_region) = in_func.nodes.get(b_in).map(|n| n.region) else {
            continue;
        };
        let Some(mapped_scs) =
            remap_side_conditions(in_func, in_region, &step.side_conditions, &|id| {
                mid1_to_in.get(&id).copied()
            })
        else {
            continue;
        };
        if step_provenance_valid(in_func, opt_func, step.axiom, in_region, b_in, a_opt)
            && seen.insert((b_in, step.axiom))
        {
            out.steps.push(RewriteStep {
                region: in_region,
                before_node: b_in,
                after_node: a_opt,
                axiom: step.axiom,
                side_conditions: mapped_scs,
            });
        }
    }

    for step in &trace2.steps {
        let Some(&b1) = mid2_to_mid1.get(&step.before_node) else {
            continue;
        };
        let Some(&b_in) = mid1_to_in.get(&b1) else {
            continue;
        };
        let Some(in_node) = in_func.nodes.get(b_in) else {
            continue;
        };
        let Some(mid2_node) = mid2_func.nodes.get(step.before_node) else {
            continue;
        };
        if std::mem::discriminant(&in_node.op) != std::mem::discriminant(&mid2_node.op) {
            continue;
        }
        let in_region = in_node.region;
        let Some(mapped_scs) =
            remap_side_conditions(in_func, in_region, &step.side_conditions, &|id| {
                mid2_to_mid1
                    .get(&id)
                    .and_then(|x| mid1_to_in.get(x))
                    .copied()
            })
        else {
            continue;
        };
        if step_provenance_valid(
            in_func,
            opt_func,
            step.axiom,
            in_region,
            b_in,
            step.after_node,
        ) && seen.insert((b_in, step.axiom))
        {
            out.steps.push(RewriteStep {
                region: in_region,
                before_node: b_in,
                after_node: step.after_node,
                axiom: step.axiom,
                side_conditions: mapped_scs,
            });
        }
    }

    out
}

fn remap_trace_to_input(
    in_func: &Function,
    opt_func: &Function,
    trace: &RewriteTrace,
    split_to_in: &BTreeMap<NodeId, NodeId>,
) -> RewriteTrace {
    let mut out = RewriteTrace::default();
    let mut seen: BTreeSet<(NodeId, AxiomId)> = BTreeSet::new();
    for step in &trace.steps {
        let Some(&b_in) = split_to_in.get(&step.before_node) else {
            continue;
        };
        let Some(in_region) = in_func.nodes.get(b_in).map(|n| n.region) else {
            continue;
        };
        let Some(mapped_scs) =
            remap_side_conditions(in_func, in_region, &step.side_conditions, &|id| {
                split_to_in.get(&id).copied()
            })
        else {
            continue;
        };
        if step_provenance_valid(
            in_func,
            opt_func,
            step.axiom,
            in_region,
            b_in,
            step.after_node,
        ) && seen.insert((b_in, step.axiom))
        {
            out.steps.push(RewriteStep {
                region: in_region,
                before_node: b_in,
                after_node: step.after_node,
                axiom: step.axiom,
                side_conditions: mapped_scs,
            });
        }
    }
    out
}

fn remap_side_conditions(
    in_func: &Function,
    in_region: RegionId,
    scs: &[SideCondition],
    map_node: &impl Fn(NodeId) -> Option<NodeId>,
) -> Option<Vec<SideCondition>> {
    let mut mapped = Vec::with_capacity(scs.len());
    for sc in scs {
        match sc {
            SideCondition::NonNeg(id) => {
                let nid = map_node(*id)?;
                let _ = in_func.nodes.get(nid)?;
                mapped.push(SideCondition::NonNeg(nid));
            }
            SideCondition::InRange { node, lo, hi } => {
                let nid = map_node(*node)?;
                let _ = in_func.nodes.get(nid)?;
                mapped.push(SideCondition::InRange {
                    node: nid,
                    lo: *lo,
                    hi: *hi,
                });
            }
            SideCondition::Congruent { node, modulus, rem } => {
                let nid = map_node(*node)?;
                let _ = in_func.nodes.get(nid)?;
                mapped.push(SideCondition::Congruent {
                    node: nid,
                    modulus: *modulus,
                    rem: *rem,
                });
            }
            SideCondition::BranchPredConst { pred, val } => {
                let nid = map_node(*pred)?;
                if in_func.nodes.get(nid)?.region != in_region {
                    return None;
                }
                mapped.push(SideCondition::BranchPredConst {
                    pred: nid,
                    val: *val,
                });
            }
            SideCondition::DbmDiffLe { lhs, rhs, bound } => {
                let l = map_node(*lhs)?;
                let r = map_node(*rhs)?;
                let _ = (in_func.nodes.get(l)?, in_func.nodes.get(r)?);
                mapped.push(SideCondition::DbmDiffLe {
                    lhs: l,
                    rhs: r,
                    bound: *bound,
                });
            }
            SideCondition::NoInterveningStore {
                mem_before,
                mem_after,
                buf,
            } => {
                let mb = map_node(*mem_before)?;
                let ma = map_node(*mem_after)?;
                let _ = (in_func.nodes.get(mb)?, in_func.nodes.get(ma)?);
                mapped.push(SideCondition::NoInterveningStore {
                    mem_before: mb,
                    mem_after: ma,
                    buf: *buf,
                });
            }
            SideCondition::StripMineFactor {
                vec_lanes,
                trip_node,
            } => {
                let tn = map_node(*trip_node)?;
                let _ = in_func.nodes.get(tn)?;
                mapped.push(SideCondition::StripMineFactor {
                    vec_lanes: *vec_lanes,
                    trip_node: tn,
                });
            }
            SideCondition::DisjointAliasSlices {
                earlier,
                later,
                earlier_token,
                later_token,
            } => {
                let e = map_node(*earlier)?;
                let l = map_node(*later)?;
                let _ = (in_func.nodes.get(e)?, in_func.nodes.get(l)?);
                mapped.push(SideCondition::DisjointAliasSlices {
                    earlier: e,
                    later: l,
                    earlier_token: *earlier_token,
                    later_token: *later_token,
                });
            }
            SideCondition::BarrettValid { .. }
            | SideCondition::MersenneValid { .. }
            | SideCondition::ConstTripCount { .. }
            | SideCondition::DisjointStackSlot { .. }
            | SideCondition::PureCalleeSite { .. } => {
                mapped.push(sc.clone());
            }
        }
    }
    Some(mapped)
}

fn step_provenance_valid(
    in_func: &Function,
    opt_func: &Function,
    axiom: AxiomId,
    step_region: RegionId,
    before_node: NodeId,
    after_node: NodeId,
) -> bool {
    let (Some(before), Some(after)) = (
        in_func.nodes.get(before_node),
        opt_func.nodes.get(after_node),
    ) else {
        return false;
    };
    let allow_flattened = matches!(
        axiom,
        AxiomId::PureGammaToSelect | AxiomId::SelectBoolIdentity | AxiomId::ConstTripThetaUnroll
    ) && step_region != in_func.root_region
        && after.region == opt_func.root_region;
    if before.region != step_region || (after.region != step_region && !allow_flattened) {
        return false;
    }
    match axiom {
        AxiomId::DeadBranch | AxiomId::PureGammaToSelect => {
            matches!(before.op, Op::Gamma { .. })
                && (axiom != AxiomId::PureGammaToSelect
                    || (after.op.is_pure()
                        && !matches!(
                            after.op,
                            Op::Gamma { .. }
                                | Op::Theta { .. }
                                | Op::BoundsCheck { .. }
                                | Op::Div(..)
                                | Op::Rem(..)
                        )))
        }
        AxiomId::SelectBoolIdentity => {
            matches!(before.op, Op::Select { .. })
                && after.op.is_pure()
                && !matches!(
                    after.op,
                    Op::Gamma { .. }
                        | Op::Theta { .. }
                        | Op::BoundsCheck { .. }
                        | Op::Div(..)
                        | Op::Rem(..)
                )
        }
        AxiomId::ConstTripThetaUnroll => {
            matches!(before.op, Op::Theta { .. }) && !matches!(after.op, Op::Theta { .. })
        }
        AxiomId::BarrettUnsigned | AxiomId::BarrettSigned | AxiomId::DivPow2 => {
            matches!(before.op, Op::Div(..))
        }
        AxiomId::MersenneRem | AxiomId::RemPow2 => matches!(before.op, Op::Rem(..)),
        AxiomId::AddZero => matches!(before.op, Op::Add(..)),
        AxiomId::SubZero | AxiomId::SubSelf => matches!(before.op, Op::Sub(..)),
        AxiomId::MulOne | AxiomId::MulZero | AxiomId::MulPow2 | AxiomId::MulSmallConstShiftAdd => {
            matches!(before.op, Op::Mul(..))
        }
        AxiomId::ShiftZero | AxiomId::ShiftCoalesce => {
            matches!(before.op, Op::Shl(..) | Op::Shr(..) | Op::Ushr(..))
        }
        AxiomId::XorSelf => matches!(before.op, Op::BitXor(..)),
        AxiomId::SelectConst | AxiomId::ZigzagEncode | AxiomId::PaethAbsDiff => {
            matches!(before.op, Op::Select { .. })
        }
        AxiomId::StoreForward => matches!(before.op, Op::Load { .. }),
        AxiomId::BoundsElim | AxiomId::DbmOobDischarge => {
            matches!(before.op, Op::BoundsCheck { .. })
        }
        AxiomId::HostEffectBarrier | AxiomId::PureDagInline => {
            matches!(before.op, Op::HostEffect { .. })
        }
        AxiomId::DisjointSliceCommute => {
            !before.op.is_pure()
                && !matches!(before.op, Op::HostEffect { .. } | Op::SafetyAssert { .. })
                && !matches!(after.op, Op::HostEffect { .. } | Op::SafetyAssert { .. })
        }
        AxiomId::StripMineLoop => matches!(before.op, Op::Theta { .. }),
        AxiomId::ColdPathSpill | AxiomId::IsleBasisRule => true,
        AxiomId::CrtMeet
        | AxiomId::ShiftMask
        | AxiomId::ShiftMaskAlign
        | AxiomId::MaskRedundant
        | AxiomId::VpackusdwSafe
        | AxiomId::VpackuswbSafe
        | AxiomId::CseIdentical
        | AxiomId::FmaFuse
        | AxiomId::DbmTriangle => true,
    }
}

fn pre_ra_collapse_for_trace(func: &mut Function, trace: &RewriteTrace) -> bool {
    if trace.steps.is_empty() {
        return chordal_ra::apply_pre_ra_collapse_status(func, None, None);
    }
    let mut pn = vec![false; func.nodes.len()];
    let mut pr = vec![false; func.regions.len()];
    for step in &trace.steps {
        if step.after_node < pn.len() {
            pn[step.after_node] = true;
            let r = func.nodes[step.after_node].region;
            if r < pr.len() {
                pr[r] = true;
            }
        }
    }
    chordal_ra::apply_pre_ra_collapse_status(func, Some(&pn), Some(&pr))
}

fn allocate_or_rescue_base_map(
    func: &mut Function,
    profile: ArchProfile,
) -> Result<(RegMap, bool), DangerSignal> {
    match chordal_ra::allocate_registers_with_idle_vec_rescue(func, profile) {
        Ok((map, _, offloaded)) => Ok((map, offloaded > 0)),
        Err(err @ DangerSignal::RegisterSpill { .. })
            if profile == ArchProfile::X86_64Avx2 && is_simd_batch_theta_func(func) =>
        {
            build_batch_simd_base_map(func, profile)
                .map(|m| (m, false))
                .ok_or(err)
        }
        Err(err) => Err(err),
    }
}

fn is_simd_batch_theta_func(func: &Function) -> bool {
    if !func.return_tys.is_empty()
        || func.bufs.is_empty()
        || !func
            .bufs
            .iter()
            .all(|b| b.known_len().is_none() && b.lanes == 0)
    {
        return false;
    }
    let root = &func.regions[func.root_region];
    let theta_node = if let Some(&t) = root
        .nodes
        .iter()
        .find(|&&n| matches!(func.nodes[n].op, Op::Theta { .. }))
    {
        if root
            .nodes
            .iter()
            .any(|&n| matches!(func.nodes[n].op, Op::Gamma { .. }))
        {
            return false;
        }
        t
    } else {
        let gammas: Vec<NodeId> = root
            .nodes
            .iter()
            .copied()
            .filter(|&n| matches!(func.nodes[n].op, Op::Gamma { .. }))
            .collect();
        if gammas.len() != 1 {
            return false;
        }
        let Op::Gamma { branches, .. } = &func.nodes[gammas[0]].op else {
            return false;
        };
        if branches.len() != 2 {
            return false;
        }
        let find_t = |br: RegionId| -> Option<NodeId> {
            let mut found = None;
            for &n in &func.regions[br].nodes {
                if matches!(func.nodes[n].op, Op::Theta { .. }) {
                    if found.is_some() {
                        return None;
                    }
                    found = Some(n);
                } else if matches!(func.nodes[n].op, Op::Gamma { .. }) {
                    return None;
                }
            }
            found
        };
        let loop_br = match (find_t(branches[0]), find_t(branches[1])) {
            (Some(_), None) => branches[0],
            (None, Some(_)) => branches[1],
            _ => return false,
        };
        let Some(t) = find_t(loop_br) else {
            return false;
        };
        t
    };

    let Op::Theta { body, .. } = func.nodes[theta_node].op else {
        return false;
    };
    let breg = &func.regions[body];
    let mut has_store = false;
    for &nid in &breg.nodes {
        match &func.nodes[nid].op {
            Op::Gamma { .. }
            | Op::Theta { .. }
            | Op::Div(..)
            | Op::Rem(..)
            | Op::Alloc { .. }
            | Op::Free { .. }
            | Op::HostEffect { .. }
            | Op::CheckGen { .. } => return false,
            Op::Store { .. } => has_store = true,
            _ => {}
        }
    }
    if !has_store {
        return false;
    }

    let stride_ok = match func.nodes[breg.results[0]].op {
        Op::Cmp(CmpKind::Lt | CmpKind::Ult | CmpKind::Gt | CmpKind::Ugt, l, r) => {
            let check_pos = match func.nodes[breg.results[0]].op {
                Op::Cmp(CmpKind::Lt | CmpKind::Ult, _, _) => l,
                _ => r,
            };
            let next_off = match func.nodes[check_pos].op {
                Op::Add(a, _) if breg.results.iter().skip(1).any(|&x| x == a) => a,
                Op::Add(_, b) if breg.results.iter().skip(1).any(|&x| x == b) => b,
                _ => check_pos,
            };
            if let Op::Add(a, b) = func.nodes[next_off].op {
                match (&func.nodes[a].op, &func.nodes[b].op) {
                    (Op::RegionArg { .. }, Op::ConstInt(s))
                    | (Op::ConstInt(s), Op::RegionArg { .. }) => *s >= 4 && *s % 4 == 0,
                    _ => false,
                }
            } else {
                false
            }
        }
        _ => false,
    };
    stride_ok
}

fn rebase_local_dbm_hints(func: &Function, witness: &mut SafetyWitness) {
    for ob in &mut witness.obligations {
        let ProofHint::DbmDiff { lhs, rhs, max_diff } = ob.proof_hint else {
            continue;
        };
        let Some(inv) = witness.regions.get(&ob.region) else {
            continue;
        };
        let st = inv.loop_invariant.as_ref().unwrap_or(&inv.entry_state);
        if st.dbm.diff_bound(lhs, rhs).is_some_and(|c| c <= max_diff) {
            continue;
        }
        let mut cur = lhs;
        let mut delta = 0i128;
        for _ in 0..8 {
            match func.nodes[cur].op {
                Op::BoundsCheck { idx, .. } => cur = idx,
                Op::Cast { val, .. } => cur = val,
                Op::Add(a, b) => {
                    if let Op::ConstInt(k) = func.nodes[b].op {
                        let Some(next_d) = delta.checked_add(i128::from(k)) else {
                            break;
                        };
                        delta = next_d;
                        cur = a;
                    } else if let Op::ConstInt(k) = func.nodes[a].op {
                        let Some(next_d) = delta.checked_add(i128::from(k)) else {
                            break;
                        };
                        delta = next_d;
                        cur = b;
                    } else {
                        break;
                    }
                }
                Op::Sub(a, b) => {
                    if let Op::ConstInt(k) = func.nodes[b].op {
                        let Some(next_d) = delta.checked_sub(i128::from(k)) else {
                            break;
                        };
                        delta = next_d;
                        cur = a;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
            if let Some(new_max) = max_diff.checked_sub(delta)
                && st.dbm.diff_bound(cur, rhs).is_some_and(|c| c <= new_max)
            {
                ob.proof_hint = ProofHint::DbmDiff {
                    lhs: cur,
                    rhs,
                    max_diff: new_max,
                };
                break;
            }
        }
    }
}

fn build_batch_simd_base_map(func: &Function, profile: ArchProfile) -> Option<RegMap> {
    if !func
        .bufs
        .iter()
        .all(|b| matches!(b.access, BufAccess::ReadOnly | BufAccess::MutNoAlias))
    {
        return None;
    }
    crate::asm::isle::packed_base_reg_map(func, profile).ok()
}
