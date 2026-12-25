// Copyright 2026 BlindLabs
//! Region-local cyclic Cubical Path-Law E-Graph optimization pass.
//!
//! Operates across `root_region`, `Theta` loop bodies, and `Gamma` branches:
//! - Ingests maximal pure homogeneous integer sub-DAGs for carriers
//!   `[I64, U64, I32, U32, U8]` while preserving exact carrier `ElemTy`.
//! - Treats impure ops, memory ops, cross-region inputs, mixed-width ops,
//!   `checked_overflow` ops, `HostEffect`, out-of-width shifts, `I32` `Ushr`, and
//!   `monoid_vec`-classified `Theta` loop bodies as opaque leaf atoms.
//! - Applies strict Zen 2 switching-energy descent (`cost_after < cost_before` in `pJ`).
//! - Emits exact `RewriteTrace` (`AxiomId::IsleBasisRule`) and node maps suitable
//!   for `compose_traces` and frozen `tcb::check_rewrites`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::ir::{
    AxiomId, DangerSignal, ElemTy, Function, NodeId, Op, Region, RegionId, RegionKind,
    RewriteStep, RewriteTrace, SideCondition,
};
use crate::opt::aegraph::MappedOptimizedFunction;
use crate::opt::ir_util::remap_op_ids;

use super::CubicalEGraphConfig;
use super::extract::MAX_RECURSION_DEPTH;
use super::region_rewrite::{CarrierPlan, EmitCtx, build_carrier_plan, region_hot_path_laws};
use super::rules::RewriteRule;

/// Supported integer carrier types for region-local multi-width E-Graph saturation.
const SUPPORTED_CARRIERS: [ElemTy; 5] = [
    ElemTy::I64,
    ElemTy::U64,
    ElemTy::I32,
    ElemTy::U32,
    ElemTy::U8,
];

/// Result returned by [`optimize_regions_with_cubical_egraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CubicalRegionOptResult {
    pub func: Function,
    pub trace: RewriteTrace,
    pub in_to_out_node: BTreeMap<NodeId, NodeId>,
    pub out_to_in_node: BTreeMap<NodeId, NodeId>,
    pub changed: bool,
    pub regions_rewritten: usize,
    pub cost_before: u64,
    pub cost_after: u64,
    pub merges_applied: usize,
    pub constant_folds: usize,
    pub applied_laws: Vec<String>,
}

fn collect_monoid_protected_regions(func: &Function) -> HashSet<RegionId> {
    let mut protected = HashSet::new();
    if !func
        .regions
        .iter()
        .any(|r| matches!(r.kind, RegionKind::ThetaBody { .. }))
    {
        return protected;
    }
    let is_monoid = crate::opt::monoid_vec::diagnose_monoid_eligibility(func).is_ok()
        || crate::opt::monoid_vec::classify_vec_algebra(func).is_ok();
    if !is_monoid {
        return protected;
    }
    let mut stack = Vec::new();
    for (rid, reg) in func.regions.iter().enumerate() {
        if matches!(reg.kind, RegionKind::ThetaBody { .. }) && protected.insert(rid) {
            stack.push(rid);
        }
    }
    while let Some(pr) = stack.pop() {
        for (rid, reg) in func.regions.iter().enumerate() {
            if reg.parent == Some(pr) && protected.insert(rid) {
                stack.push(rid);
            }
        }
    }
    protected
}

fn collect_guarded_nodes(func: &Function) -> HashSet<NodeId> {
    let mut guarded = HashSet::new();
    for reg in &func.regions {
        for (&k, &v) in &reg.proof_guards {
            guarded.insert(k);
            guarded.insert(v);
        }
    }
    guarded
}

fn collect_preorder_regions(func: &Function) -> Vec<RegionId> {
    let mut order = Vec::with_capacity(func.regions.len());
    let mut stack = vec![func.root_region];
    let mut seen = HashSet::new();
    while let Some(rid) = stack.pop() {
        if !seen.insert(rid) {
            continue;
        }
        order.push(rid);
        let mut children = Vec::new();
        for &nid in &func.regions[rid].nodes {
            match &func.nodes[nid].op {
                Op::Gamma { branches, .. } => children.extend(branches.iter().copied()),
                Op::Theta { body, .. } => children.push(*body),
                _ => {}
            }
        }
        for ch in children.into_iter().rev() {
            stack.push(ch);
        }
    }
    order
}

fn identity_result(func: &Function) -> CubicalRegionOptResult {
    let id_map: BTreeMap<NodeId, NodeId> = (0..func.nodes.len()).map(|i| (i, i)).collect();
    CubicalRegionOptResult {
        func: func.clone(),
        trace: RewriteTrace::default(),
        in_to_out_node: id_map.clone(),
        out_to_in_node: id_map,
        changed: false,
        regions_rewritten: 0,
        cost_before: 0,
        cost_after: 0,
        merges_applied: 0,
        constant_folds: 0,
        applied_laws: Vec::new(),
    }
}

/// Optimizes pure homogeneous integer (`I64`/`U64`/`I32`/`U32`/`U8`) sub-DAGs across all
/// non-protected regions (`root_region`, `Theta` bodies, and `Gamma` branches)
/// using cyclic Cubical Path-Law E-Graph saturation with strict Zen 2 energy descent.
pub fn optimize_regions_with_cubical_egraph(
    func: &Function,
    rules: &[RewriteRule],
    cfg: &CubicalEGraphConfig,
) -> Result<CubicalRegionOptResult, String> {
    func.validate()
        .map_err(|e| format!("invalid input RVSDG function: {e:?}"))?;
    if rules.is_empty() && !cfg.fold_constants {
        return Ok(identity_result(func));
    }

    let protected = collect_monoid_protected_regions(func);
    let guarded = collect_guarded_nodes(func);
    let order = collect_preorder_regions(func);

    let mut cross_region_used: Vec<HashSet<NodeId>> = vec![HashSet::new(); func.regions.len()];
    for (rid, reg) in func.regions.iter().enumerate() {
        for &res in &reg.results {
            if let Some(rn) = func.nodes.get(res)
                && rn.region != rid
            {
                cross_region_used[rn.region].insert(res);
            }
        }
        for &nid in &reg.nodes {
            let mut ops = Vec::new();
            func.nodes[nid].op.operands(&mut ops);
            for op_id in ops {
                if let Some(on) = func.nodes.get(op_id)
                    && on.region != rid
                {
                    cross_region_used[on.region].insert(op_id);
                }
            }
        }
    }

    let mut plans_by_region: BTreeMap<RegionId, Vec<CarrierPlan>> = BTreeMap::new();
    let (mut total_before, mut total_after) = (0u64, 0u64);
    let (mut total_merges, mut total_folds) = (0usize, 0usize);
    let mut applied_laws: Vec<String> = Vec::new();

    for &rid in &order {
        if protected.contains(&rid) {
            continue;
        }
        let mut reg_plans = Vec::new();
        for carrier_ty in SUPPORTED_CARRIERS {
            if let Some(plan) = build_carrier_plan(
                func,
                rid,
                carrier_ty,
                &guarded,
                &cross_region_used[rid],
                rules,
                cfg,
            )? {
                total_before = total_before.saturating_add(plan.cost_before);
                total_after = total_after.saturating_add(plan.cost_after);
                total_merges += plan.merges_applied;
                total_folds += plan.constant_folds;
                for law in &plan.applied_laws {
                    if !applied_laws.iter().any(|x| x == law) {
                        applied_laws.push(law.clone());
                    }
                }
                reg_plans.push(plan);
            }
        }
        if !reg_plans.is_empty() {
            plans_by_region.insert(rid, reg_plans);
        }
    }

    if plans_by_region.is_empty() || total_after >= total_before {
        return Ok(identity_result(func));
    }

    let mut out = Function::new(func.name.clone());
    out.opt_hint = func.opt_hint;
    out.params = func.params.clone();
    out.bufs = func.bufs.clone();
    out.return_tys = func.return_tys.clone();
    out.root_region = func.root_region;
    out.regions = func
        .regions
        .iter()
        .map(|r| Region {
            id: r.id,
            parent: r.parent,
            kind: r.kind,
            arguments: Vec::new(),
            nodes: Vec::new(),
            results: Vec::new(),
            proof_guards: BTreeMap::new(),
        })
        .collect();

    let mut in_to_out: BTreeMap<NodeId, NodeId> = BTreeMap::new();
    let mut out_to_in: BTreeMap<NodeId, NodeId> = BTreeMap::new();
    let mut trace = RewriteTrace::default();
    let mut regions_rewritten = 0usize;

    for &rid in &order {
        let old_reg = &func.regions[rid];
        for &old_arg in &old_reg.arguments {
            let n = &func.nodes[old_arg];
            let new_arg = out.add_region_arg(rid, n.ty, n.domain_hint);
            in_to_out.insert(old_arg, new_arg);
            out_to_in.entry(new_arg).or_insert(old_arg);
        }

        let reg_plans = plans_by_region.get(&rid);
        let mut root_lookup: HashMap<NodeId, (usize, usize)> = HashMap::new();
        let mut drop_interior: HashSet<NodeId> = HashSet::new();
        let mut emit_memos: Vec<HashMap<(usize, ElemTy), NodeId>> = Vec::new();
        if let Some(plans) = reg_plans {
            regions_rewritten += 1;
            for (pidx, plan) in plans.iter().enumerate() {
                emit_memos.push(HashMap::new());
                for &int_nid in &plan.interior {
                    if !matches!(func.nodes[int_nid].op, Op::ConstInt(_)) {
                        drop_interior.insert(int_nid);
                    }
                }
                for &r_nid in &plan.roots {
                    root_lookup.insert(r_nid, (pidx, plan.root_cids[&r_nid]));
                }
            }
        }

        for &old_nid in &old_reg.nodes {
            if let Some(&(pidx, fcid)) = root_lookup.get(&old_nid) {
                let plan = &reg_plans.expect("plan present")[pidx];
                let mut ecx = EmitCtx {
                    out: &mut out,
                    rid,
                    ty: plan.carrier_ty,
                    best: &plan.best,
                    in_to_out: &in_to_out,
                    memo: &mut emit_memos[pidx],
                };
                let new_nid = ecx.emit(fcid, plan.carrier_ty, MAX_RECURSION_DEPTH)?;
                in_to_out.insert(old_nid, new_nid);
                out_to_in.entry(new_nid).or_insert(old_nid);
                trace.steps.push(RewriteStep {
                    region: rid,
                    before_node: old_nid,
                    after_node: new_nid,
                    axiom: AxiomId::IsleBasisRule,
                    side_conditions: Vec::<SideCondition>::new(),
                });
                continue;
            }
            if drop_interior.contains(&old_nid) {
                continue;
            }
            let old_node = &func.nodes[old_nid];
            let mut new_op = old_node.op.clone();
            remap_op_ids(&mut new_op, |id| *in_to_out.get(&id).unwrap_or(&id));
            let new_nid = out.push_node_checked(rid, old_node.ty, new_op, old_node.checked_overflow);
            out.nodes[new_nid].domain_hint = old_node.domain_hint;
            in_to_out.insert(old_nid, new_nid);
            out_to_in.entry(new_nid).or_insert(old_nid);
        }

        let new_results = old_reg
            .results
            .iter()
            .map(|r| *in_to_out.get(r).unwrap_or(r))
            .collect();
        out.set_results(rid, new_results);
        for (&gk, &gv) in &old_reg.proof_guards {
            if let (Some(&nk), Some(&nv)) = (in_to_out.get(&gk), in_to_out.get(&gv)) {
                out.regions[rid].proof_guards.insert(nk, nv);
            }
        }
    }

    out.validate()
        .map_err(|e| format!("cubical region pass emitted invalid RVSDG: {e:?}"))?;

    Ok(CubicalRegionOptResult {
        func: out,
        trace,
        in_to_out_node: in_to_out,
        out_to_in_node: out_to_in,
        changed: true,
        regions_rewritten,
        cost_before: total_before,
        cost_after: total_after,
        merges_applied: total_merges,
        constant_folds: total_folds,
        applied_laws,
    })
}

/// Thin helper called by `src/opt/mod.rs` BEFORE `aegraph` saturation so
/// distributive factoring (`a*c + b*c -> (a+b)*c`, `a*c - b*c -> (a-b)*c`) and
/// bitwise/select laws run at full algebraic rank before `aegraph` lowers muls.
pub(crate) fn run_cubical_then_aegraph(
    work_func: &Function,
    work_fix: &crate::opt::fixpoint::FunctionFixpoint,
    enable_cubical: bool,
) -> Result<(MappedOptimizedFunction, bool), DangerSignal> {
    if !enable_cubical {
        let ae = crate::opt::aegraph::optimize_function_with_map_prevalidated(work_func, work_fix)?;
        return Ok((ae, false));
    }
    let laws = region_hot_path_laws();
    let cfg = CubicalEGraphConfig {
        max_iters: 4,
        max_enodes: 512,
        fold_constants: true,
    };
    let cub = optimize_regions_with_cubical_egraph(work_func, &laws, &cfg)
        .map_err(|detail| DangerSignal::MalformedBinary { detail })?;
    if !cub.changed {
        let ae = crate::opt::aegraph::optimize_function_with_map_prevalidated(work_func, work_fix)?;
        return Ok((ae, false));
    }
    let cub_fix = crate::opt::fixpoint::analyze_function_prevalidated(&cub.func)?;
    let ae = crate::opt::aegraph::optimize_function_with_map_prevalidated(&cub.func, &cub_fix)?;
    let cub_id: BTreeMap<NodeId, NodeId> = (0..cub.func.nodes.len()).map(|i| (i, i)).collect();
    let work_id: BTreeMap<NodeId, NodeId> = (0..work_func.nodes.len()).map(|i| (i, i)).collect();
    let raw = crate::opt::compose_traces(
        work_func,
        &cub.func,
        &ae.func,
        &cub.trace,
        &RewriteTrace::default(),
        &ae.trace,
        &work_id,
        &cub_id,
        &cub.out_to_in_node,
        &ae.in_to_out_node,
    );
    let mut trace = RewriteTrace::default();
    for step in raw.steps {
        if step.axiom == AxiomId::IsleBasisRule {
            let (Some(b), Some(a)) = (
                work_func.nodes.get(step.before_node),
                ae.func.nodes.get(step.after_node),
            ) else {
                continue;
            };
            if b.region != a.region
                || b.ty != a.ty
                || b.op.is_pure() != a.op.is_pure()
                || matches!(b.op, Op::HostEffect { .. })
                || matches!(a.op, Op::HostEffect { .. })
            {
                continue;
            }
        }
        trace.steps.push(step);
    }

    let in_to_out_node = cub
        .in_to_out_node
        .iter()
        .filter_map(|(&in_id, &mid_id)| {
            ae.in_to_out_node
                .get(&mid_id)
                .map(|&out_id| (in_id, out_id))
        })
        .collect();
    let out_to_in_node = ae
        .out_to_in_node
        .iter()
        .filter_map(|(&out_id, &mid_id)| {
            cub.out_to_in_node
                .get(&mid_id)
                .map(|&in_id| (out_id, in_id))
        })
        .collect();

    Ok((
        MappedOptimizedFunction {
            func: ae.func,
            trace,
            in_to_out_node,
            out_to_in_node,
        },
        true,
    ))
}
