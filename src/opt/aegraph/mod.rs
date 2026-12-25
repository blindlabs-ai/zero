//! Deterministic Acyclic E-Graph (`aegraph`) co-closed with `SafetyWitness`.

mod cleanup;
mod egraph;
mod extract;
mod rules;

pub(crate) use cleanup::{collect_region_nodes_preorder, dce_compact, trim_and_compact_status};

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AliasZoneMap, AxiomId, DangerSignal, Function, NodeId, Op, Region, RegionId, RegionKind,
    RewriteStep, RewriteTrace, RvsdgModule, SideCondition, ValueDomain,
};
use crate::opt::fixpoint::FunctionFixpoint;
use crate::opt::fixpoint::widen::is_valid_guard_node;
use crate::opt::ir_util::{
    collect_region_outer_used_sparse, p_gamma, p_proj, p_theta, region_node_domain,
};

use self::egraph::{EClassId, EGraph, ENode, op_to_enode};
use self::extract::{
    CurMapArgs, InlineCtx, build_cur_node_map, collect_best_eclasses,
    collect_needed_for_subregions, emit_eclass, emit_inline_structured,
};
pub use self::rules::{ExtraAegraphRule, ExtraRulePattern, ExtraRuleRhs};
use self::rules::{PendingRewrite, saturate_region_with_seed_and_rules};
pub use crate::opt::commutator::canonical_struct_hash;

const MAX_SAT_ROUNDS: usize = 8;
const MAX_ECLASSES_PER_REGION: usize = 4096;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptimizedModule {
    pub module: RvsdgModule,
    pub traces: Vec<RewriteTrace>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptimizedFunction {
    pub func: Function,
    pub trace: RewriteTrace,
}

pub(crate) struct MappedOptimizedFunction {
    pub(crate) func: Function,
    pub(crate) trace: RewriteTrace,
    pub(crate) in_to_out_node: BTreeMap<NodeId, NodeId>,
    pub(crate) out_to_in_node: BTreeMap<NodeId, NodeId>,
}

pub fn optimize_module(
    module: &RvsdgModule,
    fixpoints: &[FunctionFixpoint],
) -> Result<OptimizedModule, DangerSignal> {
    module.validate()?;
    if fixpoints.len() != module.functions.len() {
        return Err(DangerSignal::MalformedBinary {
            detail: "fixpoint count mismatch in aegraph::optimize_module".to_owned(),
        });
    }
    let mut opt_funcs = Vec::with_capacity(module.functions.len());
    let mut traces = Vec::with_capacity(module.functions.len());
    for (func, fix) in module.functions.iter().zip(fixpoints) {
        let out = optimize_function(func, fix)?;
        opt_funcs.push(out.func);
        traces.push(out.trace);
    }
    let optimized = RvsdgModule {
        name: module.name.clone(),
        functions: opt_funcs,
        entry: module.entry,
    };
    optimized.validate()?;
    Ok(OptimizedModule {
        module: optimized,
        traces,
    })
}

pub fn optimize_function(
    func: &Function,
    fix: &FunctionFixpoint,
) -> Result<OptimizedFunction, DangerSignal> {
    let mapped = optimize_function_with_map(func, fix)?;
    Ok(OptimizedFunction {
        func: mapped.func,
        trace: mapped.trace,
    })
}

pub fn optimize_function_with_seed(
    func: &Function,
    fix: &FunctionFixpoint,
    seed: u64,
    extra_rules: &[ExtraAegraphRule],
) -> Result<OptimizedFunction, DangerSignal> {
    func.validate()?;
    let m = optimize_function_seeded_inner(func, fix, Some(seed), extra_rules)?;
    Ok(OptimizedFunction {
        func: m.func,
        trace: m.trace,
    })
}

pub(crate) fn optimize_function_with_map(
    func: &Function,
    fix: &FunctionFixpoint,
) -> Result<MappedOptimizedFunction, DangerSignal> {
    func.validate()?;
    optimize_function_with_map_prevalidated(func, fix)
}

pub(crate) fn optimize_function_with_map_prevalidated(
    func: &Function,
    fix: &FunctionFixpoint,
) -> Result<MappedOptimizedFunction, DangerSignal> {
    optimize_function_seeded_inner(func, fix, None, &[])
}

fn optimize_function_seeded_inner(
    func: &Function,
    fix: &FunctionFixpoint,
    sat_seed: Option<u64>,
    extra_rules: &[ExtraAegraphRule],
) -> Result<MappedOptimizedFunction, DangerSignal> {
    let mut out = Function::new(func.name.clone());
    out.opt_hint = func.opt_hint;
    out.params = func.params.clone();
    out.bufs = func.bufs.clone();
    out.return_tys = func.return_tys.clone();

    let mut trace = RewriteTrace::default();
    let (mut in_to_pre_out, mut pre_out_to_in, mut outer_map) =
        (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    for &old_arg in &func.regions[func.root_region].arguments {
        let n = &func.nodes[old_arg];
        let new_arg = out.add_region_arg(out.root_region, n.ty, n.domain_hint);
        outer_map.insert(old_arg, new_arg);
        in_to_pre_out.insert(old_arg, new_arg);
        pre_out_to_in.entry(new_arg).or_insert(old_arg);
    }

    let effective_guards: Vec<BTreeMap<NodeId, NodeId>> = func
        .regions
        .iter()
        .enumerate()
        .map(|(rid, reg)| {
            reg.proof_guards
                .iter()
                .map(|(&op_id, &gid)| (op_id, unwrap_discharged_guard(func, fix, rid, op_id, gid)))
                .collect()
        })
        .collect();
    let all_guard_nodes: BTreeSet<NodeId> = effective_guards
        .iter()
        .flat_map(|g| g.values().copied())
        .collect();

    let mut pending_guards = Vec::new();
    let alias_zones = AliasZoneMap::from_function(func);
    let region_outer_used = collect_region_outer_used_sparse(func, false, Some(&effective_guards));
    let out_root = out.root_region;
    {
        let mut octx = OptCtx {
            old_func: func,
            fix,
            alias_zones: &alias_zones,
            effective_guards: &effective_guards,
            all_guard_nodes: &all_guard_nodes,
            region_outer_used: &region_outer_used,
            out: &mut out,
            pending_guards: &mut pending_guards,
            trace: &mut trace,
            in_to_pre_out: &mut in_to_pre_out,
            pre_out_to_in: &mut pre_out_to_in,
            sat_seed,
            extra_rules,
        };
        optimize_region_into(&mut octx, func.root_region, out_root, &outer_map)?;
    }
    for (rid, new_op, new_guard) in pending_guards {
        if !out.guard_dominates(rid, new_guard, new_op) {
            return Err(DangerSignal::HoistedPastGuard {
                node: new_op,
                guard: new_guard,
                region: rid,
            });
        }
        out.bind_proof_guard(rid, new_op, new_guard);
    }

    let remap = cleanup::trim_and_compact(&mut out, &mut trace);
    let in_to_out_node = in_to_pre_out
        .into_iter()
        .filter_map(|(old_id, pre_id)| remap.get(pre_id).copied().flatten().map(|p| (old_id, p)))
        .collect();
    let mut out_to_in_node = BTreeMap::new();
    for (pre_id, old_id) in pre_out_to_in {
        if let Some(post_id) = remap.get(pre_id).copied().flatten() {
            out_to_in_node.entry(post_id).or_insert(old_id);
        }
    }
    out.validate()?;
    Ok(MappedOptimizedFunction {
        func: out,
        trace,
        in_to_out_node,
        out_to_in_node,
    })
}

pub(super) struct OptCtx<'a, 'b> {
    pub(super) old_func: &'a Function,
    pub(super) fix: &'a FunctionFixpoint,
    pub(super) alias_zones: &'a AliasZoneMap,
    pub(super) effective_guards: &'a [BTreeMap<NodeId, NodeId>],
    pub(super) all_guard_nodes: &'a BTreeSet<NodeId>,
    pub(super) region_outer_used: &'a [Vec<NodeId>],
    pub(super) out: &'b mut Function,
    pub(super) pending_guards: &'b mut Vec<(RegionId, NodeId, NodeId)>,
    pub(super) trace: &'b mut RewriteTrace,
    pub(super) in_to_pre_out: &'b mut BTreeMap<NodeId, NodeId>,
    pub(super) pre_out_to_in: &'b mut BTreeMap<NodeId, NodeId>,
    pub(super) sat_seed: Option<u64>,
    pub(super) extra_rules: &'a [ExtraAegraphRule],
}

impl OptCtx<'_, '_> {
    pub(super) fn record_map(&mut self, old_id: NodeId, new_id: NodeId) {
        self.in_to_pre_out.insert(old_id, new_id);
        self.pre_out_to_in.entry(new_id).or_insert(old_id);
    }

    pub(super) fn reborrow(&mut self) -> OptCtx<'_, '_> {
        OptCtx {
            old_func: self.old_func,
            fix: self.fix,
            alias_zones: self.alias_zones,
            effective_guards: self.effective_guards,
            all_guard_nodes: self.all_guard_nodes,
            region_outer_used: self.region_outer_used,
            out: self.out,
            pending_guards: self.pending_guards,
            trace: self.trace,
            in_to_pre_out: self.in_to_pre_out,
            pre_out_to_in: self.pre_out_to_in,
            sat_seed: self.sat_seed,
            extra_rules: self.extra_rules,
        }
    }

    pub(super) fn emit_child_region(
        &mut self,
        old_rid: RegionId,
        new_parent: RegionId,
        kind: RegionKind,
        base_map: &BTreeMap<NodeId, NodeId>,
    ) -> Result<RegionId, DangerSignal> {
        let new_rid = self.out.new_region(new_parent, kind);
        let mut child_map = BTreeMap::new();
        for &outer_id in &self.region_outer_used[old_rid] {
            if let Some(&new_id) = base_map.get(&outer_id) {
                child_map.insert(outer_id, new_id);
            }
        }
        for &old_arg in &self.old_func.regions[old_rid].arguments {
            let an = &self.old_func.nodes[old_arg];
            let new_arg = self.out.add_region_arg(new_rid, an.ty, an.domain_hint);
            child_map.insert(old_arg, new_arg);
            self.record_map(old_arg, new_arg);
        }
        let res = optimize_region_into(self, old_rid, new_rid, &child_map)?;
        self.out.set_results(new_rid, res);
        Ok(new_rid)
    }
}

fn lookup_trivial_node(
    local_map: &[(NodeId, NodeId); 3],
    local_len: usize,
    outer_map: &BTreeMap<NodeId, NodeId>,
    id: NodeId,
) -> Result<NodeId, DangerSignal> {
    if let Some(&(_, nid)) = local_map[..local_len].iter().find(|&&(o, _)| o == id) {
        return Ok(nid);
    }
    outer_map
        .get(&id)
        .copied()
        .ok_or_else(|| DangerSignal::MalformedBinary {
            detail: format!("aegraph missing trivial leaf operand {id}"),
        })
}

fn try_emit_trivial_leaf_region(
    ctx: &mut OptCtx<'_, '_>,
    old_rid: RegionId,
    new_rid: RegionId,
    outer_map: &BTreeMap<NodeId, NodeId>,
) -> Result<Option<Vec<NodeId>>, DangerSignal> {
    let old_func = ctx.old_func;
    let old_reg = &old_func.regions[old_rid];
    let reg_guards = &ctx.effective_guards[old_rid];
    if old_reg.nodes.len() > 3 || !reg_guards.is_empty() || !old_reg.proof_guards.is_empty() {
        return Ok(None);
    }
    for (i, &old_id) in old_reg.nodes.iter().enumerate() {
        if ctx.all_guard_nodes.contains(&old_id) {
            return Ok(None);
        }
        let node = &old_func.nodes[old_id];
        match &node.op {
            Op::ConstInt(_)
            | Op::ConstF32(_)
            | Op::MemInit
            | Op::BufPtr(_)
            | Op::SliceLen(_)
            | Op::HostEffect { .. } => {}
            _ => return Ok(None),
        }
        if node.op.is_pure()
            && old_reg.nodes[..i].iter().any(|&prev_id| {
                old_func.nodes[prev_id].ty == node.ty && old_func.nodes[prev_id].op == node.op
            })
        {
            return Ok(None);
        }
    }

    let n = old_reg.nodes.len();
    let mut needed = [false; 3];
    for (i, &old_id) in old_reg.nodes.iter().enumerate() {
        if !old_func.nodes[old_id].op.is_pure() || old_reg.results.contains(&old_id) {
            needed[i] = true;
        }
    }
    for i in (0..n).rev() {
        if needed[i]
            && let Op::HostEffect { mem, args, .. } = &old_func.nodes[old_reg.nodes[i]].op
        {
            for (j, &cand) in old_reg.nodes[..i].iter().enumerate() {
                if cand == *mem || args.contains(&cand) {
                    needed[j] = true;
                }
            }
        }
    }

    let mut local_map = [(0usize, 0usize); 3];
    let mut local_len = 0usize;
    for (i, &old_id) in old_reg.nodes.iter().enumerate() {
        if !needed[i] {
            continue;
        }
        let old_node = &old_func.nodes[old_id];
        let new_op = crate::opt::ir_util::try_clone_op_mapped(&old_node.op, |id| {
            lookup_trivial_node(&local_map, local_len, outer_map, id)
        })?;
        let new_id = ctx.out.push_node(new_rid, old_node.ty, new_op);
        local_map[local_len] = (old_id, new_id);
        local_len += 1;
        ctx.record_map(old_id, new_id);
    }

    let mut res_nodes = Vec::with_capacity(old_reg.results.len());
    for &old_res in &old_reg.results {
        res_nodes.push(lookup_trivial_node(
            &local_map, local_len, outer_map, old_res,
        )?);
    }
    if old_rid == old_func.root_region {
        ctx.out.set_results(new_rid, res_nodes.clone());
    }
    Ok(Some(res_nodes))
}

pub(super) fn optimize_region_into(
    ctx: &mut OptCtx<'_, '_>,
    old_rid: RegionId,
    new_rid: RegionId,
    outer_map: &BTreeMap<NodeId, NodeId>,
) -> Result<Vec<NodeId>, DangerSignal> {
    let (old_func, fix) = (ctx.old_func, ctx.fix);
    let (effective_guards, all_guard_nodes) = (ctx.effective_guards, ctx.all_guard_nodes);
    let reg_guards = &effective_guards[old_rid];
    let old_reg = &old_func.regions[old_rid];
    for (&op_id, &gid) in &old_reg.proof_guards {
        if !old_func.guard_dominates(old_rid, gid, op_id) {
            return Err(DangerSignal::HoistedPastGuard {
                node: op_id,
                guard: gid,
                region: old_rid,
            });
        }
    }
    if let Some(res) = try_emit_trivial_leaf_region(ctx, old_rid, new_rid, outer_map)? {
        return Ok(res);
    }

    let mut eg = EGraph::new();
    let (mut old_to_eclass, mut eclass_to_new) = (BTreeMap::new(), BTreeMap::new());
    for (&old_v, &new_v) in outer_map {
        let node = &old_func.nodes[old_v];
        let dom = fix
            .node_domains
            .get(&old_v)
            .copied()
            .unwrap_or_else(|| node.ty.natural_domain());
        let ec = eg.add(node.ty, dom, Some(old_v), ENode::Outer(new_v));
        old_to_eclass.insert(old_v, ec);
        eclass_to_new.insert(ec, new_v);
    }

    let mut anchored_side_effects = Vec::new();
    let mut schedule_order = Vec::new();
    let mut inlined_guards = Vec::new();
    let mut inlined_nodes = Vec::new();
    let mut dead_branch_projs: BTreeMap<(NodeId, usize), EClassId> = BTreeMap::new();
    let mut pending_rewrites = Vec::new();
    let mut sat_dirty = false;

    for &old_id in &old_reg.nodes {
        let guarded = old_reg.proof_guards.contains_key(&old_id);
        let anchor = all_guard_nodes.contains(&old_id);
        if let Op::Project { owner, index } = old_func.nodes[old_id].op
            && let Some(&alias_ec) = dead_branch_projs.get(&(owner, index))
        {
            let root = eg.find_mut(alias_ec);
            old_to_eclass.insert(old_id, root);
            if guarded || anchor {
                anchored_side_effects.push((old_id, root));
            }
            continue;
        }
        let old_node = &old_func.nodes[old_id];
        let dom = region_node_domain(
            old_func,
            old_func.nodes.len(),
            fix,
            old_rid,
            old_id,
            old_node.ty,
        );

        if matches!(old_node.op, Op::Gamma { .. } | Op::Theta { .. }) && sat_dirty {
            saturate_pending_excluding_emitted(
                &mut eg,
                old_func,
                fix,
                ctx.alias_zones,
                old_rid,
                reg_guards,
                all_guard_nodes,
                &eclass_to_new,
                &mut pending_rewrites,
                ctx.sat_seed,
                ctx.extra_rules,
            );
            sat_dirty = false;
        }

        match &old_node.op {
            Op::Gamma {
                pred,
                inputs,
                branches,
                output_tys,
            } => {
                if let Some(cp) = eg.domain(old_to_eclass[pred]).is_const()
                    && !anchor
                    && !guarded
                {
                    let b_idx = if branches.len() == 2 {
                        usize::from(cp != 0)
                    } else if cp <= 0 {
                        0
                    } else {
                        usize::try_from(cp)
                            .unwrap_or(branches.len() - 1)
                            .min(branches.len() - 1)
                    };
                    let inlined = {
                        let mut ictx = InlineCtx {
                            opt: ctx.reborrow(),
                            eg: &mut eg,
                            new_region_id: new_rid,
                            eclass_to_new: &mut eclass_to_new,
                            anchored_side_effects: &mut anchored_side_effects,
                            schedule_order: &mut schedule_order,
                            inlined_guards: &mut inlined_guards,
                        };
                        inline_dead_branch_into(
                            &mut ictx,
                            branches[b_idx],
                            inputs,
                            &old_to_eclass,
                            &mut inlined_nodes,
                        )?
                    };
                    for (idx, res_ec) in inlined.iter().copied().enumerate() {
                        dead_branch_projs.insert((old_id, idx), res_ec);
                    }
                    if let Some(&first_ec) = inlined.first() {
                        pending_rewrites.push(PendingRewrite {
                            before_node: old_id,
                            eclass: first_ec,
                            axiom: AxiomId::DeadBranch,
                            side_conditions: vec![SideCondition::BranchPredConst {
                                pred: *pred,
                                val: cp != 0,
                            }],
                        });
                    }
                    sat_dirty = true;
                    continue;
                }
                let mut seeds = inputs.clone();
                seeds.push(*pred);
                if let Some(&g) = reg_guards.get(&old_id) {
                    seeds.push(g);
                }
                let needed = collect_needed_for_subregions(
                    ctx.region_outer_used,
                    branches,
                    &seeds,
                    &old_to_eclass,
                );
                let cur_map = build_cur_node_map(
                    &CurMapArgs {
                        eg: &eg,
                        old_to_eclass: &old_to_eclass,
                        schedule_order: &schedule_order,
                        needed: &needed,
                        reg_guards,
                        inlined_guards: &inlined_guards,
                    },
                    &mut eclass_to_new,
                    ctx.out,
                    new_rid,
                )?;
                let new_inputs = inputs.iter().map(|i| cur_map[i]).collect();
                let mut new_branches = Vec::with_capacity(branches.len());
                for (b_idx, &br_id) in branches.iter().enumerate() {
                    let kind = RegionKind::GammaBranch {
                        gamma_node: 0,
                        branch_idx: b_idx,
                    };
                    new_branches.push(ctx.emit_child_region(br_id, new_rid, kind, &cur_map)?);
                }
                let new_gamma = p_gamma(
                    ctx.out,
                    new_rid,
                    cur_map[pred],
                    new_inputs,
                    new_branches,
                    output_tys.clone(),
                );
                let ec = eg.add(old_node.ty, dom, Some(old_id), ENode::Anchored(new_gamma));
                old_to_eclass.insert(old_id, ec);
                anchored_side_effects.push((old_id, ec));
                eclass_to_new.insert(ec, new_gamma);
                schedule_order.push(ec);
            }
            Op::Theta {
                inputs,
                body,
                output_tys,
            } => {
                let mut seeds = inputs.clone();
                if let Some(&g) = reg_guards.get(&old_id) {
                    seeds.push(g);
                }
                let needed = collect_needed_for_subregions(
                    ctx.region_outer_used,
                    std::slice::from_ref(body),
                    &seeds,
                    &old_to_eclass,
                );
                let cur_map = build_cur_node_map(
                    &CurMapArgs {
                        eg: &eg,
                        old_to_eclass: &old_to_eclass,
                        schedule_order: &schedule_order,
                        needed: &needed,
                        reg_guards,
                        inlined_guards: &inlined_guards,
                    },
                    &mut eclass_to_new,
                    ctx.out,
                    new_rid,
                )?;
                let new_inputs = inputs.iter().map(|i| cur_map[i]).collect();
                let kind = RegionKind::ThetaBody { theta_node: 0 };
                let new_body = ctx.emit_child_region(*body, new_rid, kind, &cur_map)?;
                let new_theta = p_theta(ctx.out, new_rid, new_inputs, new_body, output_tys.clone());
                let ec = eg.add(old_node.ty, dom, Some(old_id), ENode::Anchored(new_theta));
                old_to_eclass.insert(old_id, ec);
                anchored_side_effects.push((old_id, ec));
                eclass_to_new.insert(ec, new_theta);
                schedule_order.push(ec);
            }
            Op::Project { owner, index } => {
                let owner_ec = old_to_eclass[owner];
                let Some(ENode::Anchored(new_owner)) = eg.classes[eg.find(owner_ec)]
                    .as_ref()
                    .and_then(|c| c.nodes.first())
                else {
                    return Err(DangerSignal::MalformedBinary {
                        detail: format!("missing anchored owner {owner}"),
                    });
                };
                let new_proj = p_proj(ctx.out, new_rid, old_node.ty, *new_owner, *index);
                let ec = eg.add(old_node.ty, dom, Some(old_id), ENode::Anchored(new_proj));
                old_to_eclass.insert(old_id, ec);
                if old_node.ty.is_mem_token() || guarded || anchor {
                    anchored_side_effects.push((old_id, ec));
                }
                eclass_to_new.insert(ec, new_proj);
                schedule_order.push(ec);
            }
            _ => {
                let enode = build_region_enode(
                    old_func,
                    fix,
                    old_rid,
                    old_id,
                    old_node,
                    &mut eg,
                    &old_to_eclass,
                )?;
                let ec = if guarded || anchor || matches!(old_node.op, Op::HostEffect { .. }) {
                    eg.add_distinct(old_node.ty, dom, Some(old_id), enode)
                } else {
                    let added = eg.add(old_node.ty, dom, Some(old_id), enode);
                    if let Some(prev_id) = eg.origin(added)
                        && prev_id != old_id
                        && old_node.op.is_pure()
                    {
                        pending_rewrites.push(PendingRewrite {
                            before_node: old_id,
                            eclass: added,
                            axiom: AxiomId::CseIdentical,
                            side_conditions: Vec::new(),
                        });
                    }
                    added
                };
                old_to_eclass.insert(old_id, ec);
                if !old_node.op.is_pure() || guarded || anchor {
                    anchored_side_effects.push((old_id, ec));
                }
                schedule_order.push(ec);
                sat_dirty = true;
            }
        }
    }

    if sat_dirty {
        saturate_pending_excluding_emitted(
            &mut eg,
            old_func,
            fix,
            ctx.alias_zones,
            old_rid,
            reg_guards,
            all_guard_nodes,
            &eclass_to_new,
            &mut pending_rewrites,
            ctx.sat_seed,
            ctx.extra_rules,
        );
    }
    if let Some(bad_cid) = eg.contradiction() {
        return Err(DangerSignal::MalformedBinary {
            detail: format!("aegraph domain contradiction in eclass {bad_cid}"),
        });
    }
    let best = eg.extract_best();
    let mut needed = BTreeSet::new();
    for &(_, ec) in &anchored_side_effects {
        collect_best_eclasses(&eg, &best, ec, &mut needed);
    }
    for &old_res in &old_reg.results {
        if let Some(&ec) = old_to_eclass.get(&old_res) {
            collect_best_eclasses(&eg, &best, ec, &mut needed);
        }
    }
    for &ec in &schedule_order {
        let root = eg.find(ec);
        if needed.contains(&root) && !eclass_to_new.contains_key(&root) {
            let new_id = emit_eclass(&eg, &best, root, &mut eclass_to_new, ctx.out, new_rid)?;
            eclass_to_new.insert(root, new_id);
        }
    }
    for (_, ec) in anchored_side_effects {
        let root = eg.find(ec);
        if !eclass_to_new.contains_key(&root) {
            let new_id = emit_eclass(&eg, &best, root, &mut eclass_to_new, ctx.out, new_rid)?;
            eclass_to_new.insert(root, new_id);
        }
    }

    let mut res_nodes = Vec::with_capacity(old_reg.results.len());
    for &old_res in &old_reg.results {
        let ec = eg.find(old_to_eclass[&old_res]);
        res_nodes.push(emit_eclass(
            &eg,
            &best,
            ec,
            &mut eclass_to_new,
            ctx.out,
            new_rid,
        )?);
    }

    for (&old_op, &old_guard) in reg_guards {
        let new_op = resolve_eclass_node(&eg, &eclass_to_new, old_to_eclass[&old_op])?;
        let new_guard = match outer_map.get(&old_guard).copied() {
            Some(g) => g,
            None => resolve_eclass_node(&eg, &eclass_to_new, old_to_eclass[&old_guard])?,
        };
        ctx.pending_guards.push((new_rid, new_op, new_guard));
    }
    for (_, op_ec, guard_ec) in inlined_guards {
        let new_op = resolve_eclass_node(&eg, &eclass_to_new, op_ec)?;
        let new_guard = resolve_eclass_node(&eg, &eclass_to_new, guard_ec)?;
        ctx.pending_guards.push((new_rid, new_op, new_guard));
    }

    let mut recorded: BTreeSet<(NodeId, AxiomId)> = BTreeSet::new();
    for pw in pending_rewrites {
        let Some(&after_id) = eclass_to_new.get(&eg.find(pw.eclass)) else {
            continue;
        };
        let same_region = old_func
            .nodes
            .get(pw.before_node)
            .is_some_and(|n| n.region == old_rid)
            && ctx
                .out
                .nodes
                .get(after_id)
                .is_some_and(|n| n.region == old_rid);
        if same_region
            && (pw.axiom != AxiomId::MulSmallConstShiftAdd
                || valid_mul_small_const_shift_add_shape(
                    old_func,
                    fix,
                    ctx.out,
                    pw.before_node,
                    after_id,
                ))
            && recorded.insert((pw.before_node, pw.axiom))
        {
            ctx.trace.steps.push(RewriteStep {
                region: old_rid,
                before_node: pw.before_node,
                after_node: after_id,
                axiom: pw.axiom,
                side_conditions: pw.side_conditions,
            });
        }
    }

    for (&old_id, &ec) in &old_to_eclass {
        if old_func.nodes[old_id].region == old_rid
            && let Some(&new_id) = eclass_to_new.get(&eg.find(ec))
        {
            ctx.record_map(old_id, new_id);
        }
    }
    for (old_id, ec) in inlined_nodes {
        if let Some(&new_id) = eclass_to_new.get(&eg.find(ec)) {
            ctx.record_map(old_id, new_id);
        }
    }
    if old_rid == old_func.root_region {
        ctx.out.set_results(new_rid, res_nodes.clone());
    }
    Ok(res_nodes)
}

fn resolve_eclass_node(
    eg: &EGraph,
    eclass_to_new: &BTreeMap<EClassId, NodeId>,
    cid: EClassId,
) -> Result<NodeId, DangerSignal> {
    let root = eg.find(cid);
    if let Some(&nid) = eclass_to_new.get(&root) {
        return Ok(nid);
    }
    if let Some(cls) = eg.classes[root].as_ref() {
        for nd in &cls.nodes {
            if let ENode::Outer(nid) | ENode::Anchored(nid) = nd {
                return Ok(*nid);
            }
        }
    }
    Err(DangerSignal::MalformedBinary {
        detail: format!("aegraph missing emitted node for eclass {root}"),
    })
}

fn inline_dead_branch_into(
    ctx: &mut InlineCtx<'_, '_>,
    br_id: RegionId,
    inputs: &[NodeId],
    old_to_eclass: &BTreeMap<NodeId, EClassId>,
    inlined_nodes: &mut Vec<(NodeId, EClassId)>,
) -> Result<Vec<EClassId>, DangerSignal> {
    let br = &ctx.opt.old_func.regions[br_id];
    for (&op_id, &gid) in &br.proof_guards {
        if !ctx.opt.old_func.guard_dominates(br_id, gid, op_id) {
            return Err(DangerSignal::HoistedPastGuard {
                node: op_id,
                guard: gid,
                region: br_id,
            });
        }
    }
    let mut local_map = old_to_eclass.clone();
    for (i, &arg_id) in br.arguments.iter().enumerate() {
        local_map.insert(arg_id, old_to_eclass[&inputs[i]]);
    }
    let orig_len = ctx.opt.old_func.nodes.len();
    for &nid in &br.nodes {
        let guarded = br.proof_guards.contains_key(&nid);
        let anchor = ctx.opt.all_guard_nodes.contains(&nid);
        let node = &ctx.opt.old_func.nodes[nid];
        let dom = region_node_domain(ctx.opt.old_func, orig_len, ctx.opt.fix, br_id, nid, node.ty);
        if matches!(
            node.op,
            Op::Gamma { .. } | Op::Theta { .. } | Op::Project { .. }
        ) {
            let new_nid = emit_inline_structured(ctx, nid, &local_map)?;
            let ec = ctx.eg.add_with_hc(
                node.ty,
                dom,
                Some(nid),
                ENode::Anchored(new_nid),
                !(guarded || anchor),
            );
            local_map.insert(nid, ec);
            ctx.eclass_to_new.insert(ec, new_nid);
            if !matches!(node.op, Op::Project { .. }) || node.ty.is_mem_token() || guarded || anchor
            {
                ctx.anchored_side_effects.push((nid, ec));
            }
            ctx.schedule_order.push(ec);
        } else {
            let en = build_region_enode(
                ctx.opt.old_func,
                ctx.opt.fix,
                br_id,
                nid,
                node,
                ctx.eg,
                &local_map,
            )?;
            let ec = ctx
                .eg
                .add_with_hc(node.ty, dom, Some(nid), en, !(guarded || anchor));
            local_map.insert(nid, ec);
            inlined_nodes.push((nid, ec));
            if !node.op.is_pure() || guarded || anchor {
                ctx.anchored_side_effects.push((nid, ec));
            }
            ctx.schedule_order.push(ec);
        }
    }
    for (&op_id, &gid) in &ctx.opt.effective_guards[br_id] {
        ctx.inlined_guards
            .push((op_id, local_map[&op_id], local_map[&gid]));
    }
    Ok(br.results.iter().map(|r| local_map[r]).collect())
}

fn is_discharged_bounds_check(
    old_func: &Function,
    fix: &FunctionFixpoint,
    rid: RegionId,
    nid: NodeId,
) -> Option<NodeId> {
    let Op::BoundsCheck { idx: inner, len } = old_func.nodes.get(nid)?.op else {
        return None;
    };
    let n = old_func.nodes.len();
    let di = region_node_domain(old_func, n, fix, rid, inner, old_func.nodes[inner].ty);
    let dl = region_node_domain(old_func, n, fix, rid, len, old_func.nodes[len].ty);
    let inv_safe = fix.witness.regions.get(&rid).is_some_and(|inv| {
        let st = inv.loop_invariant.as_ref().unwrap_or(&inv.exit_state);
        let (sdi, sdl) = (st.domain(inner), st.domain(len));
        !sdi.is_empty() && sdi.lo >= 0 && (sdi.hi < sdl.lo || st.dbm.discharge_oob(inner, 1, len))
    });
    let dom_safe = !di.is_empty() && !dl.is_empty() && di.lo >= 0 && di.hi < dl.lo;
    (inv_safe || dom_safe).then_some(inner)
}

fn unwrap_discharged_guard(
    old_func: &Function,
    fix: &FunctionFixpoint,
    rid: RegionId,
    op_id: NodeId,
    guard_id: NodeId,
) -> NodeId {
    let (mut cur, mut best) = (guard_id, guard_id);
    while let Some(inner) = is_discharged_bounds_check(old_func, fix, rid, cur) {
        cur = inner;
        let gamma_arg = matches!(
            old_func.nodes.get(cur).map(|n| &n.op),
            Some(Op::RegionArg { region, .. })
                if matches!(old_func.regions[*region].kind, RegionKind::GammaBranch { .. })
        );
        if !gamma_arg
            && is_valid_guard_node(old_func, cur)
            && old_func.guard_dominates(rid, cur, op_id)
        {
            best = cur;
        }
    }
    best
}

fn unwrap_discharged_idx(
    old_func: &Function,
    fix: &FunctionFixpoint,
    rid: RegionId,
    mut cur: NodeId,
    id_to_eclass: &BTreeMap<NodeId, EClassId>,
) -> NodeId {
    while let Some(inner) = is_discharged_bounds_check(old_func, fix, rid, cur) {
        if !id_to_eclass.contains_key(&inner) {
            break;
        }
        cur = inner;
    }
    cur
}

fn build_region_enode(
    old_func: &Function,
    fix: &FunctionFixpoint,
    rid: RegionId,
    nid: NodeId,
    node: &crate::ir::Node,
    eg: &mut EGraph,
    id_to_eclass: &BTreeMap<NodeId, EClassId>,
) -> Result<ENode, DangerSignal> {
    if let Op::SafetyAssert { mem, cond, kind } = node.op {
        let discharged = fix
            .witness
            .obligations
            .iter()
            .any(|ob| ob.region == rid && ob.node == nid)
            || !region_node_domain(
                old_func,
                old_func.nodes.len(),
                fix,
                rid,
                cond,
                old_func.nodes[cond].ty,
            )
            .contains(0);
        if discharged {
            let one_ec = eg.add(
                old_func.nodes[cond].ty,
                ValueDomain::exact(1),
                None,
                ENode::Op(Op::ConstInt(1)),
            );
            return Ok(ENode::Op(Op::SafetyAssert {
                mem: id_to_eclass[&mem],
                cond: one_ec,
                kind,
            }));
        }
    }
    let mut op = node.op.clone();
    match &mut op {
        Op::Load { idx, .. } | Op::Store { idx, .. } | Op::Init { idx, .. } => {
            *idx = unwrap_discharged_idx(old_func, fix, rid, *idx, id_to_eclass);
        }
        _ => {}
    }
    op_to_enode(&op, id_to_eclass)
}

fn saturate_pending_excluding_emitted(
    eg: &mut EGraph,
    func: &Function,
    fix: &FunctionFixpoint,
    alias_zones: &AliasZoneMap,
    region_id: RegionId,
    region_guards: &BTreeMap<NodeId, NodeId>,
    all_guard_nodes: &BTreeSet<NodeId>,
    eclass_to_new: &BTreeMap<EClassId, NodeId>,
    pending_rewrites: &mut Vec<PendingRewrite>,
    sat_seed: Option<u64>,
    extra_rules: &[ExtraAegraphRule],
) {
    let pre_emitted: BTreeSet<EClassId> = eclass_to_new.keys().map(|&ec| eg.find(ec)).collect();
    let start = pending_rewrites.len();
    saturate_region_with_seed_and_rules(
        eg,
        func,
        fix,
        alias_zones,
        region_id,
        region_guards,
        all_guard_nodes,
        pending_rewrites,
        sat_seed,
        extra_rules,
    );
    let pre_emitted_after: BTreeSet<EClassId> = pre_emitted.iter().map(|&ec| eg.find(ec)).collect();
    let mut kept = pending_rewrites.split_off(start);
    kept.retain(|pw| !pre_emitted_after.contains(&eg.find(pw.eclass)));
    pending_rewrites.extend(kept);
}

fn resolve_const_for_tcb(in_func: &Function, fix: &FunctionFixpoint, nid: NodeId) -> Option<i128> {
    if let Some(n) = in_func.nodes.get(nid)
        && let Op::ConstInt(c) = n.op
    {
        return Some(n.ty.cast_i128(i128::from(c)));
    }
    fix.node_domains.get(&nid).and_then(|d| d.is_const())
}

fn valid_mul_small_const_shift_add_shape(
    in_func: &Function,
    fix: &FunctionFixpoint,
    out_func: &Function,
    before_id: NodeId,
    after_id: NodeId,
) -> bool {
    let (Some(before), Some(after)) = (in_func.nodes.get(before_id), out_func.nodes.get(after_id))
    else {
        return false;
    };
    let Op::Mul(lhs, rhs) = before.op else {
        return false;
    };
    if before.ty != after.ty {
        return false;
    }
    let c_lhs = resolve_const_for_tcb(in_func, fix, lhs);
    let c_rhs = resolve_const_for_tcb(in_func, fix, rhs);
    let Some(c) = [c_rhs, c_lhs]
        .into_iter()
        .flatten()
        .find(|c| matches!(c, 3 | 5 | 7 | 9))
    else {
        return false;
    };
    let (expected_sh, is_add) = match c {
        3 => (1i128, true),
        5 => (2i128, true),
        7 => (3i128, false),
        _ => (3i128, true),
    };
    let shl_base = |nid: NodeId| -> Option<NodeId> {
        let Op::Shl(base, amt) = out_func.nodes.get(nid)?.op else {
            return None;
        };
        let amt_node = out_func.nodes.get(amt)?;
        (matches!(amt_node.op, Op::ConstInt(k) if amt_node.ty.cast_i128(i128::from(k)) == expected_sh))
            .then_some(base)
    };
    match after.op {
        Op::Add(u, v) if is_add => shl_base(u) == Some(v) || shl_base(v) == Some(u),
        Op::Sub(u, v) if !is_add => shl_base(u) == Some(v),
        _ => false,
    }
}

#[must_use]
pub fn count_divs_rems(func: &Function) -> usize {
    func.nodes
        .iter()
        .filter(|n| matches!(n.op, Op::Div(..) | Op::Rem(..)))
        .count()
}

#[must_use]
pub fn count_bounds_checks(func: &Function) -> usize {
    func.nodes
        .iter()
        .filter(|n| matches!(n.op, Op::BoundsCheck { .. }))
        .count()
}

#[must_use]
pub fn region_count(func: &Function) -> usize {
    let regs: &[Region] = &func.regions;
    regs.len()
}
