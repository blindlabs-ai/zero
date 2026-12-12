//! RVSDG rewriting for hot-path / cold-exit `Op::Theta` splitting.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, DangerSignal, ElemTy, Function, NodeId, Op, RegionId, RegionKind};
use crate::opt::aegraph::collect_region_nodes_preorder;
use crate::opt::fixpoint::widen::is_valid_guard_node;
use crate::opt::unroll::clone::{
    clear_region_subtree, clone_op_folded, push_inline_node, resolve_subst,
};

use super::cascade::{bind_scope_args, project_all, push_binary_gamma, split_cascade_theta};
use super::classify::{classify_theta_hot_path_plan, is_guaranteed_bool_01};
use super::{ArmAction, HotPathPlan, HotPathSplitReport};

const MAX_RESPLIT_PASSES: usize = 12;

pub(super) fn split_region_thetas(
    func: &mut Function,
    region_id: RegionId,
    report: &mut HotPathSplitReport,
    mut dirty_orig: Option<&mut [bool]>,
) -> Result<(), DangerSignal> {
    let mut needs_resplit =
        split_region_thetas_pass(func, region_id, report, dirty_orig.as_deref_mut(), true)?;
    if needs_resplit {
        let mut dummy = HotPathSplitReport::default();
        for _ in 1..MAX_RESPLIT_PASSES {
            needs_resplit = split_region_thetas_pass(
                func,
                region_id,
                &mut dummy,
                dirty_orig.as_deref_mut(),
                false,
            )?;
            if !needs_resplit {
                break;
            }
        }
    }
    Ok(())
}

fn split_region_thetas_pass(
    func: &mut Function,
    region_id: RegionId,
    report: &mut HotPathSplitReport,
    mut dirty_orig: Option<&mut [bool]>,
    count_and_recurse: bool,
) -> Result<bool, DangerSignal> {
    let orig_nodes = func.regions[region_id].nodes.clone();
    let (mut subst, mut elim, mut new_nodes, mut needs_resplit) = (
        BTreeMap::new(),
        BTreeSet::new(),
        Vec::with_capacity(orig_nodes.len()),
        false,
    );
    for nid in orig_nodes {
        let mut op_copy = func.nodes[nid].op.clone();
        crate::opt::ir_util::remap_op_ids(&mut op_copy, &|id| resolve_subst(&subst, id));
        func.nodes[nid].op = op_copy.clone();
        if let Op::Project { owner, .. } = op_copy
            && elim.contains(&owner)
        {
            if let Some(d) = dirty_orig.as_deref_mut()
                && nid < d.len()
            {
                d[nid] = true;
            }
            continue;
        }
        match op_copy {
            Op::Gamma { branches, .. } => {
                if count_and_recurse {
                    for br in branches {
                        split_region_thetas(func, br, report, dirty_orig.as_deref_mut())?;
                    }
                }
                new_nodes.push(nid);
            }
            Op::Theta { body, .. } => {
                if count_and_recurse {
                    split_region_thetas(func, body, report, dirty_orig.as_deref_mut())?;
                }
                match classify_theta_hot_path_plan(func, nid) {
                    HotPathPlan::PureWhole => {
                        if count_and_recurse {
                            report.pure_whole += 1;
                        }
                        new_nodes.push(nid);
                    }
                    HotPathPlan::ImpureHotPath => {
                        if count_and_recurse {
                            report.impure_hot_path += 1;
                        }
                        new_nodes.push(nid);
                    }
                    HotPathPlan::Split(plan) => {
                        if let Some(d) = dirty_orig.as_deref_mut() {
                            mark_theta_dirty(func, nid, body, d);
                        }
                        let before_len = new_nodes.len();
                        if plan.arms.len() == 2
                            && !plan.arms.iter().any(|a| matches!(a, ArmAction::Nested(_)))
                        {
                            let cold = usize::from(matches!(
                                plan.arms.get(1),
                                Some(ArmAction::ColdLeafExit)
                            ));
                            split_single_theta(
                                func,
                                region_id,
                                nid,
                                (plan.gamma_node, cold, 1 - cold),
                                &mut new_nodes,
                                &mut subst,
                            )?;
                        } else {
                            split_cascade_theta(
                                func,
                                region_id,
                                nid,
                                &plan,
                                &mut new_nodes,
                                &mut subst,
                            )?;
                        }
                        elim.insert(nid);
                        if count_and_recurse {
                            report.split_hot_cold += 1;
                        }
                        if new_nodes[before_len..].iter().any(|&cand| {
                            matches!(func.nodes[cand].op, Op::Theta { .. })
                                && matches!(
                                    classify_theta_hot_path_plan(func, cand),
                                    HotPathPlan::Split(_)
                                )
                        }) {
                            needs_resplit = true;
                        }
                    }
                }
            }
            _ => new_nodes.push(nid),
        }
    }
    func.regions[region_id].nodes = new_nodes;
    if !subst.is_empty() {
        remap_region_results_and_guards(func, region_id, &subst);
        remap_subregion_refs(func, region_id, &subst);
    }
    Ok(needs_resplit)
}

fn mark_theta_dirty(func: &Function, theta_id: NodeId, body: RegionId, dirty: &mut [bool]) {
    let mut sub = Vec::new();
    collect_region_nodes_preorder(func, body, &mut sub);
    for id in std::iter::once(theta_id)
        .chain(func.regions[body].arguments.iter().copied())
        .chain(sub.iter().copied())
    {
        if id < dirty.len() {
            dirty[id] = true;
        }
    }
    for sub_id in sub {
        let regs: &[RegionId] = match &func.nodes[sub_id].op {
            Op::Gamma { branches, .. } => branches,
            Op::Theta { body, .. } => std::slice::from_ref(body),
            _ => &[],
        };
        for &r in regs {
            for &arg_id in &func.regions[r].arguments {
                if arg_id < dirty.len() {
                    dirty[arg_id] = true;
                }
            }
        }
    }
}

fn remap_region_results_and_guards(
    func: &mut Function,
    rid: RegionId,
    subst: &BTreeMap<NodeId, NodeId>,
) {
    for r in &mut func.regions[rid].results {
        *r = resolve_subst(subst, *r);
    }
    let old = std::mem::take(&mut func.regions[rid].proof_guards);
    for (op_id, g_id) in old {
        func.regions[rid]
            .proof_guards
            .insert(resolve_subst(subst, op_id), resolve_subst(subst, g_id));
    }
}

fn remap_subregion_refs(func: &mut Function, parent: RegionId, subst: &BTreeMap<NodeId, NodeId>) {
    let (mut all, mut subs) = (Vec::new(), Vec::new());
    collect_region_nodes_preorder(func, parent, &mut all);
    for nid in all {
        if func.nodes[nid].region != parent {
            let mut op = func.nodes[nid].op.clone();
            crate::opt::ir_util::remap_op_ids(&mut op, &|id| resolve_subst(subst, id));
            func.nodes[nid].op = op;
        }
        match &func.nodes[nid].op {
            Op::Gamma { branches, .. } => subs.extend_from_slice(branches),
            Op::Theta { body, .. } => subs.push(*body),
            _ => {}
        }
    }
    for rid in subs {
        remap_region_results_and_guards(func, rid, subst);
    }
}

pub(super) fn collect_region_refs(
    func: &Function,
    rid: RegionId,
    cand: &BTreeSet<NodeId>,
    out: &mut BTreeSet<NodeId>,
) {
    let nodes = func.regions[rid].nodes.clone();
    collect_nodes_refs(func, &nodes, cand, out);
    for &r in &func.regions[rid].results {
        if cand.contains(&r) {
            out.insert(r);
        }
    }
    for (&op_id, &g_id) in &func.regions[rid].proof_guards {
        if cand.contains(&op_id) {
            out.insert(op_id);
        }
        if cand.contains(&g_id) {
            out.insert(g_id);
        }
    }
}

pub(super) fn collect_nodes_refs(
    func: &Function,
    nodes: &[NodeId],
    cand: &BTreeSet<NodeId>,
    out: &mut BTreeSet<NodeId>,
) {
    let mut ops = Vec::new();
    for &nid in nodes {
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        out.extend(ops.iter().copied().filter(|id| cand.contains(id)));
        match &func.nodes[nid].op {
            Op::Gamma { branches, .. } => branches
                .iter()
                .for_each(|&br| collect_region_refs(func, br, cand, out)),
            Op::Theta { body, .. } => collect_region_refs(func, *body, cand, out),
            _ => {}
        }
    }
}

pub(super) fn is_non_trapping_flat_node(func: &Function, nid: NodeId) -> bool {
    let Some(n) = func.nodes.get(nid) else {
        return false;
    };
    !n.checked_overflow
        && (crate::opt::ir_util::is_pure_scalar_alu_op(&n.op)
            || matches!(
                n.op,
                Op::ConstF32(_)
                    | Op::BufPtr(_)
                    | Op::Project { .. }
                    | Op::Fma(..)
                    | Op::FSqrt(_)
                    | Op::Broadcast { .. }
                    | Op::Shuffle { .. }
                    | Op::BarrettDiv { .. }
                    | Op::MersenneRem { .. }
                    | Op::NarrowPack { .. }
            ))
}

fn find_parent_mem_token(
    func: &mut Function,
    parent: RegionId,
    inputs: &[NodeId],
    new_nodes: &mut Vec<NodeId>,
) -> NodeId {
    inputs
        .iter()
        .chain(new_nodes.iter().rev())
        .chain(func.regions[parent].arguments.iter())
        .copied()
        .find(|&id| func.nodes[id].ty == ElemTy::MemToken)
        .unwrap_or_else(|| push_inline_node(func, parent, ElemTy::MemToken, Op::MemInit, new_nodes))
}

fn build_hit_cold_now(
    func: &mut Function,
    hot_body: RegionId,
    mapped_pred: NodeId,
    orig_pred: NodeId,
    cold_arm: usize,
    nodes: &mut Vec<NodeId>,
) -> NodeId {
    let pred_ty = func.nodes[mapped_pred].ty;
    if cold_arm == 1 {
        if is_guaranteed_bool_01(func, orig_pred) && pred_ty == ElemTy::Bool {
            return mapped_pred;
        }
        let z = push_inline_node(func, hot_body, pred_ty, Op::ConstInt(0), nodes);
        return push_inline_node(
            func,
            hot_body,
            ElemTy::Bool,
            Op::Cmp(CmpKind::Gt, mapped_pred, z),
            nodes,
        );
    }
    if let Op::Cmp(ck, a, b) = func.nodes[mapped_pred].op {
        return push_inline_node(
            func,
            hot_body,
            ElemTy::Bool,
            Op::Cmp(ck.negate(), a, b),
            nodes,
        );
    }
    let z = push_inline_node(func, hot_body, pred_ty, Op::ConstInt(0), nodes);
    let ck = if is_guaranteed_bool_01(func, orig_pred) {
        CmpKind::Eq
    } else {
        CmpKind::Le
    };
    push_inline_node(
        func,
        hot_body,
        ElemTy::Bool,
        Op::Cmp(ck, mapped_pred, z),
        nodes,
    )
}

pub(super) fn dummy_zero_node(
    func: &mut Function,
    dst: RegionId,
    ty: ElemTy,
    nodes: &mut Vec<NodeId>,
) -> NodeId {
    if ty == ElemTy::MemToken {
        func.regions[dst]
            .arguments
            .iter()
            .copied()
            .find(|&a| func.nodes[a].ty == ElemTy::MemToken)
            .unwrap_or_else(|| push_inline_node(func, dst, ElemTy::MemToken, Op::MemInit, nodes))
    } else if ty == ElemTy::F32 {
        push_inline_node(func, dst, ElemTy::F32, Op::ConstF32(0), nodes)
    } else {
        push_inline_node(func, dst, ty, Op::ConstInt(0), nodes)
    }
}

pub(super) fn clone_region_nodes_mapped(
    func: &mut Function,
    dst: RegionId,
    skip_gamma: Option<NodeId>,
    nodes: &[NodeId],
    guards: &BTreeMap<NodeId, NodeId>,
    map: &mut BTreeMap<NodeId, NodeId>,
    dst_nodes: &mut Vec<NodeId>,
    pending: &mut Vec<(NodeId, NodeId)>,
) -> Result<(), DangerSignal> {
    for &nid in nodes {
        let node = func.nodes[nid].clone();
        if let Some(skip) = skip_gamma
            && matches!(node.op, Op::Project { owner, .. } if owner == skip)
        {
            continue;
        }
        let new_id = clone_op_folded(
            func,
            dst,
            &node,
            &|id| map.get(&id).copied().unwrap_or(id),
            dst_nodes,
        )?;
        map.insert(nid, new_id);
        if let Some(&g) = guards.get(&nid) {
            pending.push((new_id, map.get(&g).copied().unwrap_or(g)));
        }
    }
    Ok(())
}

pub(super) fn bind_pending_guards(func: &mut Function, rid: RegionId, guards: &[(NodeId, NodeId)]) {
    for &(op_id, g_id) in guards {
        if is_valid_guard_node(func, g_id) && func.guard_dominates(rid, g_id, op_id) {
            func.bind_proof_guard(rid, op_id, g_id);
        }
    }
}

fn clone_arm_and_post(
    func: &mut Function,
    dst: RegionId,
    (cold_gamma, arm_reg_id): (NodeId, RegionId),
    (arm_inputs, post_nodes): (&[NodeId], &[NodeId]),
    body_guards: &BTreeMap<NodeId, NodeId>,
    map: &mut BTreeMap<NodeId, NodeId>,
    (dst_nodes, pending): (&mut Vec<NodeId>, &mut Vec<(NodeId, NodeId)>),
) -> Result<(), DangerSignal> {
    let arm_reg = func.regions[arm_reg_id].clone();
    for (&arg_id, &inp) in arm_reg.arguments.iter().zip(arm_inputs) {
        map.insert(arg_id, map.get(&inp).copied().unwrap_or(inp));
    }
    clone_region_nodes_mapped(
        func,
        dst,
        None,
        &arm_reg.nodes,
        &arm_reg.proof_guards,
        map,
        dst_nodes,
        pending,
    )?;
    let arm_res: Vec<NodeId> = arm_reg
        .results
        .iter()
        .map(|&r| map.get(&r).copied().unwrap_or(r))
        .collect();
    for &nid in post_nodes {
        if let Op::Project { owner, index } = func.nodes[nid].op
            && owner == cold_gamma
            && let Some(&r) = arm_res.get(index)
        {
            map.insert(nid, r);
        }
    }
    clone_region_nodes_mapped(
        func,
        dst,
        Some(cold_gamma),
        post_nodes,
        body_guards,
        map,
        dst_nodes,
        pending,
    )
}

pub(super) struct HotThetaScaffold {
    pub hot_theta_inputs: Vec<NodeId>,
    pub hot_theta_tys: Vec<ElemTy>,
    pub hot_body: RegionId,
    pub hot_args: Vec<NodeId>,
    pub hot_map: BTreeMap<NodeId, NodeId>,
    pub hot_nodes: Vec<NodeId>,
    pub hot_guards: Vec<(NodeId, NodeId)>,
}

pub(super) fn init_hot_theta_scaffold(
    func: &mut Function,
    parent: RegionId,
    theta_inputs: &[NodeId],
    orig_tys: &[ElemTy],
    body_reg: &crate::ir::Region,
    (pre_nodes, captured): (&[NodeId], &[NodeId]),
    new_parent_nodes: &mut Vec<NodeId>,
) -> Result<HotThetaScaffold, DangerSignal> {
    let k = theta_inputs.len();
    let arg_slot: BTreeMap<NodeId, usize> = body_reg
        .arguments
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();
    let mut hot_theta_inputs = Vec::with_capacity(k + 1 + captured.len());
    hot_theta_inputs.extend_from_slice(theta_inputs);
    hot_theta_inputs.push(push_inline_node(
        func,
        parent,
        ElemTy::I64,
        Op::ConstInt(0),
        new_parent_nodes,
    ));
    let mut hot_theta_tys = Vec::with_capacity(k + 1 + captured.len());
    hot_theta_tys.extend_from_slice(orig_tys);
    hot_theta_tys.push(ElemTy::I64);
    for &cap in captured {
        let ty = func.nodes[cap].ty;
        hot_theta_tys.push(ty);
        let init_v = if let Some(&slot) = arg_slot.get(&cap) {
            theta_inputs[slot]
        } else if ty == ElemTy::MemToken {
            find_parent_mem_token(func, parent, theta_inputs, new_parent_nodes)
        } else {
            dummy_zero_node(func, parent, ty, new_parent_nodes)
        };
        hot_theta_inputs.push(init_v);
    }
    let hot_body = func.new_region(parent, RegionKind::ThetaBody { theta_node: 0 });
    let hot_args: Vec<NodeId> = hot_theta_tys
        .iter()
        .enumerate()
        .map(|(i, &ty)| {
            let hint = (i < k)
                .then(|| func.nodes[body_reg.arguments[i]].domain_hint)
                .flatten();
            func.add_region_arg(hot_body, ty, hint)
        })
        .collect();
    let mut hot_map: BTreeMap<NodeId, NodeId> = body_reg
        .arguments
        .iter()
        .enumerate()
        .map(|(i, &a)| (a, hot_args[i]))
        .collect();
    let (mut hot_nodes, mut hot_guards) = (Vec::new(), Vec::new());
    clone_region_nodes_mapped(
        func,
        hot_body,
        None,
        pre_nodes,
        &body_reg.proof_guards,
        &mut hot_map,
        &mut hot_nodes,
        &mut hot_guards,
    )?;
    Ok(HotThetaScaffold {
        hot_theta_inputs,
        hot_theta_tys,
        hot_body,
        hot_args,
        hot_map,
        hot_nodes,
        hot_guards,
    })
}

pub(super) struct FinalizeThetaSpec<'a>(
    pub RegionId,
    pub NodeId,
    pub RegionId,
    pub &'a [ElemTy],
    pub &'a [NodeId],
    pub NodeId,
    pub &'a [NodeId],
    pub NodeId,
);

pub(super) fn finalize_hot_theta_and_outer_gamma<F>(
    func: &mut Function,
    FinalizeThetaSpec(
        parent,
        theta_id,
        body_rid,
        orig_tys,
        captured,
        final_cont,
        hot_next,
        hit_cold_i64,
    ): FinalizeThetaSpec<'_>,
    scaf: HotThetaScaffold,
    new_parent_nodes: &mut Vec<NodeId>,
    subst: &mut BTreeMap<NodeId, NodeId>,
    build_cold_arm: F,
) -> Result<(), DangerSignal>
where
    F: FnOnce(
        &mut Function,
        RegionId,
        &mut BTreeMap<NodeId, NodeId>,
        &mut Vec<NodeId>,
        &mut Vec<(NodeId, NodeId)>,
    ) -> Result<Vec<NodeId>, DangerSignal>,
{
    let k = orig_tys.len();
    let mut hot_res = Vec::with_capacity(1 + scaf.hot_theta_tys.len());
    hot_res.push(final_cont);
    hot_res.extend_from_slice(hot_next);
    hot_res.push(hit_cold_i64);
    hot_res.extend(
        captured
            .iter()
            .map(|&c| scaf.hot_map.get(&c).copied().unwrap_or(c)),
    );
    func.regions[scaf.hot_body].nodes = scaf.hot_nodes;
    func.set_results(scaf.hot_body, hot_res);
    bind_pending_guards(func, scaf.hot_body, &scaf.hot_guards);

    let hot_theta = push_inline_node(
        func,
        parent,
        scaf.hot_theta_tys.first().copied().unwrap_or(ElemTy::I64),
        Op::Theta {
            inputs: scaf.hot_theta_inputs,
            body: scaf.hot_body,
            output_tys: scaf.hot_theta_tys.clone(),
        },
        new_parent_nodes,
    );
    let hot_projs = project_all(
        func,
        parent,
        hot_theta,
        &scaf.hot_theta_tys,
        new_parent_nodes,
    );
    let mut outer_inps = Vec::with_capacity(k + captured.len());
    outer_inps.extend_from_slice(&hot_projs[..k]);
    outer_inps.extend_from_slice(&hot_projs[k + 1..]);

    let outer_hot = func.new_region(
        parent,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let hot_br_args: Vec<NodeId> = outer_inps
        .iter()
        .map(|&i| func.add_region_arg(outer_hot, func.nodes[i].ty, None))
        .collect();
    func.set_results(outer_hot, hot_br_args[..k].to_vec());

    let outer_cold = func.new_region(
        parent,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let cold_br_args: Vec<NodeId> = outer_inps
        .iter()
        .map(|&i| func.add_region_arg(outer_cold, func.nodes[i].ty, None))
        .collect();
    let mut cold_map: BTreeMap<NodeId, NodeId> = captured
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, cold_br_args[k + i]))
        .collect();
    let (mut cold_nodes, mut cold_guards) = (Vec::new(), Vec::new());
    let cold_res = build_cold_arm(
        func,
        outer_cold,
        &mut cold_map,
        &mut cold_nodes,
        &mut cold_guards,
    )?;
    func.regions[outer_cold].nodes = cold_nodes;
    func.set_results(outer_cold, cold_res);
    bind_pending_guards(func, outer_cold, &cold_guards);

    let outer_g = push_binary_gamma(
        func,
        parent,
        hot_projs[k],
        outer_inps,
        (outer_hot, outer_cold),
        orig_tys,
        new_parent_nodes,
    );
    let final_projs = project_all(func, parent, outer_g, orig_tys, new_parent_nodes);
    for &nid in &func.regions[parent].nodes {
        if let Op::Project { owner, index } = func.nodes[nid].op
            && owner == theta_id
            && let Some(&rep) = final_projs.get(index)
        {
            subst.insert(nid, rep);
        }
    }
    clear_region_subtree(func, body_rid);
    Ok(())
}

fn split_single_theta(
    func: &mut Function,
    parent: RegionId,
    theta_id: NodeId,
    (cold_gamma, cold_arm, hot_arm): (NodeId, usize, usize),
    new_parent_nodes: &mut Vec<NodeId>,
    subst: &mut BTreeMap<NodeId, NodeId>,
) -> Result<(), DangerSignal> {
    let Op::Theta {
        inputs: theta_inputs,
        body: body_rid,
        output_tys: orig_tys,
    } = func.nodes[theta_id].op.clone()
    else {
        return Ok(());
    };
    let body_reg = func.regions[body_rid].clone();
    let k = theta_inputs.len();
    let Some(gamma_pos) = body_reg.nodes.iter().position(|&n| n == cold_gamma) else {
        return Ok(());
    };
    let (pre_nodes, post_nodes) = (
        &body_reg.nodes[..gamma_pos],
        &body_reg.nodes[gamma_pos + 1..],
    );
    let Op::Gamma {
        pred: gamma_pred,
        inputs: gamma_inputs,
        branches: gamma_branches,
        ..
    } = func.nodes[cold_gamma].op.clone()
    else {
        return Ok(());
    };
    let (cold_branch, hot_branch) = (gamma_branches[cold_arm], gamma_branches[hot_arm]);
    let mut pre_or_arg = Vec::with_capacity(k + pre_nodes.len());
    pre_or_arg.extend_from_slice(&body_reg.arguments);
    pre_or_arg.extend_from_slice(pre_nodes);
    let pre_set: BTreeSet<NodeId> = pre_or_arg.iter().copied().collect();
    let mut needed = BTreeSet::new();
    needed.extend(
        gamma_inputs
            .iter()
            .copied()
            .filter(|id| pre_set.contains(id)),
    );
    collect_region_refs(func, cold_branch, &pre_set, &mut needed);
    collect_nodes_refs(func, post_nodes, &pre_set, &mut needed);
    needed.extend(
        body_reg.results[1..]
            .iter()
            .copied()
            .filter(|r| pre_set.contains(r)),
    );
    needed.extend(
        post_nodes
            .iter()
            .filter_map(|n| body_reg.proof_guards.get(n).copied())
            .filter(|g| pre_set.contains(g)),
    );
    let captured: Vec<NodeId> = pre_or_arg
        .iter()
        .copied()
        .filter(|id| needed.contains(id))
        .collect();

    let mut scaf = init_hot_theta_scaffold(
        func,
        parent,
        &theta_inputs,
        &orig_tys,
        &body_reg,
        (pre_nodes, &captured),
        new_parent_nodes,
    )?;
    let mapped_pred = scaf.hot_map.get(&gamma_pred).copied().unwrap_or(gamma_pred);
    let hit_cold_now = build_hit_cold_now(
        func,
        scaf.hot_body,
        mapped_pred,
        gamma_pred,
        cold_arm,
        &mut scaf.hot_nodes,
    );
    let hit_cold_i64 = push_inline_node(
        func,
        scaf.hot_body,
        ElemTy::I64,
        Op::Cast {
            val: hit_cold_now,
            to: ElemTy::I64,
            signed: false,
        },
        &mut scaf.hot_nodes,
    );
    let hot_arm_reg = &func.regions[hot_branch];
    let inline_flat = hot_arm_reg.proof_guards.is_empty()
        && hot_arm_reg
            .nodes
            .iter()
            .all(|&n| is_non_trapping_flat_node(func, n))
        && post_nodes.iter().all(|&n| {
            is_non_trapping_flat_node(func, n) && !body_reg.proof_guards.contains_key(&n)
        });

    let (final_cont, hot_next) = if inline_flat {
        clone_arm_and_post(
            func,
            scaf.hot_body,
            (cold_gamma, hot_branch),
            (&gamma_inputs, post_nodes),
            &body_reg.proof_guards,
            &mut scaf.hot_map,
            (&mut scaf.hot_nodes, &mut scaf.hot_guards),
        )?;
        let hot_cont = scaf
            .hot_map
            .get(&body_reg.results[0])
            .copied()
            .unwrap_or(body_reg.results[0]);
        let cont_ty = func.nodes[hot_cont].ty;
        let z = push_inline_node(
            func,
            scaf.hot_body,
            cont_ty,
            Op::ConstInt(0),
            &mut scaf.hot_nodes,
        );
        let cont_sel = push_inline_node(
            func,
            scaf.hot_body,
            cont_ty,
            Op::Select {
                cond: hit_cold_now,
                t_val: z,
                f_val: hot_cont,
            },
            &mut scaf.hot_nodes,
        );
        let states = body_reg.results[1..]
            .iter()
            .map(|&r| scaf.hot_map.get(&r).copied().unwrap_or(r))
            .collect();
        (cont_sel, states)
    } else {
        let mut scope_list: Vec<NodeId> = scaf.hot_args[..k].to_vec();
        scope_list.extend(
            pre_nodes
                .iter()
                .filter_map(|p| scaf.hot_map.get(p).copied()),
        );
        let mut scope_set: BTreeSet<NodeId> = scope_list.iter().copied().collect();
        let mut needed_in: BTreeSet<NodeId> = scaf.hot_args[..k].iter().copied().collect();
        let mut arm_orig = BTreeSet::new();
        for &inp in &gamma_inputs {
            let m = scaf.hot_map.get(&inp).copied().unwrap_or(inp);
            if scope_set.contains(&m) {
                needed_in.insert(m);
            }
        }
        collect_region_refs(func, hot_branch, &pre_set, &mut arm_orig);
        collect_nodes_refs(func, post_nodes, &pre_set, &mut arm_orig);
        arm_orig.extend(
            body_reg
                .results
                .iter()
                .copied()
                .filter(|r| pre_set.contains(r)),
        );
        for orig_id in arm_orig {
            let m = scaf.hot_map.get(&orig_id).copied().unwrap_or(orig_id);
            if scope_set.contains(&m) {
                needed_in.insert(m);
            }
        }
        scope_set.clear();
        let pure_inps: Vec<NodeId> = scope_list
            .into_iter()
            .filter(|id| needed_in.contains(id) && scope_set.insert(*id))
            .collect();
        let cont_ty = func.nodes[body_reg.results[0]].ty;
        let mut pg_tys = Vec::with_capacity(1 + k);
        pg_tys.push(cont_ty);
        pg_tys.extend_from_slice(&orig_tys);

        let pg_br0 = func.new_region(
            scaf.hot_body,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 0,
            },
        );
        let (_, mut br0_map) = bind_scope_args(func, pg_br0, &pure_inps, &scaf.hot_map);
        let (mut br0_nodes, mut br0_guards) = (Vec::new(), Vec::new());
        clone_arm_and_post(
            func,
            pg_br0,
            (cold_gamma, hot_branch),
            (&gamma_inputs, post_nodes),
            &body_reg.proof_guards,
            &mut br0_map,
            (&mut br0_nodes, &mut br0_guards),
        )?;
        let br0_res: Vec<NodeId> = body_reg
            .results
            .iter()
            .map(|&r| br0_map.get(&r).copied().unwrap_or(r))
            .collect();
        func.regions[pg_br0].nodes = br0_nodes;
        func.set_results(pg_br0, br0_res);
        bind_pending_guards(func, pg_br0, &br0_guards);

        let pg_br1 = func.new_region(
            scaf.hot_body,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 1,
            },
        );
        let (br1_args, _) = bind_scope_args(func, pg_br1, &pure_inps, &scaf.hot_map);
        let mut br1_nodes = Vec::new();
        let mut br1_res = Vec::with_capacity(1 + k);
        br1_res.push(push_inline_node(
            func,
            pg_br1,
            cont_ty,
            Op::ConstInt(0),
            &mut br1_nodes,
        ));
        for &h_arg in &scaf.hot_args[..k] {
            let pos = pure_inps.iter().position(|&x| x == h_arg).unwrap_or(0);
            br1_res.push(br1_args[pos]);
        }
        func.regions[pg_br1].nodes = br1_nodes;
        func.set_results(pg_br1, br1_res);

        let pg = push_binary_gamma(
            func,
            scaf.hot_body,
            hit_cold_now,
            pure_inps,
            (pg_br0, pg_br1),
            &pg_tys,
            &mut scaf.hot_nodes,
        );
        let projs = project_all(func, scaf.hot_body, pg, &pg_tys, &mut scaf.hot_nodes);
        (projs[0], projs[1..].to_vec())
    };
    finalize_hot_theta_and_outer_gamma(
        func,
        FinalizeThetaSpec(
            parent,
            theta_id,
            body_rid,
            &orig_tys,
            &captured,
            final_cont,
            &hot_next,
            hit_cold_i64,
        ),
        scaf,
        new_parent_nodes,
        subst,
        |func, outer_cold, cold_map, cold_nodes, cold_guards| {
            clone_arm_and_post(
                func,
                outer_cold,
                (cold_gamma, cold_branch),
                (&gamma_inputs, post_nodes),
                &body_reg.proof_guards,
                cold_map,
                (cold_nodes, cold_guards),
            )?;
            Ok(body_reg.results[1..]
                .iter()
                .map(|&r| cold_map.get(&r).copied().unwrap_or(r))
                .collect())
        },
    )
}
