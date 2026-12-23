//! Callee RVSDG region cloning, call-site substitution, dead-node compaction,
//! and single-caller pure-leaf inlining driver.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{DangerSignal, ElemTy, Function, Node, NodeId, Op, RegionId, RegionKind};
use crate::opt::ir_util::{remap_op_ids, resolve_subst_slice, try_clone_op_mapped};

use super::elig::{CallCandidate, build_tag_resolver, collect_caller_candidates, utility_cmp};
use super::{LeafInlineStats, MAX_CALLER_INLINED_NODES};

fn push_cloned_node(
    dst: &mut Function,
    region: RegionId,
    ty: ElemTy,
    op: Op,
    checked_overflow: bool,
    domain_hint: Option<crate::ir::ValueDomain>,
) -> NodeId {
    let id = dst.nodes.len();
    if let Op::Gamma { branches, .. } = &op {
        for (idx, &br) in branches.iter().enumerate() {
            if let Some(reg) = dst.regions.get_mut(br) {
                reg.kind = RegionKind::GammaBranch {
                    gamma_node: id,
                    branch_idx: idx,
                };
            }
        }
    }
    dst.nodes.push(Node {
        id,
        region,
        ty,
        op,
        checked_overflow,
        domain_hint,
    });
    id
}

fn clone_callee_region(
    leaf: &Function,
    src_rid: RegionId,
    dst: &mut Function,
    dst_rid: RegionId,
    mapped_mem: NodeId,
    callee_map: &mut [Option<NodeId>],
    root_out_nodes: Option<&mut Vec<NodeId>>,
) -> Result<usize, DangerSignal> {
    let src_reg = leaf
        .regions
        .get(src_rid)
        .ok_or_else(|| DangerSignal::MalformedBinary {
            detail: format!("leaf_inline missing callee region {src_rid}"),
        })?;
    let is_root = src_rid == leaf.root_region;
    if !is_root {
        for &arg_id in &src_reg.arguments {
            let arg_node = &leaf.nodes[arg_id];
            let new_arg = dst.add_region_arg(dst_rid, arg_node.ty, arg_node.domain_hint);
            callee_map[arg_id] = Some(new_arg);
        }
    }

    let mut added = 0usize;
    let mut local_nodes = if is_root { None } else { Some(Vec::new()) };
    for &src_nid in &src_reg.nodes {
        let src_node = &leaf.nodes[src_nid];
        match &src_node.op {
            Op::MemInit => {
                callee_map[src_nid] = Some(mapped_mem);
            }
            Op::Gamma {
                pred,
                inputs,
                branches,
                output_tys,
            } => {
                let new_pred = callee_map[*pred].ok_or_else(|| DangerSignal::MalformedBinary {
                    detail: format!("leaf_inline unmapped gamma pred {pred}"),
                })?;
                let mut new_inputs = Vec::with_capacity(inputs.len());
                for &in_id in inputs {
                    let mapped =
                        callee_map[in_id].ok_or_else(|| DangerSignal::MalformedBinary {
                            detail: format!("leaf_inline unmapped gamma input {in_id}"),
                        })?;
                    new_inputs.push(mapped);
                }
                let mut new_branches = Vec::with_capacity(branches.len());
                for &br in branches {
                    let new_br = dst.new_region(dst_rid, RegionKind::Root);
                    added +=
                        clone_callee_region(leaf, br, dst, new_br, mapped_mem, callee_map, None)?;
                    new_branches.push(new_br);
                }
                let new_op = Op::Gamma {
                    pred: new_pred,
                    inputs: new_inputs,
                    branches: new_branches,
                    output_tys: output_tys.clone(),
                };
                let new_nid = push_cloned_node(
                    dst,
                    dst_rid,
                    src_node.ty,
                    new_op,
                    src_node.checked_overflow,
                    src_node.domain_hint,
                );
                callee_map[src_nid] = Some(new_nid);
                added += 1;
                if let Some(ref mut v) = local_nodes {
                    v.push(new_nid);
                }
            }
            _ => {
                let new_op = try_clone_op_mapped(&src_node.op, |id| {
                    callee_map.get(id).copied().flatten().ok_or_else(|| {
                        DangerSignal::MalformedBinary {
                            detail: format!("leaf_inline unmapped operand {id}"),
                        }
                    })
                })?;
                let new_nid = push_cloned_node(
                    dst,
                    dst_rid,
                    src_node.ty,
                    new_op,
                    src_node.checked_overflow,
                    src_node.domain_hint,
                );
                callee_map[src_nid] = Some(new_nid);
                added += 1;
                if let Some(ref mut v) = local_nodes {
                    v.push(new_nid);
                }
            }
        }
    }

    if let Some(out_vec) = root_out_nodes {
        for &src_nid in &src_reg.nodes {
            if !matches!(leaf.nodes[src_nid].op, Op::MemInit)
                && let Some(new_nid) = callee_map[src_nid]
            {
                out_vec.push(new_nid);
            }
        }
    } else if let Some(nodes) = local_nodes {
        dst.regions[dst_rid].nodes = nodes;
        let mut mapped_results = Vec::with_capacity(src_reg.results.len());
        for &res_id in &src_reg.results {
            let mapped = callee_map[res_id].ok_or_else(|| DangerSignal::MalformedBinary {
                detail: format!("leaf_inline unmapped branch result {res_id}"),
            })?;
            mapped_results.push(mapped);
        }
        dst.set_results(dst_rid, mapped_results);
    }

    for (&op_id, &guard_id) in &src_reg.proof_guards {
        if let (Some(mo), Some(mg)) = (callee_map[op_id], callee_map[guard_id]) {
            dst.regions[dst_rid].proof_guards.insert(mo, mg);
        }
    }
    Ok(added)
}

fn substitute_leaf_at_site(
    dst: &mut Function,
    dst_rid: RegionId,
    leaf: &Function,
    mapped_mem: NodeId,
    mapped_args: &[NodeId],
    out_nodes: &mut Vec<NodeId>,
) -> Result<(NodeId, usize), DangerSignal> {
    let root_args = &leaf.regions[leaf.root_region].arguments;
    if root_args.len() != mapped_args.len() {
        return Err(DangerSignal::MalformedBinary {
            detail: "leaf_inline param arity mismatch".to_owned(),
        });
    }
    let mut callee_map = vec![None; leaf.nodes.len()];
    for (&g_arg, &f_arg) in root_args.iter().zip(mapped_args.iter()) {
        callee_map[g_arg] = Some(f_arg);
    }
    let added = clone_callee_region(
        leaf,
        leaf.root_region,
        dst,
        dst_rid,
        mapped_mem,
        &mut callee_map,
        Some(out_nodes),
    )?;
    let ret_src = leaf.regions[leaf.root_region].results[0];
    let ret_dst = callee_map[ret_src].ok_or_else(|| DangerSignal::MalformedBinary {
        detail: "leaf_inline missing mapped return node".to_owned(),
    })?;
    Ok((ret_dst, added))
}

fn rewrite_region(
    func: &mut Function,
    rid: RegionId,
    selected: &BTreeMap<NodeId, CallCandidate>,
    leaves: &BTreeMap<String, Function>,
    caller_subst: &mut [Option<NodeId>],
    stats: &mut LeafInlineStats,
    max_used_depth: &mut usize,
) -> Result<(), DangerSignal> {
    let old_nodes = std::mem::take(&mut func.regions[rid].nodes);
    let mut new_nodes = Vec::with_capacity(old_nodes.len());
    let mut dissolved_hfx_val: BTreeMap<NodeId, (u16, NodeId)> = BTreeMap::new();

    for nid in old_nodes {
        let orig_op = func.nodes[nid].op.clone();
        let _ = remap_op_ids(&mut func.nodes[nid].op, |id| {
            resolve_subst_slice(caller_subst, id)
        });

        if func.nodes[nid].ty.is_mem_token()
            && let Op::HostEffect {
                mem: orig_mem,
                op_tag,
                args: orig_args,
            } = &orig_op
            && orig_args.len() == 1
            && dissolved_hfx_val.get(&orig_args[0]) == Some(&(*op_tag, *orig_mem))
        {
            let new_mem = resolve_subst_slice(caller_subst, *orig_mem);
            caller_subst[nid] = Some(new_mem);
            stats.host_effects_dissolved += 1;
            continue;
        }

        if let Some(cand) = selected.get(&nid)
            && let Some(leaf) = leaves.get(&cand.leaf_key)
            && let Op::HostEffect {
                mem: orig_mem,
                op_tag,
                ..
            } = orig_op
            && let Op::HostEffect {
                mem: mapped_mem,
                args: mapped_args,
                ..
            } = func.nodes[nid].op.clone()
        {
            let (ret_id, added) =
                substitute_leaf_at_site(func, rid, leaf, mapped_mem, &mapped_args, &mut new_nodes)?;
            caller_subst[nid] = Some(ret_id);
            dissolved_hfx_val.insert(nid, (op_tag, orig_mem));
            stats.calls_inlined += 1;
            stats.host_effects_dissolved += 1;
            stats.nodes_added += added;
            if cand.in_theta {
                stats.inlined_inside_theta += 1;
            }
            *max_used_depth = (*max_used_depth).max(cand.leaf_depth);
            continue;
        }

        new_nodes.push(nid);
        match func.nodes[nid].op.clone() {
            Op::Gamma { branches, .. } => {
                for br in branches {
                    rewrite_region(
                        func,
                        br,
                        selected,
                        leaves,
                        caller_subst,
                        stats,
                        max_used_depth,
                    )?;
                }
            }
            Op::Theta { body, .. } => {
                rewrite_region(
                    func,
                    body,
                    selected,
                    leaves,
                    caller_subst,
                    stats,
                    max_used_depth,
                )?;
            }
            _ => {}
        }
    }

    func.regions[rid].nodes = new_nodes;
    for res in &mut func.regions[rid].results {
        *res = resolve_subst_slice(caller_subst, *res);
    }
    if !func.regions[rid].proof_guards.is_empty() {
        let old_guards = std::mem::take(&mut func.regions[rid].proof_guards);
        for (op_id, guard_id) in old_guards {
            func.regions[rid].proof_guards.insert(
                resolve_subst_slice(caller_subst, op_id),
                resolve_subst_slice(caller_subst, guard_id),
            );
        }
    }
    Ok(())
}

fn collect_live_nodes_preorder(func: &Function, rid: RegionId, live_order: &mut Vec<NodeId>) {
    let Some(region) = func.regions.get(rid) else {
        return;
    };
    live_order.extend(region.arguments.iter().copied());
    for &nid in &region.nodes {
        live_order.push(nid);
        match &func.nodes[nid].op {
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    collect_live_nodes_preorder(func, br, live_order);
                }
            }
            Op::Theta { body, .. } => {
                collect_live_nodes_preorder(func, *body, live_order);
            }
            _ => {}
        }
    }
}

fn remap_slot_slice(slots: &mut [usize], id_map: &[usize]) {
    for slot in slots {
        let old = *slot;
        *slot = id_map[old];
    }
}

fn compact_dead_nodes(func: &mut Function) {
    let mut live_order = Vec::with_capacity(func.nodes.len());
    collect_live_nodes_preorder(func, func.root_region, &mut live_order);
    let mut id_map = vec![usize::MAX; func.nodes.len()];
    let mut new_nodes = Vec::with_capacity(live_order.len());
    for (new_id, &old_id) in live_order.iter().enumerate() {
        id_map[old_id] = new_id;
        let mut node = func.nodes[old_id].clone();
        node.id = new_id;
        new_nodes.push(node);
    }
    for node in &mut new_nodes {
        let _ = remap_op_ids(&mut node.op, |id| id_map[id]);
    }
    func.nodes = new_nodes;
    for reg in &mut func.regions {
        remap_slot_slice(&mut reg.arguments, &id_map);
        remap_slot_slice(&mut reg.nodes, &id_map);
        remap_slot_slice(&mut reg.results, &id_map);
        match &mut reg.kind {
            RegionKind::Root => {}
            RegionKind::GammaBranch { gamma_node, .. } => {
                let old = *gamma_node;
                *gamma_node = id_map[old];
            }
            RegionKind::ThetaBody { theta_node } => {
                let old = *theta_node;
                *theta_node = id_map[old];
            }
        }
        if !reg.proof_guards.is_empty() {
            let old_guards = std::mem::take(&mut reg.proof_guards);
            for (op_id, guard_id) in old_guards {
                let mo = id_map[op_id];
                let mg = id_map[guard_id];
                if mo != usize::MAX && mg != usize::MAX {
                    reg.proof_guards.insert(mo, mg);
                }
            }
        }
    }
}

pub(super) fn inline_pure_leaf_calls_inner(
    func: &Function,
    leaves: &BTreeMap<String, Function>,
    leaf_depths: Option<&BTreeMap<String, usize>>,
    blocked_exact: &BTreeSet<u16>,
    blocked_short: &BTreeSet<u16>,
    max_budget_nodes: usize,
) -> (Function, LeafInlineStats, usize) {
    let mut stats = LeafInlineStats::default();
    if leaves.is_empty() || func.validate().is_err() {
        return (func.clone(), stats, 0);
    }
    let effective_budget = max_budget_nodes.min(MAX_CALLER_INLINED_NODES);
    let resolver = build_tag_resolver(leaves, blocked_exact, blocked_short);
    let mut candidates = Vec::new();
    collect_caller_candidates(func, &resolver, leaf_depths, &mut stats, &mut candidates);
    if candidates.is_empty() {
        return (func.clone(), stats, 0);
    }
    candidates.sort_by(utility_cmp);

    let mut used = 0usize;
    let mut selected = BTreeMap::new();
    for cand in candidates {
        if used + cand.cost_nodes <= effective_budget {
            used += cand.cost_nodes;
            selected.insert(cand.node_id, cand);
        } else {
            stats.skipped_budget += 1;
        }
    }
    if selected.is_empty() {
        return (func.clone(), stats, 0);
    }
    match apply_selected_rewrites(func, &selected, leaves, &mut stats) {
        Some((out, max_used_depth)) => (out, stats, max_used_depth),
        None => (func.clone(), stats, 0),
    }
}

pub(super) fn apply_selected_rewrites(
    func: &Function,
    selected: &BTreeMap<NodeId, CallCandidate>,
    leaves: &BTreeMap<String, Function>,
    stats: &mut LeafInlineStats,
) -> Option<(Function, usize)> {
    let mut out = func.clone();
    let root_region = out.root_region;
    let mut caller_subst = vec![None; out.nodes.len()];
    let mut max_used_depth = 0usize;
    if rewrite_region(
        &mut out,
        root_region,
        selected,
        leaves,
        &mut caller_subst,
        stats,
        &mut max_used_depth,
    )
    .is_err()
    {
        *stats = LeafInlineStats {
            skipped_ambiguous: stats.skipped_ambiguous,
            skipped_impure_or_theta: stats.skipped_impure_or_theta,
            skipped_signature_mismatch: stats.skipped_signature_mismatch,
            skipped_budget: stats.skipped_budget,
            skipped_depth: stats.skipped_depth,
            ..Default::default()
        };
        return None;
    }
    compact_dead_nodes(&mut out);
    if out.validate().is_err() {
        *stats = LeafInlineStats {
            skipped_ambiguous: stats.skipped_ambiguous,
            skipped_impure_or_theta: stats.skipped_impure_or_theta,
            skipped_signature_mismatch: stats.skipped_signature_mismatch,
            skipped_budget: stats.skipped_budget,
            skipped_depth: stats.skipped_depth,
            ..Default::default()
        };
        return None;
    }
    Some((out, max_used_depth))
}

/// Substitutes unambiguous pure intra-crate leaf callees from `leaves` into `func`,
/// ranking candidates by L1I utility-per-byte (prioritizing calls inside `Op::Theta`)
/// and failing closed on validation errors, recursion, impurity, or budget excess.
#[must_use]
pub fn inline_pure_leaf_calls(
    func: &Function,
    leaves: &BTreeMap<String, Function>,
    max_budget_nodes: usize,
) -> (Function, LeafInlineStats) {
    let empty = BTreeSet::new();
    let (out, stats, _) =
        inline_pure_leaf_calls_inner(func, leaves, None, &empty, &empty, max_budget_nodes);
    (out, stats)
}
