//! Pure inner-`Gamma` flattening, dead-node elimination, and dead `Theta` /
//! `outer_gamma` slot pruning for `loop_norm`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{ElemTy, Function, NodeId, Op, RegionId, RegionKind};

use super::helpers::{
    ThetaSite, apply_subst, collect_reachable_regions, count_uses_reachable, for_each_theta_site,
    insert_node_before, locate_theta_sites, remap_op_operands, resolve_subst, resolve_to_root,
};

fn region_has_side_effects_memo(func: &Function, rid: RegionId, memo: &mut [Option<bool>]) -> bool {
    if let Some(cached) = memo[rid] {
        return cached;
    }
    let mut has_fx = false;
    for &nid in &func.regions[rid].nodes {
        match &func.nodes[nid].op {
            Op::Store { .. }
            | Op::Alloc { .. }
            | Op::Free { .. }
            | Op::Init { .. }
            | Op::HostEffect { .. }
            | Op::SafetyAssert { .. }
            | Op::CheckGen { .. }
            | Op::Div(..)
            | Op::Rem(..) => {
                has_fx = true;
                break;
            }
            Op::Gamma { branches, .. } => {
                if branches
                    .iter()
                    .any(|&br| region_has_side_effects_memo(func, br, memo))
                {
                    has_fx = true;
                    break;
                }
            }
            Op::Theta { body, .. } => {
                if region_has_side_effects_memo(func, *body, memo) {
                    has_fx = true;
                    break;
                }
            }
            _ => {}
        }
    }
    memo[rid] = Some(has_fx);
    has_fx
}

/// Checks if a node (and any nested regions) has no side effects or safety traps.
/// Preserves `Op::Cmp(_, RegionArg, _)` inside `ThetaBody` so `w6` induction
/// guard invariants remain intact while staying transparent to `monoid_vec`.
fn is_pure_removable_memo(
    func: &Function,
    nid: NodeId,
    protected: &BTreeSet<NodeId>,
    side_fx: &mut [Option<bool>],
) -> bool {
    if protected.contains(&nid) {
        return false;
    }
    let reg = func.nodes[nid].region;
    if matches!(func.regions[reg].kind, RegionKind::ThetaBody { .. })
        && matches!(
            func.nodes[nid].op,
            Op::Cmp(_, lhs, _)
                if matches!(func.nodes[lhs].op, Op::RegionArg { region, .. } if region == reg)
        )
    {
        return false;
    }
    match &func.nodes[nid].op {
        Op::Store { .. }
        | Op::Alloc { .. }
        | Op::Free { .. }
        | Op::Init { .. }
        | Op::HostEffect { .. }
        | Op::SafetyAssert { .. }
        | Op::CheckGen { .. }
        | Op::Div(..)
        | Op::Rem(..) => false,
        Op::Gamma { branches, .. } => branches
            .iter()
            .all(|&br| !region_has_side_effects_memo(func, br, side_fx)),
        Op::Theta { body, .. } => !region_has_side_effects_memo(func, *body, side_fx),
        _ => true,
    }
}

fn is_pure_flat_branch(func: &Function, rid: RegionId) -> bool {
    let reg = &func.regions[rid];
    if reg.nodes.len() > 16 {
        return false;
    }
    for &nid in &reg.nodes {
        let node = &func.nodes[nid];
        if node.checked_overflow {
            return false;
        }
        // Only total pure ops may be hoisted speculatively; partial ops
        // (`Div`, `Rem`, `Shl`, `Shr`, `Ushr`) MUST stay inside their guard `Gamma`.
        let pure = matches!(
            node.op,
            Op::ConstInt(_)
                | Op::ConstF32(_)
                | Op::ConstF64(_)
                | Op::Add(..)
                | Op::Sub(..)
                | Op::Mul(..)
                | Op::BitAnd(..)
                | Op::BitOr(..)
                | Op::BitXor(..)
                | Op::BitNot(..)
                | Op::Neg(..)
                | Op::Popcnt(..)
                | Op::Tzcnt(..)
                | Op::Lzcnt(..)
                | Op::Cmp(..)
                | Op::Select { .. }
                | Op::Cast { .. }
                | Op::Abs(..)
                | Op::Min(..)
                | Op::Max(..)
                | Op::Fma(..)
        );
        if !pure {
            return false;
        }
    }
    true
}

fn hoist_branch_nodes(
    func: &mut Function,
    parent_reg: RegionId,
    gamma_id: NodeId,
    br_id: RegionId,
    gamma_inputs: &[NodeId],
) -> Vec<NodeId> {
    let mut bmap = BTreeMap::new();
    let args = func.regions[br_id].arguments.clone();
    for (idx, arg_id) in args.into_iter().enumerate() {
        bmap.insert(arg_id, gamma_inputs[idx]);
    }
    let nodes = func.regions[br_id].nodes.clone();
    for nid in nodes {
        let mut op = func.nodes[nid].op.clone();
        let ty = func.nodes[nid].ty;
        remap_op_operands(&mut op, &bmap);
        let cloned = insert_node_before(func, parent_reg, ty, op, Some(gamma_id));
        bmap.insert(nid, cloned);
    }
    func.regions[br_id]
        .results
        .iter()
        .map(|&r| resolve_subst(&bmap, r))
        .collect()
}

/// Flattens pure 2-branch `Op::Gamma` nodes with `Bool` predicates into `Op::Select`,
/// restricted strictly to `ThetaBody` regions or post-loop `normal_exit` `Gamma`s in
/// `root_region` whose predicate projects from a `Theta`-containing `outer_gamma`.
pub(super) fn flatten_pure_inner_gammas(
    func: &mut Function,
    protected: &BTreeSet<NodeId>,
) -> usize {
    let mut edits = 0usize;
    let mut subst = BTreeMap::new();
    let outer_gammas: BTreeSet<NodeId> = locate_theta_sites(func)
        .into_iter()
        .filter_map(|s| s.outer_gamma)
        .collect();

    for rid in collect_reachable_regions(func) {
        let in_theta = matches!(func.regions[rid].kind, RegionKind::ThetaBody { .. });
        let in_root = rid == func.root_region;
        if !in_theta && !in_root {
            continue;
        }
        let nodes = func.regions[rid].nodes.clone();
        for gid in nodes {
            if protected.contains(&gid) {
                continue;
            }
            let Op::Gamma {
                pred,
                inputs,
                branches,
                output_tys,
            } = func.nodes[gid].op.clone()
            else {
                continue;
            };
            if branches.len() != 2 || func.nodes[pred].ty != ElemTy::Bool {
                continue;
            }
            if in_root
                && !matches!(
                    func.nodes[pred].op,
                    Op::Project { owner, .. } if outer_gammas.contains(&owner)
                )
            {
                continue;
            }
            if !is_pure_flat_branch(func, branches[0]) || !is_pure_flat_branch(func, branches[1]) {
                continue;
            }
            let projs: Vec<(usize, NodeId)> = func.regions[rid]
                .nodes
                .iter()
                .filter_map(|&nid| match func.nodes[nid].op {
                    Op::Project { owner, index } if owner == gid => Some((index, nid)),
                    _ => None,
                })
                .collect();
            if projs.iter().any(|&(_, pid)| protected.contains(&pid)) {
                continue;
            }

            let br0_args = &func.regions[branches[0]].arguments;
            let br1_args = &func.regions[branches[1]].arguments;
            let br0_res = &func.regions[branches[0]].results;
            let br1_res = &func.regions[branches[1]].results;
            let mem_ok = output_tys.iter().enumerate().all(|(idx, ty)| {
                if !ty.is_mem_token() {
                    return true;
                }
                let r0 = br0_args.iter().position(|&a| a == br0_res[idx]);
                let r1 = br1_args.iter().position(|&a| a == br1_res[idx]);
                r0.is_some() && r0 == r1
            });
            if !mem_ok {
                continue;
            }

            let outs0 = hoist_branch_nodes(func, rid, gid, branches[0], &inputs);
            let outs1 = hoist_branch_nodes(func, rid, gid, branches[1], &inputs);
            let mut merged = Vec::with_capacity(output_tys.len());
            for idx in 0..output_tys.len() {
                let (v0, v1) = (outs0[idx], outs1[idx]);
                let res = if v0 == v1 {
                    v0
                } else {
                    insert_node_before(
                        func,
                        rid,
                        output_tys[idx],
                        Op::Select {
                            cond: pred,
                            t_val: v1,
                            f_val: v0,
                        },
                        Some(gid),
                    )
                };
                merged.push(res);
            }
            for (idx, pid) in projs {
                if let Some(&val) = merged.get(idx) {
                    subst.insert(pid, val);
                }
            }
            func.regions[rid].nodes.retain(|&n| n != gid);
            edits += 1;
        }
    }

    edits += apply_subst(func, &subst);
    edits += prune_dead_pure_nodes(func, protected);
    edits
}

fn subtract_subtree_uses(
    func: &Function,
    rid: RegionId,
    uses: &mut [usize],
    ops: &mut Vec<NodeId>,
) {
    let reg = &func.regions[rid];
    for &res in &reg.results {
        if let Some(slot) = uses.get_mut(res) {
            *slot = slot.saturating_sub(1);
        }
    }
    for &nid in &reg.nodes {
        ops.clear();
        func.nodes[nid].op.operands(ops);
        for &op_id in ops.iter() {
            if let Some(slot) = uses.get_mut(op_id) {
                *slot = slot.saturating_sub(1);
            }
        }
        match &func.nodes[nid].op {
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    subtract_subtree_uses(func, br, uses, ops);
                }
            }
            Op::Theta { body, .. } => subtract_subtree_uses(func, *body, uses, ops),
            _ => {}
        }
    }
}

fn prune_region_rev(
    func: &mut Function,
    rid: RegionId,
    protected: &BTreeSet<NodeId>,
    uses: &mut [usize],
    ops: &mut Vec<NodeId>,
    side_fx: &mut [Option<bool>],
) -> usize {
    let mut removed = 0usize;
    let nodes = std::mem::take(&mut func.regions[rid].nodes);
    let mut keep = Vec::with_capacity(nodes.len());
    for nid in nodes.into_iter().rev() {
        if uses[nid] == 0 && is_pure_removable_memo(func, nid, protected, side_fx) {
            ops.clear();
            func.nodes[nid].op.operands(ops);
            for &op_id in ops.iter() {
                if let Some(slot) = uses.get_mut(op_id) {
                    *slot = slot.saturating_sub(1);
                }
            }
            match &func.nodes[nid].op {
                Op::Gamma { branches, .. } => {
                    let brs = branches.clone();
                    for br in brs {
                        subtract_subtree_uses(func, br, uses, ops);
                    }
                }
                Op::Theta { body, .. } => {
                    let body_id = *body;
                    subtract_subtree_uses(func, body_id, uses, ops);
                }
                _ => {}
            }
            removed += 1;
        } else {
            match &func.nodes[nid].op {
                Op::Gamma { branches, .. } => {
                    let brs = branches.clone();
                    for br in brs {
                        removed += prune_region_rev(func, br, protected, uses, ops, side_fx);
                    }
                }
                Op::Theta { body, .. } => {
                    let body_id = *body;
                    removed += prune_region_rev(func, body_id, protected, uses, ops, side_fx);
                }
                _ => {}
            }
            keep.push(nid);
        }
    }
    keep.reverse();
    func.regions[rid].nodes = keep;
    removed
}

/// Removes unused pure nodes across all reachable regions in a single O(N) reverse pass.
pub(super) fn prune_dead_pure_nodes(func: &mut Function, protected: &BTreeSet<NodeId>) -> usize {
    let mut uses = count_uses_reachable(func);
    let mut ops = Vec::new();
    let mut side_fx = vec![None; func.regions.len()];
    prune_region_rev(
        func,
        func.root_region,
        protected,
        &mut uses,
        &mut ops,
        &mut side_fx,
    )
}

/// Prunes passthrough/dead `outer_gamma` and `Theta` slots and dead pure nodes.
pub(super) fn prune_loop_slots_and_dead_nodes(
    func: &mut Function,
    protected: &BTreeSet<NodeId>,
) -> usize {
    for_each_theta_site(func, protected, true, true, prune_site_slots)
}

fn root_val_dominates_site(func: &Function, site: &ThetaSite, root_val: NodeId) -> bool {
    let Some(node) = func.nodes.get(root_val) else {
        return false;
    };
    if node.region != func.root_region {
        return false;
    }
    if matches!(node.op, Op::RegionArg { region, .. } if region == func.root_region) {
        return true;
    }
    let anchor = site.outer_gamma.unwrap_or(site.theta_node);
    let root_nodes = &func.regions[func.root_region].nodes;
    let Some(val_pos) = root_nodes.iter().position(|&n| n == root_val) else {
        return false;
    };
    let Some(anchor_pos) = root_nodes.iter().position(|&n| n == anchor) else {
        return false;
    };
    val_pos < anchor_pos
}

fn prune_site_slots(func: &mut Function, site: &ThetaSite, protected: &BTreeSet<NodeId>) -> usize {
    let mut edits = 0usize;
    let mut subst = BTreeMap::new();

    // 1. Remap passthrough outer_gamma outputs directly to gamma_inputs.
    if let (Some(gid), Some(br0), Some(br1)) = (site.outer_gamma, site.br0, site.br1) {
        let gamma_parent = func.nodes[gid].region;
        let out_len = func.regions[br0].results.len();
        let g_inputs = site.gamma_inputs.clone();
        for gs in 0..out_len {
            let r0 = func.regions[br0].results[gs];
            let r1 = func.regions[br1].results[gs];
            if let Some(gi) = func.regions[br0].arguments.iter().position(|&a| a == r0)
                && func.regions[br1].arguments.get(gi).copied() == Some(r1)
            {
                for &nid in &func.regions[gamma_parent].nodes {
                    if let Op::Project { owner, index } = func.nodes[nid].op
                        && owner == gid
                        && index == gs
                        && !protected.contains(&nid)
                    {
                        subst.insert(nid, g_inputs[gi]);
                    }
                }
            }
        }
    }

    // 2. Remap invariant Theta outputs to theta_inputs; if Project is dead, substitute root val inside body.
    let uses_pre = count_uses_reachable(func);
    let theta_parent = func.nodes[site.theta_node].region;
    let tb = site.theta_body;
    for ts in 0..site.theta_inputs.len() {
        let arg = func.regions[tb].arguments[ts];
        let res = func.regions[tb].results[ts + 1];
        if res == arg {
            for &nid in &func.regions[theta_parent].nodes {
                if let Op::Project { owner, index } = func.nodes[nid].op
                    && owner == site.theta_node
                    && index == ts
                    && !protected.contains(&nid)
                {
                    subst.insert(nid, site.theta_inputs[ts]);
                }
            }
            if uses_pre[arg] > 0
                && let Some(root_val) = resolve_to_root(func, site, arg)
                && root_val_dominates_site(func, site, root_val)
                && !protected.contains(&arg)
            {
                subst.insert(arg, root_val);
            }
        }
    }
    edits += apply_subst(func, &subst);
    edits += prune_dead_pure_nodes(func, protected);

    // 3. Prune dead outer_gamma outputs.
    if let (Some(gid), Some(br0), Some(br1)) = (site.outer_gamma, site.br0, site.br1) {
        let gamma_parent = func.nodes[gid].region;
        let out_len = func.regions[br0].results.len();
        let mut live_gs = vec![false; out_len];
        for &nid in func.regions[gamma_parent]
            .nodes
            .iter()
            .chain(func.regions[gamma_parent].results.iter())
        {
            if let Op::Project { owner, index } = func.nodes[nid].op
                && owner == gid
                && index < out_len
            {
                live_gs[index] = true;
            }
        }
        if live_gs.iter().any(|&k| !k) && live_gs.iter().any(|&k| k) {
            let mut remap_idx = vec![0usize; out_len];
            let mut next = 0usize;
            for gs in 0..out_len {
                if live_gs[gs] {
                    remap_idx[gs] = next;
                    next += 1;
                }
            }
            let filter_vec = |v: &mut Vec<NodeId>| {
                let old = std::mem::take(v);
                *v = old
                    .into_iter()
                    .enumerate()
                    .filter(|&(i, _)| live_gs[i])
                    .map(|(_, x)| x)
                    .collect();
            };
            filter_vec(&mut func.regions[br0].results);
            filter_vec(&mut func.regions[br1].results);
            if let Op::Gamma { output_tys, .. } = &mut func.nodes[gid].op {
                let old = std::mem::take(output_tys);
                *output_tys = old
                    .into_iter()
                    .enumerate()
                    .filter(|&(i, _)| live_gs[i])
                    .map(|(_, x)| x)
                    .collect();
            }
            for &nid in &func.regions[gamma_parent].nodes {
                if let Op::Project { owner, index } = &mut func.nodes[nid].op
                    && *owner == gid
                {
                    let prev_slot = *index;
                    *index = remap_idx[prev_slot];
                }
            }
            edits += 1;
        }
    }

    edits += prune_dead_pure_nodes(func, protected);

    // 4. Prune dead Theta slots (no body uses and no live Project in parent).
    edits += prune_dead_theta_slots(func, site.theta_node, tb);

    // 5. Prune dead outer_gamma input args.
    if let (Some(gid), Some(br0), Some(br1)) = (site.outer_gamma, site.br0, site.br1) {
        edits += prune_dead_gamma_inputs(func, gid, br0, br1);
    }

    edits
}

pub(super) fn prune_dead_theta_slots(
    func: &mut Function,
    theta_node: NodeId,
    tb: RegionId,
) -> usize {
    let nslots = func.regions[tb].arguments.len();
    let parent = func.nodes[theta_node].region;
    let mut arg_used = vec![false; func.nodes.len()];
    let mut ops = Vec::new();
    for rid in crate::ir::util::reachable_regions_from(func, tb) {
        let reg = &func.regions[rid];
        for &nid in &reg.nodes {
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            for &o in &ops {
                if let Some(u) = arg_used.get_mut(o) {
                    *u = true;
                }
            }
        }
        for (&op_id, &guard_id) in &reg.proof_guards {
            for id in [op_id, guard_id] {
                if let Some(u) = arg_used.get_mut(id) {
                    *u = true;
                }
            }
        }
        if rid != tb {
            for &r in &reg.results {
                if let Some(u) = arg_used.get_mut(r) {
                    *u = true;
                }
            }
        }
    }
    if let Some(&cont) = func.regions[tb].results.first()
        && let Some(u) = arg_used.get_mut(cont)
    {
        *u = true;
    }
    for (s, &r) in func.regions[tb].results.iter().skip(1).enumerate() {
        let is_self_inv = r == func.regions[tb].arguments[s];
        if !is_self_inv && let Some(u) = arg_used.get_mut(r) {
            *u = true;
        }
    }

    let mut proj_live = vec![false; nslots];
    for &nid in &func.regions[parent].nodes {
        if let Op::Project { owner, index } = func.nodes[nid].op
            && owner == theta_node
            && index < nslots
        {
            proj_live[index] = true;
        }
    }
    for &r in &func.regions[parent].results {
        if let Op::Project { owner, index } = func.nodes[r].op
            && owner == theta_node
            && index < nslots
        {
            proj_live[index] = true;
        }
    }

    let mut keep = vec![false; nslots];
    for s in 0..nslots {
        let arg = func.regions[tb].arguments[s];
        keep[s] = arg_used[arg] || proj_live[s] || func.nodes[arg].ty.is_mem_token();
    }
    if keep.iter().all(|&k| k) {
        return 0;
    }

    let mut remap = vec![0usize; nslots];
    let mut next = 0usize;
    for s in 0..nslots {
        if keep[s] {
            remap[s] = next;
            next += 1;
        }
    }
    let old_args = std::mem::take(&mut func.regions[tb].arguments);
    func.regions[tb].arguments = old_args
        .into_iter()
        .enumerate()
        .filter(|&(i, _)| keep[i])
        .map(|(_, a)| {
            if let Op::RegionArg { index, .. } = &mut func.nodes[a].op {
                *index = remap[*index];
            }
            a
        })
        .collect();
    let old_res = std::mem::take(&mut func.regions[tb].results);
    let mut new_res = Vec::with_capacity(next + 1);
    new_res.push(old_res[0]);
    for (i, r) in old_res.into_iter().skip(1).enumerate() {
        if keep[i] {
            new_res.push(r);
        }
    }
    func.regions[tb].results = new_res;

    if let Op::Theta {
        inputs, output_tys, ..
    } = &mut func.nodes[theta_node].op
    {
        let old_in = std::mem::take(inputs);
        *inputs = old_in
            .into_iter()
            .enumerate()
            .filter(|&(i, _)| keep[i])
            .map(|(_, x)| x)
            .collect();
        let old_tys = std::mem::take(output_tys);
        *output_tys = old_tys
            .into_iter()
            .enumerate()
            .filter(|&(i, _)| keep[i])
            .map(|(_, t)| t)
            .collect();
    }
    for &nid in &func.regions[parent].nodes {
        if let Op::Project { owner, index } = &mut func.nodes[nid].op
            && *owner == theta_node
        {
            let prev_slot = *index;
            *index = remap[prev_slot];
        }
    }
    1
}

fn prune_dead_gamma_inputs(
    func: &mut Function,
    gid: NodeId,
    br0: RegionId,
    br1: RegionId,
) -> usize {
    let uses = count_uses_reachable(func);
    let n_in = func.regions[br0].arguments.len();
    let mut keep = vec![false; n_in];
    for i in 0..n_in {
        let a0 = func.regions[br0].arguments[i];
        let a1 = func.regions[br1].arguments[i];
        keep[i] = uses[a0] > 0 || uses[a1] > 0;
    }
    if keep.iter().all(|&k| k) {
        return 0;
    }
    let mut remap = vec![0usize; n_in];
    let mut next = 0usize;
    for i in 0..n_in {
        if keep[i] {
            remap[i] = next;
            next += 1;
        }
    }
    for br in [br0, br1] {
        let old = std::mem::take(&mut func.regions[br].arguments);
        func.regions[br].arguments = old
            .into_iter()
            .enumerate()
            .filter(|&(i, _)| keep[i])
            .map(|(_, a)| {
                if let Op::RegionArg { index, .. } = &mut func.nodes[a].op {
                    let prev_arg = *index;
                    *index = remap[prev_arg];
                }
                a
            })
            .collect();
    }
    if let Op::Gamma { inputs, .. } = &mut func.nodes[gid].op {
        let old = std::mem::take(inputs);
        *inputs = old
            .into_iter()
            .enumerate()
            .filter(|&(i, _)| keep[i])
            .map(|(_, x)| x)
            .collect();
    }
    1
}
