//! Theta-boundary `SplitCopy` live-range splitting for outer cold values.

use std::collections::BTreeMap;

use crate::ir::{ArchProfile, ElemTy, Function, NodeId, Op, RegionId, RegionKind};
use crate::opt::cold_spill::{hot_theta_nodes, precompute_remat_costs};
use crate::opt::ir_util::remap_op_ids;

use super::abi::{compute_static_active, node_reg_class, setup_abi_and_pools};
use super::liveness::compute_liveness;

/// Summary record for a single outer value split across a `Theta` entry boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitBoundaryPlan {
    pub orig_node: NodeId,
    pub hot_region: RegionId,
    pub split_arg: NodeId,
    pub cold_slot: Option<u16>,
}

fn collect_region_subtree(func: &Function, root: RegionId, out: &mut Vec<RegionId>) {
    out.push(root);
    let mut stack = vec![root];
    while let Some(rid) = stack.pop() {
        for &nid in &func.regions[rid].nodes {
            match &func.nodes[nid].op {
                Op::Gamma { branches, .. } => {
                    for &br in branches {
                        out.push(br);
                        stack.push(br);
                    }
                }
                Op::Theta { body, .. } => {
                    out.push(*body);
                    stack.push(*body);
                }
                _ => {}
            }
        }
    }
}

fn is_split_candidate(
    func: &Function,
    nid: NodeId,
    in_sub: &[bool],
    hot_nodes: &[bool],
    remat_costs: &[Option<u8>],
) -> bool {
    let Some(node) = func.nodes.get(nid) else {
        return false;
    };
    if in_sub.get(node.region).copied().unwrap_or(true) {
        return false;
    }
    if node.ty.is_mem_token() || node_reg_class(func, nid).is_none() {
        return false;
    }
    if remat_costs.get(nid).copied().flatten().is_some() {
        return false;
    }
    if matches!(
        node.op,
        Op::BufPtr(_)
            | Op::SliceLen(_)
            | Op::ConstInt(_)
            | Op::ConstF32(_)
            | Op::ConstF64(_)
            | Op::MemInit
            | Op::Broadcast { .. }
            | Op::Shuffle { .. }
            | Op::NarrowPack { .. }
    ) {
        return false;
    }
    hot_nodes.get(nid).copied().unwrap_or(true)
}

fn collect_outer_captures(
    func: &Function,
    sub_regions: &[RegionId],
    in_sub: &[bool],
    hot_nodes: &[bool],
    remat_costs: &[Option<u8>],
) -> Vec<NodeId> {
    let mut seen = vec![false; func.nodes.len()];
    let mut captures = Vec::new();
    let mut ops = Vec::new();
    let mut record = |id: NodeId| {
        if id < seen.len()
            && !seen[id]
            && is_split_candidate(func, id, in_sub, hot_nodes, remat_costs)
        {
            seen[id] = true;
            captures.push(id);
        }
    };
    for &rid in sub_regions {
        let reg = &func.regions[rid];
        for &nid in &reg.nodes {
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            for &op_id in &ops {
                record(op_id);
            }
        }
        for &res_id in &reg.results {
            record(res_id);
        }
    }
    captures
}

fn find_invariant_theta_arg(
    func: &Function,
    theta_nid: NodeId,
    outer_id: NodeId,
) -> Option<NodeId> {
    let Op::Theta { inputs, body, .. } = &func.nodes[theta_nid].op else {
        return None;
    };
    let body_reg = &func.regions[*body];
    for (slot, &in_id) in inputs.iter().enumerate() {
        if in_id == outer_id
            && let (Some(&arg_id), Some(&res_id)) =
                (body_reg.arguments.get(slot), body_reg.results.get(slot + 1))
            && res_id == arg_id
        {
            return Some(arg_id);
        }
    }
    None
}

fn rewrite_subtree_uses(
    func: &mut Function,
    sub_regions: &[RegionId],
    subst: &BTreeMap<NodeId, NodeId>,
) {
    if subst.is_empty() {
        return;
    }
    for &rid in sub_regions {
        let node_ids = func.regions[rid].nodes.clone();
        for nid in node_ids {
            remap_op_ids(&mut func.nodes[nid].op, |id| {
                subst.get(&id).copied().unwrap_or(id)
            });
        }
        for res in &mut func.regions[rid].results {
            if let Some(&mapped) = subst.get(res) {
                *res = mapped;
            }
        }
        for guard in func.regions[rid].proof_guards.values_mut() {
            if let Some(&mapped) = subst.get(guard) {
                *guard = mapped;
            }
        }
    }
}

/// Splits outer cold live values captured inside `Op::Theta` regions across `Theta`
/// entry boundaries whenever function register pressure exceeds `pressure_cut`.
pub fn split_hot_theta_live_ranges(
    func: &mut Function,
    hot_nodes: &[bool],
    pressure_cut: usize,
) -> Vec<SplitBoundaryPlan> {
    if func.validate().is_err() {
        return Vec::new();
    }
    let static_active = compute_static_active(func);
    let excluded = vec![false; func.nodes.len()];
    let node_class: Vec<Option<_>> = (0..func.nodes.len())
        .map(|n| node_reg_class(func, n))
        .collect();
    let liveness = compute_liveness(func, &static_active, &excluded, &node_class);
    let over_pressure = liveness.peak_gprs + func.bufs.len() > pressure_cut
        || liveness.adj.iter().any(|nbrs| nbrs.len() >= pressure_cut);
    if !over_pressure {
        return Vec::new();
    }

    let remat_costs = precompute_remat_costs(func);
    let mut all_regions = Vec::new();
    collect_region_subtree(func, func.root_region, &mut all_regions);
    let thetas: Vec<NodeId> = all_regions
        .into_iter()
        .flat_map(|rid| func.regions[rid].nodes.iter().copied())
        .filter(|&nid| matches!(func.nodes[nid].op, Op::Theta { .. }))
        .collect();
    let mut plans = Vec::new();

    for theta_nid in thetas {
        let Op::Theta { body, .. } = func.nodes[theta_nid].op else {
            continue;
        };
        if !matches!(func.regions[body].kind, RegionKind::ThetaBody { .. }) {
            continue;
        }
        let mut sub_regions = Vec::new();
        collect_region_subtree(func, body, &mut sub_regions);
        let mut in_sub = vec![false; func.regions.len()];
        for &rid in &sub_regions {
            in_sub[rid] = true;
        }

        let captures = collect_outer_captures(func, &sub_regions, &in_sub, hot_nodes, &remat_costs);
        if captures.is_empty() {
            continue;
        }

        let mut subst = BTreeMap::new();
        for outer_id in captures {
            let split_arg =
                if let Some(existing) = find_invariant_theta_arg(func, theta_nid, outer_id) {
                    existing
                } else {
                    let (ty, hint): (ElemTy, _) = {
                        let n = &func.nodes[outer_id];
                        (n.ty, n.domain_hint.clone())
                    };
                    let arg_id = func.add_region_arg(body, ty, hint);
                    func.regions[body].results.push(arg_id);
                    if let Op::Theta {
                        inputs, output_tys, ..
                    } = &mut func.nodes[theta_nid].op
                    {
                        inputs.push(outer_id);
                        output_tys.push(ty);
                    }
                    arg_id
                };
            subst.insert(outer_id, split_arg);
            plans.push(SplitBoundaryPlan {
                orig_node: outer_id,
                hot_region: body,
                split_arg,
                cold_slot: None,
            });
        }
        rewrite_subtree_uses(func, &sub_regions, &subst);
    }

    plans
}

/// Convenience driver computing `hot_theta_nodes` and `AbiSetup` pressure cut
/// for `profile`, then running [`split_hot_theta_live_ranges`].
pub fn split_theta_boundary_live_ranges(
    func: &mut Function,
    profile: ArchProfile,
) -> Vec<SplitBoundaryPlan> {
    if func.validate().is_err() {
        return Vec::new();
    }
    let hot_nodes = hot_theta_nodes(func);
    let mut tmp_map = crate::ir::RegMap {
        profile,
        ..Default::default()
    };
    let pressure_cut = setup_abi_and_pools(func, profile, &mut tmp_map)
        .map(|abi| abi.gpr_pool.len().saturating_sub(1))
        .unwrap_or_else(|_| profile.budget().max_gprs);
    split_hot_theta_live_ranges(func, &hot_nodes, pressure_cut)
}
