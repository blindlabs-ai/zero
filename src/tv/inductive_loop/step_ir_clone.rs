//! Loop-free RVSDG slice cloning helpers around an `Op::Theta`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, ParamDecl, Region, RegionId, RegionKind};
use crate::opt::ir_util::remap_op_ids;

use super::step_ir::IrThetaPlan;

fn empty_fn(name: &str, ir: &Function) -> Function {
    Function {
        name: name.to_owned(),
        params: Vec::new(),
        bufs: ir.bufs.clone(),
        return_tys: Vec::new(),
        root_region: 0,
        regions: vec![Region {
            id: 0,
            parent: None,
            kind: RegionKind::Root,
            arguments: Vec::new(),
            nodes: Vec::new(),
            results: Vec::new(),
            proof_guards: BTreeMap::new(),
        }],
        nodes: Vec::new(),
        opt_hint: ir.opt_hint,
    }
}

fn remap_op(
    op: &Op,
    map: &BTreeMap<NodeId, NodeId>,
    new_branches: Vec<RegionId>,
    new_body: RegionId,
) -> Op {
    let mut cloned = op.clone();
    let _ = remap_op_ids(&mut cloned, |id| map[&id]);
    match &mut cloned {
        Op::Gamma { branches, .. } => *branches = new_branches,
        Op::Theta { body, .. } => *body = new_body,
        _ => {}
    }
    cloned
}

fn clone_node_into(
    src: &Function,
    dst: &mut Function,
    dst_reg: RegionId,
    nid: NodeId,
    map: &mut BTreeMap<NodeId, NodeId>,
) -> NodeId {
    if let Some(&existing) = map.get(&nid) {
        return existing;
    }
    let snode = &src.nodes[nid];
    let mut ops = Vec::new();
    snode.op.operands(&mut ops);
    for op_id in ops {
        if !map.contains_key(&op_id) {
            clone_node_into(src, dst, dst.root_region, op_id, map);
        }
    }
    let mut new_branches = Vec::new();
    if let Op::Gamma { branches, .. } = &snode.op {
        for &br in branches {
            let new_br = dst.new_region(dst_reg, RegionKind::Root);
            let br_reg = &src.regions[br];
            for &arg_id in &br_reg.arguments {
                let an = &src.nodes[arg_id];
                let na = dst.add_region_arg(new_br, an.ty, an.domain_hint);
                map.insert(arg_id, na);
            }
            for &bnid in &br_reg.nodes {
                clone_node_into(src, dst, new_br, bnid, map);
            }
            let res: Vec<NodeId> = br_reg
                .results
                .iter()
                .map(|&r| clone_node_into(src, dst, dst.root_region, r, map))
                .collect();
            dst.set_results(new_br, res);
            new_branches.push(new_br);
        }
    }
    let op = remap_op(&snode.op, map, new_branches, 0);
    let new_id = dst.push_node_checked(dst_reg, snode.ty, op, snode.checked_overflow);
    dst.nodes[new_id].domain_hint = snode.domain_hint;
    map.insert(nid, new_id);
    new_id
}

fn add_root_args_like(src: &Function, dst: &mut Function, map: &mut BTreeMap<NodeId, NodeId>) {
    let root_args = &src.regions[src.root_region].arguments;
    for (idx, &arg_id) in root_args.iter().enumerate() {
        let an = &src.nodes[arg_id];
        let p = src.params.get(idx);
        let na = dst.add_region_arg(dst.root_region, an.ty, an.domain_hint);
        dst.params.push(ParamDecl {
            name: p.map_or_else(|| format!("a{idx}"), |d| d.name.clone()),
            ty: an.ty,
            domain: p.map_or_else(|| an.ty.natural_domain(), |d| d.domain),
            buf: p.and_then(|d| d.buf),
        });
        map.insert(arg_id, na);
    }
}

pub(super) fn clone_zero_trip(src: &Function, plan: &IrThetaPlan) -> Function {
    let mut dst = empty_fn(&format!("{}_ztrip", src.name), src);
    let mut map = BTreeMap::new();
    add_root_args_like(src, &mut dst, &mut map);
    let dst_root = dst.root_region;
    let guard = plan.guard_gamma.as_ref().expect("guard gamma");
    let root_reg = &src.regions[src.root_region];
    for &nid in &root_reg.nodes {
        if nid == guard.gamma_nid {
            let gnode = &src.nodes[nid];
            let mut new_branches = Vec::new();
            for (bi, &br) in guard.branches.iter().enumerate() {
                let new_br = dst.new_region(dst_root, RegionKind::Root);
                let br_reg = &src.regions[br];
                for &arg_id in &br_reg.arguments {
                    let an = &src.nodes[arg_id];
                    let na = dst.add_region_arg(new_br, an.ty, an.domain_hint);
                    map.insert(arg_id, na);
                }
                let mut proj_dummies: Vec<NodeId> = Vec::new();
                for &bnid in &br_reg.nodes {
                    if bi == guard.loop_br_idx && bnid == plan.theta_nid {
                        let Op::Theta { output_tys, .. } = &src.nodes[bnid].op else {
                            unreachable!();
                        };
                        proj_dummies = output_tys
                            .iter()
                            .map(|&ty| {
                                let op = match ty {
                                    ElemTy::F32 => Op::ConstF32(0),
                                    ElemTy::F64 => Op::ConstF64(0),
                                    ElemTy::MemToken => Op::MemInit,
                                    _ => Op::ConstInt(0),
                                };
                                dst.push_node(new_br, ty, op)
                            })
                            .collect();
                        continue;
                    }
                    if bi == guard.loop_br_idx
                        && let Op::Project { owner, index } = src.nodes[bnid].op
                        && owner == plan.theta_nid
                    {
                        map.insert(bnid, proj_dummies[index]);
                        continue;
                    }
                    clone_node_into(src, &mut dst, new_br, bnid, &mut map);
                }
                let res: Vec<NodeId> = br_reg
                    .results
                    .iter()
                    .map(|&r| clone_node_into(src, &mut dst, dst_root, r, &mut map))
                    .collect();
                dst.set_results(new_br, res);
                new_branches.push(new_br);
            }
            let op = Op::Gamma {
                pred: map[&guard.pred],
                inputs: guard.inputs.iter().map(|i| map[i]).collect(),
                branches: new_branches,
                output_tys: match &gnode.op {
                    Op::Gamma { output_tys, .. } => output_tys.clone(),
                    _ => unreachable!(),
                },
            };
            let gid = dst.push_node(dst_root, gnode.ty, op);
            map.insert(nid, gid);
        } else {
            clone_node_into(src, &mut dst, dst_root, nid, &mut map);
        }
    }
    dst.return_tys = src.return_tys.clone();
    let res = root_reg.results.iter().map(|r| map[r]).collect();
    dst.set_results(dst_root, res);
    dst
}

fn can_hoist_to_prefix(
    src: &Function,
    nid: NodeId,
    loop_args: &[NodeId],
    visited: &mut BTreeSet<NodeId>,
) -> bool {
    if loop_args.contains(&nid) {
        return false;
    }
    if !visited.insert(nid) {
        return true;
    }
    let op = &src.nodes[nid].op;
    if matches!(op, Op::Theta { .. } | Op::Load { .. } | Op::Store { .. }) {
        return false;
    }
    let mut ops = Vec::new();
    op.operands(&mut ops);
    ops.into_iter()
        .all(|o| can_hoist_to_prefix(src, o, loop_args, visited))
}

pub(super) fn unwrap_cmp_limit(
    nodes: &[crate::ir::Node],
    nid: NodeId,
    ind_next_nid: NodeId,
    depth: u8,
) -> Option<(CmpKind, NodeId)> {
    if depth > 16 {
        return None;
    }
    match nodes[nid].op {
        Op::Cmp(kind, a, b)
            if matches!(
                kind,
                CmpKind::Lt | CmpKind::Ult | CmpKind::Le | CmpKind::Ule
            ) =>
        {
            if a == ind_next_nid {
                Some((kind, b))
            } else if b == ind_next_nid {
                Some((kind, a))
            } else {
                None
            }
        }
        Op::Cmp(CmpKind::Ne, a, b) => {
            if matches!(nodes[b].op, Op::ConstInt(0)) {
                unwrap_cmp_limit(nodes, a, ind_next_nid, depth + 1)
            } else if matches!(nodes[a].op, Op::ConstInt(0)) {
                unwrap_cmp_limit(nodes, b, ind_next_nid, depth + 1)
            } else {
                None
            }
        }
        Op::BitAnd(lhs, rhs) => unwrap_cmp_limit(nodes, lhs, ind_next_nid, depth + 1)
            .or_else(|| unwrap_cmp_limit(nodes, rhs, ind_next_nid, depth + 1)),
        _ => None,
    }
}

fn find_hoistable_limit(src: &Function, plan: &IrThetaPlan) -> Option<NodeId> {
    let Op::Theta { inputs, body, .. } = &src.nodes[plan.theta_nid].op else {
        return None;
    };
    let breg = &src.regions[*body];
    let mut ind_next_nid = None;
    for s in 0..inputs.len() {
        let arg_id = breg.arguments[s];
        let res_id = breg.results[s + 1];
        if let Op::Add(lhs, rhs) = src.nodes[res_id].op
            && ((lhs == arg_id && matches!(src.nodes[rhs].op, Op::ConstInt(1)))
                || (rhs == arg_id && matches!(src.nodes[lhs].op, Op::ConstInt(1))))
        {
            ind_next_nid = Some(res_id);
            break;
        }
    }
    let ind_next = ind_next_nid?;
    let (_, lim_nid) = unwrap_cmp_limit(&src.nodes, breg.results[0], ind_next, 0)?;
    let mut visited = BTreeSet::new();
    can_hoist_to_prefix(src, lim_nid, &breg.arguments[..inputs.len()], &mut visited)
        .then_some(lim_nid)
}

pub(super) fn clone_prefix_enter(src: &Function, plan: &IrThetaPlan) -> Function {
    let mut dst = empty_fn(&format!("{}_pre", src.name), src);
    let mut map = BTreeMap::new();
    add_root_args_like(src, &mut dst, &mut map);
    let dst_root = dst.root_region;
    let stop_nid = plan
        .guard_gamma
        .as_ref()
        .map_or(plan.theta_nid, |g| g.gamma_nid);
    for &nid in &src.regions[src.root_region].nodes {
        if nid == stop_nid {
            break;
        }
        clone_node_into(src, &mut dst, dst_root, nid, &mut map);
    }
    let enter_pred_nid = if let Some(guard) = &plan.guard_gamma {
        let loop_br = &src.regions[guard.branches[guard.loop_br_idx]];
        for (s, &in_id) in guard.inputs.iter().enumerate() {
            map.insert(loop_br.arguments[s], map[&in_id]);
        }
        for &bnid in &loop_br.nodes {
            if bnid == plan.theta_nid {
                break;
            }
            clone_node_into(src, &mut dst, dst_root, bnid, &mut map);
        }
        map[&guard.pred]
    } else {
        dst.push_node(dst_root, ElemTy::Bool, Op::ConstInt(1))
    };
    let Op::Theta { inputs, .. } = &src.nodes[plan.theta_nid].op else {
        unreachable!();
    };
    let mut results = Vec::with_capacity(1 + inputs.len());
    let mut ret_tys = Vec::with_capacity(1 + inputs.len());
    results.push(enter_pred_nid);
    ret_tys.push(dst.nodes[enter_pred_nid].ty);
    for &in_id in inputs {
        let mapped = map[&in_id];
        results.push(mapped);
        ret_tys.push(dst.nodes[mapped].ty);
    }
    if let Some(lim_nid) = find_hoistable_limit(src, plan) {
        let mapped_lim = clone_node_into(src, &mut dst, dst_root, lim_nid, &mut map);
        results.push(mapped_lim);
        ret_tys.push(dst.nodes[mapped_lim].ty);
    }
    dst.return_tys = ret_tys;
    dst.set_results(dst_root, results);
    dst
}

pub(super) fn clone_body_step(src: &Function, plan: &IrThetaPlan) -> Function {
    let mut dst = empty_fn(&format!("{}_step", src.name), src);
    let mut map = BTreeMap::new();
    let dst_root = dst.root_region;
    let Op::Theta { body, .. } = &src.nodes[plan.theta_nid].op else {
        unreachable!();
    };
    let breg = &src.regions[*body];
    for (idx, &arg_id) in breg.arguments.iter().enumerate() {
        let an = &src.nodes[arg_id];
        let na = dst.add_region_arg(dst_root, an.ty, an.domain_hint);
        dst.params.push(ParamDecl {
            name: format!("slot_{idx}"),
            ty: an.ty,
            domain: an.domain_hint.unwrap_or_else(|| an.ty.natural_domain()),
            buf: None,
        });
        map.insert(arg_id, na);
    }
    add_root_args_like(src, &mut dst, &mut map);
    if let Some(guard) = &plan.guard_gamma {
        let loop_br = &src.regions[guard.branches[guard.loop_br_idx]];
        for (s, &in_id) in guard.inputs.iter().enumerate() {
            let mapped = clone_node_into(src, &mut dst, dst_root, in_id, &mut map);
            map.insert(loop_br.arguments[s], mapped);
        }
    }
    for &nid in &breg.nodes {
        clone_node_into(src, &mut dst, dst_root, nid, &mut map);
    }
    let results: Vec<NodeId> = breg
        .results
        .iter()
        .map(|&r| clone_node_into(src, &mut dst, dst_root, r, &mut map))
        .collect();
    dst.return_tys = results.iter().map(|&r| dst.nodes[r].ty).collect();
    dst.set_results(dst_root, results);
    dst
}

pub(super) fn clone_epilogue(src: &Function, plan: &IrThetaPlan) -> Function {
    let mut dst = empty_fn(&format!("{}_epi", src.name), src);
    let mut map = BTreeMap::new();
    add_root_args_like(src, &mut dst, &mut map);
    let dst_root = dst.root_region;
    let Op::Theta { inputs, .. } = &src.nodes[plan.theta_nid].op else {
        unreachable!();
    };
    let mut exit_args = Vec::with_capacity(inputs.len());
    for (idx, &in_id) in inputs.iter().enumerate() {
        let ty = src.nodes[in_id].ty;
        let na = dst.add_region_arg(dst_root, ty, src.nodes[in_id].domain_hint);
        dst.params.push(ParamDecl {
            name: format!("exit_{idx}"),
            ty,
            domain: ty.natural_domain(),
            buf: None,
        });
        exit_args.push(na);
    }
    let root_reg = &src.regions[src.root_region];
    let mut after_stop = false;
    if let Some(guard) = &plan.guard_gamma {
        for &nid in &root_reg.nodes {
            if !after_stop {
                if nid == guard.gamma_nid {
                    after_stop = true;
                    let loop_br = &src.regions[guard.branches[guard.loop_br_idx]];
                    for (s, &in_id) in guard.inputs.iter().enumerate() {
                        let mapped = clone_node_into(src, &mut dst, dst_root, in_id, &mut map);
                        map.insert(loop_br.arguments[s], mapped);
                    }
                    for &bnid in &loop_br.nodes {
                        if bnid == plan.theta_nid {
                            continue;
                        }
                        if let Op::Project { owner, index } = src.nodes[bnid].op
                            && owner == plan.theta_nid
                        {
                            map.insert(bnid, exit_args[index]);
                        } else {
                            clone_node_into(src, &mut dst, dst_root, bnid, &mut map);
                        }
                    }
                } else {
                    clone_node_into(src, &mut dst, dst_root, nid, &mut map);
                }
            } else if let Op::Project { owner, index } = src.nodes[nid].op
                && owner == guard.gamma_nid
            {
                let loop_br = &src.regions[guard.branches[guard.loop_br_idx]];
                let mapped =
                    clone_node_into(src, &mut dst, dst_root, loop_br.results[index], &mut map);
                map.insert(nid, mapped);
            } else {
                clone_node_into(src, &mut dst, dst_root, nid, &mut map);
            }
        }
    } else {
        for &nid in &root_reg.nodes {
            if !after_stop {
                if nid == plan.theta_nid {
                    after_stop = true;
                } else {
                    clone_node_into(src, &mut dst, dst_root, nid, &mut map);
                }
            } else if let Op::Project { owner, index } = src.nodes[nid].op
                && owner == plan.theta_nid
            {
                map.insert(nid, exit_args[index]);
            } else {
                clone_node_into(src, &mut dst, dst_root, nid, &mut map);
            }
        }
    }
    dst.return_tys = src.return_tys.clone();
    let results: Vec<NodeId> = root_reg
        .results
        .iter()
        .map(|&r| clone_node_into(src, &mut dst, dst_root, r, &mut map))
        .collect();
    dst.set_results(dst_root, results);
    dst
}
