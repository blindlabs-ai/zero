//! Structured region extraction and dead-branch inlining from an `EGraph`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{DangerSignal, Function, NodeId, Op, RegionId, RegionKind};
use crate::opt::ir_util::{p_gamma, p_proj, p_theta, try_clone_op_mapped};

use super::OptCtx;
use super::egraph::{EClassId, EGraph, ENode};

pub(super) struct InlineCtx<'a, 'b> {
    pub(super) opt: OptCtx<'a, 'b>,
    pub(super) eg: &'b mut EGraph,
    pub(super) new_region_id: RegionId,
    pub(super) eclass_to_new: &'b mut BTreeMap<EClassId, NodeId>,
    pub(super) anchored_side_effects: &'b mut Vec<(NodeId, EClassId)>,
    pub(super) schedule_order: &'b mut Vec<EClassId>,
    pub(super) inlined_guards: &'b mut Vec<(NodeId, EClassId, EClassId)>,
}

pub(super) fn emit_inline_structured(
    ctx: &mut InlineCtx<'_, '_>,
    nid: NodeId,
    local_map: &BTreeMap<NodeId, EClassId>,
) -> Result<NodeId, DangerSignal> {
    let best = ctx.eg.extract_best();
    let mut needed = BTreeSet::new();
    for &(_, ec) in ctx.anchored_side_effects.iter() {
        collect_best_eclasses(ctx.eg, &best, ec, &mut needed);
    }
    for &ec in local_map.values() {
        collect_best_eclasses(ctx.eg, &best, ec, &mut needed);
    }
    for &ec in ctx.schedule_order.iter() {
        let root = ctx.eg.find(ec);
        if needed.contains(&root) && !ctx.eclass_to_new.contains_key(&root) {
            let emitted = emit_eclass(
                ctx.eg,
                &best,
                root,
                ctx.eclass_to_new,
                ctx.opt.out,
                ctx.new_region_id,
            )?;
            ctx.eclass_to_new.insert(root, emitted);
        }
    }
    let mut map = BTreeMap::new();
    for (&ok, &ec) in local_map {
        let emitted = emit_eclass(
            ctx.eg,
            &best,
            ec,
            ctx.eclass_to_new,
            ctx.opt.out,
            ctx.new_region_id,
        )?;
        map.insert(ok, emitted);
    }
    let node = &ctx.opt.old_func.nodes[nid];
    let r = ctx.new_region_id;
    match &node.op {
        Op::Gamma {
            pred,
            inputs,
            branches,
            output_tys,
        } => {
            let new_inputs = inputs.iter().map(|i| map[i]).collect();
            let mut new_branches = Vec::with_capacity(branches.len());
            for (b_idx, &b_id) in branches.iter().enumerate() {
                let kind = RegionKind::GammaBranch {
                    gamma_node: 0,
                    branch_idx: b_idx,
                };
                new_branches.push(ctx.opt.emit_child_region(b_id, r, kind, &map)?);
            }
            let new_gamma = p_gamma(
                ctx.opt.out,
                r,
                map[pred],
                new_inputs,
                new_branches,
                output_tys.clone(),
            );
            ctx.opt.record_map(nid, new_gamma);
            Ok(new_gamma)
        }
        Op::Theta {
            inputs,
            body,
            output_tys,
        } => {
            let new_inputs = inputs.iter().map(|i| map[i]).collect();
            let new_body = ctx.opt.emit_child_region(
                *body,
                r,
                RegionKind::ThetaBody { theta_node: 0 },
                &map,
            )?;
            let new_theta = p_theta(ctx.opt.out, r, new_inputs, new_body, output_tys.clone());
            ctx.opt.record_map(nid, new_theta);
            Ok(new_theta)
        }
        Op::Project { owner, index } => Ok(p_proj(ctx.opt.out, r, node.ty, map[owner], *index)),
        _ => Err(DangerSignal::MalformedBinary {
            detail: format!("unexpected op at inline structured node {nid}"),
        }),
    }
}

pub(super) fn collect_needed_for_subregions(
    region_outer_used: &[Vec<NodeId>],
    roots: &[RegionId],
    seeds: &[NodeId],
    old_to_eclass: &BTreeMap<NodeId, EClassId>,
) -> BTreeSet<NodeId> {
    let mut needed: BTreeSet<NodeId> = seeds
        .iter()
        .copied()
        .filter(|id| old_to_eclass.contains_key(id))
        .collect();
    for &rid in roots {
        for &op in &region_outer_used[rid] {
            if old_to_eclass.contains_key(&op) {
                needed.insert(op);
            }
        }
    }
    needed
}

fn close_guard_needed(
    args: &CurMapArgs<'_>,
    best: &[Option<ENode>],
    needed_ec: &mut BTreeSet<EClassId>,
) {
    loop {
        let prev = needed_ec.len();
        for (&op_id, &gid) in args.reg_guards {
            if let (Some(&oec), Some(&gec)) =
                (args.old_to_eclass.get(&op_id), args.old_to_eclass.get(&gid))
                && needed_ec.contains(&args.eg.find(oec))
            {
                collect_best_eclasses(args.eg, best, gec, needed_ec);
            }
        }
        for &(_, oec, gec) in args.inlined_guards {
            if needed_ec.contains(&args.eg.find(oec)) {
                collect_best_eclasses(args.eg, best, gec, needed_ec);
            }
        }
        if needed_ec.len() == prev {
            break;
        }
    }
}

pub(super) struct CurMapArgs<'a> {
    pub(super) eg: &'a EGraph,
    pub(super) old_to_eclass: &'a BTreeMap<NodeId, EClassId>,
    pub(super) schedule_order: &'a [EClassId],
    pub(super) needed: &'a BTreeSet<NodeId>,
    pub(super) reg_guards: &'a BTreeMap<NodeId, NodeId>,
    pub(super) inlined_guards: &'a [(NodeId, EClassId, EClassId)],
}

pub(super) fn build_cur_node_map(
    args: &CurMapArgs<'_>,
    eclass_to_new: &mut BTreeMap<EClassId, NodeId>,
    out: &mut Function,
    new_rid: RegionId,
) -> Result<BTreeMap<NodeId, NodeId>, DangerSignal> {
    let best = args.eg.extract_best();
    let mut needed_ec = BTreeSet::new();
    for &old_id in args.needed {
        if let Some(&ec) = args.old_to_eclass.get(&old_id) {
            collect_best_eclasses(args.eg, &best, ec, &mut needed_ec);
        }
    }
    close_guard_needed(args, &best, &mut needed_ec);
    for &ec in args.schedule_order {
        let root = args.eg.find(ec);
        if needed_ec.contains(&root) && !eclass_to_new.contains_key(&root) {
            let nid = emit_eclass(args.eg, &best, root, eclass_to_new, out, new_rid)?;
            eclass_to_new.insert(root, nid);
        }
    }
    let mut map = BTreeMap::new();
    for &old_id in args.needed {
        if let Some(&ec) = args.old_to_eclass.get(&old_id) {
            let nid = emit_eclass(
                args.eg,
                &best,
                args.eg.find(ec),
                eclass_to_new,
                out,
                new_rid,
            )?;
            map.insert(old_id, nid);
        }
    }
    Ok(map)
}

pub(super) fn collect_best_eclasses(
    eg: &EGraph,
    best: &[Option<ENode>],
    cid: EClassId,
    visited: &mut BTreeSet<EClassId>,
) {
    let root = eg.find(cid);
    if visited.insert(root)
        && let Some(Some(en)) = best.get(root)
    {
        for kid in en.children() {
            collect_best_eclasses(eg, best, kid, visited);
        }
    }
}

pub(super) fn emit_eclass(
    eg: &EGraph,
    best: &[Option<ENode>],
    cid: EClassId,
    memo: &mut BTreeMap<EClassId, NodeId>,
    out: &mut Function,
    region: RegionId,
) -> Result<NodeId, DangerSignal> {
    if let Some(bad_cid) = eg.contradiction() {
        return Err(DangerSignal::MalformedBinary {
            detail: format!("aegraph domain contradiction in eclass {bad_cid}"),
        });
    }
    let root = eg.find(cid);
    if let Some(&nid) = memo.get(&root) {
        return Ok(nid);
    }
    let en =
        best.get(root)
            .and_then(Option::as_ref)
            .ok_or_else(|| DangerSignal::MalformedBinary {
                detail: format!("aegraph missing best node for eclass {root}"),
            })?;
    let ENode::Op(inner) = en else {
        let (ENode::Outer(nid) | ENode::Anchored(nid)) = en else {
            unreachable!();
        };
        memo.insert(root, *nid);
        return Ok(*nid);
    };
    let ty = eg.classes[root]
        .as_ref()
        .ok_or_else(|| DangerSignal::MalformedBinary {
            detail: format!("missing eclass {root}"),
        })?
        .ty;
    let mut op = try_clone_op_mapped(inner, |k| emit_eclass(eg, best, k, memo, out, region))?;
    if let Op::RegionArg { region: r, .. } = &mut op {
        *r = region;
    }
    let nid = out.push_node(region, ty, op);
    memo.insert(root, nid);
    Ok(nid)
}
