use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BufAccess, Function, NodeId, Op, PhysReg, RegionId};
use crate::monoid::{const_i64, unwrap_idx_and_cast};

use super::super::expr::const_bool_val;
use super::is_wire_passthrough;

pub(super) fn is_mem_only_node(func: &Function, nid: NodeId) -> bool {
    func.nodes.get(nid).is_some_and(|n| {
        n.ty.is_mem_token() && !matches!(n.op, Op::Gamma { .. } | Op::Theta { .. })
    })
}

fn mark_subtree_uses(
    func: &Function,
    root: NodeId,
    pos: usize,
    cached: &BTreeSet<NodeId>,
    last_use: &mut BTreeMap<NodeId, usize>,
) {
    let (mut stack, mut ops, mut seen) = (vec![root], Vec::new(), BTreeSet::new());
    while let Some(nid) = stack.pop() {
        if !seen.insert(nid) {
            continue;
        }
        last_use
            .entry(nid)
            .and_modify(|p| *p = (*p).max(pos))
            .or_insert(pos);
        if cached.contains(&nid) {
            continue;
        }
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        if nid != root && is_mem_only_node(func, nid) {
            continue;
        }
        ops.clear();
        node.op.operands(&mut ops);
        for &op_id in &ops {
            if !is_mem_only_node(func, op_id) {
                stack.push(op_id);
            }
        }
        if let Op::Gamma { branches, .. } = &node.op {
            for &br in branches {
                let breg = &func.regions[br];
                stack.extend(breg.nodes.iter().chain(&breg.results).copied());
            }
        } else if let Op::Theta { body, .. } = &node.op {
            let breg = &func.regions[*body];
            stack.extend(breg.nodes.iter().chain(&breg.results).copied());
        }
    }
}

fn mark_region_uses(
    func: &Function,
    br: RegionId,
    pos: usize,
    cached: &BTreeSet<NodeId>,
    last_use: &mut BTreeMap<NodeId, usize>,
) {
    let breg = &func.regions[br];
    for &id in breg.nodes.iter().chain(&breg.results) {
        mark_subtree_uses(func, id, pos, cached, last_use);
    }
}

fn record_cached_subtree(
    func: &Function,
    root: NodeId,
    cached: &mut BTreeSet<NodeId>,
    const_bools: &BTreeMap<NodeId, bool>,
    aliases: &BTreeMap<NodeId, NodeId>,
) {
    let (mut stack, mut ops, mut seen) = (vec![root], Vec::new(), BTreeSet::new());
    while let Some(mut nid) = stack.pop() {
        while let Some(&a) = aliases.get(&nid) {
            nid = a;
        }
        if !seen.insert(nid) || cached.contains(&nid) || is_mem_only_node(func, nid) {
            continue;
        }
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        if !matches!(node.op, Op::ConstInt(_))
            && const_bool_val(func, nid, const_bools, aliases).is_some()
        {
            cached.insert(nid);
            continue;
        }
        match &node.op {
            Op::BoundsCheck { idx, .. } => stack.push(*idx),
            Op::Gamma { .. } | Op::Theta { .. } | Op::HostEffect { .. } | Op::Store { .. } => {}
            Op::Load { buf, .. } => {
                if func.bufs.get(usize::from(*buf)).is_some_and(|b| {
                    matches!(b.access, BufAccess::ReadOnly | BufAccess::LookupTable(_))
                }) {
                    cached.insert(nid);
                    ops.clear();
                    node.op.operands(&mut ops);
                    stack.extend(ops.iter().copied());
                }
            }
            Op::Project { owner, .. } => {
                if let Op::Gamma { branches, .. } = &func.nodes[*owner].op
                    && branches.len() == 2
                    && branches.iter().all(|&b| is_wire_passthrough(func, b))
                {
                    cached.insert(nid);
                }
            }
            _ => {
                cached.insert(nid);
                ops.clear();
                node.op.operands(&mut ops);
                stack.extend(ops.iter().copied());
            }
        }
    }
}

pub(super) fn compute_last_uses(
    func: &Function,
    reg_id: RegionId,
    start_pos: usize,
    end_pos: usize,
    include_tail: bool,
    const_bools: &BTreeMap<NodeId, bool>,
    aliases: &BTreeMap<NodeId, NodeId>,
    pre_cached: &BTreeMap<NodeId, PhysReg>,
) -> BTreeMap<NodeId, usize> {
    let reg = &func.regions[reg_id];
    let mut last_use = BTreeMap::new();
    let mut cached: BTreeSet<NodeId> = pre_cached.keys().copied().collect();
    for (pos, &nid) in reg.nodes.iter().enumerate().skip(start_pos) {
        if !matches!(
            func.nodes[nid].op,
            Op::HostEffect { .. }
                | Op::Gamma { .. }
                | Op::Theta { .. }
                | Op::Load { .. }
                | Op::Store { .. }
        ) {
            continue;
        }
        if let Op::Gamma {
            pred,
            inputs,
            branches,
            ..
        } = &func.nodes[nid].op
            && branches.len() == 2
            && let Some(b) = const_bool_val(func, *pred, const_bools, aliases)
        {
            for &inp in inputs {
                mark_subtree_uses(func, inp, pos, &cached, &mut last_use);
            }
            mark_region_uses(func, branches[usize::from(b)], pos, &cached, &mut last_use);
            continue;
        }
        let mut ops = Vec::new();
        func.nodes[nid].op.operands(&mut ops);
        for op_id in ops {
            if !is_mem_only_node(func, op_id) {
                mark_subtree_uses(func, op_id, pos, &cached, &mut last_use);
            }
        }
        if let Op::Gamma { branches, .. } = &func.nodes[nid].op {
            for &br in branches {
                mark_region_uses(func, br, pos, &cached, &mut last_use);
            }
        }
        if pos < end_pos {
            match &func.nodes[nid].op {
                Op::HostEffect { args, .. } => {
                    for &a in args {
                        record_cached_subtree(func, a, &mut cached, const_bools, aliases);
                    }
                    if !func.nodes[nid].ty.is_mem_token() {
                        cached.insert(nid);
                    }
                }
                Op::Store { idx, val, .. } => {
                    let u = unwrap_idx_and_cast(func, *idx);
                    if const_i64(func, u) != Some(0) {
                        record_cached_subtree(func, u, &mut cached, const_bools, aliases);
                    }
                    record_cached_subtree(func, *val, &mut cached, const_bools, aliases);
                }
                Op::Load { .. } => {
                    cached.insert(nid);
                }
                Op::Gamma { pred, branches, .. } => {
                    if !branches.iter().all(|&b| is_wire_passthrough(func, b)) {
                        record_cached_subtree(func, *pred, &mut cached, const_bools, aliases);
                    }
                }
                Op::Theta { inputs, .. } => {
                    for &inp in inputs {
                        record_cached_subtree(func, inp, &mut cached, const_bools, aliases);
                    }
                }
                _ => {}
            }
        }
    }
    if include_tail {
        for &res_id in &reg.results {
            mark_subtree_uses(func, res_id, usize::MAX, &cached, &mut last_use);
        }
    }
    last_use
}
