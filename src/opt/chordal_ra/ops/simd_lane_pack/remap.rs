//! Subtree capture-remapping and `Gamma`-forwarding helpers for `xmm` offloading.

use crate::ir::{ElemTy, Function, NodeId, Op, RegionId, RegionKind};
use crate::opt::ir_util::remap_op_ids;

use super::{emit_vec_unpack, guard_set, is_guarded_use, is_prot, splice_nodes};

pub(super) fn can_unpack_in_regions(
    func: &Function,
    regions: &[RegionId],
    target: NodeId,
    require_any: bool,
    protected_nodes: Option<&[bool]>,
    has_host: &[bool],
) -> bool {
    let mut has_any = false;
    let mut ops = Vec::new();
    for &r in regions {
        let guards = guard_set(func, r);
        for &nid in &func.regions[r].nodes {
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            if !ops.contains(&target) {
                continue;
            }
            if is_prot(protected_nodes, nid) || is_guarded_use(func, &guards, nid, target) {
                return false;
            }
            match &func.nodes[nid].op {
                Op::Gamma {
                    pred,
                    inputs,
                    branches,
                    ..
                } if *pred != target
                    && !branches.is_empty()
                    && branches.len() <= 4
                    && branches.iter().all(|&br| !has_host[br]) =>
                {
                    for (slot, &in_id) in inputs.iter().enumerate() {
                        if in_id == target {
                            for &br in branches {
                                if let Some(&barg) = func.regions[br].arguments.get(slot)
                                    && !can_unpack_in_region(
                                        func,
                                        br,
                                        barg,
                                        protected_nodes,
                                        has_host,
                                    )
                                {
                                    return false;
                                }
                            }
                        }
                    }
                    has_any = true;
                }
                Op::Gamma { .. } | Op::Theta { .. } | Op::Broadcast { .. } | Op::Project { .. } => {
                    return false;
                }
                _ => has_any = true,
            }
        }
        if require_any && func.regions[r].results.contains(&target) {
            has_any = true;
        }
    }
    !require_any || has_any
}

pub(super) fn can_remap_capture_in_subtree(
    func: &Function,
    sub_regions: &[RegionId],
    cap: NodeId,
    protected_nodes: Option<&[bool]>,
    has_host: &[bool],
) -> bool {
    can_unpack_in_regions(func, sub_regions, cap, true, protected_nodes, has_host)
}

pub(super) fn can_unpack_in_region(
    func: &Function,
    rid: RegionId,
    target: NodeId,
    protected_nodes: Option<&[bool]>,
    has_host: &[bool],
) -> bool {
    can_unpack_in_regions(func, &[rid], target, false, protected_nodes, has_host)
}

pub(super) fn remap_capture_in_subtree(
    func: &mut Function,
    sub_regions: &[RegionId],
    cap: NodeId,
    vec_id: NodeId,
    ty: ElemTy,
    protected_nodes: Option<&[bool]>,
    has_host: &[bool],
) -> bool {
    let mut changed = false;
    let mut ops = Vec::new();
    for &r in sub_regions {
        let guards = guard_set(func, r);
        for nid in func.regions[r].nodes.clone() {
            if is_prot(protected_nodes, nid) || is_guarded_use(func, &guards, nid, cap) {
                continue;
            }
            if let Op::Gamma {
                pred,
                mut inputs,
                branches,
                output_tys,
            } = func.nodes[nid].op.clone()
            {
                if pred != cap
                    && !branches.is_empty()
                    && branches.len() <= 4
                    && branches.iter().all(|&br| !has_host[br])
                {
                    let mut slots = Vec::new();
                    for (slot, in_id) in inputs.iter_mut().enumerate() {
                        if *in_id == cap {
                            *in_id = vec_id;
                            slots.push(slot);
                        }
                    }
                    if !slots.is_empty() {
                        func.nodes[nid].op = Op::Gamma {
                            pred,
                            inputs,
                            branches: branches.clone(),
                            output_tys,
                        };
                        for slot in slots {
                            for &br in &branches {
                                if let Some(&barg) = func.regions[br].arguments.get(slot) {
                                    unpack_vec_consumers(func, br, barg, ty, protected_nodes);
                                }
                            }
                        }
                        changed = true;
                    }
                }
                continue;
            }
            if matches!(
                func.nodes[nid].op,
                Op::Theta { .. } | Op::Broadcast { .. } | Op::Project { .. }
            ) {
                continue;
            }
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            if !ops.contains(&cap) {
                continue;
            }
            let mut inserted = Vec::new();
            let dec = emit_vec_unpack(func, r, vec_id, ty, &mut inserted);
            splice_nodes(&mut func.regions[r].nodes, nid, &inserted, false);
            remap_op_ids(
                &mut func.nodes[nid].op,
                |id| if id == cap { dec } else { id },
            );
            changed = true;
        }
        for i in 0..func.regions[r].results.len() {
            if func.regions[r].results[i] == cap {
                let mut inserted = Vec::new();
                func.regions[r].results[i] = emit_vec_unpack(func, r, vec_id, ty, &mut inserted);
                changed = true;
            }
        }
    }
    changed
}

pub(super) fn unpack_vec_consumers(
    func: &mut Function,
    rid: RegionId,
    target_vec: NodeId,
    ty: ElemTy,
    protected_nodes: Option<&[bool]>,
) {
    let guards = guard_set(func, rid);
    let mut ops = Vec::new();
    for nid in func.regions[rid].nodes.clone() {
        if is_prot(protected_nodes, nid) || is_guarded_use(func, &guards, nid, target_vec) {
            continue;
        }
        match func.nodes[nid].op.clone() {
            Op::Gamma {
                pred,
                inputs,
                branches,
                ..
            } if pred != target_vec && !branches.is_empty() && branches.len() <= 4 => {
                for (slot, &in_id) in inputs.iter().enumerate() {
                    if in_id == target_vec {
                        for &br in &branches {
                            if let Some(&barg) = func.regions[br].arguments.get(slot) {
                                unpack_vec_consumers(func, br, barg, ty, protected_nodes);
                            }
                        }
                    }
                }
            }
            Op::Gamma { .. } | Op::Theta { .. } | Op::Broadcast { .. } | Op::Project { .. } => {}
            _ => {
                ops.clear();
                func.nodes[nid].op.operands(&mut ops);
                if ops.contains(&target_vec) {
                    let mut inserted = Vec::new();
                    let dec = emit_vec_unpack(func, rid, target_vec, ty, &mut inserted);
                    splice_nodes(&mut func.regions[rid].nodes, nid, &inserted, false);
                    remap_op_ids(&mut func.nodes[nid].op, |id| {
                        if id == target_vec { dec } else { id }
                    });
                }
            }
        }
    }
    if matches!(func.regions[rid].kind, RegionKind::GammaBranch { .. }) {
        for i in 0..func.regions[rid].results.len() {
            if func.regions[rid].results[i] == target_vec {
                let mut inserted = Vec::new();
                func.regions[rid].results[i] =
                    emit_vec_unpack(func, rid, target_vec, ty, &mut inserted);
            }
        }
    }
}
