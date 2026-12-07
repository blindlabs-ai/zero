//! Idle-`xmm` scalar pressure collapse across `Theta` loops and non-root regions.

use std::collections::BTreeSet;

use crate::ir::util::reachable_regions_from;
use crate::ir::{Function, NodeId, Op, RegClass, RegionId, RegionKind};
use crate::opt::ir_util::collect_region_outer_used_sparse;

use super::super::abi::{classify_buf_len_liveness, node_reg_class};
use super::remap::{
    can_remap_capture_in_subtree, can_unpack_in_region, can_unpack_in_regions,
    remap_capture_in_subtree, unpack_vec_consumers,
};
use super::{
    X86_MAX_GPRS, X86_SYSV_MAX_REG_ARGS, XMM_SAFE_LIMIT, count_region_vecs, emit_vec_unpack,
    guard_set, is_imm32, is_prot, is_scalar_ty, mk_bcast, offload_nodes_in_region,
    pack_scalar_quads_to_vec, splice_nodes,
};

fn has_theta_two_const_select(func: &Function) -> bool {
    func.regions.iter().any(|r| {
        matches!(r.kind, RegionKind::ThetaBody { .. })
            && r.nodes.iter().any(|&nid| {
                matches!(
                    func.nodes[nid].op,
                    Op::Select { t_val, f_val, .. }
                        if matches!(func.nodes[t_val].op, Op::ConstInt(_))
                            && matches!(func.nodes[f_val].op, Op::ConstInt(_))
                )
            })
    })
}

pub(super) fn available_gpr_budget(func: &Function) -> usize {
    let (immortal_bufs, _) = classify_buf_len_liveness(func);
    let mut reserved = func.bufs.len() + immortal_bufs.len();
    let mut abi_args = reserved;
    for &arg_id in &func.regions[func.root_region].arguments {
        if let Op::RegionArg { index, .. } = func.nodes[arg_id].op
            && func.params.get(index).and_then(|p| p.buf).is_none()
            && !func.nodes[arg_id].ty.is_mem_token()
        {
            abi_args += 1;
        }
    }
    if abi_args > X86_SYSV_MAX_REG_ARGS {
        reserved += 1;
    }
    let has_host = func.regions.iter().any(|r| {
        r.nodes
            .iter()
            .any(|&nid| matches!(func.nodes[nid].op, Op::HostEffect { .. }))
    });
    if has_host {
        reserved += 1;
    }
    if func.regions.len() > 1 || has_host {
        reserved += 1;
    }
    if has_theta_two_const_select(func) {
        reserved += 1;
    }
    X86_MAX_GPRS.saturating_sub(reserved)
}

pub(super) fn compute_host_subtrees(func: &Function) -> Vec<bool> {
    let mut has_host = vec![false; func.regions.len()];
    let mut stack = vec![func.root_region];
    let mut post = Vec::with_capacity(func.regions.len());
    while let Some(rid) = stack.pop() {
        post.push(rid);
        for &nid in &func.regions[rid].nodes {
            match &func.nodes[nid].op {
                Op::HostEffect { .. } => has_host[rid] = true,
                Op::Gamma { branches, .. } => stack.extend(branches.iter().copied()),
                Op::Theta { body, .. } => stack.push(*body),
                _ => {}
            }
        }
    }
    for &rid in post.iter().rev() {
        if !has_host[rid] {
            has_host[rid] = func.regions[rid]
                .nodes
                .iter()
                .any(|&nid| match &func.nodes[nid].op {
                    Op::Gamma { branches, .. } => branches.iter().any(|&b| has_host[b]),
                    Op::Theta { body, .. } => has_host[*body],
                    _ => false,
                });
        }
    }
    has_host
}

fn is_gpr_live(func: &Function, id: NodeId) -> bool {
    func.nodes.get(id).is_some_and(|n| {
        !n.ty.is_mem_token()
            && !matches!(n.op, Op::ConstInt(_) | Op::BufPtr(_))
            && node_reg_class(func, id) == Some(RegClass::Gpr)
    })
}

pub(super) fn estimate_live_gpr_peak(
    func: &Function,
    rid: RegionId,
    outer_used: &[Vec<NodeId>],
) -> usize {
    let reg = &func.regions[rid];
    let mut live: BTreeSet<NodeId> = reg
        .results
        .iter()
        .copied()
        .filter(|&r| is_gpr_live(func, r))
        .collect();
    if matches!(
        reg.kind,
        RegionKind::ThetaBody { .. } | RegionKind::GammaBranch { .. }
    ) {
        live.extend(
            outer_used[rid]
                .iter()
                .copied()
                .filter(|&u| is_gpr_live(func, u)),
        );
    }
    let mut peak = live.len();
    let mut ops = Vec::new();
    for &nid in reg.nodes.iter().rev() {
        live.remove(&nid);
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        match &func.nodes[nid].op {
            Op::Gamma { branches, .. } => {
                for &b in branches {
                    let b_peak = estimate_live_gpr_peak(func, b, outer_used);
                    let across = live.iter().filter(|id| !outer_used[b].contains(id)).count();
                    peak = peak.max(across + b_peak);
                    ops.extend(outer_used[b].iter().copied());
                }
            }
            Op::Theta { body, .. } => {
                let b_peak = estimate_live_gpr_peak(func, *body, outer_used);
                let across = live
                    .iter()
                    .filter(|id| !outer_used[*body].contains(id))
                    .count();
                peak = peak.max(across + b_peak);
                ops.extend(outer_used[*body].iter().copied());
            }
            _ => {}
        }
        live.extend(ops.iter().copied().filter(|&op| is_gpr_live(func, op)));
        peak = peak.max(live.len());
    }
    live.extend(
        reg.arguments
            .iter()
            .copied()
            .filter(|&a| is_gpr_live(func, a)),
    );
    peak.max(live.len())
}

pub(super) fn offload_theta(
    func: &mut Function,
    theta_nid: NodeId,
    avail_gpr: usize,
    outer_used: &[Vec<NodeId>],
    has_host: &[bool],
    protected_nodes: Option<&[bool]>,
    protected_regions: Option<&[bool]>,
) -> bool {
    let Op::Theta { body, .. } = func.nodes[theta_nid].op else {
        return false;
    };
    let parent_rid = func.nodes[theta_nid].region;
    if is_prot(protected_nodes, theta_nid) || has_host[body] {
        return false;
    }
    let mut peak = estimate_live_gpr_peak(func, body, outer_used);
    if peak <= avail_gpr {
        return false;
    }
    let sub_regions = reachable_regions_from(func, body);
    let sub_set: BTreeSet<RegionId> = sub_regions.iter().copied().collect();
    let mut vecs = sub_regions
        .iter()
        .map(|&r| count_region_vecs(func, r))
        .max()
        .unwrap_or(0);
    let mut changed = false;

    let caps: Vec<NodeId> = outer_used[body]
        .iter()
        .copied()
        .filter(|&cap| {
            let n = &func.nodes[cap];
            is_scalar_ty(n.ty)
                && !matches!(
                    n.op,
                    Op::ConstInt(_)
                        | Op::BufPtr(_)
                        | Op::SliceLen(_)
                        | Op::Broadcast { .. }
                        | Op::Shuffle { .. }
                        | Op::NarrowPack { .. }
                )
                && !is_prot(protected_nodes, cap)
                && !sub_set.contains(&n.region)
                && node_reg_class(func, cap) == Some(RegClass::Gpr)
        })
        .collect();
    for cap in caps {
        if peak <= avail_gpr || vecs >= XMM_SAFE_LIMIT {
            break;
        }
        if !can_remap_capture_in_subtree(func, &sub_regions, cap, protected_nodes, has_host) {
            continue;
        }
        let ty = func.nodes[cap].ty;
        let b_cap = mk_bcast(func, parent_rid, ty, cap);
        splice_nodes(
            &mut func.regions[parent_rid].nodes,
            theta_nid,
            &[b_cap],
            false,
        );
        if remap_capture_in_subtree(
            func,
            &sub_regions,
            cap,
            b_cap,
            ty,
            protected_nodes,
            has_host,
        ) {
            vecs += 1;
            peak = peak.saturating_sub(1);
            changed = true;
        }
    }
    if changed {
        let outer_mid = collect_region_outer_used_sparse(func, false, None);
        peak = estimate_live_gpr_peak(func, body, &outer_mid);
    }
    if peak <= avail_gpr || vecs >= XMM_SAFE_LIMIT {
        return changed;
    }

    let non_inv_gprs = func.regions[body]
        .arguments
        .iter()
        .enumerate()
        .filter(|&(slot, &arg)| {
            node_reg_class(func, arg) == Some(RegClass::Gpr)
                && func.regions[body].results.get(slot + 1) != Some(&arg)
        })
        .count();
    let has_gamma = func.regions[body]
        .nodes
        .iter()
        .any(|&nid| matches!(func.nodes[nid].op, Op::Gamma { .. }));
    if func.bufs.is_empty() && non_inv_gprs > 12 && !has_gamma {
        return changed;
    }

    let guards = guard_set(func, body);
    for slot in 0..func.regions[body].arguments.len() {
        if peak <= avail_gpr || vecs >= XMM_SAFE_LIMIT {
            break;
        }
        let arg_id = func.regions[body].arguments[slot];
        let ty = func.nodes[arg_id].ty;
        if is_prot(protected_nodes, arg_id)
            || guards.contains(&arg_id)
            || !is_scalar_ty(ty)
            || node_reg_class(func, arg_id) != Some(RegClass::Gpr)
            || !can_unpack_in_regions(func, &sub_regions, arg_id, false, protected_nodes, has_host)
        {
            continue;
        }
        let Op::Theta { inputs, .. } = &func.nodes[theta_nid].op else {
            break;
        };
        let Some(&init_id) = inputs.get(slot) else {
            continue;
        };
        if matches!(
            func.nodes[init_id].op,
            Op::BufPtr(_) | Op::SliceLen(_) | Op::Broadcast { .. }
        ) || matches!(func.nodes[init_id].op, Op::ConstInt(c) if !is_imm32(c))
        {
            continue;
        }
        let Some(&next_id) = func.regions[body].results.get(slot + 1) else {
            continue;
        };
        let projs: Vec<NodeId> = func.regions[parent_rid]
            .nodes
            .iter()
            .copied()
            .filter(|&nid| {
                matches!(
                    func.nodes[nid].op,
                    Op::Project { owner, index } if owner == theta_nid && index == slot
                )
            })
            .collect();
        if projs
            .iter()
            .any(|&p| !can_unpack_in_region(func, parent_rid, p, protected_nodes, has_host))
        {
            continue;
        }
        let b_init = mk_bcast(func, parent_rid, ty, init_id);
        splice_nodes(
            &mut func.regions[parent_rid].nodes,
            theta_nid,
            &[b_init],
            false,
        );
        if let Op::Theta { inputs, .. } = &mut func.nodes[theta_nid].op {
            inputs[slot] = b_init;
        }
        unpack_vec_consumers(func, body, arg_id, ty, protected_nodes);
        if next_id != arg_id {
            if let Op::Project {
                owner: g_nid,
                index: g_idx,
            } = func.nodes[next_id].op
                && !is_prot(protected_nodes, g_nid)
                && let Op::Gamma { branches, .. } = func.nodes[g_nid].op.clone()
                && !branches.is_empty()
                && branches.len() <= 4
                && branches
                    .iter()
                    .all(|&br| !is_prot(protected_regions, br) && !has_host[br])
            {
                for br in branches {
                    if let Some(&br_res) = func.regions[br].results.get(g_idx)
                        && node_reg_class(func, br_res) != Some(RegClass::Vec)
                    {
                        func.regions[br].results[g_idx] = mk_bcast(func, br, ty, br_res);
                    }
                }
            } else if node_reg_class(func, next_id) != Some(RegClass::Vec) {
                func.regions[body].results[slot + 1] = mk_bcast(func, body, ty, next_id);
            }
        }
        for proj_id in projs {
            unpack_vec_consumers(func, parent_rid, proj_id, ty, protected_nodes);
            for i in 0..func.regions[parent_rid].results.len() {
                if func.regions[parent_rid].results[i] == proj_id {
                    let mut inserted = Vec::new();
                    func.regions[parent_rid].results[i] =
                        emit_vec_unpack(func, parent_rid, proj_id, ty, &mut inserted);
                }
            }
        }
        vecs += 1;
        peak = peak.saturating_sub(1);
        changed = true;
    }
    changed
}

/// Collapses excess `U32|I32|U64|I64` GPR pressure into idle `xmm` registers via
/// `Broadcast -> Vec -> Cast` while respecting `<= 14` `xmm`s, `protected_*`, and `HostEffect`.
pub fn offload_high_pressure_scalars_to_vec(
    func: &mut Function,
    protected_nodes: Option<&[bool]>,
    protected_regions: Option<&[bool]>,
) -> bool {
    if func.regions.len() <= 1 && func.regions[func.root_region].nodes.len() <= X86_MAX_GPRS {
        return false;
    }
    if crate::monoid::classify_monoid_theta_raw(func, None).is_some()
        || crate::monoid::classify_vec_algebra_raw(func, None, false).is_ok()
    {
        return false;
    }
    if let Ok(rm) = super::super::alloc::allocate_registers_prevalidated(
        func,
        crate::ir::ArchProfile::X86_64Avx2,
    ) && rm.spills == 0
        && rm.hot_spills == 0
        && (!has_theta_two_const_select(func) || rm.peak_gprs < X86_MAX_GPRS)
    {
        return false;
    }
    let avail_gpr = available_gpr_budget(func);
    let has_host = compute_host_subtrees(func);
    let outer_used = collect_region_outer_used_sparse(func, false, None);
    let snapshot = func.clone();
    let mut changed = false;

    let mut thetas = Vec::new();
    for (rid, reg) in func.regions.iter().enumerate() {
        if !has_host[rid] {
            thetas.extend(
                reg.nodes
                    .iter()
                    .copied()
                    .filter(|&nid| matches!(func.nodes[nid].op, Op::Theta { .. })),
            );
        }
    }
    for theta_nid in thetas {
        if offload_theta(
            func,
            theta_nid,
            avail_gpr,
            &outer_used,
            &has_host,
            protected_nodes,
            protected_regions,
        ) {
            changed = true;
        }
    }

    let outer_after = if changed {
        collect_region_outer_used_sparse(func, false, None)
    } else {
        outer_used
    };
    for rid in 0..func.regions.len() {
        if matches!(func.regions[rid].kind, RegionKind::Root)
            || has_host.get(rid).copied().unwrap_or(false)
            || is_prot(protected_regions, rid)
            || func.regions[rid].nodes.len() <= avail_gpr
        {
            continue;
        }
        let mut enclosing_vecs = outer_after[rid]
            .iter()
            .filter(|&&id| node_reg_class(func, id) == Some(RegClass::Vec))
            .count();
        let mut cur_p = func.regions[rid].parent;
        while let Some(pr) = cur_p {
            enclosing_vecs += func.regions[pr]
                .arguments
                .iter()
                .filter(|&&id| node_reg_class(func, id) == Some(RegClass::Vec))
                .count();
            cur_p = func.regions[pr].parent;
        }
        let vec_budget = XMM_SAFE_LIMIT.saturating_sub(enclosing_vecs);
        if count_region_vecs(func, rid) >= vec_budget {
            continue;
        }
        let peak = estimate_live_gpr_peak(func, rid, &outer_after);
        if peak <= avail_gpr {
            continue;
        }
        if protected_nodes.is_none()
            && pack_scalar_quads_to_vec(func, rid, peak + (X86_MAX_GPRS - avail_gpr)).changed
        {
            changed = true;
            continue;
        }
        let cands: Vec<NodeId> = func.regions[rid]
            .nodes
            .iter()
            .copied()
            .filter(|&nid| is_scalar_ty(func.nodes[nid].ty))
            .collect();
        let need = peak - avail_gpr;
        if offload_nodes_in_region(func, rid, &cands, protected_nodes, vec_budget, need, 2) > 0 {
            changed = true;
        }
    }

    if !changed {
        return false;
    }
    if func.validate().is_err() {
        *func = snapshot;
        return false;
    }
    true
}
