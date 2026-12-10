//! Constant evaluation, guarded-load unwrapping, and Gamma safety helpers
//! shared by canonical monoid classification and AVX2 lowering.

use crate::ir::{CmpKind, Function, NodeId, Op, Region, RegionId, RegionKind};

use super::consts::{MAX_OUTER_GAMMA_DEPTH, MAX_UNWRAP_DEPTH};
use super::types::ThetaLoc;

/// Resolves a constant integer node (through at most one cast) in `func` without scanning.
pub fn const_i64(func: &Function, nid: NodeId) -> Option<i64> {
    let op = &func.nodes.get(nid)?.op;
    if let Op::ConstInt(c) = op {
        return Some(*c);
    }
    if let Op::Cast { val, to, .. } = op
        && let Op::ConstInt(c) = func.nodes.get(*val)?.op
    {
        return Some(to.cast_i64(c));
    }
    None
}

/// Evaluates constant integer expressions through casts, `Add`/`Sub`, `Cmp`, and `Select`.
pub fn const_eval_i64(func: &Function, nid: NodeId) -> Option<i64> {
    const_eval_rec(func, nid, 0)
}

fn const_eval_rec(func: &Function, nid: NodeId, depth: usize) -> Option<i64> {
    if depth > MAX_UNWRAP_DEPTH {
        return None;
    }
    if let Some(c) = const_i64(func, nid) {
        return Some(c);
    }
    let node = func.nodes.get(nid)?;
    match node.op {
        Op::Cast { val, to, .. } => Some(to.cast_i64(const_eval_rec(func, val, depth + 1)?)),
        Op::Add(a, b) => Some(
            const_eval_rec(func, a, depth + 1)?.wrapping_add(const_eval_rec(func, b, depth + 1)?),
        ),
        Op::Sub(a, b) => Some(
            const_eval_rec(func, a, depth + 1)?.wrapping_sub(const_eval_rec(func, b, depth + 1)?),
        ),
        Op::Cmp(kind, a, b) => {
            let va = const_eval_rec(func, a, depth + 1)?;
            let vb = const_eval_rec(func, b, depth + 1)?;
            let cond = match kind {
                CmpKind::Eq => va == vb,
                CmpKind::Ne => va != vb,
                CmpKind::Lt => va < vb,
                CmpKind::Le => va <= vb,
                CmpKind::Gt => va > vb,
                CmpKind::Ge => va >= vb,
                CmpKind::Ult => (va as u64) < (vb as u64),
                CmpKind::Ule => (va as u64) <= (vb as u64),
                CmpKind::Ugt => (va as u64) > (vb as u64),
                CmpKind::Uge => (va as u64) >= (vb as u64),
            };
            Some(i64::from(cond))
        }
        Op::Select { cond, t_val, f_val } => {
            let c = const_eval_rec(func, cond, depth + 1)?;
            let chosen = if c != 0 { t_val } else { f_val };
            const_eval_rec(func, chosen, depth + 1)
        }
        _ => None,
    }
}

/// Resolves an expression or region argument upward through invariant `ThetaBody`
/// and outer `Gamma` arguments to `root_region`.
pub fn resolve_to_root(func: &Function, loc: &ThetaLoc, mut nid: NodeId) -> Option<NodeId> {
    for _ in 0..(MAX_UNWRAP_DEPTH + MAX_OUTER_GAMMA_DEPTH + 4) {
        let node = func.nodes.get(nid)?;
        if node.region == func.root_region || matches!(node.op, Op::ConstInt(_) | Op::SliceLen(_)) {
            return Some(nid);
        }
        if let Op::Broadcast { val, lanes: 1 } = node.op {
            nid = val;
            continue;
        }
        if let Op::RegionArg { region, index } = node.op {
            if region == loc.theta_body
                && func.regions.get(region)?.results.get(index + 1).copied() == Some(nid)
            {
                nid = *loc.theta_inputs.get(index)?;
                continue;
            }
            if let RegionKind::GammaBranch { gamma_node, .. } = func.regions.get(region)?.kind
                && loc.outer_gamma_chain.iter().any(|&(g, _)| g == gamma_node)
                && let Op::Gamma { inputs, .. } = &func.nodes.get(gamma_node)?.op
            {
                nid = *inputs.get(index)?;
                continue;
            }
            return None;
        }
        return None;
    }
    None
}

/// Unwraps a `RegionArg` of an inner `GammaBranch` seated directly in `body`.
pub(super) fn unwrap_inner_gamma_arg(func: &Function, body: RegionId, nid: NodeId) -> NodeId {
    if let Some(node) = func.nodes.get(nid)
        && let Op::RegionArg { region, .. } = node.op
        && let Some(reg) = func.regions.get(region)
        && let RegionKind::GammaBranch { gamma_node, .. } = reg.kind
        && func
            .nodes
            .get(gamma_node)
            .is_some_and(|gn| gn.region == body)
    {
        return unwrap_gamma_branch_arg(func, gamma_node, region, nid);
    }
    nid
}

/// Unwraps a `RegionArg` inside a `GammaBranch` back to the corresponding `Gamma` input.
pub fn unwrap_gamma_branch_arg(
    func: &Function,
    gamma_node: NodeId,
    branch_reg: RegionId,
    mut nid: NodeId,
) -> NodeId {
    for _ in 0..MAX_UNWRAP_DEPTH {
        if let Op::RegionArg { region, index } = func.nodes[nid].op
            && region == branch_reg
            && let Op::Gamma { inputs, .. } = &func.nodes[gamma_node].op
            && let Some(&inp) = inputs.get(index)
        {
            nid = inp;
        } else {
            break;
        }
    }
    nid
}

fn unwrap_idx_inner(func: &Function, mut nid: NodeId, strip_ring: bool) -> NodeId {
    for _ in 0..MAX_UNWRAP_DEPTH {
        match func.nodes[nid].op {
            Op::BoundsCheck { idx, .. } => nid = idx,
            Op::Cast { val, to, .. } if to.is_int() => nid = val,
            Op::Rem(a, _) | Op::BitAnd(a, _) if strip_ring => nid = a,
            _ => break,
        }
    }
    nid
}

/// Unwraps bounded chains of `BoundsCheck` and integer `Cast` nodes around an index.
pub fn unwrap_idx_and_cast(func: &Function, nid: NodeId) -> NodeId {
    unwrap_idx_inner(func, nid, false)
}

/// Unwraps bounded chains of integer `Cast` and 1-lane `Broadcast` nodes.
pub fn unwrap_cast_only(func: &Function, mut nid: NodeId) -> NodeId {
    for _ in 0..MAX_UNWRAP_DEPTH {
        match func.nodes[nid].op {
            Op::Cast { val, to, .. } if to.is_int() => nid = val,
            Op::Broadcast { val, lanes: 1 } => nid = val,
            _ => break,
        }
    }
    nid
}

/// Unwraps bounded chains of `BoundsCheck`, integer `Cast`, and `Rem`/`BitAnd` ring masks.
pub fn unwrap_ring_idx(func: &Function, nid: NodeId) -> NodeId {
    unwrap_idx_inner(func, nid, true)
}

/// Unwraps a direct `Op::Load` or a 2-arm `Op::Gamma` choosing between `ConstInt` and `Op::Load`.
pub fn unwrap_guarded_load(func: &Function, nid: NodeId) -> Option<(u8, NodeId)> {
    let core = unwrap_cast_only(func, nid);
    match func.nodes.get(core)?.op {
        Op::Load { buf, idx, .. } => Some((buf, idx)),
        Op::Project { owner, index } => {
            let Op::Gamma { branches, .. } = &func.nodes.get(owner)?.op else {
                return None;
            };
            if branches.len() != 2 {
                return None;
            }
            let r0 = *func.regions[branches[0]].results.get(index)?;
            let r1 = *func.regions[branches[1]].results.get(index)?;
            match (
                &func.nodes[unwrap_cast_only(func, r0)].op,
                &func.nodes[unwrap_cast_only(func, r1)].op,
            ) {
                (Op::ConstInt(_), Op::Load { buf, idx, .. }) => {
                    let u_idx = unwrap_gamma_branch_arg(
                        func,
                        owner,
                        branches[1],
                        unwrap_idx_and_cast(func, *idx),
                    );
                    Some((*buf, u_idx))
                }
                (Op::Load { buf, idx, .. }, Op::ConstInt(_)) => {
                    let u_idx = unwrap_gamma_branch_arg(
                        func,
                        owner,
                        branches[0],
                        unwrap_idx_and_cast(func, *idx),
                    );
                    Some((*buf, u_idx))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Returns `true` iff `gamma_node` is a 2-arm post-exit guard permitting cold `HostEffect`s.
pub fn is_post_exit_cold_gamma(func: &Function, gamma_node: NodeId) -> bool {
    is_safe_gamma(func, gamma_node, true)
}

/// Returns `true` iff `gamma_node` is a 2-arm `Gamma` with safe branches.
pub fn is_safe_gamma(func: &Function, gamma_node: NodeId, allow_host_effect: bool) -> bool {
    let Op::Gamma { branches, .. } = &func.nodes[gamma_node].op else {
        return false;
    };
    branches.len() == 2
        && branches
            .iter()
            .all(|&br| is_safe_branch(func, br, 0, allow_host_effect))
}

/// Returns `true` iff `region_id` is a safe cold failure branch for an outer guard `Gamma`.
pub fn is_cold_fail_branch(func: &Function, region_id: RegionId, depth: usize) -> bool {
    is_safe_branch(func, region_id, depth, true)
}

fn is_safe_branch(
    func: &Function,
    region_id: RegionId,
    depth: usize,
    allow_host_effect: bool,
) -> bool {
    if depth >= 32 {
        return false;
    }
    for &nid in &func.regions[region_id].nodes {
        match &func.nodes[nid].op {
            Op::Theta { .. } | Op::Store { .. } | Op::Alloc { .. } | Op::Free { .. } => {
                return false;
            }
            Op::HostEffect { .. } if !allow_host_effect => return false,
            Op::Gamma { branches, .. } => {
                if !branches
                    .iter()
                    .all(|&br| is_safe_branch(func, br, depth + 1, allow_host_effect))
                {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

/// Returns `true` iff `gamma_node` is a flat 2-arm pure post-exit `Gamma`.
pub fn is_safe_post_exit_gamma(func: &Function, gamma_node: NodeId) -> bool {
    let Op::Gamma { branches, .. } = &func.nodes[gamma_node].op else {
        return false;
    };
    branches.len() == 2
        && branches.iter().all(|&br| {
            !func.regions[br].nodes.iter().any(|&nid| {
                matches!(
                    func.nodes[nid].op,
                    Op::Theta { .. }
                        | Op::Gamma { .. }
                        | Op::Store { .. }
                        | Op::HostEffect { .. }
                        | Op::Alloc { .. }
                        | Op::Free { .. }
                        | Op::CheckGen { .. }
                        | Op::SafetyAssert { .. }
                )
            })
        })
}

/// Returns `true` iff `reg` contains no loops, branches, memory ops, or host effects.
pub fn is_pure_passthrough(func: &Function, reg: &Region) -> bool {
    !reg.nodes.iter().any(|&nid| {
        matches!(
            func.nodes[nid].op,
            Op::Theta { .. }
                | Op::Gamma { .. }
                | Op::Store { .. }
                | Op::Load { .. }
                | Op::HostEffect { .. }
                | Op::Alloc { .. }
                | Op::Free { .. }
        )
    })
}
