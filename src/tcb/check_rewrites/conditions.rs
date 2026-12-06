use std::collections::BTreeMap;

use crate::ir::util::resolve_theta_const_with;
use crate::ir::{
    CmpKind, DangerSignal, Function, NodeId, Op, ReducedState, RegionId, RegionKind, SideCondition,
};

use super::fail_rewrite;

pub(super) fn check_barrett_math(
    d: i64,
    max_x: i64,
    mul_const: i64,
    shift: u8,
) -> Result<(), String> {
    if d < 3 || (d as u64).is_power_of_two() {
        return Err(format!("invalid Barrett divisor {d}"));
    }
    if max_x < 0 || mul_const <= 0 || shift > 126 {
        return Err(format!(
            "invalid Barrett parameters max_x={max_x}, mul={mul_const}, shift={shift}"
        ));
    }
    let du = d as u128;
    let mu = mul_const as u128;
    let xu = max_x as u128;
    let two_s = 1u128 << u32::from(shift);
    let md = mu
        .checked_mul(du)
        .ok_or_else(|| format!("Barrett product m * d overflow: {mu} * {du}"))?;
    if md < two_s {
        return Err(format!(
            "Barrett lower bound violated: {mu} * {du} < 2^{shift}"
        ));
    }
    if xu.checked_mul(mu).is_none() {
        return Err(format!("Barrett product overflow: {xu} * {mu} > u128::MAX"));
    }
    let err_mul = (xu / du)
        .checked_mul(md - two_s)
        .ok_or_else(|| "Barrett residual product overflow".to_owned())?;
    let rem_mul = (du - 1)
        .checked_mul(mu)
        .ok_or_else(|| "Barrett remainder bound overflow".to_owned())?;
    let err_term = err_mul
        .checked_add(rem_mul)
        .ok_or_else(|| "Barrett residual sum overflow".to_owned())?;
    if err_term >= two_s {
        return Err(format!(
            "Barrett residual bound violated: {err_term} >= 2^{shift}"
        ));
    }
    Ok(())
}

pub(super) fn check_side_condition(
    func: &Function,
    state: &ReducedState,
    region_id: RegionId,
    node: NodeId,
    cond: &SideCondition,
) -> Result<(), DangerSignal> {
    match cond {
        SideCondition::NonNeg(target) => {
            let d = state.domain(*target);
            if !d.is_nonneg() {
                return Err(fail_rewrite(
                    node,
                    format!(
                        "NonNeg side condition failed on node {target}: [{}, {}]",
                        d.lo, d.hi
                    ),
                ));
            }
        }
        SideCondition::InRange {
            node: target,
            lo,
            hi,
        } => {
            let d = state.domain(*target);
            if d.is_empty() || d.lo < *lo || d.hi > *hi {
                return Err(fail_rewrite(
                    node,
                    format!(
                        "InRange side condition failed on node {target}: [{}, {}] not in [{lo}, {hi}]",
                        d.lo, d.hi
                    ),
                ));
            }
        }
        SideCondition::Congruent {
            node: target,
            modulus,
            rem,
        } => {
            let d = state.domain(*target);
            let m = (*modulus).max(1);
            let r = rem.rem_euclid(m);
            if d.modulus % m != 0 || d.rem.rem_euclid(m) != r {
                return Err(fail_rewrite(
                    node,
                    format!("Congruent side condition failed on node {target}"),
                ));
            }
        }
        SideCondition::BarrettValid {
            divisor,
            max_x,
            mul_const,
            shift,
        } => {
            check_barrett_math(*divisor, *max_x, *mul_const, *shift)
                .map_err(|e| fail_rewrite(node, e))?;
        }
        SideCondition::MersenneValid { k, max_x } => {
            if *k < 2 || *k > 63 || *max_x < 0 || *max_x > i128::from(u64::MAX) {
                return Err(fail_rewrite(
                    node,
                    format!("invalid Mersenne parameters k={k}, max_x={max_x}"),
                ));
            }
            if *k <= 32 {
                let bound = (1u128 << (2 * u32::from(*k))) - 1;
                if (*max_x as u128) >= bound {
                    return Err(fail_rewrite(
                        node,
                        format!("Mersenne bound violated: max_x={max_x} >= 2^(2*{k})-1"),
                    ));
                }
            }
        }
        SideCondition::DbmDiffLe { lhs, rhs, bound } => match state.dbm.diff_bound(*lhs, *rhs) {
            Some(c) if c <= *bound => {}
            other => {
                return Err(fail_rewrite(
                    node,
                    format!("DbmDiffLe ({lhs} - {rhs}) = {other:?} > {bound}"),
                ));
            }
        },
        SideCondition::BranchPredConst { pred, val } => {
            let d = state.domain(*pred);
            let ok = if *val {
                !d.contains(0)
            } else {
                d.is_const() == Some(0)
            };
            if !ok {
                return Err(fail_rewrite(
                    node,
                    format!(
                        "BranchPredConst failed on {pred}: [{}, {}] != {val}",
                        d.lo, d.hi
                    ),
                ));
            }
        }
        SideCondition::NoInterveningStore {
            mem_before,
            mem_after,
            buf,
        } => {
            let reg = func
                .regions
                .get(region_id)
                .ok_or_else(|| fail_rewrite(node, "missing region for StoreForward"))?;
            let pos_a = reg.nodes.iter().position(|&n| n == *mem_before);
            let pos_b = reg.nodes.iter().position(|&n| n == *mem_after);
            let (Some(ia), Some(ib)) = (pos_a, pos_b) else {
                return Err(fail_rewrite(
                    node,
                    "NoInterveningStore tokens missing from region",
                ));
            };
            if ia > ib {
                return Err(fail_rewrite(node, "NoInterveningStore order reversed"));
            }
            for &nid in &reg.nodes[ia + 1..=ib] {
                if let Some(n) = func.nodes.get(nid) {
                    let touches = matches!(
                        n.op,
                        Op::Store { buf: b, .. }
                            | Op::Init { buf: b, .. }
                            | Op::Alloc { buf: b, .. }
                            | Op::Free { buf: b, .. }
                            if b == *buf
                    ) || matches!(n.op, Op::HostEffect { .. });
                    if touches && nid != *mem_before {
                        return Err(fail_rewrite(
                            node,
                            format!(
                                "intervening write or HostEffect barrier for buf {buf} at node {nid}"
                            ),
                        ));
                    }
                }
            }
        }
        SideCondition::ConstTripCount { trip_count } => {
            if !matches!(*trip_count, 4 | 8 | 16 | 32) {
                return Err(fail_rewrite(
                    node,
                    format!(
                        "invalid ConstTripCount {trip_count}: expected one of {{4, 8, 16, 32}}"
                    ),
                ));
            }
        }
        SideCondition::StripMineFactor {
            vec_lanes,
            trip_node,
        } => {
            if *vec_lanes < 2 || !vec_lanes.is_power_of_two() {
                return Err(fail_rewrite(
                    node,
                    format!(
                        "invalid StripMineFactor vec_lanes={vec_lanes}: must be power of two >= 2"
                    ),
                ));
            }
            if *trip_node >= func.nodes.len() {
                return Err(fail_rewrite(
                    node,
                    format!("StripMineFactor trip_node {trip_node} out of range"),
                ));
            }
            let d = state.domain(*trip_node);
            if d.is_empty() || d.lo < 0 {
                return Err(fail_rewrite(
                    node,
                    format!(
                        "StripMineFactor trip_node {trip_node} has invalid domain [{}, {}]",
                        d.lo, d.hi
                    ),
                ));
            }
        }
        SideCondition::DisjointStackSlot { slot, frame_bytes } => {
            if *frame_bytes == 0 || *frame_bytes % 16 != 0 {
                return Err(fail_rewrite(
                    node,
                    format!(
                        "DisjointStackSlot frame_bytes={frame_bytes} violates SysV 16-byte alignment"
                    ),
                ));
            }
            let end_byte = u32::from(*slot) * 8 + 8;
            if end_byte > *frame_bytes {
                return Err(fail_rewrite(
                    node,
                    format!(
                        "DisjointStackSlot slot={slot} out of bounds (end={end_byte} > frame_bytes={frame_bytes})"
                    ),
                ));
            }
            if let Some(reg) = func.regions.get(region_id)
                && matches!(reg.kind, RegionKind::ThetaBody { .. })
            {
                return Err(fail_rewrite(
                    node,
                    format!(
                        "DisjointStackSlot slot={slot} forbidden inside ThetaBody region {region_id}"
                    ),
                ));
            }
        }
        SideCondition::DisjointAliasSlices { .. } => {
            super::alias_slice::check_disjoint_slices_cond(func, region_id, node, cond)?;
        }
        SideCondition::PureCalleeSite { .. } => {}
    }
    Ok(())
}

fn unwrap_gamma_passthrough_rec(func: &Function, mut nid: NodeId, depth: usize) -> NodeId {
    let mut steps = depth;
    while steps < 16 {
        let Some(node) = func.nodes.get(nid) else {
            break;
        };
        let Op::Project { owner, index } = node.op else {
            break;
        };
        let Some(Op::Gamma {
            inputs, branches, ..
        }) = func.nodes.get(owner).map(|n| &n.op)
        else {
            break;
        };
        if branches.is_empty() {
            break;
        }
        let mut common_in_idx: Option<usize> = None;
        let mut all_passthrough = true;
        for &br in branches {
            let Some(br_reg) = func.regions.get(br) else {
                all_passthrough = false;
                break;
            };
            let Some(&br_res) = br_reg.results.get(index) else {
                all_passthrough = false;
                break;
            };
            let inner = unwrap_gamma_passthrough_rec(func, br_res, steps + 1);
            let Some(Op::RegionArg {
                region,
                index: in_idx,
            }) = func.nodes.get(inner).map(|n| &n.op)
            else {
                all_passthrough = false;
                break;
            };
            if *region != br {
                all_passthrough = false;
                break;
            }
            match common_in_idx {
                None => common_in_idx = Some(*in_idx),
                Some(prev) if prev == *in_idx => {}
                Some(_) => {
                    all_passthrough = false;
                    break;
                }
            }
        }
        if !all_passthrough {
            break;
        }
        let Some(in_idx) = common_in_idx else {
            break;
        };
        let Some(&gamma_in) = inputs.get(in_idx) else {
            break;
        };
        nid = gamma_in;
        steps += 1;
    }
    nid
}

pub(super) fn unwrap_gamma_passthrough(func: &Function, nid: NodeId) -> NodeId {
    unwrap_gamma_passthrough_rec(func, nid, 0)
}

fn resolve_const_int_rec(
    func: &Function,
    state: &ReducedState,
    nid: NodeId,
    depth: usize,
) -> Option<i128> {
    if depth >= 16 {
        return None;
    }
    let nid = unwrap_gamma_passthrough_rec(func, nid, depth);
    let node = func.nodes.get(nid)?;
    match node.op {
        Op::ConstInt(v) => Some(node.ty.cast_i128(i128::from(v))),
        Op::Cast { val, to, .. } => {
            resolve_const_int_rec(func, state, val, depth + 1).map(|v| to.cast_i128(v))
        }
        Op::RegionArg { region, index } => {
            if let Some(c) = state.domain(nid).is_const() {
                return Some(c);
            }
            if let Some(reg) = func.regions.get(region)
                && let RegionKind::GammaBranch { gamma_node, .. } = reg.kind
                && let Some(Op::Gamma { inputs, .. }) = func.nodes.get(gamma_node).map(|n| &n.op)
                && let Some(&parent_in) = inputs.get(index)
            {
                return resolve_const_int_rec(func, state, parent_in, depth + 1);
            }
            None
        }
        _ => state.domain(nid).is_const(),
    }
}

pub(super) fn resolve_const_int(
    func: &Function,
    state: &ReducedState,
    nid: NodeId,
) -> Option<i128> {
    resolve_const_int_rec(func, state, nid, 0)
}

pub(super) fn resolve_theta_const(
    func: &Function,
    state: &ReducedState,
    body: RegionId,
    inputs: &[NodeId],
    nid: NodeId,
) -> Option<i128> {
    resolve_theta_const_with(
        func,
        body,
        inputs,
        nid,
        |id| unwrap_gamma_passthrough(func, id),
        |_, id| resolve_const_int(func, state, id),
    )
}

pub(super) fn unwrap_cmp_kind(func: &Function, nid: NodeId) -> Option<CmpKind> {
    match *crate::ir::util::unwrap_cast_op(func, nid)? {
        Op::Cmp(kind, ..) => Some(kind),
        _ => None,
    }
}

pub(super) fn is_bool_expr(func: &Function, state: &ReducedState, nid: NodeId) -> bool {
    crate::ir::util::is_bool_expr_with_domain(func, nid, |_| state.domain(nid))
}

pub(super) fn check_pure_region(
    func: &Function,
    region_id: RegionId,
    owner: NodeId,
    depth: usize,
) -> Result<(), DangerSignal> {
    if depth >= 32 {
        return Err(fail_rewrite(
            owner,
            "PureGammaToSelect nested region depth exceeded",
        ));
    }
    let reg = func
        .regions
        .get(region_id)
        .ok_or_else(|| fail_rewrite(owner, format!("missing Gamma branch region {region_id}")))?;
    if !reg.proof_guards.is_empty() {
        return Err(fail_rewrite(
            owner,
            format!("PureGammaToSelect forbids proof_guards in branch {region_id}"),
        ));
    }
    for &nid in &reg.nodes {
        let node = func
            .nodes
            .get(nid)
            .ok_or_else(|| fail_rewrite(owner, format!("missing node {nid} in Gamma branch")))?;
        match &node.op {
            Op::Gamma { branches, .. } => {
                if branches.len() != 2 {
                    return Err(fail_rewrite(
                        owner,
                        format!(
                            "nested Gamma node {nid} in PureGammaToSelect must have 2 branches"
                        ),
                    ));
                }
                for &br in branches {
                    check_pure_region(func, br, owner, depth + 1)?;
                }
            }
            Op::Theta { .. }
            | Op::Store { .. }
            | Op::Alloc { .. }
            | Op::Free { .. }
            | Op::Init { .. }
            | Op::Load { .. }
            | Op::BoundsCheck { .. }
            | Op::SafetyAssert { .. }
            | Op::CheckGen { .. }
            | Op::Div(..)
            | Op::Rem(..) => {
                return Err(fail_rewrite(
                    owner,
                    format!(
                        "impure or trapping op {:?} in PureGammaToSelect branch {region_id} (node {nid})",
                        node.op
                    ),
                ));
            }
            _ => {}
        }
    }
    Ok(())
}

pub(super) fn collect_theta_body_stores(
    func: &Function,
    region_id: RegionId,
    owner: NodeId,
    stores_per_buf: &mut BTreeMap<u8, usize>,
    depth: usize,
) -> Result<(), DangerSignal> {
    if depth >= 32 {
        return Err(fail_rewrite(
            owner,
            "ConstTripThetaUnroll nested region depth exceeded",
        ));
    }
    let reg = func
        .regions
        .get(region_id)
        .ok_or_else(|| fail_rewrite(owner, format!("missing Theta body region {region_id}")))?;
    for &nid in &reg.nodes {
        let node = func
            .nodes
            .get(nid)
            .ok_or_else(|| fail_rewrite(owner, format!("missing node {nid} in Theta body")))?;
        match &node.op {
            Op::Theta { .. } => {
                return Err(fail_rewrite(
                    owner,
                    format!("ConstTripThetaUnroll forbids nested Theta node {nid}"),
                ));
            }
            Op::Store { buf, .. } => {
                *stores_per_buf.entry(*buf).or_insert(0) += 1;
            }
            Op::Gamma { branches, .. } => {
                let mut branch_max: BTreeMap<u8, usize> = BTreeMap::new();
                for &br in branches {
                    let mut br_counts = BTreeMap::new();
                    collect_theta_body_stores(func, br, owner, &mut br_counts, depth + 1)?;
                    for (b, c) in br_counts {
                        let e = branch_max.entry(b).or_insert(0);
                        *e = (*e).max(c);
                    }
                }
                for (b, c) in branch_max {
                    *stores_per_buf.entry(b).or_insert(0) += c;
                }
            }
            _ => {}
        }
    }
    Ok(())
}
