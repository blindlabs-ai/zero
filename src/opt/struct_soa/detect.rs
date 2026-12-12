//! Fail-closed detection of affine strided AoS loops over `BufDecl` buffers.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AliasZoneMap, BufAccess, CmpKind, CommuteVerdict, ElemTy, Function, NodeId, Op, RegionId,
    ValueDomain, effects_commute, node_slice_token,
};
use crate::opt::fixpoint::FunctionFixpoint;

use super::types::{
    AffineFieldAccess, AoSBufPlan, SUPPORTED_SOA_STRIDES, SoaDetectionReport, SoaRejectReason,
    SoaThetaPlan, count_value_uses,
};

fn region_scan_safety(func: &Function, rid: RegionId) -> Result<(), SoaRejectReason> {
    let mut stack = vec![rid];
    let mut visited = BTreeSet::new();
    let mut bad_cf = false;
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        for &nid in &func.regions[cur].nodes {
            match &func.nodes[nid].op {
                Op::HostEffect { .. } => return Err(SoaRejectReason::HostEffectBarrier),
                Op::Gamma { branches, .. } => {
                    bad_cf = true;
                    stack.extend(branches.iter().copied());
                }
                Op::Theta { body, .. } => {
                    bad_cf = true;
                    stack.push(*body);
                }
                Op::Alloc { .. }
                | Op::Free { .. }
                | Op::Init { .. }
                | Op::CheckGen { .. }
                | Op::SafetyAssert { .. } => {
                    bad_cf = true;
                }
                _ => {}
            }
        }
    }
    if bad_cf {
        Err(SoaRejectReason::UnsupportedControlFlow)
    } else {
        Ok(())
    }
}

pub(crate) fn eval_const_i64(func: &Function, nid: NodeId) -> Option<i64> {
    match func.nodes.get(nid)?.op {
        Op::ConstInt(c) => Some(c),
        Op::Cast { val, to, .. } if to.is_int() => {
            let inner = eval_const_i64(func, val)?;
            Some(to.cast_i64(inner))
        }
        _ => None,
    }
}

fn resolve_node_dom(
    func: &Function,
    fix: Option<&FunctionFixpoint>,
    body: RegionId,
    inputs: &[NodeId],
    nid: NodeId,
) -> ValueDomain {
    if let Some(c) = eval_const_i64(func, nid) {
        return ValueDomain::exact(i128::from(c));
    }
    if let Op::RegionArg { region, index } = func.nodes[nid].op
        && region == body
        && func.regions[body].results.get(index + 1) == Some(&nid)
        && let Some(&outer) = inputs.get(index)
    {
        return resolve_node_dom(func, fix, body, inputs, outer);
    }
    match &func.nodes[nid].op {
        Op::SliceLen(buf) => {
            if let Some(len) = func.bufs.get(usize::from(*buf)).and_then(|b| b.known_len()) {
                return ValueDomain::exact(i128::try_from(len).unwrap_or(i128::from(i64::MAX)));
            }
            if let Some(f) = fix
                && let Some(&d) = f.node_domains.get(&nid)
                && !d.is_empty()
                && d.lo >= 0
            {
                return d;
            }
            return ValueDomain::range(0, i128::from(i64::MAX));
        }
        Op::Min(a, b) => {
            let da = resolve_node_dom(func, fix, body, inputs, *a);
            let db = resolve_node_dom(func, fix, body, inputs, *b);
            if !da.is_empty() && !db.is_empty() {
                return ValueDomain::range(da.lo.min(db.lo), da.hi.min(db.hi));
            }
        }
        Op::Div(a, b) | Op::Ushr(a, b) => {
            let da = resolve_node_dom(func, fix, body, inputs, *a);
            if let Some(c) = eval_const_i64(func, *b) {
                let div = if matches!(func.nodes[nid].op, Op::Ushr(..)) {
                    if (0..63).contains(&c) {
                        1i128 << (c as u32)
                    } else {
                        0
                    }
                } else {
                    i128::from(c)
                };
                if da.lo >= 0 && div > 0 {
                    return ValueDomain::range(da.lo / div, da.hi / div);
                }
            }
        }
        Op::Cast { val, to, .. } if to.is_int() => {
            let dv = resolve_node_dom(func, fix, body, inputs, *val);
            let nat = to.natural_domain();
            if !dv.is_empty() && dv.lo >= nat.lo && dv.hi <= nat.hi {
                return dv;
            }
        }
        _ => {}
    }
    if let Some(f) = fix
        && let Some(&d) = f.node_domains.get(&nid)
        && !d.is_empty()
    {
        return d.meet(func.nodes[nid].ty.natural_domain());
    }
    func.nodes[nid].domain_hint.map_or_else(
        || func.nodes[nid].ty.natural_domain(),
        |h| h.meet(func.nodes[nid].ty.natural_domain()),
    )
}

fn match_counted_theta(
    func: &Function,
    fix: Option<&FunctionFixpoint>,
    inputs: &[NodeId],
    body: RegionId,
) -> Result<(usize, NodeId, NodeId, ValueDomain), SoaRejectReason> {
    let breg = &func.regions[body];
    if breg.results.len() != inputs.len() + 1 || breg.arguments.len() != inputs.len() {
        return Err(SoaRejectReason::NoCountedTheta);
    }
    let cont_node = breg.results[0];
    let Op::Cmp(cmp_kind, lhs, rhs) = func.nodes[cont_node].op else {
        return Err(SoaRejectReason::NoCountedTheta);
    };
    let (pos_node, raw_lim) = match cmp_kind {
        CmpKind::Lt | CmpKind::Ult => (lhs, rhs),
        CmpKind::Gt | CmpKind::Ugt => (rhs, lhs),
        _ => return Err(SoaRejectReason::NoCountedTheta),
    };

    let lim_node = match func.nodes[raw_lim].op {
        Op::RegionArg { region, index }
            if region == body && breg.results.get(index + 1) == Some(&raw_lim) =>
        {
            inputs[index]
        }
        _ if func.nodes[raw_lim].region != body => raw_lim,
        _ => return Err(SoaRejectReason::NoCountedTheta),
    };

    let mut matched_iv = None;
    for slot in 0..inputs.len() {
        let arg = breg.arguments[slot];
        let next = breg.results[slot + 1];
        if arg == lim_node || next == arg {
            continue;
        }
        let Op::Add(a, b) = func.nodes[next].op else {
            continue;
        };
        let is_step = (a == arg && eval_const_i64(func, b) == Some(1))
            || (b == arg && eval_const_i64(func, a) == Some(1));
        if is_step && (pos_node == next || pos_node == arg) {
            matched_iv = Some((slot, arg, next));
            break;
        }
    }
    let Some((iv_slot, iv_arg, _next_iv)) = matched_iv else {
        return Err(SoaRejectReason::NoCountedTheta);
    };

    let init_dom = resolve_node_dom(func, fix, body, inputs, inputs[iv_slot]);
    let lim_dom = resolve_node_dom(func, fix, body, inputs, lim_node);
    if init_dom.is_empty() || lim_dom.is_empty() || init_dom.lo < 0 || lim_dom.lo < 0 {
        return Err(SoaRejectReason::NoCountedTheta);
    }
    let k_max = init_dom.hi.max(lim_dom.hi);
    Ok((
        iv_slot,
        iv_arg,
        lim_node,
        ValueDomain::range(init_dom.lo, k_max),
    ))
}

fn unwrap_idx_wrappers(
    func: &Function,
    fix: Option<&FunctionFixpoint>,
    body: RegionId,
    inputs: &[NodeId],
    mut nid: NodeId,
) -> (NodeId, bool) {
    let mut has_bc = false;
    loop {
        let node = &func.nodes[nid];
        match node.op {
            Op::BoundsCheck { idx, .. } => {
                has_bc = true;
                nid = idx;
            }
            Op::Cast { val, to, .. } if to.is_int() && to.bytes() >= 4 => {
                let inner_dom = resolve_node_dom(func, fix, body, inputs, val);
                let nat = to.natural_domain();
                if !inner_dom.is_empty() && inner_dom.lo >= 0 && inner_dom.hi <= nat.hi {
                    nid = val;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    (nid, has_bc)
}

fn match_scaled_iv(
    func: &Function,
    fix: Option<&FunctionFixpoint>,
    body: RegionId,
    inputs: &[NodeId],
    iv_arg: NodeId,
    nid: NodeId,
) -> Option<u8> {
    let (u, _) = unwrap_idx_wrappers(func, fix, body, inputs, nid);
    let n = &func.nodes[u];
    let stride = match n.op {
        Op::Mul(a, b) => {
            if unwrap_idx_wrappers(func, fix, body, inputs, a).0 == iv_arg {
                eval_const_i64(func, b)
            } else if unwrap_idx_wrappers(func, fix, body, inputs, b).0 == iv_arg {
                eval_const_i64(func, a)
            } else {
                None
            }
        }
        Op::Shl(a, b) if unwrap_idx_wrappers(func, fix, body, inputs, a).0 == iv_arg => {
            match eval_const_i64(func, b) {
                Some(1) => Some(2),
                Some(2) => Some(4),
                Some(3) => Some(8),
                _ => None,
            }
        }
        Op::Add(a, b) => {
            let ua = unwrap_idx_wrappers(func, fix, body, inputs, a).0;
            let ub = unwrap_idx_wrappers(func, fix, body, inputs, b).0;
            if ua == iv_arg && ub == iv_arg {
                Some(2)
            } else if ua == iv_arg && match_scaled_shl1(func, fix, body, inputs, ub, iv_arg) {
                Some(3)
            } else if ub == iv_arg && match_scaled_shl1(func, fix, body, inputs, ua, iv_arg) {
                Some(3)
            } else {
                None
            }
        }
        _ => None,
    }?;
    let s_u8 = u8::try_from(stride).ok()?;
    SUPPORTED_SOA_STRIDES.contains(&s_u8).then_some(s_u8)
}

fn match_scaled_shl1(
    func: &Function,
    fix: Option<&FunctionFixpoint>,
    body: RegionId,
    inputs: &[NodeId],
    nid: NodeId,
    iv_arg: NodeId,
) -> bool {
    let u = unwrap_idx_wrappers(func, fix, body, inputs, nid).0;
    matches!(
        func.nodes[u].op,
        Op::Shl(a, b)
            if unwrap_idx_wrappers(func, fix, body, inputs, a).0 == iv_arg
                && eval_const_i64(func, b) == Some(1)
    )
}

fn match_affine_strided_idx(
    func: &Function,
    fix: Option<&FunctionFixpoint>,
    body: RegionId,
    inputs: &[NodeId],
    iv_arg: NodeId,
    k_dom: ValueDomain,
    idx_nid: NodeId,
) -> Result<(u8, u8, bool), SoaRejectReason> {
    let (u, has_bc) = unwrap_idx_wrappers(func, fix, body, inputs, idx_nid);
    if u == iv_arg {
        return Err(SoaRejectReason::NonAffineOrDynamicStride);
    }
    let idx_ty = func.nodes[u].ty;
    if !matches!(
        idx_ty,
        ElemTy::I64 | ElemTy::U64 | ElemTy::I32 | ElemTy::U32
    ) {
        return Err(SoaRejectReason::NonAffineOrDynamicStride);
    }

    let (stride, field_off) = if let Some(s) = match_scaled_iv(func, fix, body, inputs, iv_arg, u) {
        (s, 0i64)
    } else {
        match func.nodes[u].op {
            Op::Add(a, b) => {
                if let (Some(s), Some(off)) = (
                    match_scaled_iv(func, fix, body, inputs, iv_arg, a),
                    eval_const_i64(func, b),
                ) {
                    (s, off)
                } else if let (Some(s), Some(off)) = (
                    match_scaled_iv(func, fix, body, inputs, iv_arg, b),
                    eval_const_i64(func, a),
                ) {
                    (s, off)
                } else {
                    return Err(SoaRejectReason::NonAffineOrDynamicStride);
                }
            }
            Op::BitOr(a, b) => {
                if let (Some(s), Some(off)) = (
                    match_scaled_iv(func, fix, body, inputs, iv_arg, a),
                    eval_const_i64(func, b),
                ) && s.is_power_of_two()
                {
                    (s, off)
                } else if let (Some(s), Some(off)) = (
                    match_scaled_iv(func, fix, body, inputs, iv_arg, b),
                    eval_const_i64(func, a),
                ) && s.is_power_of_two()
                {
                    (s, off)
                } else {
                    return Err(SoaRejectReason::NonAffineOrDynamicStride);
                }
            }
            _ => return Err(SoaRejectReason::NonAffineOrDynamicStride),
        }
    };

    if field_off < 0 || field_off >= i64::from(stride) {
        return Err(SoaRejectReason::OutOfRangeFieldOffset);
    }
    let carrier_max = idx_ty.natural_domain().hi.min(i128::from(i64::MAX));
    let max_idx = k_dom
        .hi
        .checked_mul(i128::from(stride))
        .and_then(|v| v.checked_add(i128::from(stride - 1)));
    if max_idx.is_none_or(|m| m > carrier_max) {
        return Err(SoaRejectReason::PossibleIndexOverflow);
    }
    Ok((stride, field_off as u8, has_bc))
}

fn is_buf_bounds_safe(
    func: &Function,
    buf: u8,
    stride: u8,
    k_dom: ValueDomain,
    accesses: &[AffineFieldAccess],
) -> bool {
    if accesses.iter().all(|a| a.has_bounds_check) {
        return true;
    }
    let Some(decl) = func.bufs.get(usize::from(buf)) else {
        return false;
    };
    if let Some(len) = decl.known_len()
        && let Some(need) = k_dom.hi.checked_mul(i128::from(stride))
    {
        return need <= i128::try_from(len).unwrap_or(i128::MAX);
    }
    false
}

fn check_alias_safety(
    func: &Function,
    zones: &AliasZoneMap,
    body: RegionId,
    cand_buf: u8,
    cand_ops: &[AffineFieldAccess],
    all_mem_ops: &[NodeId],
) -> bool {
    let Some(decl) = func.bufs.get(usize::from(cand_buf)) else {
        return false;
    };
    let has_writes = cand_ops.iter().any(|a| a.is_write);
    let cand_tok = crate::ir::MemSliceToken::from_buf_decl(decl, has_writes);
    for &other_nid in all_mem_ops {
        let other_buf = match func.nodes[other_nid].op {
            Op::Load { buf, .. } | Op::Store { buf, .. } => Some(buf),
            _ => None,
        };
        if other_buf == Some(cand_buf) {
            continue;
        }
        let Some(other_tok) = node_slice_token(func, other_nid) else {
            return false;
        };
        if !effects_commute(cand_tok, other_tok) {
            return false;
        }
        for acc in cand_ops {
            if let (Some(ta), Some(tb)) = (
                zones.slice_token_of(func, acc.node),
                zones.slice_token_of(func, other_nid),
            ) && !effects_commute(ta, tb)
            {
                return false;
            }
            if matches!(
                zones.can_commute_slice_tokens(func, body, acc.node, other_nid),
                CommuteVerdict::BlockedByAliasGroup(_) | CommuteVerdict::BlockedByGuardDominance(_)
            ) {
                return false;
            }
        }
    }
    true
}

/// Detects verified affine strided AoS loops inside `func`.
#[must_use]
pub fn detect_strided_aos(func: &Function, fix: Option<&FunctionFixpoint>) -> SoaDetectionReport {
    let mut report = SoaDetectionReport::default();
    let zones = AliasZoneMap::from_function(func);
    let uses = count_value_uses(func);

    for node in &func.nodes {
        let Op::Theta { inputs, body, .. } = &node.op else {
            continue;
        };
        report.analyzed_thetas += 1;
        if let Err(reason) = region_scan_safety(func, *body) {
            report.rejected.push((node.id, reason));
            continue;
        }
        let (iv_slot, iv_arg, limit_node, k_dom) =
            match match_counted_theta(func, fix, inputs, *body) {
                Ok(v) => v,
                Err(reason) => {
                    report.rejected.push((node.id, reason));
                    continue;
                }
            };

        let mut all_mem_ops = Vec::new();
        let mut by_buf: BTreeMap<u8, Vec<NodeId>> = BTreeMap::new();
        for &nid in &func.regions[*body].nodes {
            match func.nodes[nid].op {
                Op::Load { buf, .. } | Op::Store { buf, .. } => {
                    all_mem_ops.push(nid);
                    by_buf.entry(buf).or_default().push(nid);
                }
                _ => {}
            }
        }

        let mut candidates = Vec::new();
        let mut theta_reject: Option<SoaRejectReason> = None;

        for (buf, op_nids) in by_buf {
            let Some(decl) = func.bufs.get(usize::from(buf)) else {
                continue;
            };
            if !(decl.elem_ty.is_int() || decl.elem_ty == ElemTy::F32)
                || decl.elem_ty.is_mem_token()
            {
                continue;
            }
            if op_nids.iter().all(|&nid| {
                let idx = match func.nodes[nid].op {
                    Op::Load { idx, .. } | Op::Store { idx, .. } => idx,
                    _ => return false,
                };
                unwrap_idx_wrappers(func, fix, *body, inputs, idx).0 == iv_arg
            }) {
                continue;
            }

            let mut buf_stride: Option<u8> = None;
            let mut accesses = Vec::with_capacity(op_nids.len());
            let mut buf_err: Option<SoaRejectReason> = None;

            for nid in op_nids {
                let (mem_node, idx_node, is_write, val_node) = match func.nodes[nid].op {
                    Op::Load { mem, idx, .. } => (mem, idx, false, None),
                    Op::Store { mem, idx, val, .. } => (mem, idx, true, Some(val)),
                    _ => continue,
                };
                if is_write && !matches!(decl.access, BufAccess::MutNoAlias) {
                    buf_err = Some(SoaRejectReason::AliasingGroupHazard);
                    break;
                }
                match match_affine_strided_idx(func, fix, *body, inputs, iv_arg, k_dom, idx_node) {
                    Ok((stride, field_off, has_bounds_check)) => {
                        if let Some(prev) = buf_stride
                            && prev != stride
                        {
                            buf_err = Some(SoaRejectReason::MixedBufferStride);
                            break;
                        }
                        buf_stride = Some(stride);
                        accesses.push(AffineFieldAccess {
                            node: nid,
                            buf,
                            is_write,
                            stride,
                            field_off,
                            has_bounds_check,
                            idx_node,
                            k_node: iv_arg,
                            mem_node,
                            val_node,
                        });
                    }
                    Err(reason) => {
                        buf_err = Some(reason);
                        break;
                    }
                }
            }

            if let Some(reason) = buf_err {
                theta_reject.get_or_insert(reason);
                continue;
            }
            let Some(stride) = buf_stride else {
                continue;
            };
            if !check_alias_safety(func, &zones, *body, buf, &accesses, &all_mem_ops) {
                theta_reject.get_or_insert(SoaRejectReason::AliasingGroupHazard);
                continue;
            }

            let bounds_safe_for_dce = is_buf_bounds_safe(func, buf, stride, k_dom, &accesses);
            let mut live_set = BTreeSet::new();
            let mut dead_set = BTreeSet::new();
            for acc in &accesses {
                if acc.is_write || uses.get(acc.node).copied().unwrap_or(0) > 0 {
                    live_set.insert(acc.field_off);
                } else {
                    dead_set.insert(acc.field_off);
                }
            }
            for f in &live_set {
                dead_set.remove(f);
            }

            candidates.push(AoSBufPlan {
                buf,
                stride,
                elem_ty: decl.elem_ty,
                access: decl.access,
                alias_group: decl.alias_group,
                bounds_safe_for_dce,
                live_fields: live_set.into_iter().collect(),
                dead_load_fields: dead_set.into_iter().collect(),
                accesses,
            });
        }

        if candidates.is_empty() {
            report.rejected.push((
                node.id,
                theta_reject.unwrap_or(SoaRejectReason::NoEligibleAoSBuffer),
            ));
        } else {
            report.thetas.push(SoaThetaPlan {
                theta_node: node.id,
                body_region: *body,
                parent_region: node.region,
                iv_slot,
                iv_arg,
                limit_node,
                candidates,
            });
        }
    }

    report
}
