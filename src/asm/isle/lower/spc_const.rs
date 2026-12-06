//! 0D constant propagation and bit-width soundness predicates for Wizard-SPC.

use std::collections::BTreeSet;

use crate::ir::{ElemTy, Function, NodeId, Op, RegionId, RegionKind, SafetyWitness};

use super::super::patterns::op_to_alu;

fn eval_alu_const(op: &Op, ty: ElemTy, a: i64, b: i64) -> Option<i64> {
    let raw = match op {
        Op::Add(..) => a.wrapping_add(b),
        Op::Sub(..) => a.wrapping_sub(b),
        Op::Mul(..) => a.wrapping_mul(b),
        Op::Div(..) | Op::Rem(..) => {
            let is_rem = matches!(op, Op::Rem(..));
            if ty.is_unsigned() {
                let mask = if ty.bits() >= 64 {
                    u64::MAX
                } else {
                    (1u64 << u32::from(ty.bits())) - 1
                };
                let (ux, uy) = ((a as u64) & mask, (b as u64) & mask);
                if uy == 0 {
                    return None;
                }
                (if is_rem { ux % uy } else { ux / uy }) as i64
            } else {
                if b == 0 || (a == i64::MIN && b == -1) {
                    return None;
                }
                if is_rem { a % b } else { a / b }
            }
        }
        Op::Shl(..) => {
            let w = i64::from(ty.bits().max(1));
            if b < 0 || b >= w {
                return None;
            }
            a.wrapping_shl(b as u32)
        }
        Op::Shr(..) => {
            let w = i64::from(ty.bits().max(1));
            if b < 0 || b >= w {
                return None;
            }
            a.wrapping_shr(b as u32)
        }
        Op::Ushr(..) => {
            let w = i64::from(ty.bits().max(1));
            if b < 0 || b >= w {
                return None;
            }
            ((a as u64).wrapping_shr(b as u32)) as i64
        }
        Op::BitAnd(..) => a & b,
        Op::BitOr(..) => a | b,
        Op::BitXor(..) => a ^ b,
        Op::Min(..) => {
            let va = ty.cast_i128(i128::from(a));
            let vb = ty.cast_i128(i128::from(b));
            va.min(vb) as i64
        }
        Op::Max(..) => {
            let va = ty.cast_i128(i128::from(a));
            let vb = ty.cast_i128(i128::from(b));
            va.max(vb) as i64
        }
        _ => return None,
    };
    Some(ty.cast_i64(raw))
}

fn eval_unary_const(op: &Op, ty: ElemTy, a: i64) -> Option<i64> {
    let raw = match op {
        Op::BitNot(..) => !a,
        Op::Neg(..) => a.wrapping_neg(),
        Op::Popcnt(..) => i64::from((a as u64).count_ones()),
        Op::Tzcnt(..) => i64::from((a as u64).trailing_zeros()),
        Op::Lzcnt(..) => i64::from((a as u64).leading_zeros()),
        Op::Abs(..) => a.wrapping_abs(),
        _ => return None,
    };
    Some(ty.cast_i64(raw))
}

fn is_scalar_int_ty(ty: ElemTy) -> bool {
    !ty.is_mem_token() && !ty.is_float() && ty != ElemTy::Ptr
}

pub(super) fn seed_safety_singletons(
    func: &Function,
    safety: Option<&SafetyWitness>,
    const_vals: &mut [Option<i64>],
    pre_order: &[RegionId],
) {
    let Some(sw) = safety else { return };
    for &rid in pre_order {
        let Some(reg_inv) = sw.regions.get(&rid) else {
            continue;
        };
        let reg = &func.regions[rid];
        let is_theta = matches!(reg.kind, RegionKind::ThetaBody { .. });
        let arg_state = if is_theta {
            reg_inv.loop_invariant.as_ref()
        } else {
            Some(&reg_inv.entry_state)
        };
        if let Some(arg_st) = arg_state
            && arg_st.reachable
        {
            for &arg_id in &reg.arguments {
                let ty = func.nodes[arg_id].ty;
                if is_scalar_int_ty(ty)
                    && let Some(dom) = arg_st.values.get(&arg_id)
                    && !dom.is_empty()
                    && dom.lo == dom.hi
                {
                    const_vals[arg_id] = Some(ty.cast_i64(dom.lo as i64));
                }
            }
        }
        let body_state = if is_theta {
            reg_inv.loop_invariant.as_ref()
        } else {
            Some(&reg_inv.exit_state)
        };
        if let Some(body_st) = body_state
            && body_st.reachable
        {
            for &nid in &reg.nodes {
                let node = &func.nodes[nid];
                if !is_scalar_int_ty(node.ty) {
                    continue;
                }
                let foldable = matches!(
                    node.op,
                    Op::ConstInt(_)
                        | Op::SliceLen(_)
                        | Op::Cast { .. }
                        | Op::Cmp(..)
                        | Op::Select { .. }
                        | Op::BitNot(_)
                        | Op::Neg(_)
                        | Op::Popcnt(_)
                        | Op::Tzcnt(_)
                        | Op::Lzcnt(_)
                        | Op::Abs(_)
                        | Op::Project { .. }
                ) || op_to_alu(&node.op).is_some();
                if foldable
                    && let Some(dom) = body_st.values.get(&nid)
                    && !dom.is_empty()
                    && dom.lo == dom.hi
                {
                    const_vals[nid] = Some(node.ty.cast_i64(dom.lo as i64));
                }
            }
        }
    }
}

fn eval_single_region_consts(
    func: &Function,
    safety: Option<&SafetyWitness>,
    region_id: RegionId,
    const_vals: &mut [Option<i64>],
    projects_by_owner: &[Vec<(usize, NodeId)>],
) {
    let region = &func.regions[region_id];
    for &nid in &region.nodes {
        let node = &func.nodes[nid];
        let ty = node.ty;
        match &node.op {
            Op::ConstInt(c) if is_scalar_int_ty(ty) => {
                if const_vals[nid].is_none() {
                    const_vals[nid] = Some(ty.cast_i64(*c));
                }
            }
            Op::SliceLen(buf) if is_scalar_int_ty(ty) => {
                if const_vals[nid].is_none()
                    && let Some(len) = func.bufs.get(usize::from(*buf)).and_then(|b| b.known_len())
                    && let Ok(v) = i64::try_from(len)
                {
                    const_vals[nid] = Some(ty.cast_i64(v));
                }
            }
            Op::Cast { val, to, .. }
                if is_scalar_int_ty(ty)
                    && is_scalar_int_ty(*to)
                    && is_scalar_int_ty(func.nodes[*val].ty) =>
            {
                if const_vals[nid].is_none()
                    && let Some(x) = const_vals[*val]
                {
                    const_vals[nid] = Some(ty.cast_i64(to.cast_i64(x)));
                }
            }
            Op::Cmp(k, a, b)
                if is_scalar_int_ty(ty)
                    && is_scalar_int_ty(func.nodes[*a].ty)
                    && is_scalar_int_ty(func.nodes[*b].ty) =>
            {
                if const_vals[nid].is_none()
                    && let (Some(x), Some(y)) = (const_vals[*a], const_vals[*b])
                {
                    const_vals[nid] = Some(ty.cast_i64(i64::from(k.eval(x, y))));
                }
            }
            Op::Select { cond, t_val, f_val } if is_scalar_int_ty(ty) => {
                if const_vals[nid].is_none() {
                    if let Some(c) = const_vals[*cond] {
                        let chosen = if c != 0 { *t_val } else { *f_val };
                        const_vals[nid] = const_vals[chosen].map(|v| ty.cast_i64(v));
                    } else if let (Some(vt), Some(vf)) = (const_vals[*t_val], const_vals[*f_val])
                        && vt == vf
                    {
                        const_vals[nid] = Some(ty.cast_i64(vt));
                    }
                }
            }
            Op::BitNot(a)
            | Op::Neg(a)
            | Op::Popcnt(a)
            | Op::Tzcnt(a)
            | Op::Lzcnt(a)
            | Op::Abs(a)
                if is_scalar_int_ty(ty) =>
            {
                if const_vals[nid].is_none()
                    && let Some(x) = const_vals[*a]
                {
                    const_vals[nid] = eval_unary_const(&node.op, ty, x);
                }
            }
            Op::Add(a, b)
            | Op::Sub(a, b)
            | Op::Mul(a, b)
            | Op::Div(a, b)
            | Op::Rem(a, b)
            | Op::Shl(a, b)
            | Op::Shr(a, b)
            | Op::Ushr(a, b)
            | Op::BitAnd(a, b)
            | Op::BitOr(a, b)
            | Op::BitXor(a, b)
            | Op::Min(a, b)
            | Op::Max(a, b)
                if is_scalar_int_ty(ty) =>
            {
                if const_vals[nid].is_none()
                    && let (Some(x), Some(y)) = (const_vals[*a], const_vals[*b])
                {
                    const_vals[nid] = eval_alu_const(&node.op, ty, x, y);
                }
            }
            Op::Gamma {
                inputs, branches, ..
            } => {
                for &br in branches {
                    for (slot, &arg_id) in func.regions[br].arguments.iter().enumerate() {
                        if const_vals[arg_id].is_none()
                            && is_scalar_int_ty(func.nodes[arg_id].ty)
                            && let Some(&in_id) = inputs.get(slot)
                        {
                            const_vals[arg_id] = const_vals[in_id];
                        }
                    }
                }
            }
            Op::Theta { inputs, body, .. } => {
                let body_reg = &func.regions[*body];
                for (slot, &barg) in body_reg.arguments.iter().enumerate() {
                    if const_vals[barg].is_none()
                        && is_scalar_int_ty(func.nodes[barg].ty)
                        && body_reg.results.get(slot + 1).copied() == Some(barg)
                        && let Some(&in_id) = inputs.get(slot)
                    {
                        const_vals[barg] = const_vals[in_id];
                    }
                }
            }
            _ => {}
        }
    }
    // Second sweep on child Gamma/Theta projections after children are visited in pre_order:
    // handled in `propagate_region_consts_with_safety` in reverse (post-order) for projections!
    let _ = (safety, projects_by_owner);
}

pub(super) fn propagate_region_consts_with_safety(
    func: &Function,
    safety: Option<&SafetyWitness>,
    pre_order: &[RegionId],
    const_vals: &mut [Option<i64>],
    projects_by_owner: &[Vec<(usize, NodeId)>],
) {
    // Iterative pre-order forward propagation, then post-order projection merge (handles 900-deep Gamma!).
    for &rid in pre_order {
        eval_single_region_consts(func, safety, rid, const_vals, projects_by_owner);
    }
    for &rid in pre_order.iter().rev() {
        for &nid in &func.regions[rid].nodes {
            match &func.nodes[nid].op {
                Op::Gamma { pred, branches, .. } => {
                    if let Some(projs) = projects_by_owner.get(nid) {
                        for &(index, proj_id) in projs {
                            let p_ty = func.nodes[proj_id].ty;
                            if !is_scalar_int_ty(p_ty) || const_vals[proj_id].is_some() {
                                continue;
                            }
                            if let Some(p) = const_vals[*pred]
                                && !branches.is_empty()
                            {
                                let bi = if p == 0 { 0 } else { 1.min(branches.len() - 1) };
                                if let Some(&res_id) = func.regions[branches[bi]].results.get(index)
                                {
                                    const_vals[proj_id] =
                                        const_vals[res_id].map(|v| p_ty.cast_i64(v));
                                }
                            } else if !branches.is_empty() {
                                let mut unanimous: Option<i64> = None;
                                let mut ok = true;
                                let mut any_reach = false;
                                for &br in branches {
                                    if let Some(sw) = safety
                                        && sw
                                            .regions
                                            .get(&br)
                                            .is_some_and(|inv| !inv.exit_state.reachable)
                                    {
                                        continue;
                                    }
                                    any_reach = true;
                                    let val = func.regions[br]
                                        .results
                                        .get(index)
                                        .and_then(|&r| const_vals[r]);
                                    match (unanimous, val) {
                                        (_, None) => {
                                            ok = false;
                                            break;
                                        }
                                        (None, Some(v)) => unanimous = Some(v),
                                        (Some(u), Some(v)) if u != v => {
                                            ok = false;
                                            break;
                                        }
                                        _ => {}
                                    }
                                }
                                if ok && any_reach {
                                    const_vals[proj_id] = unanimous.map(|v| p_ty.cast_i64(v));
                                }
                            }
                        }
                    }
                }
                Op::Theta { inputs, body, .. } => {
                    let body_reg = &func.regions[*body];
                    let mut changed = false;
                    for (slot, &barg) in body_reg.arguments.iter().enumerate() {
                        if const_vals[barg].is_none()
                            && is_scalar_int_ty(func.nodes[barg].ty)
                            && let Some(&in_id) = inputs.get(slot)
                            && let Some(c_in) = const_vals[in_id]
                            && let Some(&next_id) = body_reg.results.get(slot + 1)
                            && const_vals[next_id] == Some(c_in)
                        {
                            const_vals[barg] = Some(c_in);
                            changed = true;
                        }
                    }
                    if changed {
                        eval_single_region_consts(
                            func,
                            safety,
                            *body,
                            const_vals,
                            projects_by_owner,
                        );
                    }
                    if let Some(projs) = projects_by_owner.get(nid) {
                        for &(index, proj_id) in projs {
                            let p_ty = func.nodes[proj_id].ty;
                            if const_vals[proj_id].is_none()
                                && is_scalar_int_ty(p_ty)
                                && let Some(&next_id) = body_reg.results.get(index + 1)
                                && let Some(c) = const_vals[next_id]
                            {
                                const_vals[proj_id] = Some(p_ty.cast_i64(c));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        // Re-evaluate post-Gamma/Theta nodes in `rid` in case a `Project` folded to const.
        eval_single_region_consts(func, safety, rid, const_vals, projects_by_owner);
    }
}

/// Returns `true` when `nid` is proven to hold `0` or `1` with bits `1..63` cleared.
pub(super) fn is_proven_bool(
    func: &Function,
    const_vals: &[Option<i64>],
    nid: NodeId,
    depth: u8,
    visited: &mut BTreeSet<NodeId>,
) -> bool {
    if let Some(c) = const_vals.get(nid).copied().flatten() {
        return c == 0 || c == 1;
    }
    let node = &func.nodes[nid];
    match &node.op {
        Op::Cmp(..) => true,
        Op::Cast {
            to: ElemTy::Bool, ..
        } => true,
        Op::Cast {
            val,
            to: ElemTy::U8 | ElemTy::U16 | ElemTy::U32 | ElemTy::U64 | ElemTy::I64,
            signed: false,
        } if depth > 0 => is_proven_bool(func, const_vals, *val, depth - 1, visited),
        Op::BitAnd(a, b) | Op::BitOr(a, b) | Op::BitXor(a, b) if depth > 0 => {
            is_proven_bool(func, const_vals, *a, depth - 1, visited)
                && is_proven_bool(func, const_vals, *b, depth - 1, visited)
        }
        Op::Select { t_val, f_val, .. } if depth > 0 => {
            is_proven_bool(func, const_vals, *t_val, depth - 1, visited)
                && is_proven_bool(func, const_vals, *f_val, depth - 1, visited)
        }
        Op::RegionArg { index, .. } if depth > 0 => {
            if !visited.insert(nid) {
                return true;
            }
            let ok = match func.regions[node.region].kind {
                RegionKind::ThetaBody { theta_node } => {
                    let next_id = func.regions[node.region].results.get(*index + 1).copied();
                    let in_id = match &func.nodes[theta_node].op {
                        Op::Theta { inputs, .. } => inputs.get(*index).copied(),
                        _ => None,
                    };
                    in_id.is_some_and(|i| is_proven_bool(func, const_vals, i, depth - 1, visited))
                        && next_id.is_some_and(|nx| {
                            nx == nid || is_proven_bool(func, const_vals, nx, depth - 1, visited)
                        })
                }
                RegionKind::GammaBranch { gamma_node, .. } => match &func.nodes[gamma_node].op {
                    Op::Gamma { inputs, .. } => inputs
                        .get(*index)
                        .copied()
                        .is_some_and(|i| is_proven_bool(func, const_vals, i, depth - 1, visited)),
                    _ => false,
                },
                RegionKind::Root => false,
            };
            visited.remove(&nid);
            ok
        }
        Op::Project { owner, index } if depth > 0 => {
            if !visited.insert(nid) {
                return true;
            }
            let ok = match &func.nodes[*owner].op {
                Op::Gamma { branches, .. } => {
                    !branches.is_empty()
                        && branches.iter().all(|&br| {
                            func.regions[br]
                                .results
                                .get(*index)
                                .copied()
                                .is_some_and(|r| {
                                    is_proven_bool(func, const_vals, r, depth - 1, visited)
                                })
                        })
                }
                Op::Theta { body, .. } => func.regions[*body]
                    .arguments
                    .get(*index)
                    .copied()
                    .is_some_and(|a| is_proven_bool(func, const_vals, a, depth - 1, visited)),
                _ => false,
            };
            visited.remove(&nid);
            ok
        }
        _ => false,
    }
}

/// Returns `true` when `nid` is proven zero-extended within `max_bits` (`8` or `16`).
pub(super) fn is_proven_zero_ext_bits(
    func: &Function,
    const_vals: &[Option<i64>],
    nid: NodeId,
    max_bits: u8,
    depth: u8,
    visited: &mut BTreeSet<NodeId>,
) -> bool {
    let limit = if max_bits <= 8 { 255i64 } else { 65535i64 };
    if let Some(c) = const_vals.get(nid).copied().flatten() {
        return (0..=limit).contains(&c);
    }
    let node = &func.nodes[nid];
    match &node.op {
        Op::ConstInt(c) => {
            let v = node.ty.cast_i64(*c);
            (0..=limit).contains(&v)
        }
        Op::Load { .. } => {
            node.ty == ElemTy::U8
                || node.ty == ElemTy::Bool
                || (max_bits >= 16 && node.ty == ElemTy::U16)
        }
        Op::Cmp(..) => true,
        Op::Cast {
            to: ElemTy::Bool | ElemTy::U8,
            ..
        } => true,
        Op::Cast {
            to: ElemTy::U16, ..
        } if max_bits >= 16 => true,
        Op::Cast {
            val,
            to: ElemTy::U32 | ElemTy::U64 | ElemTy::I64 | ElemTy::I32,
            signed: false,
        } if depth > 0 => {
            is_proven_zero_ext_bits(func, const_vals, *val, max_bits, depth - 1, visited)
        }
        Op::BitAnd(a, b) if depth > 0 => {
            let in_lim = |id: NodeId| {
                const_vals
                    .get(id)
                    .copied()
                    .flatten()
                    .is_some_and(|c| (0..=limit).contains(&c))
            };
            in_lim(*a)
                || in_lim(*b)
                || (is_proven_zero_ext_bits(func, const_vals, *a, max_bits, depth - 1, visited)
                    && is_proven_zero_ext_bits(func, const_vals, *b, max_bits, depth - 1, visited))
        }
        Op::BitOr(a, b) | Op::BitXor(a, b) if depth > 0 => {
            is_proven_zero_ext_bits(func, const_vals, *a, max_bits, depth - 1, visited)
                && is_proven_zero_ext_bits(func, const_vals, *b, max_bits, depth - 1, visited)
        }
        Op::Ushr(a, b) if depth > 0 => {
            const_vals
                .get(*b)
                .copied()
                .flatten()
                .is_some_and(|s| (0..64).contains(&s))
                && is_proven_zero_ext_bits(func, const_vals, *a, max_bits, depth - 1, visited)
        }
        Op::Select { t_val, f_val, .. } if depth > 0 => {
            is_proven_zero_ext_bits(func, const_vals, *t_val, max_bits, depth - 1, visited)
                && is_proven_zero_ext_bits(func, const_vals, *f_val, max_bits, depth - 1, visited)
        }
        Op::RegionArg { index, .. } if depth > 0 => {
            if !visited.insert(nid) {
                return true;
            }
            let ok = match func.regions[node.region].kind {
                RegionKind::ThetaBody { theta_node } => {
                    let next_id = func.regions[node.region].results.get(*index + 1).copied();
                    let in_id = match &func.nodes[theta_node].op {
                        Op::Theta { inputs, .. } => inputs.get(*index).copied(),
                        _ => None,
                    };
                    in_id.is_some_and(|i| {
                        is_proven_zero_ext_bits(func, const_vals, i, max_bits, depth - 1, visited)
                    }) && next_id.is_some_and(|nx| {
                        nx == nid
                            || is_proven_zero_ext_bits(
                                func,
                                const_vals,
                                nx,
                                max_bits,
                                depth - 1,
                                visited,
                            )
                    })
                }
                RegionKind::GammaBranch { gamma_node, .. } => match &func.nodes[gamma_node].op {
                    Op::Gamma { inputs, .. } => inputs.get(*index).copied().is_some_and(|i| {
                        is_proven_zero_ext_bits(func, const_vals, i, max_bits, depth - 1, visited)
                    }),
                    _ => false,
                },
                RegionKind::Root => false,
            };
            visited.remove(&nid);
            ok
        }
        Op::Project { owner, index } if depth > 0 => {
            if !visited.insert(nid) {
                return true;
            }
            let ok = match &func.nodes[*owner].op {
                Op::Gamma { branches, .. } => {
                    !branches.is_empty()
                        && branches.iter().all(|&br| {
                            func.regions[br]
                                .results
                                .get(*index)
                                .copied()
                                .is_some_and(|r| {
                                    is_proven_zero_ext_bits(
                                        func,
                                        const_vals,
                                        r,
                                        max_bits,
                                        depth - 1,
                                        visited,
                                    )
                                })
                        })
                }
                Op::Theta { body, .. } => func.regions[*body]
                    .arguments
                    .get(*index)
                    .copied()
                    .is_some_and(|a| {
                        is_proven_zero_ext_bits(func, const_vals, a, max_bits, depth - 1, visited)
                    }),
                _ => false,
            };
            visited.remove(&nid);
            ok
        }
        _ => false,
    }
}
