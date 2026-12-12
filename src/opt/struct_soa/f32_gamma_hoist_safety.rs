//! Proven-bounds safety discharge helpers for `f32_gamma_hoist`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, ObligationKind, Op, RegionId};
use crate::opt::ir_util::remap_op_ids;

use super::f32_gamma_hoist::{
    eval_const_i64, match_scaled_iv_strict, resolve_outer_slice_len_buf, unwrap_cast_bc,
};

fn eval_const_i64_with_env(
    func: &Function,
    nid: NodeId,
    env: Option<(RegionId, &[NodeId])>,
) -> Option<i64> {
    match func.nodes.get(nid)?.op {
        Op::ConstInt(c) => Some(c),
        Op::RegionArg { region, index } if env.is_some_and(|(r, _)| r == region) => {
            let (_, inputs) = env?;
            eval_const_i64_with_env(func, *inputs.get(index)?, None)
        }
        Op::Cast { val, to, .. } if to.is_int() => {
            Some(to.cast_i64(eval_const_i64_with_env(func, val, env)?))
        }
        _ => None,
    }
}

fn eval_const_bool_with_env(
    func: &Function,
    nid: NodeId,
    env: Option<(RegionId, &[NodeId])>,
) -> Option<bool> {
    match func.nodes.get(nid)?.op {
        Op::ConstInt(c) => Some(c != 0),
        Op::Cmp(ck, a, b) => {
            let ca = eval_const_i64_with_env(func, a, env)?;
            let cb = eval_const_i64_with_env(func, b, env)?;
            Some(match ck {
                CmpKind::Eq => ca == cb,
                CmpKind::Ne => ca != cb,
                CmpKind::Lt => ca < cb,
                CmpKind::Le => ca <= cb,
                CmpKind::Gt => ca > cb,
                CmpKind::Ge => ca >= cb,
                CmpKind::Ult => (ca as u64) < (cb as u64),
                CmpKind::Ule => (ca as u64) <= (cb as u64),
                CmpKind::Ugt => (ca as u64) > (cb as u64),
                CmpKind::Uge => (ca as u64) >= (cb as u64),
            })
        }
        _ => None,
    }
}

pub(super) fn region_has_side_effect_recursive_env(
    func: &Function,
    rid: RegionId,
    env: Option<(RegionId, &[NodeId])>,
) -> bool {
    func.regions[rid]
        .nodes
        .iter()
        .any(|&nid| match &func.nodes[nid].op {
            Op::Store { .. }
            | Op::HostEffect { .. }
            | Op::Alloc { .. }
            | Op::Free { .. }
            | Op::Init { .. }
            | Op::CheckGen { .. }
            | Op::Theta { .. } => true,
            Op::SafetyAssert {
                kind: ObligationKind::DivZero,
                cond,
                ..
            } if eval_const_bool_with_env(func, *cond, env) == Some(true) => false,
            Op::SafetyAssert { .. } => true,
            Op::Gamma {
                inputs, branches, ..
            } => branches
                .iter()
                .any(|&br| region_has_side_effect_recursive_env(func, br, Some((br, inputs)))),
            _ => false,
        })
}

fn idx_within_stride_bound(func: &Function, tb_i: NodeId, idx_expr: NodeId, stride: u64) -> bool {
    let u = unwrap_cast_bc(func, idx_expr);
    if stride == 1 {
        return u == tb_i;
    }
    if match_scaled_iv_strict(func, tb_i, u) == Some(stride) {
        return true;
    }
    let (off_s, off_c) = match func.nodes[u].op {
        Op::Add(a, b) => {
            if let (Some(s), Some(c)) = (
                match_scaled_iv_strict(func, tb_i, a),
                eval_const_i64(func, b),
            ) {
                (s, c)
            } else if let (Some(s), Some(c)) = (
                match_scaled_iv_strict(func, tb_i, b),
                eval_const_i64(func, a),
            ) {
                (s, c)
            } else {
                return false;
            }
        }
        Op::BitOr(a, b) => {
            if let (Some(s), Some(c)) = (
                match_scaled_iv_strict(func, tb_i, a),
                eval_const_i64(func, b),
            ) && s.is_power_of_two()
            {
                (s, c)
            } else if let (Some(s), Some(c)) = (
                match_scaled_iv_strict(func, tb_i, b),
                eval_const_i64(func, a),
            ) && s.is_power_of_two()
            {
                (s, c)
            } else {
                return false;
            }
        }
        _ => return false,
    };
    off_s == stride && u64::try_from(off_c).is_ok_and(|c| c < stride)
}

fn cond_is_proven_by_bounds(
    func: &Function,
    body: RegionId,
    theta_inputs: &[NodeId],
    outer_parent_map: &BTreeMap<NodeId, NodeId>,
    tb_i: NodeId,
    cond: NodeId,
    proven_bounds: &[(u8, u64)],
) -> bool {
    if eval_const_i64(func, cond) == Some(1) {
        return true;
    }
    let Op::Cmp(ck, lhs, rhs) = func.nodes[cond].op else {
        return false;
    };
    let (idx_expr, len_expr) = match ck {
        CmpKind::Ult | CmpKind::Lt => (lhs, rhs),
        CmpKind::Ugt | CmpKind::Gt => (rhs, lhs),
        _ => return false,
    };
    let Some(buf) =
        resolve_outer_slice_len_buf(func, body, theta_inputs, outer_parent_map, len_expr)
    else {
        return false;
    };
    proven_bounds
        .iter()
        .any(|&(b, s)| b == buf && idx_within_stride_bound(func, tb_i, idx_expr, s))
}

fn is_mul_overflow_check_gamma(
    func: &Function,
    tb_i: NodeId,
    gamma_nid: NodeId,
    proven_bounds: &[(u8, u64)],
) -> bool {
    let Op::Gamma {
        pred,
        inputs,
        branches,
        output_tys,
    } = &func.nodes[gamma_nid].op
    else {
        return false;
    };
    if branches.len() != 2 || output_tys.len() != 2 || !output_tys[0].is_mem_token() {
        return false;
    }
    if eval_const_bool_with_env(func, *pred, None) != Some(true) {
        return false;
    }
    let has_iv_and_stride = inputs.contains(&tb_i)
        && inputs.iter().any(|&inp| {
            eval_const_i64(func, inp)
                .and_then(|c| u64::try_from(c).ok())
                .is_some_and(|s| s >= 2 && proven_bounds.iter().any(|&(_, ps)| ps == s))
        });
    if !has_iv_and_stride {
        return false;
    }
    branches
        .iter()
        .all(|&br| !region_has_side_effect_recursive_env(func, br, Some((br, inputs))))
}

fn is_proven_unsigned_overflow_guard(
    func: &Function,
    tb_i: NodeId,
    cond: NodeId,
    proven_bounds: &[(u8, u64)],
) -> bool {
    if proven_bounds.is_empty() {
        return false;
    }
    let inner = match func.nodes.get(cond).map(|n| &n.op) {
        Some(Op::Cmp(CmpKind::Eq, l, r)) if eval_const_i64(func, *r) == Some(0) => *l,
        Some(Op::Cmp(CmpKind::Eq, l, r)) if eval_const_i64(func, *l) == Some(0) => *r,
        _ => return false,
    };
    if let Some(Op::Project { owner, index: 1 }) = func.nodes.get(inner).map(|n| &n.op)
        && is_mul_overflow_check_gamma(func, tb_i, *owner, proven_bounds)
    {
        return true;
    }
    let Some(Op::Cmp(CmpKind::Ult, lhs, rhs)) = func.nodes.get(inner).map(|n| &n.op) else {
        return false;
    };
    let is_iv_plus_one = matches!(
        func.nodes.get(*lhs).map(|n| &n.op),
        Some(Op::Add(a, b))
            if (*a == tb_i && eval_const_i64(func, *b) == Some(1))
                || (*b == tb_i && eval_const_i64(func, *a) == Some(1))
    ) && *rhs == tb_i;
    if is_iv_plus_one {
        return true;
    }
    proven_bounds
        .iter()
        .any(|&(_, s)| idx_within_stride_bound(func, tb_i, *lhs, s))
}

pub(super) fn discharge_proven_theta_safety(
    func: &mut Function,
    body: RegionId,
    theta_inputs: &[NodeId],
    outer_parent_map: &BTreeMap<NodeId, NodeId>,
    tb_i: NodeId,
    proven_bounds: &[(u8, u64)],
) {
    let mut repl = BTreeMap::new();
    let mut remove_set = BTreeSet::new();
    let body_nodes = func.regions[body].nodes.clone();
    for nid in body_nodes {
        match func.nodes[nid].op {
            Op::SafetyAssert { mem, cond, kind } => {
                let safe =
                    cond_is_proven_by_bounds(
                        func,
                        body,
                        theta_inputs,
                        outer_parent_map,
                        tb_i,
                        cond,
                        proven_bounds,
                    ) || (matches!(kind, ObligationKind::IntegerOverflow { signed: false, .. })
                        && is_proven_unsigned_overflow_guard(func, tb_i, cond, proven_bounds));
                if safe {
                    repl.insert(nid, mem);
                    remove_set.insert(nid);
                }
            }
            Op::BoundsCheck { idx, len } => {
                if let Some(buf) =
                    resolve_outer_slice_len_buf(func, body, theta_inputs, outer_parent_map, len)
                    && proven_bounds
                        .iter()
                        .any(|&(b, s)| b == buf && idx_within_stride_bound(func, tb_i, idx, s))
                {
                    repl.insert(nid, idx);
                    remove_set.insert(nid);
                }
            }
            _ => {}
        }
    }
    if !remove_set.is_empty() {
        let resolve = |mut id: NodeId| -> NodeId {
            while let Some(&next) = repl.get(&id) {
                id = next;
            }
            id
        };
        for nid in 0..func.nodes.len() {
            if !remove_set.contains(&nid) {
                remap_op_ids(&mut func.nodes[nid].op, resolve);
            }
        }
        for reg in &mut func.regions {
            for res in &mut reg.results {
                *res = resolve(*res);
            }
        }
        func.regions[body]
            .nodes
            .retain(|id| !remove_set.contains(id));
    }

    let mut gamma_repl = BTreeMap::new();
    let mut gamma_remove = BTreeSet::new();
    let rem_nodes = func.regions[body].nodes.clone();
    for gnid in rem_nodes {
        if !matches!(func.nodes[gnid].op, Op::Gamma { .. })
            || !is_mul_overflow_check_gamma(func, tb_i, gnid, proven_bounds)
        {
            continue;
        }
        let Op::Gamma { inputs, .. } = &func.nodes[gnid].op else {
            continue;
        };
        let Some(&mem_in) = inputs.first() else {
            continue;
        };
        let mut proj_mem = None;
        let mut proj_bool = None;
        let mut other_proj = false;
        for &nid in &func.regions[body].nodes {
            if let Op::Project { owner, index } = func.nodes[nid].op
                && owner == gnid
            {
                match index {
                    0 => proj_mem = Some(nid),
                    1 => proj_bool = Some(nid),
                    _ => other_proj = true,
                }
            }
        }
        if other_proj {
            continue;
        }
        let bool_used = proj_bool.is_some_and(|pb| {
            func.nodes.iter().any(|n| {
                if !func.regions[body].nodes.contains(&n.id) {
                    return false;
                }
                let mut ops = Vec::new();
                n.op.operands(&mut ops);
                ops.contains(&pb)
            })
        });
        if bool_used {
            let Some(pb) = proj_bool else { continue };
            let cmp_users: Vec<NodeId> = func.regions[body]
                .nodes
                .iter()
                .copied()
                .filter(|&nid| {
                    let mut ops = Vec::new();
                    func.nodes[nid].op.operands(&mut ops);
                    ops.contains(&pb)
                })
                .collect();
            let all_dead_cmps = cmp_users.iter().all(|&cu| {
                matches!(func.nodes[cu].op, Op::Cmp(..))
                    && !func.regions[body].nodes.iter().any(|&nid| {
                        let mut ops = Vec::new();
                        func.nodes[nid].op.operands(&mut ops);
                        ops.contains(&cu)
                    })
                    && !func.regions[body].results.contains(&cu)
            });
            if !all_dead_cmps {
                continue;
            }
            for cu in cmp_users {
                gamma_remove.insert(cu);
            }
        }
        if let Some(pm) = proj_mem {
            gamma_repl.insert(pm, mem_in);
            gamma_remove.insert(pm);
        }
        if let Some(pb) = proj_bool {
            gamma_remove.insert(pb);
        }
        gamma_remove.insert(gnid);
    }
    if !gamma_remove.is_empty() {
        let resolve = |mut id: NodeId| -> NodeId {
            while let Some(&next) = gamma_repl.get(&id) {
                id = next;
            }
            id
        };
        for nid in 0..func.nodes.len() {
            if !gamma_remove.contains(&nid) {
                remap_op_ids(&mut func.nodes[nid].op, resolve);
            }
        }
        for reg in &mut func.regions {
            for res in &mut reg.results {
                *res = resolve(*res);
            }
        }
        func.regions[body]
            .nodes
            .retain(|id| !gamma_remove.contains(id));
    }
}

/// Threads a `+0 TCB` linear stride-`S` shadow induction variable (`base = 0, += S`)
/// alongside `tb_i` when all strided hoisted bounds share a single `stride = S >= 2`,
/// conjoining `(S - 1) < lim_s` onto `outer_g` and `base_next < (lim_s - (S - 1))`
/// onto `Theta`'s continuation predicate so frozen `SparseDbm` proves all `base + off`
/// loads safe natively.
pub(super) fn thread_strided_shadow_iv(
    func: &mut Function,
    outer_g: NodeId,
    outer_rid: RegionId,
    parent_rid: RegionId,
    theta_nid: NodeId,
    body: RegionId,
    tb_i: NodeId,
    proven_bounds: &[(u8, u64)],
) {
    let mut strided_bufs: Vec<u8> = Vec::new();
    let mut stride_opt: Option<u64> = None;
    for &(buf, stride) in proven_bounds {
        if stride <= 1 {
            continue;
        }
        match stride_opt {
            None => stride_opt = Some(stride),
            Some(s) if s != stride => return,
            _ => {}
        }
        if !strided_bufs.contains(&buf) {
            strided_bufs.push(buf);
        }
    }
    let Some(stride) = stride_opt.filter(|&s| s >= 2 && s <= i64::MAX as u64) else {
        return;
    };
    let lim_ty = func.nodes[tb_i].ty;
    if !matches!(lim_ty, ElemTy::U64 | ElemTy::U32) {
        return;
    }
    let Op::Gamma {
        pred: old_outer_pred,
        branches,
        ..
    } = func.nodes[outer_g].op.clone()
    else {
        return;
    };
    if branches.len() != 2 || branches[1] != parent_rid {
        return;
    }
    let old_cont = func.regions[body].results[0];
    if !matches!(func.nodes[old_cont].op, Op::Cmp(..)) {
        return;
    }
    let has_scaled = func.regions[body].nodes.iter().any(|&nid| {
        matches!(func.nodes[nid].op, Op::Mul(..) | Op::Shl(..))
            && func.nodes[nid].ty == lim_ty
            && match_scaled_iv_strict(func, tb_i, nid) == Some(stride)
    });
    if !has_scaled {
        return;
    }

    // 1. In `outer_rid` before `outer_g`: emit `lim_s = Min(SliceLen(buf)...)` and
    //    `outer_g.pred = BitAnd(old_outer_pred, Cmp(Ult, stride - 1, lim_s))`.
    let mut outer_ins = Vec::new();
    let mut lim_s_opt: Option<NodeId> = None;
    for &buf in &strided_bufs {
        let slen = func.push_node(outer_rid, lim_ty, Op::SliceLen(buf));
        outer_ins.push(slen);
        lim_s_opt = Some(match lim_s_opt {
            None => slen,
            Some(prev) => {
                let m = func.push_node(outer_rid, lim_ty, Op::Min(prev, slen));
                outer_ins.push(m);
                m
            }
        });
    }
    let Some(lim_s) = lim_s_opt else {
        return;
    };
    let sm1 = (stride - 1) as i64;
    let c_sm1 = func.push_node(outer_rid, lim_ty, Op::ConstInt(sm1));
    outer_ins.push(c_sm1);
    let guard_s = func.push_node(outer_rid, ElemTy::Bool, Op::Cmp(CmpKind::Ult, c_sm1, lim_s));
    outer_ins.push(guard_s);
    let new_outer_pred =
        func.push_node(outer_rid, ElemTy::Bool, Op::BitAnd(old_outer_pred, guard_s));
    outer_ins.push(new_outer_pred);

    let added_outer = outer_ins.len();
    let outer_len = func.regions[outer_rid].nodes.len();
    if let Some(pos) = func.regions[outer_rid].nodes[..(outer_len - added_outer)]
        .iter()
        .position(|&id| id == outer_g)
    {
        func.regions[outer_rid].nodes[pos..].rotate_right(added_outer);
    }
    if let Op::Gamma { pred, .. } = &mut func.nodes[outer_g].op {
        *pred = new_outer_pred;
    }

    // 2. In `parent_rid` before `theta_nid`: `lim_s_m = Sub(lim_s, stride - 1)` and `base_0 = 0`.
    let c_sm1_p = func.push_node(parent_rid, lim_ty, Op::ConstInt(sm1));
    let lim_s_m = func.push_node(parent_rid, lim_ty, Op::Sub(lim_s, c_sm1_p));
    let base_init = func.push_node(parent_rid, lim_ty, Op::ConstInt(0));
    let parent_len = func.regions[parent_rid].nodes.len();
    if let Some(pos) = func.regions[parent_rid].nodes[..(parent_len - 3)]
        .iter()
        .position(|&id| id == theta_nid)
    {
        func.regions[parent_rid].nodes[pos..].rotate_right(3);
    }

    // 3. Thread `tb_base` into `Theta`, replace `i * S`, and conjoin `base_next < lim_s_m`.
    let tb_base = func.add_region_arg(body, lim_ty, None);
    if let Op::Theta {
        inputs, output_tys, ..
    } = &mut func.nodes[theta_nid].op
    {
        inputs.push(base_init);
        output_tys.push(lim_ty);
    }
    let mut scaled_repl = BTreeMap::new();
    let body_snapshot = func.regions[body].nodes.clone();
    for nid in body_snapshot {
        if matches!(func.nodes[nid].op, Op::Mul(..) | Op::Shl(..))
            && func.nodes[nid].ty == lim_ty
            && match_scaled_iv_strict(func, tb_i, nid) == Some(stride)
        {
            scaled_repl.insert(nid, tb_base);
        }
    }
    if !scaled_repl.is_empty() {
        for &nid in &func.regions[body].nodes {
            if !scaled_repl.contains_key(&nid) {
                remap_op_ids(&mut func.nodes[nid].op, |id| {
                    scaled_repl.get(&id).copied().unwrap_or(id)
                });
            }
        }
        for res in &mut func.regions[body].results {
            if let Some(&r) = scaled_repl.get(res) {
                *res = r;
            }
        }
        func.regions[body]
            .nodes
            .retain(|id| !scaled_repl.contains_key(id));
    }

    let c_s = func.push_node(body, lim_ty, Op::ConstInt(stride as i64));
    let base_next = func.push_node(body, lim_ty, Op::Add(tb_base, c_s));
    func.regions[body].results.push(base_next);
    let cmp_s = func.push_node(
        body,
        ElemTy::Bool,
        Op::Cmp(CmpKind::Ult, base_next, lim_s_m),
    );
    let new_cont = func.push_node(body, ElemTy::Bool, Op::BitAnd(old_cont, cmp_s));
    func.regions[body].results[0] = new_cont;
}
