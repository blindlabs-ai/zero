//! Pure-integer 2-level `Op::Gamma` length-guard flattening for `struct_soa`.
//!
//! Flattens `if len_a != len_b { return empty; } if 0 < lim { Theta }` into a
//! single 1-level guarded `Theta` (`if 0 < lim_safe { Theta }`) using pure
//! integer `Op::Min`/`Op::BitXor`/bitmask ops (zero `Op::HostEffect`, zero
//! `Op::Select`) so DBM proves `lim_safe <= len_a && lim_safe <= len_b` and
//! native AVX2 backends lower slice-pair maps without spills.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    CmpKind, DangerSignal, ElemTy, Function, NodeId, Op, RegionId, RegionKind, RewriteTrace,
};
use crate::opt::aegraph::dce_compact;
use crate::opt::fixpoint::FunctionFixpoint;
use crate::opt::ir_util::remap_op_ids;
use crate::opt::unroll::contains_nested_theta;

use super::eval_const_i64;
use super::f32_gamma_hoist_safety::region_has_side_effect_recursive_env;

const MAX_FLATTEN_NODES: usize = 16_384;

#[derive(Clone, Copy, PartialEq, Eq)]
enum EmptyVal {
    OuterNode(NodeId),
    ConstInt(i64, ElemTy),
    ConstF32(u32),
    MemInit,
}

struct LenGuardMatch {
    outer_g: NodeId,
    lhs: NodeId,
    rhs: NodeId,
    len_ty: ElemTy,
    outer_empty_br: RegionId,
    outer_cont_br: RegionId,
    inner_g: NodeId,
    inner_empty_br: RegionId,
    inner_loop_br: RegionId,
    theta_nid: NodeId,
    theta_cmp_nid: NodeId,
    theta_bound_arg: NodeId,
}

fn unwrap_cast_same_region(func: &Function, rid: RegionId, mut nid: NodeId) -> NodeId {
    for _ in 0..8 {
        if let Some(node) = func.nodes.get(nid)
            && node.region == rid
            && let Op::Cast { val, to, .. } = node.op
            && to.is_int()
            && func.nodes.get(val).is_some_and(|v| v.ty == to)
        {
            nid = val;
            continue;
        }
        return nid;
    }
    nid
}

fn match_ne_eq_pred(
    func: &Function,
    rid: RegionId,
    pred: NodeId,
) -> Option<(bool, NodeId, NodeId)> {
    let mut invert = false;
    let mut cur = pred;
    for _ in 0..4 {
        let node = func.nodes.get(cur)?;
        if node.region != rid {
            return None;
        }
        match node.op {
            Op::BitNot(inner) => {
                invert = !invert;
                cur = inner;
            }
            Op::Cmp(ck @ (CmpKind::Ne | CmpKind::Eq), a, b) => {
                let is_ne = (ck == CmpKind::Ne) ^ invert;
                let ua = unwrap_cast_same_region(func, rid, a);
                let ub = unwrap_cast_same_region(func, rid, b);
                let ty = func.nodes.get(ua)?.ty;
                if func.nodes.get(ub)?.ty != ty || !ty.is_unsigned() || ty.bits() < 32 {
                    return None;
                }
                return Some((is_ne, ua, ub));
            }
            _ => return None,
        }
    }
    None
}

fn region_contains_theta_direct(func: &Function, rid: RegionId) -> Option<NodeId> {
    let mut found = None;
    for &nid in &func.regions[rid].nodes {
        if matches!(func.nodes[nid].op, Op::Theta { .. }) {
            if found.is_some() {
                return None;
            }
            found = Some(nid);
        } else if let Op::Gamma { branches, .. } = &func.nodes[nid].op
            && branches.iter().any(|&b| contains_nested_theta(func, b, 0))
        {
            return None;
        }
    }
    found
}

fn is_pure_len_node(
    func: &Function,
    rid: RegionId,
    nid: NodeId,
    inputs: &[NodeId],
    lhs: NodeId,
    rhs: NodeId,
) -> bool {
    if let Some(Op::RegionArg { region, index }) = func.nodes.get(nid).map(|n| &n.op)
        && *region == rid
        && let Some(&inp) = inputs.get(*index)
    {
        return inp == lhs || inp == rhs;
    }
    if let Some(Op::SliceLen(b)) = func.nodes.get(nid).map(|n| &n.op) {
        return matches!(func.nodes.get(lhs).map(|n| &n.op), Some(Op::SliceLen(ba)) if ba == b)
            || matches!(func.nodes.get(rhs).map(|n| &n.op), Some(Op::SliceLen(bb)) if bb == b);
    }
    false
}

fn match_pos_len_guard(
    func: &Function,
    outer_cont_br: RegionId,
    outer_inputs: &[NodeId],
    pred: NodeId,
    loop_on_true: bool,
    lhs: NodeId,
    rhs: NodeId,
) -> bool {
    let Some(Op::Cmp(ck, a, b)) = func.nodes.get(pred).map(|n| &n.op) else {
        return false;
    };
    let (ck, a, b) = (*ck, *a, *b);
    let ca = eval_const_i64(func, a);
    let cb = eval_const_i64(func, b);
    let lim = if loop_on_true {
        match (ck, ca, cb) {
            (CmpKind::Ult | CmpKind::Ne, Some(0), _) => b,
            (CmpKind::Ugt | CmpKind::Ne, _, Some(0)) => a,
            (CmpKind::Uge, _, Some(1)) => a,
            (CmpKind::Ule, Some(1), _) => b,
            _ => return false,
        }
    } else {
        match (ck, ca, cb) {
            (CmpKind::Ule | CmpKind::Eq, _, Some(0)) => a,
            (CmpKind::Uge | CmpKind::Eq, Some(0), _) => b,
            _ => return false,
        }
    };
    let ulim = unwrap_cast_same_region(func, outer_cont_br, lim);
    is_pure_len_node(func, outer_cont_br, ulim, outer_inputs, lhs, rhs)
}

fn resolve_empty_val(
    func: &Function,
    rid: RegionId,
    inputs: &[NodeId],
    nid: NodeId,
    outer_cont_ctx: Option<(RegionId, &[NodeId])>,
) -> Option<EmptyVal> {
    let node = func.nodes.get(nid)?;
    match node.op {
        Op::RegionArg { region, index } if region == rid => {
            let inp = *inputs.get(index)?;
            if let Some((cont_br, outer_inputs)) = outer_cont_ctx {
                resolve_empty_val(func, cont_br, outer_inputs, inp, None)
            } else {
                Some(EmptyVal::OuterNode(inp))
            }
        }
        Op::ConstInt(c) => Some(EmptyVal::ConstInt(c, node.ty)),
        Op::ConstF32(b) => Some(EmptyVal::ConstF32(b)),
        Op::MemInit => Some(EmptyVal::MemInit),
        _ => None,
    }
}

struct BoundCtx<'a> {
    func: &'a Function,
    theta_body: RegionId,
    t_in: &'a [NodeId],
    inner_loop_br: RegionId,
    inner_inputs: &'a [NodeId],
    outer_cont_br: RegionId,
    outer_inputs: &'a [NodeId],
    lhs: NodeId,
    rhs: NodeId,
}

fn resolve_theta_bound_cmp(
    func: &Function,
    theta_nid: NodeId,
    inner_loop_br: RegionId,
    inner_inputs: &[NodeId],
    outer_cont_br: RegionId,
    outer_inputs: &[NodeId],
    lhs: NodeId,
    rhs: NodeId,
) -> Option<(NodeId, NodeId)> {
    let Op::Theta {
        inputs: t_in, body, ..
    } = &func.nodes[theta_nid].op
    else {
        return None;
    };
    let ctx = BoundCtx {
        func,
        theta_body: *body,
        t_in,
        inner_loop_br,
        inner_inputs,
        outer_cont_br,
        outer_inputs,
        lhs,
        rhs,
    };
    let breg = &func.regions[*body];
    let mut stack = vec![*breg.results.first()?];
    let mut seen = BTreeSet::new();
    let mut found = None;
    while let Some(nid) = stack.pop() {
        if !seen.insert(nid) || seen.len() > 32 {
            return None;
        }
        let Some(node) = func.nodes.get(nid) else {
            return None;
        };
        if node.region != *body {
            continue;
        }
        match node.op {
            Op::BitAnd(a, b) if node.ty == ElemTy::Bool => {
                stack.push(a);
                stack.push(b);
            }
            Op::Cmp(ck @ (CmpKind::Ult | CmpKind::Ugt), a, b) => {
                let cand_bound = if ck == CmpKind::Ult { b } else { a };
                if bound_resolves_to_pair(&ctx, cand_bound) {
                    if found.is_some() {
                        return None;
                    }
                    found = Some((nid, cand_bound));
                }
            }
            _ => {}
        }
    }
    found
}

fn bound_resolves_to_pair(ctx: &BoundCtx<'_>, mut nid: NodeId) -> bool {
    for _ in 0..8 {
        let Some(node) = ctx.func.nodes.get(nid) else {
            return false;
        };
        if let Op::SliceLen(b) = node.op {
            return matches!(ctx.func.nodes.get(ctx.lhs).map(|n| &n.op), Some(Op::SliceLen(ba)) if *ba == b)
                || matches!(ctx.func.nodes.get(ctx.rhs).map(|n| &n.op), Some(Op::SliceLen(bb)) if *bb == b);
        }
        if let Op::RegionArg { region, index } = node.op {
            if region == ctx.theta_body {
                if let Some(&inp) = ctx.t_in.get(index) {
                    nid = inp;
                    continue;
                }
                return false;
            }
            if region == ctx.inner_loop_br {
                if let Some(&inp) = ctx.inner_inputs.get(index) {
                    nid = inp;
                    continue;
                }
                return false;
            }
            if region == ctx.outer_cont_br {
                return ctx
                    .outer_inputs
                    .get(index)
                    .copied()
                    .is_some_and(|x| x == ctx.lhs || x == ctx.rhs);
            }
            return false;
        }
        if let Op::Cast { val, to, .. } = node.op
            && to.is_int()
        {
            nid = val;
            continue;
        }
        return nid == ctx.lhs || nid == ctx.rhs;
    }
    false
}

fn can_resolve_outer_cont_node(
    func: &Function,
    outer_cont_br: RegionId,
    nid: NodeId,
    depth: usize,
) -> bool {
    if depth >= 16 {
        return false;
    }
    let Some(node) = func.nodes.get(nid) else {
        return false;
    };
    if node.region != outer_cont_br {
        return true;
    }
    match &node.op {
        Op::RegionArg { region, .. } => *region == outer_cont_br,
        Op::ConstInt(_) | Op::ConstF32(_) | Op::MemInit | Op::SliceLen(_) => true,
        Op::Cast { val, .. } | Op::BitNot(val) | Op::Neg(val) => {
            can_resolve_outer_cont_node(func, outer_cont_br, *val, depth + 1)
        }
        Op::Cmp(_, a, b)
        | Op::Add(a, b)
        | Op::Sub(a, b)
        | Op::Mul(a, b)
        | Op::Min(a, b)
        | Op::Max(a, b)
        | Op::BitAnd(a, b)
        | Op::BitOr(a, b)
        | Op::BitXor(a, b)
        | Op::Shl(a, b)
        | Op::Shr(a, b)
        | Op::Ushr(a, b) => {
            can_resolve_outer_cont_node(func, outer_cont_br, *a, depth + 1)
                && can_resolve_outer_cont_node(func, outer_cont_br, *b, depth + 1)
        }
        _ => false,
    }
}

fn lift_outer_cont_node(
    func: &mut Function,
    dst_rid: RegionId,
    outer_cont_br: RegionId,
    outer_inputs: &[NodeId],
    nid: NodeId,
    cache: &mut BTreeMap<NodeId, NodeId>,
    inserted: &mut Vec<NodeId>,
) -> NodeId {
    if let Some(&mapped) = cache.get(&nid) {
        return mapped;
    }
    let node = func.nodes[nid].clone();
    if node.region != outer_cont_br {
        return nid;
    }
    if let Op::RegionArg { region, index } = node.op
        && region == outer_cont_br
    {
        let mapped = outer_inputs[index];
        cache.insert(nid, mapped);
        return mapped;
    }
    let mut op = node.op;
    let mut deps = Vec::new();
    op.operands(&mut deps);
    for dep in deps {
        let _ = lift_outer_cont_node(
            func,
            dst_rid,
            outer_cont_br,
            outer_inputs,
            dep,
            cache,
            inserted,
        );
    }
    remap_op_ids(&mut op, |id| cache.get(&id).copied().unwrap_or(id));
    let new_id = func.push_node(dst_rid, node.ty, op);
    inserted.push(new_id);
    cache.insert(nid, new_id);
    new_id
}

fn match_len_guard_pair(func: &Function, rid: RegionId, outer_g: NodeId) -> Option<LenGuardMatch> {
    let Op::Gamma {
        pred,
        inputs: outer_inputs,
        branches: outer_branches,
        output_tys: outer_tys,
    } = &func.nodes[outer_g].op
    else {
        return None;
    };
    if outer_branches.len() != 2 || outer_tys.is_empty() {
        return None;
    }
    let (is_ne, lhs, rhs) = match_ne_eq_pred(func, rid, *pred)?;
    let len_ty = func.nodes[lhs].ty;
    let (outer_empty_br, outer_cont_br) = if is_ne {
        (outer_branches[1], outer_branches[0])
    } else {
        (outer_branches[0], outer_branches[1])
    };
    if region_has_side_effect_recursive_env(
        func,
        outer_empty_br,
        Some((outer_empty_br, outer_inputs)),
    ) || contains_nested_theta(func, outer_empty_br, 0)
        || func.regions[outer_empty_br]
            .nodes
            .iter()
            .any(|&n| matches!(func.nodes[n].op, Op::Gamma { .. }))
    {
        return None;
    }
    let mut inner_g = None;
    for &nid in &func.regions[outer_cont_br].nodes {
        match &func.nodes[nid].op {
            Op::Gamma { .. } => {
                if inner_g.is_some() {
                    return None;
                }
                inner_g = Some(nid);
            }
            Op::Theta { .. }
            | Op::Store { .. }
            | Op::HostEffect { .. }
            | Op::Alloc { .. }
            | Op::Free { .. }
            | Op::Init { .. }
            | Op::CheckGen { .. }
            | Op::Div(..)
            | Op::Rem(..)
            | Op::SafetyAssert { .. } => return None,
            _ => {}
        }
    }
    let inner_g = inner_g?;
    let Op::Gamma {
        pred: inner_pred,
        inputs: inner_inputs,
        branches: inner_branches,
        ..
    } = &func.nodes[inner_g].op
    else {
        return None;
    };
    if inner_branches.len() != 2
        || !inner_inputs
            .iter()
            .all(|&x| can_resolve_outer_cont_node(func, outer_cont_br, x, 0))
    {
        return None;
    }
    let t0 = region_contains_theta_direct(func, inner_branches[0]);
    let t1 = region_contains_theta_direct(func, inner_branches[1]);
    let (inner_empty_br, inner_loop_br, theta_nid, loop_on_true) = match (t0, t1) {
        (None, Some(t)) => (inner_branches[0], inner_branches[1], t, true),
        (Some(t), None) => (inner_branches[1], inner_branches[0], t, false),
        _ => return None,
    };
    if region_has_side_effect_recursive_env(func, inner_empty_br, None)
        || contains_nested_theta(func, inner_empty_br, 0)
        || func.regions[inner_empty_br]
            .nodes
            .iter()
            .any(|&n| matches!(func.nodes[n].op, Op::Gamma { .. }))
    {
        return None;
    }
    if !match_pos_len_guard(
        func,
        outer_cont_br,
        outer_inputs,
        *inner_pred,
        loop_on_true,
        lhs,
        rhs,
    ) {
        return None;
    }
    for s in 0..outer_tys.len() {
        let e_out = resolve_empty_val(
            func,
            outer_empty_br,
            outer_inputs,
            func.regions[outer_empty_br].results[s],
            None,
        )?;
        let c_res = func.regions[outer_cont_br].results[s];
        let e_in = match func.nodes[c_res].op {
            Op::Project { owner, index } if owner == inner_g => resolve_empty_val(
                func,
                inner_empty_br,
                inner_inputs,
                *func.regions[inner_empty_br].results.get(index)?,
                Some((outer_cont_br, outer_inputs)),
            )?,
            Op::RegionArg { region, index } if region == outer_cont_br => {
                EmptyVal::OuterNode(*outer_inputs.get(index)?)
            }
            _ => return None,
        };
        if e_out != e_in {
            return None;
        }
    }
    let (theta_cmp_nid, theta_bound_arg) = resolve_theta_bound_cmp(
        func,
        theta_nid,
        inner_loop_br,
        inner_inputs,
        outer_cont_br,
        outer_inputs,
        lhs,
        rhs,
    )?;
    Some(LenGuardMatch {
        outer_g,
        lhs,
        rhs,
        len_ty,
        outer_empty_br,
        outer_cont_br,
        inner_g,
        inner_empty_br,
        inner_loop_br,
        theta_nid,
        theta_cmp_nid,
        theta_bound_arg,
    })
}

fn rewrite_len_guard_match(
    func: &mut Function,
    rid: RegionId,
    m: &LenGuardMatch,
    dirty: &mut Option<&mut Vec<bool>>,
) {
    let mut mark_dirty = |nid: NodeId| {
        if let Some(d) = dirty.as_deref_mut()
            && nid < d.len()
        {
            d[nid] = true;
        }
    };
    mark_dirty(m.outer_g);
    mark_dirty(m.inner_g);
    mark_dirty(m.theta_nid);
    mark_dirty(m.theta_cmp_nid);
    for &nid in &func.regions[m.outer_empty_br].nodes {
        mark_dirty(nid);
    }
    for &nid in &func.regions[m.outer_cont_br].nodes {
        mark_dirty(nid);
    }

    let mut inserted = Vec::new();
    let min_ab = func.push_node(rid, m.len_ty, Op::Min(m.lhs, m.rhs));
    let diff = func.push_node(rid, m.len_ty, Op::BitXor(m.lhs, m.rhs));
    let c0 = func.push_node(rid, m.len_ty, Op::ConstInt(0));
    let c1 = func.push_node(rid, m.len_ty, Op::ConstInt(1));
    let c_sh = func.push_node(rid, m.len_ty, Op::ConstInt(i64::from(m.len_ty.bits() - 1)));
    let neg_diff = func.push_node(rid, m.len_ty, Op::Sub(c0, diff));
    let nz = func.push_node(rid, m.len_ty, Op::BitOr(diff, neg_diff));
    let is_ne = func.push_node(rid, m.len_ty, Op::Ushr(nz, c_sh));
    let mask = func.push_node(rid, m.len_ty, Op::Sub(is_ne, c1));
    let masked = func.push_node(rid, m.len_ty, Op::BitAnd(min_ab, mask));
    let lim_safe = func.push_node(rid, m.len_ty, Op::Min(masked, min_ab));
    let new_pred = func.push_node(rid, ElemTy::Bool, Op::Cmp(CmpKind::Ult, c0, lim_safe));
    inserted.extend_from_slice(&[
        min_ab, diff, c0, c1, c_sh, neg_diff, nz, is_ne, mask, masked, lim_safe, new_pred,
    ]);

    let outer_inputs = match &func.nodes[m.outer_g].op {
        Op::Gamma { inputs, .. } => inputs.clone(),
        _ => return,
    };
    let inner_inputs = match &func.nodes[m.inner_g].op {
        Op::Gamma { inputs, .. } => inputs.clone(),
        _ => return,
    };

    let mut cache = BTreeMap::new();
    let mut new_inputs = Vec::with_capacity(inner_inputs.len() + 2);
    for inp in inner_inputs {
        new_inputs.push(lift_outer_cont_node(
            func,
            rid,
            m.outer_cont_br,
            &outer_inputs,
            inp,
            &mut cache,
            &mut inserted,
        ));
    }

    let outer_cont_results = func.regions[m.outer_cont_br].results.clone();
    let empty_old_res = func.regions[m.inner_empty_br].results.clone();
    let loop_old_res = func.regions[m.inner_loop_br].results.clone();
    let mut new_empty_res = Vec::with_capacity(outer_cont_results.len());
    let mut new_loop_res = Vec::with_capacity(outer_cont_results.len());
    for res_id in outer_cont_results {
        match func.nodes[res_id].op {
            Op::Project { owner, index } if owner == m.inner_g => {
                new_empty_res.push(empty_old_res[index]);
                new_loop_res.push(loop_old_res[index]);
            }
            Op::RegionArg { region, index } if region == m.outer_cont_br => {
                let outer_val = outer_inputs[index];
                new_inputs.push(outer_val);
                let ty = func.nodes[outer_val].ty;
                let ea = func.add_region_arg(m.inner_empty_br, ty, None);
                let la = func.add_region_arg(m.inner_loop_br, ty, None);
                new_empty_res.push(ea);
                new_loop_res.push(la);
            }
            _ => {}
        }
    }
    func.regions[m.inner_empty_br].results = new_empty_res;
    func.regions[m.inner_loop_br].results = new_loop_res;

    remap_op_ids(&mut func.nodes[m.theta_cmp_nid].op, |id| {
        if id == m.theta_bound_arg {
            lim_safe
        } else {
            id
        }
    });

    let added = inserted.len();
    let cur_len = func.regions[rid].nodes.len();
    if let Some(pos) = func.regions[rid].nodes[..(cur_len - added)]
        .iter()
        .position(|&id| id == m.outer_g)
    {
        func.regions[rid].nodes[pos..].rotate_right(added);
    }

    func.regions[m.inner_empty_br].kind = RegionKind::GammaBranch {
        gamma_node: m.outer_g,
        branch_idx: 0,
    };
    func.regions[m.inner_loop_br].kind = RegionKind::GammaBranch {
        gamma_node: m.outer_g,
        branch_idx: 1,
    };
    let outer_tys = match &func.nodes[m.outer_g].op {
        Op::Gamma { output_tys, .. } => output_tys.clone(),
        _ => return,
    };
    func.nodes[m.outer_g].op = Op::Gamma {
        pred: new_pred,
        inputs: new_inputs,
        branches: [m.inner_empty_br, m.inner_loop_br].into(),
        output_tys: outer_tys,
    };
    func.regions[m.outer_empty_br].nodes.clear();
    func.regions[m.outer_empty_br].results.clear();
    func.regions[m.outer_cont_br].nodes.clear();
    func.regions[m.outer_cont_br].results.clear();
}

/// Flattens pure-integer 2-level `Op::Gamma` slice-length guards into 1-level guarded `Theta`s.
pub fn collapse_two_level_len_guards(func: &mut Function) -> bool {
    collapse_two_level_len_guards_impl(func, None)
}

fn collapse_two_level_len_guards_impl(
    func: &mut Function,
    mut dirty: Option<&mut Vec<bool>>,
) -> bool {
    if func.nodes.len() > MAX_FLATTEN_NODES {
        return false;
    }
    let mut changed = false;
    for _ in 0..4 {
        let mut round_changed = false;
        let region_ids: Vec<RegionId> = (0..func.regions.len()).collect();
        for rid in region_ids {
            let nodes = func.regions[rid].nodes.clone();
            for nid in nodes {
                if matches!(func.nodes.get(nid).map(|n| &n.op), Some(Op::Gamma { .. }))
                    && let Some(m) = match_len_guard_pair(func, rid, nid)
                {
                    rewrite_len_guard_match(func, rid, &m, &mut dirty);
                    round_changed = true;
                    changed = true;
                    break;
                }
            }
        }
        if !round_changed {
            break;
        }
    }
    if changed && dirty.is_none() {
        let _ = dce_compact(func, &mut RewriteTrace::default());
        let _ = func.validate();
    }
    changed
}

/// Runs pure-integer 2-level length-guard flattening for `struct_soa::apply_pipeline`.
pub(crate) fn flatten_in_place_for_pipeline(
    func: &Function,
    _fix: &FunctionFixpoint,
) -> Result<Option<(Function, FunctionFixpoint, BTreeMap<NodeId, NodeId>)>, DangerSignal> {
    if func.nodes.len() > MAX_FLATTEN_NODES {
        return Ok(None);
    }
    super::run_pipeline_transform(func, |out, dirty| {
        collapse_two_level_len_guards_impl(out, Some(dirty))
    })
}
