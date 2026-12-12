//! Region cloning, constant folding, and inline node emission helpers for `unroll`.

use std::collections::BTreeMap;

use crate::ir::{DangerSignal, ElemTy, Function, NodeId, Op, RegionId, RegionKind};

use crate::opt::fixpoint::FunctionFixpoint;
use crate::opt::ir_util::{region_node_domain, remap_op_ids};

fn clone_region_body(
    out: &mut Function,
    src_region: RegionId,
    dst_region: RegionId,
    mut local_map: BTreeMap<NodeId, NodeId>,
    outer_map: &dyn Fn(NodeId) -> NodeId,
    new_nodes: &mut Vec<NodeId>,
) -> Result<Vec<NodeId>, DangerSignal> {
    let reg = out.regions[src_region].clone();
    for &nid in &reg.nodes {
        let node = out.nodes[nid].clone();
        let map_op = |id: NodeId| local_map.get(&id).copied().unwrap_or_else(|| outer_map(id));
        let new_id = clone_op_folded(out, dst_region, &node, &map_op, new_nodes)?;
        local_map.insert(nid, new_id);
    }
    let map_ref = |id: NodeId| local_map.get(&id).copied().unwrap_or_else(|| outer_map(id));
    for (&op_id, &guard_id) in &reg.proof_guards {
        let new_op = map_ref(op_id);
        let new_guard = map_ref(guard_id);
        if out.guard_dominates(dst_region, new_guard, new_op) {
            out.bind_proof_guard(dst_region, new_op, new_guard);
        }
    }
    Ok(reg.results.iter().map(|&r| map_ref(r)).collect())
}

pub(super) fn clone_region_into_parent(
    out: &mut Function,
    src_region: RegionId,
    dst_region: RegionId,
    inputs: &[NodeId],
    new_nodes: &mut Vec<NodeId>,
) -> Result<Vec<NodeId>, DangerSignal> {
    let mut local_map: BTreeMap<NodeId, NodeId> = BTreeMap::new();
    for (idx, &arg_id) in out.regions[src_region].arguments.iter().enumerate() {
        if let Some(&inp) = inputs.get(idx) {
            local_map.insert(arg_id, inp);
        }
    }
    clone_region_body(out, src_region, dst_region, local_map, &|id| id, new_nodes)
}

pub(crate) fn clone_subtree_region(
    out: &mut Function,
    src_region: RegionId,
    new_parent: RegionId,
    kind: RegionKind,
    outer_map: &dyn Fn(NodeId) -> NodeId,
) -> Result<RegionId, DangerSignal> {
    let old_args = out.regions[src_region].arguments.clone();
    let cap = out.regions[src_region].nodes.len();
    let new_reg = out.new_region(new_parent, kind);
    let mut local_map: BTreeMap<NodeId, NodeId> = BTreeMap::new();
    for old_arg in old_args {
        let an = &out.nodes[old_arg];
        let new_arg = out.add_region_arg(new_reg, an.ty, an.domain_hint);
        local_map.insert(old_arg, new_arg);
    }
    let mut reg_nodes = Vec::with_capacity(cap);
    let new_res = clone_region_body(
        out,
        src_region,
        new_reg,
        local_map,
        outer_map,
        &mut reg_nodes,
    )?;
    out.regions[new_reg].nodes = reg_nodes;
    out.set_results(new_reg, new_res);
    Ok(new_reg)
}

pub(crate) fn clone_op_folded(
    out: &mut Function,
    dst_region: RegionId,
    node: &crate::ir::Node,
    map_op: &dyn Fn(NodeId) -> NodeId,
    new_nodes: &mut Vec<NodeId>,
) -> Result<NodeId, DangerSignal> {
    let mut op = node.op.clone();
    remap_op_ids(&mut op, map_op);
    match &op {
        Op::Gamma {
            pred,
            inputs,
            branches,
            output_tys,
        } => {
            let mut new_branches = Vec::with_capacity(branches.len());
            for (b_idx, &br) in branches.iter().enumerate() {
                new_branches.push(clone_subtree_region(
                    out,
                    br,
                    dst_region,
                    RegionKind::GammaBranch {
                        gamma_node: 0,
                        branch_idx: b_idx,
                    },
                    map_op,
                )?);
            }
            let gamma_op = Op::Gamma {
                pred: *pred,
                inputs: inputs.clone(),
                branches: new_branches,
                output_tys: output_tys.clone(),
            };
            return Ok(push_inline_node_checked(
                out,
                dst_region,
                node.ty,
                gamma_op,
                node.checked_overflow,
                new_nodes,
            ));
        }
        Op::Theta {
            inputs,
            body,
            output_tys,
        } => {
            let new_body = clone_subtree_region(
                out,
                *body,
                dst_region,
                RegionKind::ThetaBody { theta_node: 0 },
                map_op,
            )?;
            let theta_op = Op::Theta {
                inputs: inputs.clone(),
                body: new_body,
                output_tys: output_tys.clone(),
            };
            return Ok(push_inline_node_checked(
                out,
                dst_region,
                node.ty,
                theta_op,
                node.checked_overflow,
                new_nodes,
            ));
        }
        _ => {}
    }

    if !node.ty.is_float()
        && !node.checked_overflow
        && let Some(folded) = try_fold_mapped_op(out, node.ty, &op)
    {
        return Ok(push_inline_node(
            out,
            dst_region,
            node.ty,
            Op::ConstInt(folded),
            new_nodes,
        ));
    }
    Ok(push_inline_node_checked(
        out,
        dst_region,
        node.ty,
        op,
        node.checked_overflow,
        new_nodes,
    ))
}

fn try_fold_mapped_op(func: &Function, ty: ElemTy, op: &Op) -> Option<i64> {
    let val = match op {
        Op::ConstInt(v) => return Some(ty.cast_i64(*v)),
        Op::Cast { val, to, .. } => {
            let v = eval_const_pure(func, *val)?;
            return Some(to.cast_i64(v));
        }
        Op::Add(a, b) => eval_const_pure(func, *a)?.wrapping_add(eval_const_pure(func, *b)?),
        Op::Sub(a, b) => eval_const_pure(func, *a)?.wrapping_sub(eval_const_pure(func, *b)?),
        Op::Mul(a, b) => eval_const_pure(func, *a)?.wrapping_mul(eval_const_pure(func, *b)?),
        Op::BitAnd(a, b) => eval_const_pure(func, *a)? & eval_const_pure(func, *b)?,
        Op::BitOr(a, b) => eval_const_pure(func, *a)? | eval_const_pure(func, *b)?,
        Op::BitXor(a, b) => eval_const_pure(func, *a)? ^ eval_const_pure(func, *b)?,
        Op::Shl(a, b) => {
            let s = eval_const_pure(func, *b)?;
            let w = i64::from(ty.bits().max(1));
            if s < 0 || s >= w {
                return None;
            }
            eval_const_pure(func, *a)?.wrapping_shl(s as u32)
        }
        Op::Shr(a, b) => {
            let s = eval_const_pure(func, *b)?;
            let w = i64::from(ty.bits().max(1));
            if s < 0 || s >= w {
                return None;
            }
            eval_const_pure(func, *a)?.wrapping_shr(s as u32)
        }
        Op::Ushr(a, b) => {
            let s = eval_const_pure(func, *b)?;
            let w = i64::from(ty.bits().max(1));
            if s < 0 || s >= w {
                return None;
            }
            ((eval_const_pure(func, *a)? as u64).wrapping_shr(s as u32)) as i64
        }
        Op::BitNot(a) => !eval_const_pure(func, *a)?,
        Op::Neg(a) => eval_const_pure(func, *a)?.wrapping_neg(),
        Op::Abs(a) => eval_const_pure(func, *a)?.wrapping_abs(),
        Op::Popcnt(a) => i64::from((eval_const_pure(func, *a)? as u64).count_ones()),
        Op::Tzcnt(a) => i64::from((eval_const_pure(func, *a)? as u64).trailing_zeros()),
        Op::Lzcnt(a) => i64::from((eval_const_pure(func, *a)? as u64).leading_zeros()),
        Op::Min(a, b) => {
            let va = ty.cast_i128(i128::from(eval_const_pure(func, *a)?));
            let vb = ty.cast_i128(i128::from(eval_const_pure(func, *b)?));
            va.min(vb) as i64
        }
        Op::Max(a, b) => {
            let va = ty.cast_i128(i128::from(eval_const_pure(func, *a)?));
            let vb = ty.cast_i128(i128::from(eval_const_pure(func, *b)?));
            va.max(vb) as i64
        }
        Op::Cmp(k, a, b) => {
            i64::from(k.eval(eval_const_pure(func, *a)?, eval_const_pure(func, *b)?))
        }
        Op::Select { cond, t_val, f_val } => {
            let c = eval_const_pure(func, *cond)?;
            if c != 0 {
                eval_const_pure(func, *t_val)?
            } else {
                eval_const_pure(func, *f_val)?
            }
        }
        _ => return None,
    };
    Some(ty.cast_i64(val))
}

pub(super) fn eval_const_pure(func: &Function, nid: NodeId) -> Option<i64> {
    eval_const_pure_rec(func, nid, 0)
}

fn eval_const_pure_rec(func: &Function, nid: NodeId, depth: usize) -> Option<i64> {
    if depth >= 16 {
        return None;
    }
    let node = func.nodes.get(nid)?;
    if node.ty.is_float() || node.checked_overflow {
        return None;
    }
    match node.op {
        Op::ConstInt(v) => Some(node.ty.cast_i64(v)),
        Op::Cast { val, to, .. } => {
            eval_const_pure_rec(func, val, depth + 1).map(|v| to.cast_i64(v))
        }
        Op::Cmp(k, a, b) => {
            let va = eval_const_pure_rec(func, a, depth + 1)?;
            let vb = eval_const_pure_rec(func, b, depth + 1)?;
            Some(i64::from(k.eval(va, vb)))
        }
        Op::Add(a, b) => {
            let va = eval_const_pure_rec(func, a, depth + 1)?;
            let vb = eval_const_pure_rec(func, b, depth + 1)?;
            Some(node.ty.cast_i64(va.wrapping_add(vb)))
        }
        Op::Sub(a, b) => {
            let va = eval_const_pure_rec(func, a, depth + 1)?;
            let vb = eval_const_pure_rec(func, b, depth + 1)?;
            Some(node.ty.cast_i64(va.wrapping_sub(vb)))
        }
        Op::Mul(a, b) => {
            let va = eval_const_pure_rec(func, a, depth + 1)?;
            let vb = eval_const_pure_rec(func, b, depth + 1)?;
            Some(node.ty.cast_i64(va.wrapping_mul(vb)))
        }
        Op::Select { cond, t_val, f_val } => {
            let c = eval_const_pure_rec(func, cond, depth + 1)?;
            let chosen = if c != 0 { t_val } else { f_val };
            eval_const_pure_rec(func, chosen, depth + 1).map(|v| node.ty.cast_i64(v))
        }
        _ => None,
    }
}

pub(super) fn resolve_len_upper(func: &Function, len_id: NodeId) -> Option<i64> {
    if let Some(c) = eval_const_pure(func, len_id) {
        return Some(c);
    }
    if let Op::SliceLen(buf) = func.nodes.get(len_id)?.op {
        return func
            .bufs
            .get(usize::from(buf))
            .and_then(|b| b.known_len())
            .and_then(|n| i64::try_from(n).ok());
    }
    None
}

pub(super) fn resolve_const_int(
    func: &Function,
    orig_len: usize,
    fix: &FunctionFixpoint,
    region_id: RegionId,
    nid: NodeId,
) -> Option<i128> {
    resolve_const_int_rec(func, orig_len, fix, region_id, nid, 0)
}

fn resolve_const_int_rec(
    func: &Function,
    orig_len: usize,
    fix: &FunctionFixpoint,
    region_id: RegionId,
    nid: NodeId,
    depth: usize,
) -> Option<i128> {
    if depth >= 16 {
        return None;
    }
    if let Some(c) = eval_const_pure(func, nid) {
        return Some(func.nodes[nid].ty.cast_i128(i128::from(c)));
    }
    let node = func.nodes.get(nid)?;
    match node.op {
        Op::RegionArg { region, index } => {
            if let Some(c) =
                region_node_domain(func, orig_len, fix, region, nid, node.ty).is_const()
            {
                return Some(c);
            }
            if let Some(reg) = func.regions.get(region)
                && let RegionKind::GammaBranch { gamma_node, .. } = reg.kind
                && let Some(Op::Gamma { inputs, .. }) = func.nodes.get(gamma_node).map(|n| &n.op)
                && let Some(&parent_in) = inputs.get(index)
            {
                return resolve_const_int_rec(
                    func,
                    orig_len,
                    fix,
                    func.nodes[parent_in].region,
                    parent_in,
                    depth + 1,
                );
            }
            None
        }
        _ => region_node_domain(func, orig_len, fix, region_id, nid, node.ty).is_const(),
    }
}

pub(super) fn resolve_const_bool_or_int(
    func: &Function,
    orig_len: usize,
    fix: &FunctionFixpoint,
    region_id: RegionId,
    nid: NodeId,
) -> Option<i128> {
    resolve_const_int(func, orig_len, fix, region_id, nid)
}

pub(super) fn resolve_theta_const(
    func: &Function,
    orig_len: usize,
    fix: &FunctionFixpoint,
    body: RegionId,
    inputs: &[NodeId],
    nid: NodeId,
) -> Option<i128> {
    crate::ir::util::resolve_theta_const(func, body, inputs, nid, |reg, id| {
        resolve_const_int(func, orig_len, fix, reg, id)
    })
}

pub(crate) fn push_inline_node(
    out: &mut Function,
    region_id: RegionId,
    ty: ElemTy,
    op: Op,
    new_nodes: &mut Vec<NodeId>,
) -> NodeId {
    push_inline_node_checked(out, region_id, ty, op, false, new_nodes)
}

fn push_inline_node_checked(
    out: &mut Function,
    region_id: RegionId,
    ty: ElemTy,
    op: Op,
    checked_overflow: bool,
    new_nodes: &mut Vec<NodeId>,
) -> NodeId {
    let id = out.push_node_checked(region_id, ty, op, checked_overflow);
    // `push_node_checked` appended `id` at the tail of `out.regions[region_id].nodes`;
    // pop it so `new_nodes` controls exact in-order placement in `region_id`.
    out.regions[region_id].nodes.pop();
    new_nodes.push(id);
    id
}

pub(super) fn record_project_substs(
    out: &Function,
    region_id: RegionId,
    owner: NodeId,
    proj_map: &BTreeMap<usize, NodeId>,
    subst: &mut BTreeMap<NodeId, NodeId>,
) {
    crate::opt::ir_util::bind_project_substs(
        out,
        &out.regions[region_id].nodes,
        owner,
        |i| proj_map.get(&i).copied(),
        subst,
    );
}

pub(crate) fn clear_region_subtree(func: &mut Function, region_id: RegionId) {
    let nodes = std::mem::take(&mut func.regions[region_id].nodes);
    for nid in nodes {
        match func.nodes[nid].op.clone() {
            Op::Gamma { branches, .. } => {
                for br in branches {
                    clear_region_subtree(func, br);
                }
            }
            Op::Theta { body, .. } => {
                clear_region_subtree(func, body);
            }
            _ => {}
        }
    }
    func.regions[region_id].arguments.clear();
    func.regions[region_id].results.clear();
    func.regions[region_id].proof_guards.clear();
}

pub(crate) use crate::opt::ir_util::resolve_subst;
