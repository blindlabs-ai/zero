//! Exhaustive 256-byte semantic truth-table classifier for two-buffer byte transforms.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind};
use crate::monoid::types::TwoBufByteTransform;
use crate::monoid::{
    BodyInventory, IvSpec, ThetaLoc, collect_min_bound_leaves, const_eval_i64, const_i64,
    resolve_to_root, unwrap_cast_only, unwrap_gamma_branch_arg, unwrap_idx_and_cast,
};

use super::twobuf_scan::same_root_or_const;

const MAX_XFORM_NODES: usize = 256;
const MAX_XFORM_DEPTH: u8 = 48;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LoadDep {
    A,
    B,
}

#[derive(Clone, Copy)]
struct XformCtx<'a> {
    func: &'a Function,
    loc: &'a ThetaLoc,
    inv: &'a BodyInventory,
    iv: &'a IvSpec,
    loads: (NodeId, NodeId),
    bufs: (u8, u8),
}

fn is_ancestor_region(
    func: &Function,
    ancestor: RegionId,
    mut reg: RegionId,
    stop_reg: RegionId,
) -> bool {
    for _ in 0..MAX_XFORM_DEPTH {
        if reg == ancestor {
            return true;
        }
        if reg == stop_reg {
            return false;
        }
        let Some(RegionKind::GammaBranch { gamma_node, .. }) =
            func.regions.get(reg).map(|r| r.kind)
        else {
            return false;
        };
        let Some(g_node) = func.nodes.get(gamma_node) else {
            return false;
        };
        reg = g_node.region;
    }
    false
}

fn region_has_load_or_effect(func: &Function, reg: RegionId, depth: u8) -> bool {
    if depth > 16 {
        return true;
    }
    let Some(r) = func.regions.get(reg) else {
        return true;
    };
    for &nid in &r.nodes {
        let Some(n) = func.nodes.get(nid) else {
            return true;
        };
        match &n.op {
            Op::Load { .. } | Op::Store { .. } | Op::Theta { .. } | Op::HostEffect { .. } => {
                return true;
            }
            Op::Gamma { branches, .. } => {
                if branches
                    .iter()
                    .any(|&br| region_has_load_or_effect(func, br, depth + 1))
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn is_in_bound_nodes(
    func: &Function,
    loc: &ThetaLoc,
    bound_nodes: &[NodeId],
    expr: NodeId,
) -> bool {
    let u = unwrap_cast_only(func, expr);
    let root = resolve_to_root(func, loc, u);
    let mut leaves = Vec::new();
    for &b in bound_nodes {
        collect_min_bound_leaves(func, b, &mut leaves);
    }
    leaves.iter().any(|&lb| {
        let ulb = unwrap_cast_only(func, lb);
        ulb == u
            || root.is_some_and(|r| r == ulb || resolve_to_root(func, loc, ulb) == Some(r))
            || matches!(
                (const_eval_i64(func, u), const_eval_i64(func, ulb)),
                (Some(a), Some(b)) if a == b
            )
    })
}

fn is_buf_slice_len(func: &Function, expr: NodeId, buf_id: u8) -> bool {
    let u = unwrap_cast_only(func, expr);
    matches!(func.nodes.get(u).map(|n| &n.op), Some(Op::SliceLen(b)) if *b == buf_id)
}

fn same_idx_expr(func: &Function, loc: &ThetaLoc, a: NodeId, b: NodeId) -> bool {
    let au = unwrap_idx_and_cast(func, a);
    let bu = unwrap_idx_and_cast(func, b);
    if au == bu {
        return true;
    }
    if let (Op::Add(al, ar), Op::Add(bl, br)) = (&func.nodes[au].op, &func.nodes[bu].op) {
        return (same_root_or_const(func, loc, *al, *bl, true)
            && same_root_or_const(func, loc, *ar, *br, true))
            || (same_root_or_const(func, loc, *al, *br, true)
                && same_root_or_const(func, loc, *ar, *bl, true));
    }
    false
}

fn is_certified_bound_pred(
    ctx: XformCtx<'_>,
    pred: NodeId,
    taken_br: usize,
    ld_buf: u8,
    resolved_ld_idx: NodeId,
    depth: u8,
) -> bool {
    if depth > 8 {
        return false;
    }
    let p = unwrap_cast_only(ctx.func, pred);
    let Some(pnode) = ctx.func.nodes.get(p) else {
        return false;
    };
    if pnode.region != ctx.loc.theta_body {
        return false;
    }
    match &pnode.op {
        Op::BitAnd(a, b) if taken_br == 1 && pnode.ty == ElemTy::Bool => {
            is_certified_bound_pred(ctx, *a, taken_br, ld_buf, resolved_ld_idx, depth + 1)
                && is_certified_bound_pred(ctx, *b, taken_br, ld_buf, resolved_ld_idx, depth + 1)
        }
        Op::BitOr(a, b) if taken_br == 0 && pnode.ty == ElemTy::Bool => {
            is_certified_bound_pred(ctx, *a, taken_br, ld_buf, resolved_ld_idx, depth + 1)
                && is_certified_bound_pred(ctx, *b, taken_br, ld_buf, resolved_ld_idx, depth + 1)
        }
        Op::Cmp(ck, lhs, rhs) => {
            let (idx_expr, bound_expr, is_signed) = match (taken_br, ck) {
                (1, CmpKind::Ult) | (0, CmpKind::Uge) => (*lhs, *rhs, false),
                (1, CmpKind::Lt) | (0, CmpKind::Ge) => (*lhs, *rhs, true),
                (1, CmpKind::Ugt) | (0, CmpKind::Ule) => (*rhs, *lhs, false),
                (1, CmpKind::Gt) | (0, CmpKind::Le) => (*rhs, *lhs, true),
                _ => return false,
            };
            if is_signed && ctx.iv.init_val < 0 {
                return false;
            }
            let u_idx = unwrap_idx_and_cast(ctx.func, idx_expr);
            (u_idx == ctx.iv.tb_i
                && is_in_bound_nodes(ctx.func, ctx.loc, &ctx.iv.bound_nodes, bound_expr))
                || (same_idx_expr(ctx.func, ctx.loc, u_idx, resolved_ld_idx)
                    && is_buf_slice_len(ctx.func, bound_expr, ld_buf))
        }
        _ => false,
    }
}

/// Returns `Some(ld_x)` iff `gamma_id` is a 2-branch `Gamma` in `theta_body`
/// whose `taken_br` yields `ld_x`, whose other branch has no buffer load, and
/// whose predicate is a certified loop-bound guard forcing `taken_br` on every
/// iteration of `0..min(len_a, len_b)`.
fn certified_guarded_load(
    ctx: XformCtx<'_>,
    gamma_id: NodeId,
    proj_index: usize,
) -> Option<NodeId> {
    let g_node = ctx.func.nodes.get(gamma_id)?;
    if g_node.region != ctx.loc.theta_body {
        return None;
    }
    let Op::Gamma { pred, branches, .. } = &g_node.op else {
        return None;
    };
    if branches.len() != 2 {
        return None;
    }
    let r0 = unwrap_gamma_branch_arg(
        ctx.func,
        gamma_id,
        branches[0],
        *ctx.func.regions.get(branches[0])?.results.get(proj_index)?,
    );
    let r1 = unwrap_gamma_branch_arg(
        ctx.func,
        gamma_id,
        branches[1],
        *ctx.func.regions.get(branches[1])?.results.get(proj_index)?,
    );
    let (ld_a, ld_b) = ctx.loads;
    let (taken_br, ld_x, expected_buf) = match ((r0 == ld_a, r0 == ld_b), (r1 == ld_a, r1 == ld_b))
    {
        ((false, false), (true, false)) => (1usize, ld_a, ctx.bufs.0),
        ((false, false), (false, true)) => (1usize, ld_b, ctx.bufs.1),
        ((true, false), (false, false)) => (0usize, ld_a, ctx.bufs.0),
        ((false, true), (false, false)) => (0usize, ld_b, ctx.bufs.1),
        _ => return None,
    };
    if region_has_load_or_effect(ctx.func, branches[1 - taken_br], 0) {
        return None;
    }
    let Op::Load {
        buf: ld_buf,
        idx: ld_idx,
        ..
    } = ctx.func.nodes.get(ld_x)?.op
    else {
        return None;
    };
    if ld_buf != expected_buf {
        return None;
    }
    let resolved_ld_idx = unwrap_idx_and_cast(
        ctx.func,
        unwrap_gamma_branch_arg(
            ctx.func,
            gamma_id,
            branches[taken_br],
            unwrap_idx_and_cast(ctx.func, ld_idx),
        ),
    );
    is_certified_bound_pred(ctx, *pred, taken_br, ld_buf, resolved_ld_idx, 0).then_some(ld_x)
}

fn classify_load_dep(ctx: XformCtx<'_>, start_reg: RegionId, root: NodeId) -> Option<LoadDep> {
    let (func, loc, inv) = (ctx.func, ctx.loc, ctx.inv);
    let (ld_a, ld_b) = ctx.loads;
    let mut stack = vec![(start_reg, root)];
    let mut seen = BTreeSet::new();
    let mut saw_a = false;
    let mut saw_b = false;
    let mut ops = Vec::new();

    while let Some((reg, nid)) = stack.pop() {
        if !seen.insert((reg, nid)) {
            continue;
        }
        if seen.len() > MAX_XFORM_NODES {
            return None;
        }
        let node = func.nodes.get(nid)?;
        if node.region != reg {
            if is_ancestor_region(func, node.region, reg, loc.theta_body) {
                stack.push((node.region, nid));
                continue;
            }
            const_eval_i64(func, nid)?;
            continue;
        }
        match &node.op {
            Op::Load { .. } => {
                if nid == ld_a {
                    saw_a = true;
                } else if nid == ld_b {
                    saw_b = true;
                } else {
                    return None;
                }
            }
            Op::RegionArg { region, index } => {
                if *region == loc.theta_body {
                    if inv.mut_slots.contains(index) {
                        return None;
                    }
                    let inp = *loc.theta_inputs.get(*index)?;
                    const_eval_i64(func, inp)?;
                } else if let RegionKind::GammaBranch { gamma_node, .. } =
                    func.regions.get(*region)?.kind
                {
                    let Op::Gamma { inputs, .. } = &func.nodes.get(gamma_node)?.op else {
                        return None;
                    };
                    let parent_reg = func.nodes[gamma_node].region;
                    stack.push((parent_reg, *inputs.get(*index)?));
                } else {
                    return None;
                }
            }
            Op::Project { owner, index } => {
                if let Some(ld_x) = certified_guarded_load(ctx, *owner, *index) {
                    if ld_x == ld_a {
                        saw_a = true;
                    } else if ld_x == ld_b {
                        saw_b = true;
                    } else {
                        return None;
                    }
                    continue;
                }
                let g_node = func.nodes.get(*owner)?;
                let Op::Gamma { pred, branches, .. } = &g_node.op else {
                    return None;
                };
                if g_node.region != reg || branches.is_empty() {
                    return None;
                }
                stack.push((reg, *pred));
                for &br in branches {
                    let res = *func.regions.get(br)?.results.get(*index)?;
                    stack.push((br, res));
                }
            }
            Op::ConstInt(_) => {}
            Op::BoundsCheck { idx, .. } => stack.push((reg, *idx)),
            Op::Cast { .. }
            | Op::Add(..)
            | Op::Sub(..)
            | Op::Mul(..)
            | Op::Shl(..)
            | Op::Shr(..)
            | Op::Ushr(..)
            | Op::BitAnd(..)
            | Op::BitOr(..)
            | Op::BitXor(..)
            | Op::BitNot(..)
            | Op::Neg(..)
            | Op::Cmp(..)
            | Op::Select { .. } => {
                ops.clear();
                node.op.operands(&mut ops);
                for &op in &ops {
                    stack.push((reg, op));
                }
            }
            _ => return None,
        }
    }

    match (saw_a, saw_b) {
        (true, false) => Some(LoadDep::A),
        (false, true) => Some(LoadDep::B),
        _ => None,
    }
}

fn eval_load_byte(ty: ElemTy, byte_val: u8) -> Option<i64> {
    match ty {
        ElemTy::U8 => Some(i64::from(byte_val)),
        ElemTy::I8 => Some(i64::from(byte_val as i8)),
        _ => None,
    }
}

fn eval_xform_node(
    ctx: XformCtx<'_>,
    target_ld: NodeId,
    byte_val: u8,
    reg: RegionId,
    nid: NodeId,
    br_args: Option<&[i64]>,
    memo: &mut BTreeMap<(RegionId, NodeId), i64>,
    depth: u8,
) -> Option<i64> {
    let (func, loc, inv) = (ctx.func, ctx.loc, ctx.inv);
    if depth > MAX_XFORM_DEPTH {
        return None;
    }
    if let Some(&cached) = memo.get(&(reg, nid)) {
        return Some(cached);
    }
    let node = func.nodes.get(nid)?;
    if node.region != reg {
        if is_ancestor_region(func, node.region, reg, loc.theta_body) {
            return eval_xform_node(
                ctx,
                target_ld,
                byte_val,
                node.region,
                nid,
                None,
                memo,
                depth + 1,
            );
        }
        return const_eval_i64(func, nid).map(|c| node.ty.cast_i64(c));
    }
    if node.ty.is_mem_token() {
        return None;
    }

    let mut sub = |child: NodeId| -> Option<i64> {
        eval_xform_node(
            ctx,
            target_ld,
            byte_val,
            reg,
            child,
            br_args,
            memo,
            depth + 1,
        )
    };

    let raw = match &node.op {
        Op::Load { .. } => {
            if nid != target_ld {
                return None;
            }
            eval_load_byte(node.ty, byte_val)?
        }
        Op::ConstInt(c) => *c,
        Op::RegionArg { region, index } => {
            if *region == loc.theta_body {
                if inv.mut_slots.contains(index) {
                    return None;
                }
                let inp = *loc.theta_inputs.get(*index)?;
                const_eval_i64(func, inp)?
            } else if *region == reg {
                if let Some(args) = br_args {
                    *args.get(*index)?
                } else if let RegionKind::GammaBranch { gamma_node, .. } =
                    func.regions.get(*region)?.kind
                {
                    let Op::Gamma { inputs, .. } = &func.nodes.get(gamma_node)?.op else {
                        return None;
                    };
                    let parent_reg = func.nodes[gamma_node].region;
                    let inp = *inputs.get(*index)?;
                    eval_xform_node(
                        ctx,
                        target_ld,
                        byte_val,
                        parent_reg,
                        inp,
                        None,
                        memo,
                        depth + 1,
                    )?
                } else {
                    return None;
                }
            } else {
                return None;
            }
        }
        Op::BoundsCheck { idx, .. } => sub(*idx)?,
        Op::Cast { val, to, .. } => to.cast_i64(sub(*val)?),
        Op::Add(a, b) => sub(*a)?.wrapping_add(sub(*b)?),
        Op::Sub(a, b) => sub(*a)?.wrapping_sub(sub(*b)?),
        Op::Mul(a, b) => sub(*a)?.wrapping_mul(sub(*b)?),
        Op::Shl(a, b) | Op::Shr(a, b) | Op::Ushr(a, b) => {
            let x = sub(*a)?;
            let s = sub(*b)?;
            let w = node.ty.bits().max(1);
            if s < 0 || s >= i64::from(w) {
                return None;
            }
            match node.op {
                Op::Shl(..) => x.wrapping_shl(s as u32),
                Op::Shr(..) => x.wrapping_shr(s as u32),
                Op::Ushr(..) => {
                    if node.ty.is_signed() {
                        return None;
                    }
                    ((x as u64).wrapping_shr(s as u32)) as i64
                }
                _ => unreachable!(),
            }
        }
        Op::BitAnd(a, b) => sub(*a)? & sub(*b)?,
        Op::BitOr(a, b) => sub(*a)? | sub(*b)?,
        Op::BitXor(a, b) => sub(*a)? ^ sub(*b)?,
        Op::BitNot(a) => !sub(*a)?,
        Op::Neg(a) => sub(*a)?.wrapping_neg(),
        Op::Cmp(ck, a, b) => i64::from(ck.eval(sub(*a)?, sub(*b)?)),
        Op::Select { cond, t_val, f_val } => {
            if sub(*cond)? != 0 {
                sub(*t_val)?
            } else {
                sub(*f_val)?
            }
        }
        Op::Project { owner, index } => {
            if let Some(ld_x) = certified_guarded_load(ctx, *owner, *index) {
                if ld_x != target_ld {
                    return None;
                }
                eval_load_byte(func.nodes.get(ld_x)?.ty, byte_val)?
            } else {
                let g_node = func.nodes.get(*owner)?;
                let Op::Gamma {
                    pred,
                    inputs,
                    branches,
                    ..
                } = &g_node.op
                else {
                    return None;
                };
                let p = sub(*pred)?;
                let br_idx = if func.nodes[*pred].ty == ElemTy::Bool {
                    usize::from(p != 0)
                } else {
                    usize::try_from(p).ok()?.min(branches.len().checked_sub(1)?)
                };
                let chosen_br = *branches.get(br_idx)?;
                let br_res = *func.regions.get(chosen_br)?.results.get(*index)?;
                let mut child_args = Vec::with_capacity(inputs.len());
                for &inp in inputs {
                    if func.nodes.get(inp)?.ty.is_mem_token() {
                        child_args.push(0);
                    } else {
                        child_args.push(sub(inp)?);
                    }
                }
                let mut br_memo = BTreeMap::new();
                eval_xform_node(
                    ctx,
                    target_ld,
                    byte_val,
                    chosen_br,
                    br_res,
                    Some(&child_args),
                    &mut br_memo,
                    depth + 1,
                )?
            }
        }
        _ => return None,
    };

    let val = node.ty.cast_i64(raw);
    memo.insert((reg, nid), val);
    Some(val)
}

fn eval_result_to_u8(val: i64, ty: ElemTy) -> Option<u8> {
    match ty {
        ElemTy::U8 => Some(val as u8),
        ElemTy::I8 => Some((val as i8) as u8),
        _ if ty.is_int() && ty.bits() > 8 => u8::try_from(val).ok(),
        _ => None,
    }
}

fn classify_256_table(
    ctx: XformCtx<'_>,
    start_reg: RegionId,
    root: NodeId,
    target_ld: NodeId,
) -> Option<TwoBufByteTransform> {
    let out_ty = ctx.func.nodes.get(root)?.ty;
    let mut table = [0u8; 256];
    let mut memo = BTreeMap::new();
    for b in 0u8..=255u8 {
        memo.clear();
        let val = eval_xform_node(ctx, target_ld, b, start_reg, root, None, &mut memo, 0)?;
        table[usize::from(b)] = eval_result_to_u8(val, out_ty)?;
    }
    if (0u8..=255u8).all(|b| table[usize::from(b)] == b) {
        Some(TwoBufByteTransform::Identity)
    } else if (0u8..=255u8).all(|b| table[usize::from(b)] == b.to_ascii_lowercase()) {
        Some(TwoBufByteTransform::AsciiLower)
    } else if (0u8..=255u8).all(|b| table[usize::from(b)] == b.to_ascii_uppercase()) {
        Some(TwoBufByteTransform::AsciiUpper)
    } else {
        None
    }
}

/// Normalizes `Cmp(Ult|Lt, Select(guard, tb_i + 1, tb_i), SliceLen)` in `tmp`
/// to `Cmp(Ult|Lt, tb_i + 1, SliceLen)` when `tb_i` starts non-negative and `guard`
/// checks `tb_i < SliceLen`, enabling `extract_iv_and_bounds` on `Zip`-like loops.
pub(super) fn simplify_guarded_step_cmps(
    func: &Function,
    loc: &ThetaLoc,
    tmp: &mut Function,
    rem: &[NodeId],
) {
    let breg = &func.regions[loc.theta_body];
    for &nid in rem {
        let Op::Cmp(ck @ (CmpKind::Ult | CmpKind::Lt), l, r) = tmp.nodes[nid].op else {
            continue;
        };
        if !matches!(func.nodes[unwrap_cast_only(func, r)].op, Op::SliceLen(_)) {
            continue;
        }
        let Op::Select { cond, t_val, f_val } = func.nodes[l].op else {
            continue;
        };
        let Op::Cmp(cck, cl, cr) = func.nodes[cond].op else {
            continue;
        };
        let signed = ck == CmpKind::Lt;
        for slot in 0..loc.theta_inputs.len() {
            let tb_arg = breg.arguments[slot];
            let next_i = breg.results[slot + 1];
            let is_plus_one = matches!(
                func.nodes.get(next_i).map(|n| &n.op),
                Some(Op::Add(a, b))
                    if (*a == tb_arg && const_i64(func, *b) == Some(1))
                        || (*b == tb_arg && const_i64(func, *a) == Some(1))
            );
            if !is_plus_one {
                continue;
            }
            let Some(init_v) = resolve_to_root(func, loc, loc.theta_inputs[slot])
                .and_then(|root| const_eval_i64(func, root))
            else {
                continue;
            };
            if init_v < 0 {
                continue;
            }
            let want_true = match (signed, cck) {
                (false, CmpKind::Ult) | (true, CmpKind::Lt) if cl == tb_arg && cr == r => true,
                (false, CmpKind::Ugt) | (true, CmpKind::Gt) if cl == r && cr == tb_arg => true,
                (false, CmpKind::Uge) | (true, CmpKind::Ge) if cl == tb_arg && cr == r => false,
                (false, CmpKind::Ule) | (true, CmpKind::Le) if cl == r && cr == tb_arg => false,
                _ => continue,
            };
            let ok = if want_true {
                t_val == next_i && f_val == tb_arg
            } else {
                t_val == tb_arg && f_val == next_i
            };
            if ok {
                tmp.nodes[nid].op = Op::Cmp(ck, next_i, r);
                break;
            }
        }
    }
}

/// Matches `Op::Cmp(Eq | Ne, lhs, rhs)` where each side is a pure unary `u8 -> u8`
/// transform of a distinct load in `(ld_a, ld_b)`, returning `(ck, xform_a, xform_b)`.
pub(super) fn match_byte_cmp_xform(
    func: &Function,
    loc: &ThetaLoc,
    inv: &BodyInventory,
    iv: &IvSpec,
    cmp_node: NodeId,
    loads: (NodeId, NodeId),
    bufs: (u8, u8),
) -> Option<(CmpKind, TwoBufByteTransform, TwoBufByteTransform)> {
    let cmp = func.nodes.get(cmp_node)?;
    let start_reg = cmp.region;
    if !is_ancestor_region(func, loc.theta_body, start_reg, loc.theta_body) {
        return None;
    }
    let Op::Cmp(ck, lhs, rhs) = cmp.op else {
        return None;
    };
    if !matches!(ck, CmpKind::Eq | CmpKind::Ne) {
        return None;
    }
    let lty = func.nodes.get(lhs)?.ty;
    let rty = func.nodes.get(rhs)?.ty;
    if lty != rty || !lty.is_int() {
        return None;
    }

    let ctx = XformCtx {
        func,
        loc,
        inv,
        iv,
        loads,
        bufs,
    };
    let (ld_a, ld_b) = loads;
    let dep_l = classify_load_dep(ctx, start_reg, lhs)?;
    let dep_r = classify_load_dep(ctx, start_reg, rhs)?;
    if dep_l == dep_r {
        return None;
    }

    let (node_a, node_b) = match (dep_l, dep_r) {
        (LoadDep::A, LoadDep::B) => (lhs, rhs),
        (LoadDep::B, LoadDep::A) => (rhs, lhs),
        _ => return None,
    };

    let xform_a = if node_a == ld_a {
        TwoBufByteTransform::Identity
    } else {
        classify_256_table(ctx, start_reg, node_a, ld_a)?
    };
    let xform_b = if node_b == ld_b {
        TwoBufByteTransform::Identity
    } else {
        classify_256_table(ctx, start_reg, node_b, ld_b)?
    };
    Some((ck, xform_a, xform_b))
}
