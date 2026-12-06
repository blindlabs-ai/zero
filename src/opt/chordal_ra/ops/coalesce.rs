//! Two-address operand interference and coalescing-preference extraction.

use crate::ir::{NodeId, Op, RegClass};

use super::super::types::LivenessCtx;

fn can_share_class(ctx: &LivenessCtx<'_>, op_id: NodeId, nid_cls: Option<RegClass>) -> bool {
    ctx.active[op_id] && ctx.node_class[op_id] == nid_cls
}

fn prefer_if_same_class(
    ctx: &mut LivenessCtx<'_>,
    nid: NodeId,
    op_id: NodeId,
    nid_cls: Option<RegClass>,
) {
    if can_share_class(ctx, op_id, nid_cls) {
        ctx.graph.add_coalesce_pref(nid, op_id);
    }
}

fn tie_dst_to_src_and_interfere_rest(
    ctx: &mut LivenessCtx<'_>,
    nid: NodeId,
    nid_cls: Option<RegClass>,
    dst_src: NodeId,
    other_ops: &[NodeId],
) {
    for &op_id in other_ops {
        if op_id != dst_src && can_share_class(ctx, op_id, nid_cls) {
            ctx.graph.add_edge(nid, op_id);
        }
    }
    prefer_if_same_class(ctx, nid, dst_src, nid_cls);
}

/// Records instruction-level two-address coalescing preferences and operand conflicts.
pub(crate) fn record_node_coalesce_and_operand_edges(
    ctx: &mut LivenessCtx<'_>,
    nid: NodeId,
    nid_cls: Option<RegClass>,
    ops: &[NodeId],
) {
    match &ctx.func.nodes[nid].op {
        Op::Add(lhs, rhs)
        | Op::Mul(lhs, rhs)
        | Op::BitAnd(lhs, rhs)
        | Op::BitOr(lhs, rhs)
        | Op::BitXor(lhs, rhs)
        | Op::Min(lhs, rhs)
        | Op::Max(lhs, rhs) => {
            let (lhs, rhs) = (*lhs, *rhs);
            prefer_if_same_class(ctx, nid, lhs, nid_cls);
            if rhs != lhs {
                prefer_if_same_class(ctx, nid, rhs, nid_cls);
            }
        }
        Op::Sub(lhs, rhs)
        | Op::Shl(lhs, rhs)
        | Op::Shr(lhs, rhs)
        | Op::Ushr(lhs, rhs)
        | Op::Shuffle { lhs, rhs, .. }
        | Op::NarrowPack { lhs, rhs, .. } => {
            let (lhs, rhs) = (*lhs, *rhs);
            tie_dst_to_src_and_interfere_rest(ctx, nid, nid_cls, lhs, &[rhs]);
        }
        Op::Select { cond, t_val, f_val } => {
            let (cond, t_val, f_val) = (*cond, *t_val, *f_val);
            tie_dst_to_src_and_interfere_rest(ctx, nid, nid_cls, f_val, &[cond, t_val]);
        }
        Op::Fma(a, b, c) => {
            let (a, b, c) = (*a, *b, *c);
            tie_dst_to_src_and_interfere_rest(ctx, nid, nid_cls, c, &[a, b]);
        }
        Op::Cmp(_, a, b) => {
            let (a, b) = (*a, *b);
            if can_share_class(ctx, a, nid_cls) {
                ctx.graph.add_coalesce_pref(nid, a);
            } else {
                prefer_if_same_class(ctx, nid, b, nid_cls);
            }
        }
        Op::BitNot(src)
        | Op::Neg(src)
        | Op::Abs(src)
        | Op::Popcnt(src)
        | Op::Tzcnt(src)
        | Op::Lzcnt(src)
        | Op::FSqrt(src)
        | Op::Cast { val: src, .. }
        | Op::Broadcast { val: src, .. }
        | Op::MersenneRem { val: src, .. }
        | Op::BarrettDiv { val: src, .. }
        | Op::Load { idx: src, .. } => {
            let src = *src;
            prefer_if_same_class(ctx, nid, src, nid_cls);
        }
        Op::BoundsCheck { idx, len } => {
            let (idx, len) = (*idx, *len);
            tie_dst_to_src_and_interfere_rest(ctx, nid, nid_cls, idx, &[len]);
        }
        Op::Project { owner, index } => {
            let (owner, index) = (*owner, *index);
            match &ctx.func.nodes[owner].op {
                Op::Gamma {
                    inputs, branches, ..
                } => {
                    for &br in branches {
                        if let Some(&res_id) = ctx.func.regions[br].results.get(index) {
                            prefer_if_same_class(ctx, nid, res_id, nid_cls);
                            if let Op::RegionArg {
                                region,
                                index: arg_idx,
                            } = ctx.func.nodes[res_id].op
                                && region == br
                                && let Some(&in_id) = inputs.get(arg_idx)
                            {
                                prefer_if_same_class(ctx, nid, in_id, nid_cls);
                            }
                        }
                    }
                }
                Op::Theta { inputs, body, .. } => {
                    if let Some(&in_id) = inputs.get(index) {
                        prefer_if_same_class(ctx, nid, in_id, nid_cls);
                    }
                    if let Some(&arg_id) = ctx.func.regions[*body].arguments.get(index) {
                        prefer_if_same_class(ctx, nid, arg_id, nid_cls);
                    }
                }
                _ => {}
            }
        }
        _ => {
            for &op_id in ops {
                if can_share_class(ctx, op_id, nid_cls) {
                    ctx.graph.add_edge(nid, op_id);
                }
            }
        }
    }
}
