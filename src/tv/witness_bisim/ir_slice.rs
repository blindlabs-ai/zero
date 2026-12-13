//! Region slicing helpers for local inductive `Op::Theta` bisimulation.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{ElemTy, Function, Node, NodeId, Op, RegionId, RegionKind, ValueDomain};
use crate::tv::smt2::TvError;

pub(super) fn collect_outer_refs_in_nodes(
    ir: &Function,
    nodes: &[NodeId],
    root_id: RegionId,
    out: &mut BTreeSet<NodeId>,
) {
    let mut ops = Vec::new();
    for &nid in nodes {
        ops.clear();
        ir.nodes[nid].op.operands(&mut ops);
        for &op_id in &ops {
            if ir.nodes[op_id].region == root_id {
                out.insert(op_id);
            }
        }
        if let Op::Gamma { branches, .. } = &ir.nodes[nid].op {
            for &br in branches {
                collect_outer_refs(ir, br, root_id, out);
            }
        }
    }
}

pub(super) fn collect_outer_refs(
    ir: &Function,
    reg_id: RegionId,
    root_id: RegionId,
    out: &mut BTreeSet<NodeId>,
) {
    let reg = &ir.regions[reg_id];
    collect_outer_refs_in_nodes(ir, &reg.nodes, root_id, out);
    for &rid in &reg.results {
        if ir.nodes[rid].region == root_id {
            out.insert(rid);
        }
    }
}

struct SliceScope<'a> {
    alias_map: &'a BTreeMap<NodeId, NodeId>,
    pending_root: &'a mut BTreeSet<NodeId>,
}

fn resolve_outer(
    ir: &Function,
    sub: &mut Function,
    _new_reg: RegionId,
    map: &mut BTreeMap<NodeId, NodeId>,
    scope: &mut SliceScope<'_>,
    id: NodeId,
) -> Result<NodeId, TvError> {
    if let Some(&mapped) = map.get(&id) {
        return Ok(mapped);
    }
    if let Some(&target) = scope.alias_map.get(&id) {
        let mapped = resolve_outer(ir, sub, 0, map, scope, target)?;
        map.insert(id, mapped);
        return Ok(mapped);
    }
    if scope.pending_root.remove(&id) {
        copy_single_node(ir, sub, id, 0, map, scope)?;
        return Ok(map[&id]);
    }
    let n = &ir.nodes[id];
    if matches!(
        n.op,
        Op::ConstInt(_) | Op::ConstF32(_) | Op::MemInit | Op::BufPtr(_) | Op::SliceLen(_)
    ) {
        let new_id = sub.nodes.len();
        sub.nodes.push(Node {
            id: new_id,
            region: sub.root_region,
            ty: n.ty,
            op: n.op.clone(),
            checked_overflow: n.checked_overflow,
            domain_hint: n.domain_hint,
        });
        sub.regions[sub.root_region].nodes.push(new_id);
        map.insert(id, new_id);
        return Ok(new_id);
    }
    Err(TvError::InvalidIr(format!("unmapped outer operand {id}")))
}

fn resolve_all(
    ir: &Function,
    sub: &mut Function,
    new_reg: RegionId,
    map: &mut BTreeMap<NodeId, NodeId>,
    scope: &mut SliceScope<'_>,
    ids: &[NodeId],
) -> Result<Vec<NodeId>, TvError> {
    ids.iter()
        .map(|&x| resolve_outer(ir, sub, new_reg, map, scope, x))
        .collect()
}

fn remap_node_op(
    ir: &Function,
    sub: &mut Function,
    new_nid: NodeId,
    op: &Op,
    new_reg: RegionId,
    map: &mut BTreeMap<NodeId, NodeId>,
    scope: &mut SliceScope<'_>,
) -> Result<Op, TvError> {
    let mut r = |id: NodeId| resolve_outer(ir, sub, new_reg, map, scope, id);
    Ok(match op {
        Op::Gamma {
            pred,
            inputs,
            branches,
            output_tys,
        } => {
            let npred = r(*pred)?;
            let ninputs = resolve_all(ir, sub, new_reg, map, scope, inputs)?;
            let mut nbranches = Vec::with_capacity(branches.len());
            for (bi, &br) in branches.iter().enumerate() {
                let nb = sub.new_region(
                    new_reg,
                    RegionKind::GammaBranch {
                        gamma_node: new_nid,
                        branch_idx: bi,
                    },
                );
                let breg = &ir.regions[br];
                for &barg in &breg.arguments {
                    let na = sub.add_region_arg(nb, ir.nodes[barg].ty, ir.nodes[barg].domain_hint);
                    map.insert(barg, na);
                }
                copy_nodes(ir, sub, &breg.nodes, nb, map, scope)?;
                for (&op_id, &guard_id) in &breg.proof_guards {
                    if let (Some(&nop), Some(&nguard)) = (map.get(&op_id), map.get(&guard_id)) {
                        sub.bind_proof_guard(nb, nop, nguard);
                    }
                }
                sub.regions[nb].results = resolve_all(ir, sub, nb, map, scope, &breg.results)?;
                nbranches.push(nb);
            }
            Op::Gamma {
                pred: npred,
                inputs: ninputs,
                branches: nbranches,
                output_tys: output_tys.clone(),
            }
        }
        Op::ConstInt(c) => Op::ConstInt(*c),
        Op::ConstF32(b) => Op::ConstF32(*b),
        Op::ConstF64(b) => Op::ConstF64(*b),
        Op::MemInit => Op::MemInit,
        Op::BufPtr(b) => Op::BufPtr(*b),
        Op::SliceLen(b) => Op::SliceLen(*b),
        Op::Alloc { mem, buf, len } => Op::Alloc {
            mem: r(*mem)?,
            buf: *buf,
            len: r(*len)?,
        },
        Op::Free { mem, buf } => Op::Free {
            mem: r(*mem)?,
            buf: *buf,
        },
        Op::Init { mem, buf, idx } => Op::Init {
            mem: r(*mem)?,
            buf: *buf,
            idx: r(*idx)?,
        },
        Op::Load { mem, buf, idx } => Op::Load {
            mem: r(*mem)?,
            buf: *buf,
            idx: r(*idx)?,
        },
        Op::Store { mem, buf, idx, val } => Op::Store {
            mem: r(*mem)?,
            buf: *buf,
            idx: r(*idx)?,
            val: r(*val)?,
        },
        Op::BoundsCheck { idx, len } => Op::BoundsCheck {
            idx: r(*idx)?,
            len: r(*len)?,
        },
        Op::SafetyAssert { mem, cond, kind } => Op::SafetyAssert {
            mem: r(*mem)?,
            cond: r(*cond)?,
            kind: *kind,
        },
        Op::HostEffect { mem, op_tag, args } => Op::HostEffect {
            mem: r(*mem)?,
            op_tag: *op_tag,
            args: resolve_all(ir, sub, new_reg, map, scope, args)?,
        },
        Op::CheckGen {
            mem,
            buf,
            expected_gen,
        } => Op::CheckGen {
            mem: r(*mem)?,
            buf: *buf,
            expected_gen: *expected_gen,
        },
        Op::Add(a, b) => Op::Add(r(*a)?, r(*b)?),
        Op::Sub(a, b) => Op::Sub(r(*a)?, r(*b)?),
        Op::Mul(a, b) => Op::Mul(r(*a)?, r(*b)?),
        Op::Div(a, b) => Op::Div(r(*a)?, r(*b)?),
        Op::Rem(a, b) => Op::Rem(r(*a)?, r(*b)?),
        Op::Shl(a, b) => Op::Shl(r(*a)?, r(*b)?),
        Op::Shr(a, b) => Op::Shr(r(*a)?, r(*b)?),
        Op::Ushr(a, b) => Op::Ushr(r(*a)?, r(*b)?),
        Op::BitAnd(a, b) => Op::BitAnd(r(*a)?, r(*b)?),
        Op::BitOr(a, b) => Op::BitOr(r(*a)?, r(*b)?),
        Op::BitXor(a, b) => Op::BitXor(r(*a)?, r(*b)?),
        Op::BitNot(a) => Op::BitNot(r(*a)?),
        Op::Neg(a) => Op::Neg(r(*a)?),
        Op::Popcnt(a) => Op::Popcnt(r(*a)?),
        Op::Tzcnt(a) => Op::Tzcnt(r(*a)?),
        Op::Lzcnt(a) => Op::Lzcnt(r(*a)?),
        Op::Cmp(k, a, b) => Op::Cmp(*k, r(*a)?, r(*b)?),
        Op::Select { cond, t_val, f_val } => Op::Select {
            cond: r(*cond)?,
            t_val: r(*t_val)?,
            f_val: r(*f_val)?,
        },
        Op::Cast { val, to, signed } => Op::Cast {
            val: r(*val)?,
            to: *to,
            signed: *signed,
        },
        Op::Fma(a, b, c) => Op::Fma(r(*a)?, r(*b)?, r(*c)?),
        Op::Abs(a) => Op::Abs(r(*a)?),
        Op::Min(a, b) => Op::Min(r(*a)?, r(*b)?),
        Op::Max(a, b) => Op::Max(r(*a)?, r(*b)?),
        Op::FSqrt(a) => Op::FSqrt(r(*a)?),
        Op::Broadcast { val, lanes } => Op::Broadcast {
            val: r(*val)?,
            lanes: *lanes,
        },
        Op::Shuffle {
            lhs,
            rhs,
            mask,
            lanes,
        } => Op::Shuffle {
            lhs: r(*lhs)?,
            rhs: r(*rhs)?,
            mask: *mask,
            lanes: *lanes,
        },
        Op::BarrettDiv {
            val,
            divisor,
            mul_const,
            shift,
            signed,
        } => Op::BarrettDiv {
            val: r(*val)?,
            divisor: *divisor,
            mul_const: *mul_const,
            shift: *shift,
            signed: *signed,
        },
        Op::MersenneRem { val, k } => Op::MersenneRem {
            val: r(*val)?,
            k: *k,
        },
        Op::NarrowPack {
            lhs,
            rhs,
            src_ty,
            dst_ty,
            saturating,
        } => Op::NarrowPack {
            lhs: r(*lhs)?,
            rhs: r(*rhs)?,
            src_ty: *src_ty,
            dst_ty: *dst_ty,
            saturating: *saturating,
        },
        Op::Project { owner, index } => {
            let new_owner = r(*owner)?;
            let out_len = match &sub.nodes[new_owner].op {
                Op::Gamma { output_tys, .. } => output_tys.len(),
                _ => {
                    return Err(TvError::UnsupportedIr(format!(
                        "nested op Project owner {owner} -> {new_owner} is not in-slice Gamma"
                    )));
                }
            };
            if *index >= out_len {
                return Err(TvError::InvalidIr(format!(
                    "Project {new_nid} index {index} >= {out_len}"
                )));
            }
            Op::Project {
                owner: new_owner,
                index: *index,
            }
        }
        other => {
            return Err(TvError::UnsupportedIr(format!(
                "nested op {other:?} in Theta slice"
            )));
        }
    })
}

fn copy_single_node(
    ir: &Function,
    sub: &mut Function,
    nid: NodeId,
    new_reg: RegionId,
    map: &mut BTreeMap<NodeId, NodeId>,
    scope: &mut SliceScope<'_>,
) -> Result<(), TvError> {
    if map.contains_key(&nid) {
        return Ok(());
    }
    let old = &ir.nodes[nid];
    let new_id = sub.nodes.len();
    sub.nodes.push(Node {
        id: new_id,
        region: new_reg,
        ty: old.ty,
        op: Op::MemInit,
        checked_overflow: old.checked_overflow,
        domain_hint: old.domain_hint,
    });
    let op = remap_node_op(ir, sub, new_id, &old.op, new_reg, map, scope)?;
    sub.nodes[new_id].op = op;
    sub.regions[new_reg].nodes.push(new_id);
    map.insert(nid, new_id);
    Ok(())
}

fn copy_nodes(
    ir: &Function,
    sub: &mut Function,
    node_ids: &[NodeId],
    new_reg: RegionId,
    map: &mut BTreeMap<NodeId, NodeId>,
    scope: &mut SliceScope<'_>,
) -> Result<(), TvError> {
    for &nid in node_ids {
        scope.pending_root.remove(&nid);
        copy_single_node(ir, sub, nid, new_reg, map, scope)?;
    }
    Ok(())
}

pub(super) struct GammaWrapInfo {
    pub gamma_node: NodeId,
    pub branch_idx: usize,
    pub pred: NodeId,
    pub g_inputs: Vec<NodeId>,
    pub br_run: RegionId,
    pub br_skip: RegionId,
}

pub(super) struct ThetaContext {
    pub anchor_pos: usize,
    pub owner_node: NodeId,
    pub gamma_wrap: Option<GammaWrapInfo>,
}

pub(super) fn locate_theta_context(
    ir: &Function,
    theta_node: NodeId,
) -> Result<ThetaContext, TvError> {
    let root_nodes = &ir.regions[ir.root_region].nodes;
    let theta_reg = ir.nodes[theta_node].region;
    if theta_reg == ir.root_region {
        let anchor_pos = root_nodes
            .iter()
            .position(|&id| id == theta_node)
            .ok_or_else(|| TvError::InvalidIr(format!("Theta {theta_node} not in root region")))?;
        return Ok(ThetaContext {
            anchor_pos,
            owner_node: theta_node,
            gamma_wrap: None,
        });
    }
    if let RegionKind::GammaBranch {
        gamma_node,
        branch_idx,
    } = ir.regions[theta_reg].kind
        && ir.nodes[gamma_node].region == ir.root_region
        && let Op::Gamma {
            pred,
            inputs,
            branches,
            ..
        } = &ir.nodes[gamma_node].op
        && branches.len() == 2
    {
        let anchor_pos = root_nodes
            .iter()
            .position(|&id| id == gamma_node)
            .ok_or_else(|| TvError::InvalidIr(format!("Gamma {gamma_node} not in root region")))?;
        let br_skip = branches[1 - branch_idx];
        return Ok(ThetaContext {
            anchor_pos,
            owner_node: gamma_node,
            gamma_wrap: Some(GammaWrapInfo {
                gamma_node,
                branch_idx,
                pred: *pred,
                g_inputs: inputs.clone(),
                br_run: theta_reg,
                br_skip,
            }),
        });
    }
    Err(TvError::InvalidIr(format!(
        "Theta {theta_node} nested outside 1-level Gamma"
    )))
}

pub(super) fn slice_function_for_region(
    ir: &Function,
    include_orig_root_args: bool,
    extra_params: &[(NodeId, ElemTy, ValueDomain)],
    region_nodes: &[NodeId],
    results: &[NodeId],
) -> Result<Function, TvError> {
    slice_with_arg_aliases(
        ir,
        include_orig_root_args,
        extra_params,
        &[],
        region_nodes,
        results,
    )
}

pub(super) fn slice_with_arg_aliases(
    ir: &Function,
    include_orig_root_args: bool,
    extra_params: &[(NodeId, ElemTy, ValueDomain)],
    arg_aliases: &[(NodeId, NodeId)],
    region_nodes: &[NodeId],
    results: &[NodeId],
) -> Result<Function, TvError> {
    let mut sub = Function::new(format!("{}_slice", ir.name));
    sub.bufs = ir.bufs.clone();
    let mut map = BTreeMap::new();
    if include_orig_root_args {
        for (idx, &arg_id) in ir.regions[ir.root_region].arguments.iter().enumerate() {
            let old = &ir.nodes[arg_id];
            let p = ir.params.get(idx);
            let dom = p.map_or_else(|| old.ty.natural_domain(), |d| d.domain);
            let na = sub.add_param(
                p.map_or_else(|| format!("a{idx}"), |d| d.name.clone()),
                old.ty,
                dom,
            );
            if let Some(pd) = p {
                sub.params.last_mut().expect("param").buf = pd.buf;
            }
            map.insert(arg_id, na);
        }
    }
    for &(old_id, ty, dom) in extra_params {
        if !map.contains_key(&old_id) {
            let na = sub.add_param(format!("cut_{old_id}"), ty, dom);
            map.insert(old_id, na);
        }
    }
    let alias_map: BTreeMap<NodeId, NodeId> = arg_aliases.iter().copied().collect();
    let mut pending_root: BTreeSet<NodeId> = region_nodes.iter().copied().collect();
    let mut scope = SliceScope {
        alias_map: &alias_map,
        pending_root: &mut pending_root,
    };
    for &(alias_id, target_id) in arg_aliases {
        let mapped = resolve_outer(ir, &mut sub, 0, &mut map, &mut scope, target_id)?;
        map.insert(alias_id, mapped);
    }
    copy_nodes(ir, &mut sub, region_nodes, 0, &mut map, &mut scope)?;
    for &nid in region_nodes {
        let orig_reg = ir.nodes[nid].region;
        if let Some(&guard_id) = ir.regions[orig_reg].proof_guards.get(&nid)
            && let (Some(&nop), Some(&nguard)) = (map.get(&nid), map.get(&guard_id))
        {
            sub.bind_proof_guard(0, nop, nguard);
        }
    }
    for &rid in results {
        let nr = resolve_outer(ir, &mut sub, 0, &mut map, &mut scope, rid)?;
        sub.regions[0].results.push(nr);
        sub.return_tys.push(ir.nodes[rid].ty);
    }
    Ok(sub)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_with_outer_or_param_owner_fails_closed() {
        let mut ir = Function::new("outer_proj");
        let root = ir.root_region;
        let pred = ir.add_param("p", ElemTy::Bool, ElemTy::Bool.natural_domain());
        let x = ir.add_param("x", ElemTy::I64, ElemTy::I64.natural_domain());
        let outer_g = ir.push_node(
            root,
            ElemTy::I64,
            Op::Gamma {
                pred,
                inputs: vec![x],
                branches: vec![],
                output_tys: vec![ElemTy::I64],
            },
        );
        let b0 = ir.new_region(
            root,
            RegionKind::GammaBranch {
                gamma_node: outer_g,
                branch_idx: 0,
            },
        );
        let b1 = ir.new_region(
            root,
            RegionKind::GammaBranch {
                gamma_node: outer_g,
                branch_idx: 1,
            },
        );
        let a0 = ir.add_region_arg(b0, ElemTy::I64, Some(ElemTy::I64.natural_domain()));
        let a1 = ir.add_region_arg(b1, ElemTy::I64, Some(ElemTy::I64.natural_domain()));
        ir.set_results(b0, vec![a0]);
        ir.set_results(b1, vec![a1]);
        ir.nodes[outer_g].op = Op::Gamma {
            pred,
            inputs: vec![x],
            branches: vec![b0, b1],
            output_tys: vec![ElemTy::I64],
        };
        let bad_proj = ir.push_node(
            root,
            ElemTy::I64,
            Op::Project {
                owner: outer_g,
                index: 0,
            },
        );
        // Case 1: owner is outside slice (unmapped) -> InvalidIr.
        let err_unmapped = slice_function_for_region(&ir, false, &[], &[bad_proj], &[bad_proj]);
        assert!(matches!(err_unmapped, Err(TvError::InvalidIr(_))));
        // Case 2: owner was passed as a scalar RegionArg param -> UnsupportedIr (not in-slice Gamma).
        let err_param = slice_function_for_region(
            &ir,
            false,
            &[(outer_g, ElemTy::I64, ElemTy::I64.natural_domain())],
            &[bad_proj],
            &[bad_proj],
        );
        assert!(matches!(err_param, Err(TvError::UnsupportedIr(_))));
    }
}
