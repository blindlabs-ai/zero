// Copyright 2026 BlindLabs
//! Bottom-up Knaster-Tarski minimum-cost extractor and DAG-preserving RVSDG emitter.
//!
//! Hardware cycle cost model:
//! - `Param` / `Const`: `0`
//! - `Add` / `Sub` / `BitXor` / `BitAnd` / `BitOr` / `Shl` / `Ushr` / `Cmp`: `1`
//! - `Select`: `2`
//! - `Mul`: `3`
//!
//! RVSDG emission memoizes `eclass -> NodeId` in a `HashMap<usize, NodeId>` so shared
//! e-classes emit a single RVSDG node instead of duplicating subtrees.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::ir::{ElemTy, Function, NodeId, Op};

use super::{EGraph, ENode};

/// Explicit recursion depth ceiling for E-Graph ingest/extract/emit passes.
pub(crate) const MAX_RECURSION_DEPTH: usize = 512;

/// Explicit hardware cycle cost of one [`ENode`] operator.
#[must_use]
pub fn enode_hw_cost(nd: &ENode) -> u64 {
    match nd {
        ENode::Param(_) | ENode::Const(_) | ENode::Opaque(_) => 0,
        ENode::Add(_, _)
        | ENode::Sub(_, _)
        | ENode::BitXor(_, _)
        | ENode::BitAnd(_, _)
        | ENode::BitOr(_, _)
        | ENode::Shl(_, _)
        | ENode::Ushr(_, _)
        | ENode::Cmp(_, _, _) => 1,
        ENode::Select(_, _, _) => 2,
        ENode::Mul(_, _) => 3,
    }
}

/// Zen 2 switching-energy cost model in exact picojoules (`pJ`) per [`ENode`].
///
/// - `Param` / `Const` / `Opaque`: `0 pJ`
/// - `Add` / `Sub` / `BitXor` / `BitAnd` / `BitOr` / `Shl` / `Ushr` / `Cmp`: `8 pJ`
/// - `Select`: `16 pJ`
/// - `Mul`: `28 pJ`
#[must_use]
pub fn enode_zen2_energy_pj(nd: &ENode) -> u64 {
    match nd {
        ENode::Param(_) | ENode::Const(_) | ENode::Opaque(_) => 0,
        ENode::Add(_, _)
        | ENode::Sub(_, _)
        | ENode::BitXor(_, _)
        | ENode::BitAnd(_, _)
        | ENode::BitOr(_, _)
        | ENode::Shl(_, _)
        | ENode::Ushr(_, _)
        | ENode::Cmp(_, _, _) => 8,
        ENode::Select(_, _, _) => 16,
        ENode::Mul(_, _) => 28,
    }
}

fn op_hw_cost(op: &Op) -> u64 {
    match op {
        Op::RegionArg { .. } | Op::ConstInt(_) => 0,
        Op::Add(_, _)
        | Op::Sub(_, _)
        | Op::BitXor(_, _)
        | Op::BitAnd(_, _)
        | Op::BitOr(_, _)
        | Op::Shl(_, _)
        | Op::Ushr(_, _)
        | Op::Cmp(_, _, _) => 1,
        Op::Select { .. } => 2,
        Op::Mul(_, _) => 3,
        _ => 4,
    }
}

/// Computes the unshared tree hardware cost rooted at `root_nid` without recursion.
#[must_use]
pub fn rvsdg_tree_cost(func: &Function, root_nid: NodeId) -> u64 {
    let mut memo: HashMap<NodeId, u64> = HashMap::new();
    let mut stack: Vec<(NodeId, bool)> = vec![(root_nid, false)];
    while let Some((nid, ready)) = stack.pop() {
        if memo.contains_key(&nid) {
            continue;
        }
        let op = &func.nodes[nid].op;
        if ready {
            let base = op_hw_cost(op);
            let cost = match *op {
                Op::RegionArg { .. } | Op::ConstInt(_) => 0,
                Op::Add(a, b)
                | Op::Sub(a, b)
                | Op::Mul(a, b)
                | Op::BitXor(a, b)
                | Op::BitAnd(a, b)
                | Op::BitOr(a, b)
                | Op::Shl(a, b)
                | Op::Ushr(a, b)
                | Op::Cmp(_, a, b) => base
                    .saturating_add(memo.get(&a).copied().unwrap_or(0))
                    .saturating_add(memo.get(&b).copied().unwrap_or(0)),
                Op::Select { cond, t_val, f_val } => base
                    .saturating_add(memo.get(&cond).copied().unwrap_or(0))
                    .saturating_add(memo.get(&t_val).copied().unwrap_or(0))
                    .saturating_add(memo.get(&f_val).copied().unwrap_or(0)),
                _ => 4,
            };
            memo.insert(nid, cost);
            continue;
        }
        stack.push((nid, true));
        match *op {
            Op::RegionArg { .. } | Op::ConstInt(_) => {}
            Op::Add(a, b)
            | Op::Sub(a, b)
            | Op::Mul(a, b)
            | Op::BitXor(a, b)
            | Op::BitAnd(a, b)
            | Op::BitOr(a, b)
            | Op::Shl(a, b)
            | Op::Ushr(a, b)
            | Op::Cmp(_, a, b) => {
                stack.push((a, false));
                stack.push((b, false));
            }
            Op::Select { cond, t_val, f_val } => {
                stack.push((cond, false));
                stack.push((t_val, false));
                stack.push((f_val, false));
            }
            _ => {}
        }
    }
    memo.get(&root_nid).copied().unwrap_or(0)
}

/// Computes the DAG-shared hardware cost rooted at `root_nid` (each RVSDG node counted once).
#[must_use]
pub fn rvsdg_dag_cost(func: &Function, root_nid: NodeId) -> u64 {
    let mut visited: HashSet<NodeId> = HashSet::new();
    let mut stack: Vec<NodeId> = vec![root_nid];
    let mut total = 0u64;
    while let Some(nid) = stack.pop() {
        if !visited.insert(nid) {
            continue;
        }
        let op = &func.nodes[nid].op;
        total = total.saturating_add(op_hw_cost(op));
        match *op {
            Op::RegionArg { .. } | Op::ConstInt(_) => {}
            Op::Add(a, b)
            | Op::Sub(a, b)
            | Op::Mul(a, b)
            | Op::BitXor(a, b)
            | Op::BitAnd(a, b)
            | Op::BitOr(a, b)
            | Op::Shl(a, b)
            | Op::Ushr(a, b)
            | Op::Cmp(_, a, b) => {
                stack.push(a);
                stack.push(b);
            }
            Op::Select { cond, t_val, f_val } => {
                stack.push(cond);
                stack.push(t_val);
                stack.push(f_val);
            }
            _ => {}
        }
    }
    total
}

/// Memoized DAG ingestion of pure scalar/bitwise/shift/cmp/select RVSDG nodes into `eg`.
pub(crate) fn ingest_rvsdg_dag(
    func: &Function,
    nid: NodeId,
    eg: &mut EGraph,
    memo: &mut HashMap<NodeId, usize>,
    depth: usize,
) -> Result<usize, String> {
    if depth == 0 {
        return Err("cubical E-Graph ingest recursion depth exceeded".to_owned());
    }
    if let Some(&cid) = memo.get(&nid) {
        return Ok(eg.find(cid));
    }
    let next = depth - 1;
    let en = match func.nodes[nid].op {
        Op::RegionArg { index, .. } => ENode::Param(index),
        Op::ConstInt(k) => ENode::Const(k as u64),
        Op::Add(a, b) => ENode::Add(
            ingest_rvsdg_dag(func, a, eg, memo, next)?,
            ingest_rvsdg_dag(func, b, eg, memo, next)?,
        ),
        Op::Sub(a, b) => ENode::Sub(
            ingest_rvsdg_dag(func, a, eg, memo, next)?,
            ingest_rvsdg_dag(func, b, eg, memo, next)?,
        ),
        Op::Mul(a, b) => ENode::Mul(
            ingest_rvsdg_dag(func, a, eg, memo, next)?,
            ingest_rvsdg_dag(func, b, eg, memo, next)?,
        ),
        Op::BitXor(a, b) => ENode::BitXor(
            ingest_rvsdg_dag(func, a, eg, memo, next)?,
            ingest_rvsdg_dag(func, b, eg, memo, next)?,
        ),
        Op::BitAnd(a, b) => ENode::BitAnd(
            ingest_rvsdg_dag(func, a, eg, memo, next)?,
            ingest_rvsdg_dag(func, b, eg, memo, next)?,
        ),
        Op::BitOr(a, b) => ENode::BitOr(
            ingest_rvsdg_dag(func, a, eg, memo, next)?,
            ingest_rvsdg_dag(func, b, eg, memo, next)?,
        ),
        Op::Shl(a, b) => ENode::Shl(
            ingest_rvsdg_dag(func, a, eg, memo, next)?,
            ingest_rvsdg_dag(func, b, eg, memo, next)?,
        ),
        Op::Ushr(a, b) => ENode::Ushr(
            ingest_rvsdg_dag(func, a, eg, memo, next)?,
            ingest_rvsdg_dag(func, b, eg, memo, next)?,
        ),
        Op::Cmp(kind, a, b) => ENode::Cmp(
            kind,
            ingest_rvsdg_dag(func, a, eg, memo, next)?,
            ingest_rvsdg_dag(func, b, eg, memo, next)?,
        ),
        Op::Select { cond, t_val, f_val } => ENode::Select(
            ingest_rvsdg_dag(func, cond, eg, memo, next)?,
            ingest_rvsdg_dag(func, t_val, eg, memo, next)?,
            ingest_rvsdg_dag(func, f_val, eg, memo, next)?,
        ),
        ref other => {
            return Err(format!(
                "cubical E-Graph supports pure scalar/bitwise/cmp/select RVSDG ops, got {other:?}"
            ));
        }
    };
    let cid = eg.add(en);
    memo.insert(nid, cid);
    Ok(cid)
}

/// Bottom-up Knaster-Tarski minimum-cost extraction parameterized by `cost_fn`.
///
/// Ties break canonically via `ENode: Ord`, guaranteeing deterministic extraction
/// across runs when every non-leaf `ENode` has strictly positive cost.
#[must_use]
pub fn extract_min_cost_with(
    eg: &EGraph,
    root_cid: usize,
    cost_fn: fn(&ENode) -> u64,
) -> (u64, BTreeMap<usize, (u64, ENode)>) {
    let mut best: BTreeMap<usize, (u64, ENode)> = BTreeMap::new();
    let max_rounds = eg.total_enodes().saturating_add(4);
    for _ in 0..max_rounds {
        let mut changed = false;
        for (&cid, nodes) in &eg.classes {
            for nd in nodes {
                let mut total = cost_fn(nd);
                let mut ready = true;
                for ch in nd.children().into_iter().flatten() {
                    if let Some((c_cost, _)) = best.get(&ch) {
                        total = total.saturating_add(*c_cost);
                    } else {
                        ready = false;
                        break;
                    }
                }
                if !ready {
                    continue;
                }
                let better = match best.get(&cid) {
                    None => true,
                    Some((old_cost, old_nd)) => {
                        total < *old_cost || (total == *old_cost && nd < old_nd)
                    }
                };
                if better {
                    best.insert(cid, (total, nd.clone()));
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let root_cost = best.get(&root_cid).map_or(u64::MAX, |(c, _)| *c);
    (root_cost, best)
}

/// Bottom-up Knaster-Tarski minimum-cost extraction using [`enode_hw_cost`].
pub(crate) fn extract_min_cost(
    eg: &EGraph,
    root_cid: usize,
) -> (u64, BTreeMap<usize, (u64, ENode)>) {
    extract_min_cost_with(eg, root_cid, enode_hw_cost)
}

/// Emits the extracted minimum-cost graph into `out_fn` with CSE memoization so
/// each shared e-class materializes exactly ONE RVSDG node, rejecting any cycle
/// or recursion depth overflow fail-closed.
pub(crate) fn emit_extracted_rvsdg(
    best: &BTreeMap<usize, (u64, ENode)>,
    cid: usize,
    out_fn: &mut Function,
    params: &[NodeId],
    memo: &mut HashMap<usize, NodeId>,
    visiting: &mut HashSet<usize>,
    depth: usize,
) -> Result<NodeId, String> {
    if depth == 0 {
        return Err("cubical E-Graph emit recursion depth exceeded".to_owned());
    }
    if let Some(&existing) = memo.get(&cid) {
        return Ok(existing);
    }
    if !visiting.insert(cid) {
        return Err(format!(
            "cubical E-Graph extractor detected cyclic e-class {cid}"
        ));
    }
    let (_, nd) = match best.get(&cid) {
        Some(pair) => pair,
        None => {
            visiting.remove(&cid);
            return Err(format!("missing extracted ENode for eclass {cid}"));
        }
    };
    let next = depth - 1;
    let r = out_fn.root_region;
    let res = match *nd {
        ENode::Param(i) => params
            .get(i)
            .copied()
            .ok_or_else(|| format!("extracted param index {i} out of bounds")),
        ENode::Opaque(id) => Err(format!(
            "unexpected opaque ENode({id}) in standalone RVSDG emitter"
        )),
        ENode::Const(k) => Ok(out_fn.push_node(r, ElemTy::I64, Op::ConstInt(k as i64))),
        ENode::Add(a, b) => {
            let na = emit_extracted_rvsdg(best, a, out_fn, params, memo, visiting, next)?;
            let nb = emit_extracted_rvsdg(best, b, out_fn, params, memo, visiting, next)?;
            Ok(out_fn.push_node(r, ElemTy::I64, Op::Add(na, nb)))
        }
        ENode::Sub(a, b) => {
            let na = emit_extracted_rvsdg(best, a, out_fn, params, memo, visiting, next)?;
            let nb = emit_extracted_rvsdg(best, b, out_fn, params, memo, visiting, next)?;
            Ok(out_fn.push_node(r, ElemTy::I64, Op::Sub(na, nb)))
        }
        ENode::Mul(a, b) => {
            let na = emit_extracted_rvsdg(best, a, out_fn, params, memo, visiting, next)?;
            let nb = emit_extracted_rvsdg(best, b, out_fn, params, memo, visiting, next)?;
            Ok(out_fn.push_node(r, ElemTy::I64, Op::Mul(na, nb)))
        }
        ENode::BitXor(a, b) => {
            let na = emit_extracted_rvsdg(best, a, out_fn, params, memo, visiting, next)?;
            let nb = emit_extracted_rvsdg(best, b, out_fn, params, memo, visiting, next)?;
            Ok(out_fn.push_node(r, ElemTy::I64, Op::BitXor(na, nb)))
        }
        ENode::BitAnd(a, b) => {
            let na = emit_extracted_rvsdg(best, a, out_fn, params, memo, visiting, next)?;
            let nb = emit_extracted_rvsdg(best, b, out_fn, params, memo, visiting, next)?;
            Ok(out_fn.push_node(r, ElemTy::I64, Op::BitAnd(na, nb)))
        }
        ENode::BitOr(a, b) => {
            let na = emit_extracted_rvsdg(best, a, out_fn, params, memo, visiting, next)?;
            let nb = emit_extracted_rvsdg(best, b, out_fn, params, memo, visiting, next)?;
            Ok(out_fn.push_node(r, ElemTy::I64, Op::BitOr(na, nb)))
        }
        ENode::Shl(a, b) => {
            let na = emit_extracted_rvsdg(best, a, out_fn, params, memo, visiting, next)?;
            let nb = emit_extracted_rvsdg(best, b, out_fn, params, memo, visiting, next)?;
            Ok(out_fn.push_node(r, ElemTy::I64, Op::Shl(na, nb)))
        }
        ENode::Ushr(a, b) => {
            let na = emit_extracted_rvsdg(best, a, out_fn, params, memo, visiting, next)?;
            let nb = emit_extracted_rvsdg(best, b, out_fn, params, memo, visiting, next)?;
            Ok(out_fn.push_node(r, ElemTy::I64, Op::Ushr(na, nb)))
        }
        ENode::Cmp(kind, a, b) => {
            let na = emit_extracted_rvsdg(best, a, out_fn, params, memo, visiting, next)?;
            let nb = emit_extracted_rvsdg(best, b, out_fn, params, memo, visiting, next)?;
            Ok(out_fn.push_node(r, ElemTy::Bool, Op::Cmp(kind, na, nb)))
        }
        ENode::Select(c, t, f) => {
            let nc = emit_extracted_rvsdg(best, c, out_fn, params, memo, visiting, next)?;
            let nt = emit_extracted_rvsdg(best, t, out_fn, params, memo, visiting, next)?;
            let nf = emit_extracted_rvsdg(best, f, out_fn, params, memo, visiting, next)?;
            Ok(out_fn.push_node(
                r,
                ElemTy::I64,
                Op::Select {
                    cond: nc,
                    t_val: nt,
                    f_val: nf,
                },
            ))
        }
    };
    visiting.remove(&cid);
    let nid = res?;
    memo.insert(cid, nid);
    Ok(nid)
}
