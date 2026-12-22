// Copyright 2026 BlindLabs
//! Region-local cyclic Cubical Path-Law E-Graph optimization pass.
//!
//! Operates across `root_region`, `Theta` loop bodies, and `Gamma` branches:
//! - Ingests maximal pure homogeneous 64-bit integer (`I64` or `U64`) sub-DAGs
//!   inside each region while preserving exact carrier `ElemTy`.
//! - Treats impure ops, memory ops, cross-region inputs, mixed-width ops,
//!   `checked_overflow` ops, `HostEffect`, dynamic shifts, and `monoid_vec`-classified
//!   `Theta` loop bodies as opaque leaf atoms (`ENode::Opaque(NodeId)`).
//! - Applies strict cost descent (`cost_after < cost_before`) per region/carrier.
//! - Emits exact `RewriteTrace` (`AxiomId::IsleBasisRule`) and node maps suitable
//!   for `compose_traces` and frozen `tcb::check_rewrites`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::ir::{
    AxiomId, DangerSignal, ElemTy, Function, NodeId, Op, Region, RegionId, RegionKind,
    RewriteStep, RewriteTrace, SideCondition,
};
use crate::opt::aegraph::MappedOptimizedFunction;
use crate::opt::ir_util::remap_op_ids;

use super::extract::{MAX_RECURSION_DEPTH, enode_hw_cost, extract_min_cost};
use super::rules::{self, RewriteRule, builtin_cubical_laws};
use super::{CubicalEGraphConfig, EGraph, ENode};

/// Result returned by [`optimize_regions_with_cubical_egraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CubicalRegionOptResult {
    pub func: Function,
    pub trace: RewriteTrace,
    pub in_to_out_node: BTreeMap<NodeId, NodeId>,
    pub out_to_in_node: BTreeMap<NodeId, NodeId>,
    pub changed: bool,
    pub regions_rewritten: usize,
    pub cost_before: u64,
    pub cost_after: u64,
    pub merges_applied: usize,
    pub constant_folds: usize,
    pub applied_laws: Vec<String>,
}

struct CarrierPlan {
    carrier_ty: ElemTy,
    roots: Vec<NodeId>,
    root_cids: BTreeMap<NodeId, usize>,
    interior: BTreeSet<NodeId>,
    best: BTreeMap<usize, (u64, ENode)>,
    cost_before: u64,
    cost_after: u64,
    merges_applied: usize,
    constant_folds: usize,
    applied_laws: Vec<String>,
}

#[inline]
fn is_safe_const_shift(func: &Function, nid: NodeId) -> bool {
    matches!(func.nodes.get(nid).map(|n| &n.op), Some(Op::ConstInt(k)) if (0..64).contains(k))
}

fn is_interior_data_op(
    func: &Function,
    rid: RegionId,
    ty: ElemTy,
    guarded: &HashSet<NodeId>,
    nid: NodeId,
) -> bool {
    let Some(node) = func.nodes.get(nid) else {
        return false;
    };
    if node.region != rid || node.checked_overflow || node.ty != ty || guarded.contains(&nid) {
        return false;
    }
    match node.op {
        Op::ConstInt(_)
        | Op::Add(_, _)
        | Op::Sub(_, _)
        | Op::Mul(_, _)
        | Op::BitXor(_, _)
        | Op::BitAnd(_, _)
        | Op::BitOr(_, _) => true,
        Op::Shl(_, b) | Op::Ushr(_, b) => is_safe_const_shift(func, b),
        Op::Select { cond, t_val, f_val } => {
            let collapsible = t_val == f_val
                || matches!(func.nodes.get(cond).map(|n| &n.op), Some(Op::ConstInt(_)))
                || matches!(
                    func.nodes.get(cond).map(|n| &n.op),
                    Some(Op::Cmp(_, a, b))
                        if matches!(func.nodes.get(*a).map(|n| &n.op), Some(Op::ConstInt(_)))
                            && matches!(func.nodes.get(*b).map(|n| &n.op), Some(Op::ConstInt(_)))
                );
            collapsible
                && func.nodes.get(t_val).is_some_and(|n| n.ty == ty)
                && func.nodes.get(f_val).is_some_and(|n| n.ty == ty)
        }
        _ => false,
    }
}

fn is_interior_cmp_op(
    func: &Function,
    rid: RegionId,
    ty: ElemTy,
    guarded: &HashSet<NodeId>,
    nid: NodeId,
) -> bool {
    let Some(node) = func.nodes.get(nid) else {
        return false;
    };
    if node.region != rid
        || node.checked_overflow
        || node.ty != ElemTy::Bool
        || guarded.contains(&nid)
    {
        return false;
    }
    matches!(node.op, Op::Cmp(_, a, b)
        if func.nodes.get(a).is_some_and(|n| n.ty == ty)
            && func.nodes.get(b).is_some_and(|n| n.ty == ty))
}

fn op_hw_cost_local(op: &Op) -> u64 {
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
        _ => 0,
    }
}

fn collect_monoid_protected_regions(func: &Function) -> HashSet<RegionId> {
    let mut protected = HashSet::new();
    if !func
        .regions
        .iter()
        .any(|r| matches!(r.kind, RegionKind::ThetaBody { .. }))
    {
        return protected;
    }
    let is_monoid = crate::opt::monoid_vec::diagnose_monoid_eligibility(func).is_ok()
        || crate::opt::monoid_vec::classify_vec_algebra(func).is_ok();
    if !is_monoid {
        return protected;
    }
    let mut stack = Vec::new();
    for (rid, reg) in func.regions.iter().enumerate() {
        if matches!(reg.kind, RegionKind::ThetaBody { .. }) && protected.insert(rid) {
            stack.push(rid);
        }
    }
    while let Some(pr) = stack.pop() {
        for (rid, reg) in func.regions.iter().enumerate() {
            if reg.parent == Some(pr) && protected.insert(rid) {
                stack.push(rid);
            }
        }
    }
    protected
}

fn collect_guarded_nodes(func: &Function) -> HashSet<NodeId> {
    let mut guarded = HashSet::new();
    for reg in &func.regions {
        for (&k, &v) in &reg.proof_guards {
            guarded.insert(k);
            guarded.insert(v);
        }
    }
    guarded
}

fn collect_preorder_regions(func: &Function) -> Vec<RegionId> {
    let mut order = Vec::with_capacity(func.regions.len());
    let mut stack = vec![func.root_region];
    let mut seen = HashSet::new();
    while let Some(rid) = stack.pop() {
        if !seen.insert(rid) {
            continue;
        }
        order.push(rid);
        let mut children = Vec::new();
        for &nid in &func.regions[rid].nodes {
            match &func.nodes[nid].op {
                Op::Gamma { branches, .. } => children.extend(branches.iter().copied()),
                Op::Theta { body, .. } => children.push(*body),
                _ => {}
            }
        }
        for ch in children.into_iter().rev() {
            stack.push(ch);
        }
    }
    order
}

struct IngestCtx<'a> {
    func: &'a Function,
    rid: RegionId,
    ty: ElemTy,
    guarded: &'a HashSet<NodeId>,
    interior: &'a BTreeSet<NodeId>,
    eg: EGraph,
    memo: HashMap<NodeId, usize>,
}

impl IngestCtx<'_> {
    fn ingest(&mut self, nid: NodeId, allow_cmp: bool, depth: usize) -> Result<usize, String> {
        if depth == 0 {
            return Err("cubical region E-Graph ingest depth exceeded".to_owned());
        }
        if let Some(&cid) = self.memo.get(&nid) {
            return Ok(self.eg.find(cid));
        }
        let d = depth - 1;
        let is_data = self.interior.contains(&nid);
        let is_cmp = allow_cmp && is_interior_cmp_op(self.func, self.rid, self.ty, self.guarded, nid);
        let en = if is_data {
            match self.func.nodes[nid].op {
                Op::ConstInt(k) => ENode::Const(k as u64),
                Op::Add(a, b) => ENode::Add(self.ingest(a, false, d)?, self.ingest(b, false, d)?),
                Op::Sub(a, b) => ENode::Sub(self.ingest(a, false, d)?, self.ingest(b, false, d)?),
                Op::Mul(a, b) => ENode::Mul(self.ingest(a, false, d)?, self.ingest(b, false, d)?),
                Op::BitXor(a, b) => {
                    ENode::BitXor(self.ingest(a, false, d)?, self.ingest(b, false, d)?)
                }
                Op::BitAnd(a, b) => {
                    ENode::BitAnd(self.ingest(a, false, d)?, self.ingest(b, false, d)?)
                }
                Op::BitOr(a, b) => {
                    ENode::BitOr(self.ingest(a, false, d)?, self.ingest(b, false, d)?)
                }
                Op::Shl(a, b) => ENode::Shl(self.ingest(a, false, d)?, self.ingest(b, false, d)?),
                Op::Ushr(a, b) => ENode::Ushr(self.ingest(a, false, d)?, self.ingest(b, false, d)?),
                Op::Select { cond, t_val, f_val } => {
                    let c_ok = self.func.nodes[cond].ty == ElemTy::Bool;
                    ENode::Select(
                        self.ingest(cond, c_ok, d)?,
                        self.ingest(t_val, false, d)?,
                        self.ingest(f_val, false, d)?,
                    )
                }
                _ => ENode::Opaque(nid),
            }
        } else if is_cmp
            && let Op::Cmp(k, a, b) = self.func.nodes[nid].op
        {
            ENode::Cmp(k, self.ingest(a, false, d)?, self.ingest(b, false, d)?)
        } else {
            ENode::Opaque(nid)
        };
        let cid = self.eg.add(en);
        self.memo.insert(nid, cid);
        Ok(cid)
    }
}

fn compute_orig_dag_cost(
    func: &Function,
    rid: RegionId,
    ty: ElemTy,
    guarded: &HashSet<NodeId>,
    interior: &BTreeSet<NodeId>,
    roots: &[NodeId],
) -> u64 {
    let mut visited = HashSet::new();
    let mut stack: Vec<(NodeId, bool)> = roots.iter().map(|&r| (r, false)).collect();
    let mut total = 0u64;
    while let Some((nid, allow_cmp)) = stack.pop() {
        if !visited.insert(nid) {
            continue;
        }
        let is_cmp = allow_cmp && is_interior_cmp_op(func, rid, ty, guarded, nid);
        if !interior.contains(&nid) && !is_cmp {
            continue;
        }
        total = total.saturating_add(op_hw_cost_local(&func.nodes[nid].op));
        match func.nodes[nid].op {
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
                stack.push((cond, func.nodes[cond].ty == ElemTy::Bool));
                stack.push((t_val, false));
                stack.push((f_val, false));
            }
            _ => {}
        }
    }
    total
}

fn compute_extracted_dag_cost(
    best: &BTreeMap<usize, (u64, ENode)>,
    roots: &[usize],
) -> Option<u64> {
    let mut visited = HashSet::new();
    let mut stack = roots.to_vec();
    let mut total = 0u64;
    while let Some(cid) = stack.pop() {
        if !visited.insert(cid) {
            continue;
        }
        let (_, nd) = best.get(&cid)?;
        total = total.saturating_add(enode_hw_cost(nd));
        for ch in nd.children().into_iter().flatten() {
            stack.push(ch);
        }
    }
    Some(total)
}

struct ValCtx<'a> {
    func: &'a Function,
    rid: RegionId,
    pos_in_reg: &'a HashMap<NodeId, usize>,
    root_pos: usize,
    carrier_ty: ElemTy,
    best: &'a BTreeMap<usize, (u64, ENode)>,
    visiting: HashSet<usize>,
    visited: HashSet<(usize, ElemTy)>,
}

impl ValCtx<'_> {
    fn check(&mut self, cid: usize, expected_ty: ElemTy, depth: usize) -> bool {
        if depth == 0 {
            return false;
        }
        if self.visited.contains(&(cid, expected_ty)) {
            return true;
        }
        if !self.visiting.insert(cid) {
            return false;
        }
        let Some((_, nd)) = self.best.get(&cid) else {
            self.visiting.remove(&cid);
            return false;
        };
        let d = depth - 1;
        let ty = self.carrier_ty;
        let ok = match *nd {
            ENode::Param(_) => false,
            ENode::Const(_) => expected_ty == ty || expected_ty == ElemTy::Bool,
            ENode::Opaque(orig) => match self.func.nodes.get(orig) {
                Some(on) => {
                    let dom_ok = if on.region == self.rid {
                        self.pos_in_reg
                            .get(&orig)
                            .map_or(self.func.regions[self.rid].arguments.contains(&orig), |&p| {
                                p < self.root_pos
                            })
                    } else {
                        true
                    };
                    dom_ok && on.ty == expected_ty
                }
                None => false,
            },
            ENode::Add(a, b)
            | ENode::Sub(a, b)
            | ENode::Mul(a, b)
            | ENode::BitXor(a, b)
            | ENode::BitAnd(a, b)
            | ENode::BitOr(a, b) => expected_ty == ty && self.check(a, ty, d) && self.check(b, ty, d),
            ENode::Shl(a, b) | ENode::Ushr(a, b) => {
                expected_ty == ty
                    && matches!(self.best.get(&b), Some((_, ENode::Const(k))) if *k < 64)
                    && self.check(a, ty, d)
            }
            ENode::Cmp(_, a, b) => {
                expected_ty == ElemTy::Bool && self.check(a, ty, d) && self.check(b, ty, d)
            }
            ENode::Select(c, t, f) => {
                let cty = match self.best.get(&c).map(|(_, x)| x) {
                    Some(ENode::Cmp(_, _, _)) => ElemTy::Bool,
                    Some(ENode::Opaque(orig)) => self.func.nodes.get(*orig).map_or(ty, |n| n.ty),
                    _ => ty,
                };
                expected_ty == ty
                    && self.check(c, cty, d)
                    && self.check(t, ty, d)
                    && self.check(f, ty, d)
            }
        };
        self.visiting.remove(&cid);
        if ok {
            self.visited.insert((cid, expected_ty));
        }
        ok
    }
}

fn validate_extracted_root(
    func: &Function,
    rid: RegionId,
    pos_in_reg: &HashMap<NodeId, usize>,
    root_nid: NodeId,
    root_cid: usize,
    carrier_ty: ElemTy,
    best: &BTreeMap<usize, (u64, ENode)>,
) -> bool {
    let Some((_, root_nd)) = best.get(&root_cid) else {
        return false;
    };
    if let ENode::Opaque(orig) = *root_nd {
        let Some(on) = func.nodes.get(orig) else {
            return false;
        };
        if !on.op.is_pure()
            || matches!(on.op, Op::HostEffect { .. })
            || on.ty != func.nodes[root_nid].ty
        {
            return false;
        }
    }
    let mut ctx = ValCtx {
        func,
        rid,
        pos_in_reg,
        root_pos: pos_in_reg.get(&root_nid).copied().unwrap_or(usize::MAX),
        carrier_ty,
        best,
        visiting: HashSet::new(),
        visited: HashSet::new(),
    };
    ctx.check(root_cid, carrier_ty, MAX_RECURSION_DEPTH)
}

fn saturate_egraph(
    eg: &mut EGraph,
    rules: &[RewriteRule],
    cfg: &CubicalEGraphConfig,
) -> (usize, usize, Vec<String>) {
    let mut merges_applied = 0usize;
    let mut constant_folds = 0usize;
    let mut applied_laws: Vec<String> = Vec::new();
    let max_iters = cfg.max_iters.max(1);
    if cfg.fold_constants {
        let folded = eg.fold_constants(cfg.max_enodes);
        constant_folds += folded;
        merges_applied += folded;
    }
    for _ in 0..max_iters {
        let classes_before = eg.num_classes();
        let enodes_before = eg.total_enodes();
        let mut pending = Vec::new();
        let max_pending = cfg.max_enodes.saturating_mul(2).max(64);
        let class_ids: Vec<usize> = eg.classes.keys().copied().collect();
        'match_loop: for rule in rules {
            for &cid in &class_ids {
                for s in rules::ematch(eg, &rule.lhs, cid, &BTreeMap::new(), rules::MAX_PAT_DEPTH) {
                    pending.push((cid, &rule.rhs, s, rule.name.as_str()));
                    if pending.len() >= max_pending {
                        break 'match_loop;
                    }
                }
                if rule.bidirectional {
                    for s in
                        rules::ematch(eg, &rule.rhs, cid, &BTreeMap::new(), rules::MAX_PAT_DEPTH)
                    {
                        pending.push((cid, &rule.lhs, s, rule.name.as_str()));
                        if pending.len() >= max_pending {
                            break 'match_loop;
                        }
                    }
                }
            }
        }
        let mut iter_merges = 0usize;
        for (cid, rhs_pat, subst, law_name) in pending {
            if eg.total_enodes() >= cfg.max_enodes {
                break;
            }
            if let Some(new_cid) = rules::instantiate(
                eg,
                rhs_pat,
                &subst,
                cfg.max_enodes,
                rules::MAX_PAT_DEPTH,
            ) && eg.union(cid, new_cid)
            {
                iter_merges += 1;
                if !applied_laws.iter().any(|n| n == law_name) {
                    applied_laws.push(law_name.to_owned());
                }
            }
        }
        iter_merges += eg.rebuild();
        if cfg.fold_constants {
            let folded = eg.fold_constants(cfg.max_enodes);
            constant_folds += folded;
            iter_merges += folded;
        }
        merges_applied += iter_merges;
        if iter_merges == 0
            && eg.num_classes() == classes_before
            && eg.total_enodes() == enodes_before
        {
            break;
        }
    }
    (merges_applied, constant_folds, applied_laws)
}

fn has_cubical_opportunity(func: &Function, interior: &BTreeSet<NodeId>) -> bool {
    let is_const = |id: NodeId| matches!(func.nodes.get(id).map(|n| &n.op), Some(Op::ConstInt(_)));
    let is_zero = |id: NodeId| matches!(func.nodes.get(id).map(|n| &n.op), Some(Op::ConstInt(0)));
    let is_add_sub_const = |id: NodeId| match func.nodes.get(id).map(|n| &n.op) {
        Some(Op::Add(x, y) | Op::Sub(x, y)) => is_const(*x) || is_const(*y),
        _ => false,
    };
    let mut seen_ops: HashSet<(u8, NodeId, NodeId)> = HashSet::new();
    let mut mul_count = 0usize;
    for &nid in interior {
        match func.nodes[nid].op {
            Op::Mul(a, b) => {
                mul_count += 1;
                if mul_count >= 2 || is_const(a) || is_const(b) {
                    return true;
                }
            }
            Op::Select { cond, t_val, f_val } => {
                let cmp_consts = matches!(
                    func.nodes.get(cond).map(|n| &n.op),
                    Some(Op::Cmp(_, x, y)) if is_const(*x) && is_const(*y)
                );
                if t_val == f_val || is_const(cond) || cmp_consts {
                    return true;
                }
            }
            Op::Add(a, b) => {
                if is_zero(a)
                    || is_zero(b)
                    || (is_const(a) && is_const(b))
                    || (is_const(a) && is_add_sub_const(b))
                    || (is_const(b) && is_add_sub_const(a))
                    || !seen_ops.insert((0, a.min(b), a.max(b)))
                {
                    return true;
                }
            }
            Op::Sub(a, b) => {
                if a == b
                    || is_zero(b)
                    || (is_const(a) && is_const(b))
                    || (is_const(b) && is_add_sub_const(a))
                {
                    return true;
                }
            }
            Op::BitXor(a, b) => {
                if a == b
                    || is_zero(a)
                    || is_zero(b)
                    || (is_const(a) && is_const(b))
                    || !seen_ops.insert((1, a.min(b), a.max(b)))
                {
                    return true;
                }
            }
            Op::BitAnd(a, b) => {
                if a == b
                    || is_zero(a)
                    || is_zero(b)
                    || (is_const(a) && is_const(b))
                    || !seen_ops.insert((2, a.min(b), a.max(b)))
                {
                    return true;
                }
            }
            Op::BitOr(a, b) => {
                if a == b
                    || is_zero(a)
                    || is_zero(b)
                    || (is_const(a) && is_const(b))
                    || !seen_ops.insert((3, a.min(b), a.max(b)))
                {
                    return true;
                }
            }
            Op::Shl(a, b) | Op::Ushr(a, b) => {
                if is_zero(b) || (is_const(a) && is_const(b)) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn build_carrier_plan(
    func: &Function,
    rid: RegionId,
    carrier_ty: ElemTy,
    guarded: &HashSet<NodeId>,
    ext_used: &HashSet<NodeId>,
    rules: &[RewriteRule],
    cfg: &CubicalEGraphConfig,
) -> Result<Option<CarrierPlan>, String> {
    let reg = &func.regions[rid];
    let mut interior = BTreeSet::new();
    let mut pos_in_reg = HashMap::new();
    for (idx, &nid) in reg.nodes.iter().enumerate() {
        pos_in_reg.insert(nid, idx);
        if is_interior_data_op(func, rid, carrier_ty, guarded, nid) {
            interior.insert(nid);
        }
    }
    if interior.is_empty() || interior.len() > 192 || !has_cubical_opportunity(func, &interior) {
        return Ok(None);
    }

    let mut external_nodes = ext_used.clone();
    external_nodes.extend(reg.results.iter().copied());
    for &nid in &reg.nodes {
        if !interior.contains(&nid) {
            let mut ops = Vec::new();
            func.nodes[nid].op.operands(&mut ops);
            external_nodes.extend(ops);
        }
    }
    let roots: Vec<NodeId> = reg
        .nodes
        .iter()
        .copied()
        .filter(|&nid| {
            interior.contains(&nid)
                && external_nodes.contains(&nid)
                && !matches!(func.nodes[nid].op, Op::ConstInt(_))
        })
        .collect();
    if roots.is_empty() {
        return Ok(None);
    }

    let cost_before = compute_orig_dag_cost(func, rid, carrier_ty, guarded, &interior, &roots);
    if cost_before == 0 {
        return Ok(None);
    }

    let mut icx = IngestCtx {
        func,
        rid,
        ty: carrier_ty,
        guarded,
        interior: &interior,
        eg: EGraph::new(),
        memo: HashMap::new(),
    };
    let mut root_cids = BTreeMap::new();
    for &r in &roots {
        root_cids.insert(r, icx.ingest(r, false, MAX_RECURSION_DEPTH)?);
    }
    let _ = icx.eg.rebuild();
    let (merges_applied, constant_folds, applied_laws) = saturate_egraph(&mut icx.eg, rules, cfg);

    let mut final_cids = BTreeMap::new();
    for (&r, &cid) in &root_cids {
        final_cids.insert(r, icx.eg.find(cid));
    }
    let any_root = *final_cids.values().next().unwrap_or(&0);
    let (_, best) = extract_min_cost(&icx.eg, any_root);

    let mut active_cids = Vec::with_capacity(final_cids.len());
    for (&r, &fcid) in &final_cids {
        if !validate_extracted_root(func, rid, &pos_in_reg, r, fcid, carrier_ty, &best) {
            return Ok(None);
        }
        active_cids.push(fcid);
    }
    let Some(cost_after) = compute_extracted_dag_cost(&best, &active_cids) else {
        return Ok(None);
    };
    if cost_after >= cost_before {
        return Ok(None);
    }

    Ok(Some(CarrierPlan {
        carrier_ty,
        roots,
        root_cids: final_cids,
        interior,
        best,
        cost_before,
        cost_after,
        merges_applied,
        constant_folds,
        applied_laws,
    }))
}

struct EmitCtx<'a> {
    out: &'a mut Function,
    rid: RegionId,
    ty: ElemTy,
    best: &'a BTreeMap<usize, (u64, ENode)>,
    in_to_out: &'a BTreeMap<NodeId, NodeId>,
    memo: &'a mut HashMap<(usize, ElemTy), NodeId>,
}

impl EmitCtx<'_> {
    fn emit_bin(
        &mut self,
        a: usize,
        b: usize,
        d: usize,
        mk: fn(NodeId, NodeId) -> Op,
    ) -> Result<NodeId, String> {
        let na = self.emit(a, self.ty, d)?;
        let nb = self.emit(b, self.ty, d)?;
        Ok(self.out.push_node(self.rid, self.ty, mk(na, nb)))
    }

    fn emit(&mut self, cid: usize, expected_ty: ElemTy, depth: usize) -> Result<NodeId, String> {
        if depth == 0 {
            return Err("cubical region emit depth exceeded".to_owned());
        }
        if let Some(&existing) = self.memo.get(&(cid, expected_ty)) {
            return Ok(existing);
        }
        let (_, nd) = self
            .best
            .get(&cid)
            .ok_or_else(|| format!("missing extracted ENode for eclass {cid}"))?;
        let d = depth - 1;
        let nid = match *nd {
            ENode::Param(i) => return Err(format!("unexpected Param({i}) in region emitter")),
            ENode::Opaque(orig) => *self
                .in_to_out
                .get(&orig)
                .ok_or_else(|| format!("opaque node {orig} missing from in_to_out map"))?,
            ENode::Const(k) => {
                let val = if expected_ty == ElemTy::Bool {
                    i64::from(k != 0)
                } else {
                    k as i64
                };
                self.out.push_node(self.rid, expected_ty, Op::ConstInt(val))
            }
            ENode::Add(a, b) => self.emit_bin(a, b, d, Op::Add)?,
            ENode::Sub(a, b) => self.emit_bin(a, b, d, Op::Sub)?,
            ENode::Mul(a, b) => self.emit_bin(a, b, d, Op::Mul)?,
            ENode::BitXor(a, b) => self.emit_bin(a, b, d, Op::BitXor)?,
            ENode::BitAnd(a, b) => self.emit_bin(a, b, d, Op::BitAnd)?,
            ENode::BitOr(a, b) => self.emit_bin(a, b, d, Op::BitOr)?,
            ENode::Shl(a, b) => self.emit_bin(a, b, d, Op::Shl)?,
            ENode::Ushr(a, b) => self.emit_bin(a, b, d, Op::Ushr)?,
            ENode::Cmp(kind, a, b) => {
                let na = self.emit(a, self.ty, d)?;
                let nb = self.emit(b, self.ty, d)?;
                self.out
                    .push_node(self.rid, ElemTy::Bool, Op::Cmp(kind, na, nb))
            }
            ENode::Select(c, t, f) => {
                let cty = match self.best.get(&c).map(|(_, x)| x) {
                    Some(ENode::Cmp(_, _, _)) => ElemTy::Bool,
                    Some(ENode::Opaque(orig)) => self
                        .in_to_out
                        .get(orig)
                        .map_or(self.ty, |&m| self.out.nodes[m].ty),
                    _ => self.ty,
                };
                let nc = self.emit(c, cty, d)?;
                let nt = self.emit(t, self.ty, d)?;
                let nf = self.emit(f, self.ty, d)?;
                self.out.push_node(
                    self.rid,
                    self.ty,
                    Op::Select {
                        cond: nc,
                        t_val: nt,
                        f_val: nf,
                    },
                )
            }
        };
        self.memo.insert((cid, expected_ty), nid);
        Ok(nid)
    }
}

fn identity_result(func: &Function) -> CubicalRegionOptResult {
    let id_map: BTreeMap<NodeId, NodeId> = (0..func.nodes.len()).map(|i| (i, i)).collect();
    CubicalRegionOptResult {
        func: func.clone(),
        trace: RewriteTrace::default(),
        in_to_out_node: id_map.clone(),
        out_to_in_node: id_map,
        changed: false,
        regions_rewritten: 0,
        cost_before: 0,
        cost_after: 0,
        merges_applied: 0,
        constant_folds: 0,
        applied_laws: Vec::new(),
    }
}

/// Optimizes pure homogeneous 64-bit integer (`I64`/`U64`) sub-DAGs across all
/// non-protected regions (`root_region`, `Theta` bodies, and `Gamma` branches)
/// using cyclic Cubical Path-Law E-Graph saturation with strict cost descent.
pub fn optimize_regions_with_cubical_egraph(
    func: &Function,
    rules: &[RewriteRule],
    cfg: &CubicalEGraphConfig,
) -> Result<CubicalRegionOptResult, String> {
    func.validate()
        .map_err(|e| format!("invalid input RVSDG function: {e:?}"))?;
    if rules.is_empty() && !cfg.fold_constants {
        return Ok(identity_result(func));
    }

    let protected = collect_monoid_protected_regions(func);
    let guarded = collect_guarded_nodes(func);
    let order = collect_preorder_regions(func);

    let mut cross_region_used: Vec<HashSet<NodeId>> = vec![HashSet::new(); func.regions.len()];
    for (rid, reg) in func.regions.iter().enumerate() {
        for &res in &reg.results {
            if let Some(rn) = func.nodes.get(res)
                && rn.region != rid
            {
                cross_region_used[rn.region].insert(res);
            }
        }
        for &nid in &reg.nodes {
            let mut ops = Vec::new();
            func.nodes[nid].op.operands(&mut ops);
            for op_id in ops {
                if let Some(on) = func.nodes.get(op_id)
                    && on.region != rid
                {
                    cross_region_used[on.region].insert(op_id);
                }
            }
        }
    }

    let mut plans_by_region: BTreeMap<RegionId, Vec<CarrierPlan>> = BTreeMap::new();
    let (mut total_before, mut total_after) = (0u64, 0u64);
    let (mut total_merges, mut total_folds) = (0usize, 0usize);
    let mut applied_laws: Vec<String> = Vec::new();

    for &rid in &order {
        if protected.contains(&rid) {
            continue;
        }
        let mut reg_plans = Vec::new();
        for carrier_ty in [ElemTy::I64, ElemTy::U64] {
            if let Some(plan) = build_carrier_plan(
                func,
                rid,
                carrier_ty,
                &guarded,
                &cross_region_used[rid],
                rules,
                cfg,
            )? {
                total_before = total_before.saturating_add(plan.cost_before);
                total_after = total_after.saturating_add(plan.cost_after);
                total_merges += plan.merges_applied;
                total_folds += plan.constant_folds;
                for law in &plan.applied_laws {
                    if !applied_laws.iter().any(|x| x == law) {
                        applied_laws.push(law.clone());
                    }
                }
                reg_plans.push(plan);
            }
        }
        if !reg_plans.is_empty() {
            plans_by_region.insert(rid, reg_plans);
        }
    }

    if plans_by_region.is_empty() || total_after >= total_before {
        return Ok(identity_result(func));
    }

    let mut out = Function::new(func.name.clone());
    out.params = func.params.clone();
    out.bufs = func.bufs.clone();
    out.return_tys = func.return_tys.clone();
    out.root_region = func.root_region;
    out.regions = func
        .regions
        .iter()
        .map(|r| Region {
            id: r.id,
            parent: r.parent,
            kind: r.kind,
            arguments: Vec::new(),
            nodes: Vec::new(),
            results: Vec::new(),
            proof_guards: BTreeMap::new(),
        })
        .collect();

    let mut in_to_out: BTreeMap<NodeId, NodeId> = BTreeMap::new();
    let mut out_to_in: BTreeMap<NodeId, NodeId> = BTreeMap::new();
    let mut trace = RewriteTrace::default();
    let mut regions_rewritten = 0usize;

    for &rid in &order {
        let old_reg = &func.regions[rid];
        for &old_arg in &old_reg.arguments {
            let n = &func.nodes[old_arg];
            let new_arg = out.add_region_arg(rid, n.ty, n.domain_hint);
            in_to_out.insert(old_arg, new_arg);
            out_to_in.entry(new_arg).or_insert(old_arg);
        }

        let reg_plans = plans_by_region.get(&rid);
        let mut root_lookup: HashMap<NodeId, (usize, usize)> = HashMap::new();
        let mut drop_interior: HashSet<NodeId> = HashSet::new();
        let mut emit_memos: Vec<HashMap<(usize, ElemTy), NodeId>> = Vec::new();
        if let Some(plans) = reg_plans {
            regions_rewritten += 1;
            for (pidx, plan) in plans.iter().enumerate() {
                emit_memos.push(HashMap::new());
                for &int_nid in &plan.interior {
                    if !matches!(func.nodes[int_nid].op, Op::ConstInt(_)) {
                        drop_interior.insert(int_nid);
                    }
                }
                for &r_nid in &plan.roots {
                    root_lookup.insert(r_nid, (pidx, plan.root_cids[&r_nid]));
                }
            }
        }

        for &old_nid in &old_reg.nodes {
            if let Some(&(pidx, fcid)) = root_lookup.get(&old_nid) {
                let plan = &reg_plans.expect("plan present")[pidx];
                let mut ecx = EmitCtx {
                    out: &mut out,
                    rid,
                    ty: plan.carrier_ty,
                    best: &plan.best,
                    in_to_out: &in_to_out,
                    memo: &mut emit_memos[pidx],
                };
                let new_nid = ecx.emit(fcid, plan.carrier_ty, MAX_RECURSION_DEPTH)?;
                in_to_out.insert(old_nid, new_nid);
                out_to_in.entry(new_nid).or_insert(old_nid);
                trace.steps.push(RewriteStep {
                    region: rid,
                    before_node: old_nid,
                    after_node: new_nid,
                    axiom: AxiomId::IsleBasisRule,
                    side_conditions: Vec::<SideCondition>::new(),
                });
                continue;
            }
            if drop_interior.contains(&old_nid) {
                continue;
            }
            let old_node = &func.nodes[old_nid];
            let mut new_op = old_node.op.clone();
            remap_op_ids(&mut new_op, |id| *in_to_out.get(&id).unwrap_or(&id));
            let new_nid = out.push_node_checked(rid, old_node.ty, new_op, old_node.checked_overflow);
            out.nodes[new_nid].domain_hint = old_node.domain_hint;
            in_to_out.insert(old_nid, new_nid);
            out_to_in.entry(new_nid).or_insert(old_nid);
        }

        let new_results = old_reg
            .results
            .iter()
            .map(|r| *in_to_out.get(r).unwrap_or(r))
            .collect();
        out.set_results(rid, new_results);
        for (&gk, &gv) in &old_reg.proof_guards {
            if let (Some(&nk), Some(&nv)) = (in_to_out.get(&gk), in_to_out.get(&gv)) {
                out.regions[rid].proof_guards.insert(nk, nv);
            }
        }
    }

    out.validate()
        .map_err(|e| format!("cubical region pass emitted invalid RVSDG: {e:?}"))?;

    Ok(CubicalRegionOptResult {
        func: out,
        trace,
        in_to_out_node: in_to_out,
        out_to_in_node: out_to_in,
        changed: true,
        regions_rewritten,
        cost_before: total_before,
        cost_after: total_after,
        merges_applied: total_merges,
        constant_folds: total_folds,
        applied_laws,
    })
}

fn region_hot_path_laws() -> Vec<RewriteRule> {
    builtin_cubical_laws()
        .into_iter()
        .filter(|r| r.name != "cubical-select-cmp-ne-eq")
        .map(|mut r| {
            if matches!(
                r.name.as_str(),
                "cubical-add-zero-r"
                    | "cubical-sub-zero-r"
                    | "cubical-mul-one-r"
                    | "cubical-mul-two-add"
                    | "cubical-distrib-r"
            ) {
                r.bidirectional = false;
            }
            r
        })
        .collect()
}

/// Thin helper called by `src/opt/mod.rs` BEFORE `aegraph` saturation so
/// distributive factoring (`a*c + b*c -> (a+b)*c`) and bitwise/select laws
/// run at full algebraic rank before `aegraph` strength-reduces small muls.
pub(crate) fn run_cubical_then_aegraph(
    work_func: &Function,
    work_fix: &crate::opt::fixpoint::FunctionFixpoint,
    enable_cubical: bool,
) -> Result<(MappedOptimizedFunction, bool), DangerSignal> {
    if !enable_cubical {
        let ae = crate::opt::aegraph::optimize_function_with_map_prevalidated(work_func, work_fix)?;
        return Ok((ae, false));
    }
    let laws = region_hot_path_laws();
    let cfg = CubicalEGraphConfig {
        max_iters: 4,
        max_enodes: 512,
        fold_constants: true,
    };
    let cub = optimize_regions_with_cubical_egraph(work_func, &laws, &cfg)
        .map_err(|detail| DangerSignal::MalformedBinary { detail })?;
    if !cub.changed {
        let ae = crate::opt::aegraph::optimize_function_with_map_prevalidated(work_func, work_fix)?;
        return Ok((ae, false));
    }
    let cub_fix = crate::opt::fixpoint::analyze_function_prevalidated(&cub.func)?;
    let ae = crate::opt::aegraph::optimize_function_with_map_prevalidated(&cub.func, &cub_fix)?;
    let cub_id: BTreeMap<NodeId, NodeId> = (0..cub.func.nodes.len()).map(|i| (i, i)).collect();
    let work_id: BTreeMap<NodeId, NodeId> = (0..work_func.nodes.len()).map(|i| (i, i)).collect();
    let raw = crate::opt::compose_traces(
        work_func,
        &cub.func,
        &ae.func,
        &cub.trace,
        &RewriteTrace::default(),
        &ae.trace,
        &work_id,
        &cub_id,
        &cub.out_to_in_node,
        &ae.in_to_out_node,
    );
    let mut trace = RewriteTrace::default();
    for step in raw.steps {
        if step.axiom == AxiomId::IsleBasisRule {
            let (Some(b), Some(a)) = (
                work_func.nodes.get(step.before_node),
                ae.func.nodes.get(step.after_node),
            ) else {
                continue;
            };
            if b.region != a.region
                || b.ty != a.ty
                || b.op.is_pure() != a.op.is_pure()
                || matches!(b.op, Op::HostEffect { .. })
                || matches!(a.op, Op::HostEffect { .. })
            {
                continue;
            }
        }
        trace.steps.push(step);
    }

    let in_to_out_node = cub
        .in_to_out_node
        .iter()
        .filter_map(|(&in_id, &mid_id)| {
            ae.in_to_out_node
                .get(&mid_id)
                .map(|&out_id| (in_id, out_id))
        })
        .collect();
    let out_to_in_node = ae
        .out_to_in_node
        .iter()
        .filter_map(|(&out_id, &mid_id)| {
            cub.out_to_in_node
                .get(&mid_id)
                .map(|&in_id| (out_id, in_id))
        })
        .collect();

    Ok((
        MappedOptimizedFunction {
            func: ae.func,
            trace,
            in_to_out_node,
            out_to_in_node,
        },
        true,
    ))
}
