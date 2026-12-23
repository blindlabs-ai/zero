// Copyright 2026 BlindLabs
//! Region-local E-Graph ingestion, carrier-sound saturation, plan construction
//! (strict Zen 2 energy descent), hot-path rule selection, and RVSDG emission.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::ir::{ElemTy, Function, NodeId, Op, RegionId};

use super::extract::{MAX_RECURSION_DEPTH, enode_zen2_energy_pj, extract_min_cost_with};
use super::region_cost::{
    compute_extracted_dag_energy_pj, compute_orig_dag_energy_pj, has_cubical_opportunity,
    is_interior_cmp_op, is_interior_data_op, validate_extracted_root,
};
use super::rules::{self, RewriteRule, builtin_cubical_laws};
use super::{CubicalEGraphConfig, EGraph, ENode};

pub(crate) struct CarrierPlan {
    pub(crate) carrier_ty: ElemTy,
    pub(crate) roots: Vec<NodeId>,
    pub(crate) root_cids: BTreeMap<NodeId, usize>,
    pub(crate) interior: BTreeSet<NodeId>,
    pub(crate) best: BTreeMap<usize, (u64, ENode)>,
    pub(crate) cost_before: u64,
    pub(crate) cost_after: u64,
    pub(crate) merges_applied: usize,
    pub(crate) constant_folds: usize,
    pub(crate) applied_laws: Vec<String>,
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
                Op::ConstInt(k) => ENode::Const(self.ty.cast_i64(k) as u64),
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

fn saturate_egraph_for_ty(
    eg: &mut EGraph,
    ty: ElemTy,
    rules: &[RewriteRule],
    cfg: &CubicalEGraphConfig,
) -> (usize, usize, Vec<String>) {
    let mut merges_applied = 0usize;
    let mut constant_folds = 0usize;
    let mut applied_laws: Vec<String> = Vec::new();
    let max_iters = cfg.max_iters.max(1);
    if cfg.fold_constants {
        let folded = eg.fold_constants_for_ty(ty, cfg.max_enodes);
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
            let folded = eg.fold_constants_for_ty(ty, cfg.max_enodes);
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

pub(crate) fn build_carrier_plan(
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
    if interior.is_empty()
        || interior.len() > 192
        || !has_cubical_opportunity(func, carrier_ty, &interior)
    {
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

    let cost_before =
        compute_orig_dag_energy_pj(func, rid, carrier_ty, guarded, &interior, &roots);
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
    let (merges_applied, constant_folds, applied_laws) =
        saturate_egraph_for_ty(&mut icx.eg, carrier_ty, rules, cfg);

    let mut final_cids = BTreeMap::new();
    for (&r, &cid) in &root_cids {
        final_cids.insert(r, icx.eg.find(cid));
    }
    let any_root = *final_cids.values().next().unwrap_or(&0);
    let (_, best) = extract_min_cost_with(&icx.eg, any_root, enode_zen2_energy_pj);

    let mut active_cids = Vec::with_capacity(final_cids.len());
    for (&r, &fcid) in &final_cids {
        if !validate_extracted_root(func, rid, &pos_in_reg, r, fcid, carrier_ty, &best) {
            return Ok(None);
        }
        active_cids.push(fcid);
    }
    let Some(cost_after) = compute_extracted_dag_energy_pj(&best, &active_cids) else {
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

pub(crate) struct EmitCtx<'a> {
    pub(crate) out: &'a mut Function,
    pub(crate) rid: RegionId,
    pub(crate) ty: ElemTy,
    pub(crate) best: &'a BTreeMap<usize, (u64, ENode)>,
    pub(crate) in_to_out: &'a BTreeMap<NodeId, NodeId>,
    pub(crate) memo: &'a mut HashMap<(usize, ElemTy), NodeId>,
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

    pub(crate) fn emit(
        &mut self,
        cid: usize,
        expected_ty: ElemTy,
        depth: usize,
    ) -> Result<NodeId, String> {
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
                    expected_ty.cast_i64(k as i64)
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

/// Non-expanding hot-path rule basis for `run_cubical_then_aegraph`.
pub(crate) fn region_hot_path_laws() -> Vec<RewriteRule> {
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
                    | "cubical-distrib-sub-r"
                    | "cubical-mul-three-shl-add"
                    | "cubical-xor-cancel-r"
                    | "cubical-and-absorb"
                    | "cubical-or-absorb"
            ) {
                r.bidirectional = false;
            }
            r
        })
        .collect()
}
