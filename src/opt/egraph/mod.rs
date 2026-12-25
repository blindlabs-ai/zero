// Copyright 2026 BlindLabs
//! General Cubical Path-Law Cyclic E-Graph Optimizer (`zero::opt::egraph`).
//!
//! Promotes the cyclic Cubical Path-Law E-Graph architecture into a first-class
//! RVSDG optimization pass over pure scalar, bitwise, shift, comparison, and
//! select operations in exact modular `u64` (`Z/2^64Z`) semantics:
//! - `mod.rs`: Public API, `ENode`, `UnionFind`, `EGraph` with congruence closure
//!   and exact carrier-parameterized modular constant folding (`I64`/`U64`/`I32`/`U32`/`U8`).
//! - `rules.rs`: Built-in Cubical-Agda-verified rewrite rule basis, `AgdaPathLaw`
//!   adapter, e-matching, and budget-guarded instantiation.
//! - `extract.rs`: Bottom-up Knaster-Tarski minimum-cost extractor with cycle and
//!   Zen 2 switching-energy (`pJ`) cost models and DAG-preserving RVSDG emission.
//! - `region_cost.rs`, `region_rewrite.rs`, `region_pass.rs`: Multi-width region-local
//!   cyclic E-Graph pass with strict Zen 2 energy descent.

#![forbid(unsafe_code)]

pub mod extract;
pub mod region_cost;
pub mod region_pass;
pub mod region_rewrite;
pub mod rules;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;

use crate::fe::agda::extract_agda_path_laws;
use crate::ir::{CmpKind, ElemTy, Function, NodeId, ValueDomain};

pub use extract::{
    enode_hw_cost, enode_zen2_energy_pj, extract_min_cost_with, rvsdg_dag_cost, rvsdg_tree_cost,
};
pub use region_pass::{CubicalRegionOptResult, optimize_regions_with_cubical_egraph};
pub use rules::{
    EPat, RewriteRule, agda_laws_to_rewrite_rules, builtin_cubical_laws, from_agda_path_law,
};

/// Configuration budgets for cyclic Cubical E-Graph saturation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CubicalEGraphConfig {
    /// Maximum saturation iterations before stopping.
    pub max_iters: usize,
    /// Maximum total e-nodes allowed across all e-classes.
    pub max_enodes: usize,
    /// Enable exact modular `Z/2^64Z` constant folding during saturation.
    pub fold_constants: bool,
}

impl Default for CubicalEGraphConfig {
    fn default() -> Self {
        Self {
            max_iters: 16,
            max_enodes: 4096,
            fold_constants: true,
        }
    }
}

/// Receipt emitted by [`optimize_function_with_cubical_egraph`] and
/// [`optimize_function_with_agda_file`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CubicalOptReceipt {
    pub rules_loaded: usize,
    pub iterations: usize,
    pub converged: bool,
    pub eclasses: usize,
    pub enodes: usize,
    pub merges_applied: usize,
    pub constant_folds: usize,
    pub cost_before: u64,
    pub cost_after: u64,
    pub nodes_before: usize,
    pub nodes_after: usize,
    pub applied_laws: Vec<String>,
}

/// Pure scalar/bitwise/shift/comparison/select E-Node over modular `u64` (`Z/2^64Z`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ENode {
    Param(usize),
    Const(u64),
    Opaque(NodeId),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    BitXor(usize, usize),
    BitAnd(usize, usize),
    BitOr(usize, usize),
    Shl(usize, usize),
    Ushr(usize, usize),
    Cmp(CmpKind, usize, usize),
    Select(usize, usize, usize),
}

impl ENode {
    pub(crate) fn canonicalize(&self, uf: &mut UnionFind) -> Self {
        match *self {
            Self::Param(i) => Self::Param(i),
            Self::Const(k) => Self::Const(k),
            Self::Opaque(id) => Self::Opaque(id),
            Self::Add(a, b) => Self::Add(uf.find(a), uf.find(b)),
            Self::Sub(a, b) => Self::Sub(uf.find(a), uf.find(b)),
            Self::Mul(a, b) => Self::Mul(uf.find(a), uf.find(b)),
            Self::BitXor(a, b) => Self::BitXor(uf.find(a), uf.find(b)),
            Self::BitAnd(a, b) => Self::BitAnd(uf.find(a), uf.find(b)),
            Self::BitOr(a, b) => Self::BitOr(uf.find(a), uf.find(b)),
            Self::Shl(a, b) => Self::Shl(uf.find(a), uf.find(b)),
            Self::Ushr(a, b) => Self::Ushr(uf.find(a), uf.find(b)),
            Self::Cmp(k, a, b) => Self::Cmp(k, uf.find(a), uf.find(b)),
            Self::Select(c, t, f) => Self::Select(uf.find(c), uf.find(t), uf.find(f)),
        }
    }

    pub(crate) fn children(&self) -> [Option<usize>; 3] {
        match *self {
            Self::Param(_) | Self::Const(_) | Self::Opaque(_) => [None, None, None],
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::BitXor(a, b)
            | Self::BitAnd(a, b)
            | Self::BitOr(a, b)
            | Self::Shl(a, b)
            | Self::Ushr(a, b)
            | Self::Cmp(_, a, b) => [Some(a), Some(b), None],
            Self::Select(c, t, f) => [Some(c), Some(t), Some(f)],
        }
    }
}

/// Deterministic Union-Find with path halving and smaller-root tie breaking.
pub(crate) struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    pub(crate) fn new() -> Self {
        Self { parent: Vec::new() }
    }

    pub(crate) fn make_set(&mut self) -> usize {
        let id = self.parent.len();
        self.parent.push(id);
        id
    }

    pub(crate) fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            let gp = self.parent[p];
            self.parent[x] = gp;
            x = gp;
        }
        x
    }

    pub(crate) fn find_ro(&self, mut x: usize) -> usize {
        while self.parent[x] != x {
            x = self.parent[x];
        }
        x
    }

    pub(crate) fn union(&mut self, a: usize, b: usize) -> (usize, bool) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return (ra, false);
        }
        if ra < rb {
            self.parent[rb] = ra;
            (ra, true)
        } else {
            self.parent[ra] = rb;
            (rb, true)
        }
    }
}

/// Canonicalizes a 64-bit bit-pattern under `ty`'s width and signedness, matching
/// `src/ir/rvsdg/eval.rs` (`node.ty.cast_i64(val)`).
#[inline]
pub(crate) fn canon_for_ty(ty: ElemTy, val: u64) -> u64 {
    ty.cast_i64(val as i64) as u64
}

/// Exact comparison semantics over `u64` matching `eval_rvsdg_scalar_i64`.
#[inline]
pub(crate) fn eval_cmp_u64(kind: CmpKind, a: u64, b: u64) -> bool {
    match kind {
        CmpKind::Eq => a == b,
        CmpKind::Ne => a != b,
        CmpKind::Lt => (a as i64) < (b as i64),
        CmpKind::Le => (a as i64) <= (b as i64),
        CmpKind::Gt => (a as i64) > (b as i64),
        CmpKind::Ge => (a as i64) >= (b as i64),
        CmpKind::Ult => a < b,
        CmpKind::Ule => a <= b,
        CmpKind::Ugt => a > b,
        CmpKind::Uge => a >= b,
    }
}

/// Carrier-sound comparison semantics over `ty`, canonicalizing both operands via
/// `ty.cast_i64` before comparing (matching `eval.rs`).
#[inline]
pub(crate) fn eval_cmp_for_ty(ty: ElemTy, kind: CmpKind, a: u64, b: u64) -> bool {
    eval_cmp_u64(kind, canon_for_ty(ty, a), canon_for_ty(ty, b))
}

enum PendingFold {
    ToConst(usize, u64),
    ToClass(usize, usize),
}

/// Cyclic hash-consed E-Graph with congruence closure and `Z/2^64Z` constant folding.
pub struct EGraph {
    pub(crate) uf: UnionFind,
    pub(crate) classes: BTreeMap<usize, Vec<ENode>>,
    hashcons: BTreeMap<ENode, usize>,
}

impl Default for EGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl EGraph {
    /// Creates an empty E-Graph.
    #[must_use]
    pub fn new() -> Self {
        Self {
            uf: UnionFind::new(),
            classes: BTreeMap::new(),
            hashcons: BTreeMap::new(),
        }
    }

    /// Inserts `node` into the E-Graph, returning its canonical e-class id.
    pub fn add(&mut self, node: ENode) -> usize {
        let canon = node.canonicalize(&mut self.uf);
        if let Some(&id) = self.hashcons.get(&canon) {
            return self.uf.find(id);
        }
        let id = self.uf.make_set();
        self.hashcons.insert(canon.clone(), id);
        self.classes.insert(id, vec![canon]);
        id
    }

    /// Finds the canonical representative for `id`.
    pub fn find(&mut self, id: usize) -> usize {
        self.uf.find(id)
    }

    /// Merges e-classes `a` and `b`. Returns `true` if they were distinct.
    pub fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.uf.find(a);
        let rb = self.uf.find(b);
        if ra == rb {
            return false;
        }
        let (keep, merged) = self.uf.union(ra, rb);
        if !merged {
            return false;
        }
        let drop_id = if keep == ra { rb } else { ra };
        if let Some(mut dropped) = self.classes.remove(&drop_id) {
            let entry = self.classes.entry(keep).or_default();
            entry.append(&mut dropped);
        }
        true
    }

    /// Restores hash-consing and congruence closure invariants across all e-classes.
    pub fn rebuild(&mut self) -> usize {
        let mut extra_merges = 0usize;
        loop {
            let mut new_hashcons: BTreeMap<ENode, usize> = BTreeMap::new();
            let mut to_merge: Vec<(usize, usize)> = Vec::new();
            let class_ids: Vec<usize> = self.classes.keys().copied().collect();
            for cid in class_ids {
                let root = self.uf.find(cid);
                let nodes = self.classes.remove(&cid).unwrap_or_default();
                let mut dedup: Vec<ENode> = Vec::with_capacity(nodes.len());
                for nd in nodes {
                    let c = nd.canonicalize(&mut self.uf);
                    if let Some(&prev) = new_hashcons.get(&c) {
                        if self.uf.find(prev) != root {
                            to_merge.push((prev, root));
                        }
                    } else {
                        new_hashcons.insert(c.clone(), root);
                    }
                    dedup.push(c);
                }
                dedup.sort();
                dedup.dedup();
                let entry = self.classes.entry(root).or_default();
                entry.extend(dedup);
                entry.sort();
                entry.dedup();
            }
            self.hashcons = new_hashcons;
            if to_merge.is_empty() {
                break;
            }
            for (a, b) in to_merge {
                if self.union(a, b) {
                    extra_merges += 1;
                }
            }
        }
        extra_merges
    }

    /// Returns the total number of live canonical e-classes.
    #[must_use]
    pub fn num_classes(&self) -> usize {
        self.classes.len()
    }

    /// Returns the total number of e-nodes across all live e-classes.
    #[must_use]
    pub fn total_enodes(&self) -> usize {
        self.classes.values().map(Vec::len).sum()
    }

    /// Returns the unique constant in `cid` if present (returns `None` on absence or conflict).
    fn unique_const(&self, cid: usize) -> Option<u64> {
        let root = self.uf.find_ro(cid);
        let nodes = self.classes.get(&root)?;
        let mut found: Option<u64> = None;
        for nd in nodes {
            if let ENode::Const(k) = *nd {
                if let Some(prev) = found {
                    if prev != k {
                        return None;
                    }
                } else {
                    found = Some(k);
                }
            }
        }
        found
    }

    /// Exact constant folding in modular `u64` (`Z/2^64Z`) plus constant-condition `Select`.
    pub fn fold_constants(&mut self, max_enodes: usize) -> usize {
        self.fold_constants_for_ty(ElemTy::U64, max_enodes)
    }

    /// Exact carrier-sound constant folding for `ty` (`I64`, `U64`, `I32`, `U32`, `U8`).
    ///
    /// Canonicalizes every operand and folded result via `ty.cast_i64`, guards shift
    /// amounts strictly to `< ty.bits()`, and keeps `ENode::Ushr` unfolded on `I32`
    /// to avoid signed-extension vs logical-shift divergence.
    pub fn fold_constants_for_ty(&mut self, ty: ElemTy, max_enodes: usize) -> usize {
        let bits = u64::from(ty.bits());
        let mut folds: Vec<PendingFold> = Vec::new();
        for (&cid, nodes) in &self.classes {
            let existing = self.unique_const(cid).map(|k| canon_for_ty(ty, k));
            for nd in nodes {
                let maybe_res: Option<u64> = match *nd {
                    ENode::Param(_) | ENode::Const(_) | ENode::Opaque(_) => None,
                    ENode::Add(a, b) => match (self.unique_const(a), self.unique_const(b)) {
                        (Some(va), Some(vb)) => Some(canon_for_ty(
                            ty,
                            canon_for_ty(ty, va).wrapping_add(canon_for_ty(ty, vb)),
                        )),
                        _ => None,
                    },
                    ENode::Sub(a, b) => match (self.unique_const(a), self.unique_const(b)) {
                        (Some(va), Some(vb)) => Some(canon_for_ty(
                            ty,
                            canon_for_ty(ty, va).wrapping_sub(canon_for_ty(ty, vb)),
                        )),
                        _ => None,
                    },
                    ENode::Mul(a, b) => match (self.unique_const(a), self.unique_const(b)) {
                        (Some(va), Some(vb)) => Some(canon_for_ty(
                            ty,
                            canon_for_ty(ty, va).wrapping_mul(canon_for_ty(ty, vb)),
                        )),
                        _ => None,
                    },
                    ENode::BitXor(a, b) => match (self.unique_const(a), self.unique_const(b)) {
                        (Some(va), Some(vb)) => {
                            Some(canon_for_ty(ty, canon_for_ty(ty, va) ^ canon_for_ty(ty, vb)))
                        }
                        _ => None,
                    },
                    ENode::BitAnd(a, b) => match (self.unique_const(a), self.unique_const(b)) {
                        (Some(va), Some(vb)) => {
                            Some(canon_for_ty(ty, canon_for_ty(ty, va) & canon_for_ty(ty, vb)))
                        }
                        _ => None,
                    },
                    ENode::BitOr(a, b) => match (self.unique_const(a), self.unique_const(b)) {
                        (Some(va), Some(vb)) => {
                            Some(canon_for_ty(ty, canon_for_ty(ty, va) | canon_for_ty(ty, vb)))
                        }
                        _ => None,
                    },
                    ENode::Shl(a, b) => match (self.unique_const(a), self.unique_const(b)) {
                        (Some(va), Some(vb)) => {
                            let shift = canon_for_ty(ty, vb);
                            if shift < bits {
                                Some(canon_for_ty(
                                    ty,
                                    canon_for_ty(ty, va).wrapping_shl(shift as u32),
                                ))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    },
                    ENode::Ushr(a, b) => match (self.unique_const(a), self.unique_const(b)) {
                        (Some(va), Some(vb)) if ty != ElemTy::I32 => {
                            let shift = canon_for_ty(ty, vb);
                            if shift < bits {
                                Some(canon_for_ty(
                                    ty,
                                    canon_for_ty(ty, va).wrapping_shr(shift as u32),
                                ))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    },
                    ENode::Cmp(kind, a, b) => match (self.unique_const(a), self.unique_const(b)) {
                        (Some(va), Some(vb)) => Some(u64::from(eval_cmp_for_ty(ty, kind, va, vb))),
                        _ => None,
                    },
                    ENode::Select(c, t, f) => {
                        if let Some(vc) = self.unique_const(c) {
                            let target = if canon_for_ty(ty, vc) != 0 { t } else { f };
                            if self.uf.find_ro(target) != self.uf.find_ro(cid) {
                                folds.push(PendingFold::ToClass(cid, target));
                            }
                        }
                        None
                    }
                };
                if let Some(res) = maybe_res
                    && existing != Some(res)
                {
                    folds.push(PendingFold::ToConst(cid, res));
                }
            }
        }
        let mut applied = 0usize;
        for fold in folds {
            match fold {
                PendingFold::ToConst(cid, val) => {
                    if !self.hashcons.contains_key(&ENode::Const(val))
                        && self.total_enodes() >= max_enodes
                    {
                        continue;
                    }
                    let k_cid = self.add(ENode::Const(val));
                    if self.union(cid, k_cid) {
                        applied += 1;
                    }
                }
                PendingFold::ToClass(cid, target) => {
                    if self.union(cid, target) {
                        applied += 1;
                    }
                }
            }
        }
        if applied > 0 {
            applied += self.rebuild();
        }
        applied
    }
}

/// Saturates pure scalar RVSDG `func` under `rules` using a cyclic E-Graph and
/// extracts the minimum-hardware-cost DAG-preserving RVSDG function.
pub fn optimize_function_with_cubical_egraph(
    func: &Function,
    rules: &[RewriteRule],
    cfg: &CubicalEGraphConfig,
) -> Result<(Function, CubicalOptReceipt), String> {
    func.validate()
        .map_err(|e| format!("invalid input RVSDG function: {e:?}"))?;
    let root_region = func.root_region;
    let region = func
        .regions
        .get(root_region)
        .ok_or_else(|| "missing root region in RVSDG function".to_string())?;
    let res_id = *region
        .results
        .first()
        .ok_or_else(|| "function has no root result".to_string())?;
    if region.results.len() != 1 {
        return Err(format!(
            "cubical E-Graph expects 1 root result, got {}",
            region.results.len()
        ));
    }

    let cost_before = extract::rvsdg_dag_cost(func, res_id);
    let nodes_before = region.nodes.len();

    let mut eg = EGraph::new();
    let mut ingest_memo: HashMap<NodeId, usize> = HashMap::new();
    let root_cid = extract::ingest_rvsdg_dag(
        func,
        res_id,
        &mut eg,
        &mut ingest_memo,
        extract::MAX_RECURSION_DEPTH,
    )?;
    let _ = eg.rebuild();

    let mut merges_applied = 0usize;
    let mut constant_folds = 0usize;
    let mut iterations = 0usize;
    let mut converged = false;
    let mut applied_laws: Vec<String> = Vec::new();
    let max_iters = cfg.max_iters.max(1);

    if cfg.fold_constants {
        let folded = eg.fold_constants(cfg.max_enodes);
        constant_folds += folded;
        merges_applied += folded;
    }

    for iter in 0..max_iters {
        iterations = iter + 1;
        let classes_before = eg.num_classes();
        let enodes_before = eg.total_enodes();
        let mut pending: Vec<(usize, &EPat, BTreeMap<usize, usize>, &str)> = Vec::new();

        let class_ids: Vec<usize> = eg.classes.keys().copied().collect();
        for rule in rules {
            for &cid in &class_ids {
                for s in rules::ematch(&eg, &rule.lhs, cid, &BTreeMap::new(), rules::MAX_PAT_DEPTH)
                {
                    pending.push((cid, &rule.rhs, s, rule.name.as_str()));
                }
                if rule.bidirectional {
                    for s in
                        rules::ematch(&eg, &rule.rhs, cid, &BTreeMap::new(), rules::MAX_PAT_DEPTH)
                    {
                        pending.push((cid, &rule.lhs, s, rule.name.as_str()));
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
                &mut eg,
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
            converged = true;
            break;
        }
    }

    let final_root = eg.find(root_cid);
    let (tree_cost_est, best) = extract::extract_min_cost(&eg, final_root);

    let mut out_fn = Function::new(&func.name);
    out_fn.opt_hint = func.opt_hint;
    let mut out_params = Vec::with_capacity(func.params.len());
    for p in &func.params {
        out_params.push(out_fn.add_param(&p.name, p.ty, ValueDomain::top()));
    }
    let mut emit_memo: HashMap<usize, NodeId> = HashMap::new();
    let mut emit_visiting: HashSet<usize> = HashSet::new();
    let out_res = extract::emit_extracted_rvsdg(
        &best,
        final_root,
        &mut out_fn,
        &out_params,
        &mut emit_memo,
        &mut emit_visiting,
        extract::MAX_RECURSION_DEPTH,
    )?;
    out_fn.return_tys = func.return_tys.clone();
    let out_root = out_fn.root_region;
    out_fn.set_results(out_root, vec![out_res]);
    out_fn
        .validate()
        .map_err(|e| format!("cubical E-Graph emitted invalid RVSDG: {e:?}"))?;

    let cost_after = extract::rvsdg_dag_cost(&out_fn, out_res).min(tree_cost_est);
    let nodes_after = out_fn.regions[out_root].nodes.len();

    Ok((
        out_fn,
        CubicalOptReceipt {
            rules_loaded: rules.len(),
            iterations,
            converged,
            eclasses: eg.num_classes(),
            enodes: eg.total_enodes(),
            merges_applied,
            constant_folds,
            cost_before,
            cost_after,
            nodes_before,
            nodes_after,
            applied_laws,
        },
    ))
}

/// Loads proven `===` algebraic path laws directly from a `--cubical --safe --guardedness`
/// `.agda` source file and optimizes `func` with them.
pub fn optimize_function_with_agda_file(
    func: &Function,
    agda_path: &Path,
    cfg: &CubicalEGraphConfig,
) -> Result<(Function, CubicalOptReceipt), String> {
    let src = fs::read_to_string(agda_path)
        .map_err(|e| format!("read agda law file `{}`: {e}", agda_path.display()))?;
    let agda_laws = extract_agda_path_laws(&src);
    let rules = agda_laws_to_rewrite_rules(&agda_laws)?;
    optimize_function_with_cubical_egraph(func, &rules, cfg)
}
