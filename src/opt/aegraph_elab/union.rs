//! Immutable Cranelift-style `Union` DAG nodes, dominance metadata, and
//! linear topological DP cost extraction for single-pass `aegraph` elaboration.

use std::collections::HashSet;

use crate::ir::{DangerSignal, ElemTy, Function, NodeId, Op, RegionId, RegionKind};

use super::scoped_map::{ScopedKey, ScopedMap};
use super::{canonicalize_pure_op, op_self_cost};

/// Dense identifier for an immutable value or `Union` node in [`UnionDag`].
pub type EValId = u32;

/// Converts an [`EValId`] into an operand slot `NodeId` inside `Op`.
#[inline]
#[must_use]
pub const fn eval_to_op_id(id: EValId) -> NodeId {
    id as NodeId
}

/// Converts an operand slot `NodeId` back into an [`EValId`].
#[inline]
#[must_use]
pub const fn op_id_to_eval(id: NodeId) -> EValId {
    id as EValId
}

/// Immutable node kind inside an acyclic [`UnionDag`].
///
/// Once appended, entries are never mutated in place; equivalence merges are
/// represented solely by appending new [`EValKind::Union`] nodes whose
/// children strictly precede them in topological order.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum EValKind {
    /// Value anchored outside the pure sea (e.g. `RegionArg`, `Project`, or
    /// impure/guarded op) in `avail_region`.
    Root {
        orig: NodeId,
        ty: ElemTy,
        avail_region: RegionId,
    },
    /// Pure operation whose operands are [`EValId`]s encoded via
    /// [`eval_to_op_id`], available at `avail_region`.
    Pure {
        op: Op,
        ty: ElemTy,
        avail_region: RegionId,
        orig: Option<NodeId>,
    },
    /// Immutable binary equivalence-class union spine node (`lhs < self` and
    /// `rhs < self`).
    Union {
        lhs: EValId,
        rhs: EValId,
        ty: ElemTy,
        avail_region: RegionId,
    },
}

impl EValKind {
    #[must_use]
    const fn meta(&self) -> (ElemTy, RegionId) {
        match self {
            Self::Root {
                ty, avail_region, ..
            }
            | Self::Pure {
                ty, avail_region, ..
            }
            | Self::Union {
                ty, avail_region, ..
            } => (*ty, *avail_region),
        }
    }

    /// Returns the element type carried by this e-value node.
    #[must_use]
    pub const fn ty(&self) -> ElemTy {
        self.meta().0
    }

    /// Returns the lexical availability region of this e-value node.
    #[must_use]
    pub const fn avail_region(&self) -> RegionId {
        self.meta().1
    }
}

/// Precomputed region-tree dominance, loop-nesting depth, and `Gamma` barrier
/// metadata for an RVSDG [`Function`].
#[derive(Clone, Debug)]
pub struct RegionDominance {
    pub root: RegionId,
    pub parent: Vec<Option<RegionId>>,
    pub owner_node: Vec<Option<NodeId>>,
    pub depth: Vec<u32>,
    pub theta_depth: Vec<u32>,
    pub gamma_barrier: Vec<RegionId>,
}

impl RegionDominance {
    /// Builds dominance and `Gamma`-barrier tables for `func`, validating that
    /// regions form an acyclic rooted tree.
    pub fn from_function(func: &Function) -> Result<Self, DangerSignal> {
        let n = func.regions.len();
        if func.root_region >= n {
            return Err(DangerSignal::MalformedBinary {
                detail: "aegraph_elab invalid root_region".to_owned(),
            });
        }
        let mut parent = vec![None; n];
        let mut owner_node = vec![None; n];
        for (rid, reg) in func.regions.iter().enumerate() {
            parent[rid] = reg.parent;
            owner_node[rid] = match reg.kind {
                RegionKind::Root => None,
                RegionKind::GammaBranch { gamma_node, .. } => Some(gamma_node),
                RegionKind::ThetaBody { theta_node } => Some(theta_node),
            };
        }
        let mut depth = vec![0u32; n];
        let mut theta_depth = vec![0u32; n];
        let mut gamma_barrier = vec![func.root_region; n];
        let mut computed = vec![false; n];
        computed[func.root_region] = true;

        for rid in 0..n {
            if computed[rid] {
                continue;
            }
            let mut chain = Vec::new();
            let mut cur = rid;
            let mut seen = HashSet::new();
            while !computed[cur] {
                if !seen.insert(cur) || chain.len() > n {
                    return Err(DangerSignal::MalformedBinary {
                        detail: format!("aegraph_elab cyclic region parent at {cur}"),
                    });
                }
                chain.push(cur);
                let Some(p) = parent[cur] else {
                    return Err(DangerSignal::MalformedBinary {
                        detail: format!("aegraph_elab detached region {cur}"),
                    });
                };
                if p >= n {
                    return Err(DangerSignal::MalformedBinary {
                        detail: format!("aegraph_elab out-of-range parent {p}"),
                    });
                }
                cur = p;
            }
            while let Some(r) = chain.pop() {
                let p = parent[r].unwrap_or(func.root_region);
                depth[r] = depth[p].saturating_add(1);
                let is_theta = matches!(func.regions[r].kind, RegionKind::ThetaBody { .. });
                theta_depth[r] = theta_depth[p].saturating_add(u32::from(is_theta));
                gamma_barrier[r] = match func.regions[r].kind {
                    RegionKind::Root => func.root_region,
                    RegionKind::GammaBranch { .. } => r,
                    RegionKind::ThetaBody { .. } => gamma_barrier[p],
                };
                computed[r] = true;
            }
        }

        Ok(Self {
            root: func.root_region,
            parent,
            owner_node,
            depth,
            theta_depth,
            gamma_barrier,
        })
    }

    /// Returns `true` iff `anc` dominates (is an ancestor of or equal to) `desc`.
    #[must_use]
    pub fn dominates(&self, anc: RegionId, desc: RegionId) -> bool {
        let mut cur = Some(desc);
        let mut steps = 0usize;
        let limit = self.parent.len();
        while let Some(r) = cur {
            if r == anc {
                return true;
            }
            if r >= limit || steps > limit || self.depth[r] <= self.depth[anc] {
                return false;
            }
            cur = self.parent[r];
            steps += 1;
        }
        false
    }

    /// Returns the deeper of two regions lying on a common ancestor chain.
    #[must_use]
    pub fn deepest(&self, a: RegionId, b: RegionId) -> RegionId {
        if self.depth[a] >= self.depth[b] { a } else { b }
    }

    /// Returns the execution cost multiplier for a node placed in `rid`.
    ///
    /// Each enclosing `Theta` loop multiplies weight by `8` (capped at `2^12`).
    #[must_use]
    pub fn region_weight(&self, rid: RegionId) -> u64 {
        let td = self.theta_depth.get(rid).copied().unwrap_or(0);
        let shift = if td > 4 { 12 } else { td * 3 };
        1u64 << shift
    }

    /// Walks from `desc` up to the child immediately beneath `anc`, returning
    /// its owning `Gamma`/`Theta` `NodeId` in `anc` if `anc` strictly dominates `desc`.
    #[must_use]
    pub fn child_owner_in(&self, anc: RegionId, desc: RegionId) -> Option<NodeId> {
        let mut cur = desc;
        let mut steps = 0usize;
        let limit = self.parent.len();
        while cur != anc && steps <= limit {
            let p = self.parent.get(cur).copied().flatten()?;
            if p == anc {
                return self.owner_node.get(cur).copied().flatten();
            }
            cur = p;
            steps += 1;
        }
        None
    }
}

/// Result of linear single-pass DP extraction over [`UnionDag`].
#[derive(Clone, Debug)]
pub struct BestPlan {
    pub best_cost: Vec<u64>,
    pub best_choice: Vec<EValId>,
}

/// Append-only acyclic e-graph storing immutable [`EValKind`] nodes.
#[derive(Clone, Debug, Default)]
pub struct UnionDag {
    nodes: Vec<EValKind>,
    union_count: usize,
}

impl UnionDag {
    /// Creates an empty [`UnionDag`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of nodes in the DAG.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if the DAG is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Returns the number of immutable [`EValKind::Union`] nodes created.
    #[must_use]
    pub const fn union_count(&self) -> usize {
        self.union_count
    }

    /// Borrows the [`EValKind`] at `id`.
    #[must_use]
    pub fn get(&self, id: EValId) -> Option<&EValKind> {
        self.nodes.get(id as usize)
    }

    /// Appends an anchored root value at `avail_region`.
    pub fn add_root(&mut self, orig: NodeId, ty: ElemTy, avail_region: RegionId) -> EValId {
        let id = self.nodes.len() as EValId;
        self.nodes.push(EValKind::Root {
            orig,
            ty,
            avail_region,
        });
        id
    }

    /// Appends a pure operation node at `avail_region`.
    pub fn add_pure(
        &mut self,
        op: Op,
        ty: ElemTy,
        avail_region: RegionId,
        orig: Option<NodeId>,
    ) -> EValId {
        let id = self.nodes.len() as EValId;
        self.nodes.push(EValKind::Pure {
            op,
            ty,
            avail_region,
            orig,
        });
        id
    }

    /// Appends an immutable binary `Union(lhs, rhs)` node without mutating
    /// either child e-class.
    pub fn add_union(
        &mut self,
        lhs: EValId,
        rhs: EValId,
        avail_region: RegionId,
    ) -> Result<EValId, DangerSignal> {
        if lhs == rhs {
            return Ok(lhs);
        }
        let n = self.nodes.len() as EValId;
        if lhs >= n || rhs >= n {
            return Err(DangerSignal::MalformedBinary {
                detail: format!("union child out of topological order: ({lhs}, {rhs}) >= {n}"),
            });
        }
        let ty = self.nodes[lhs as usize].ty();
        if self.nodes[rhs as usize].ty() != ty {
            return Err(DangerSignal::TcbRefinementFailure {
                node: lhs as NodeId,
                detail: "union operand ElemTy mismatch".to_owned(),
            });
        }
        let id = n;
        self.nodes.push(EValKind::Union {
            lhs,
            rhs,
            ty,
            avail_region,
        });
        self.union_count += 1;
        Ok(id)
    }

    /// Extracts an integer constant represented by `id` (following `Union`
    /// spines up to bounded depth `8`).
    #[must_use]
    pub fn const_int_of(&self, id: EValId) -> Option<i64> {
        self.const_int_rec(id, 0)
    }

    fn const_int_rec(&self, id: EValId, depth: u8) -> Option<i64> {
        if depth >= 8 {
            return None;
        }
        match self.nodes.get(id as usize)? {
            EValKind::Pure {
                op: Op::ConstInt(c),
                ty,
                ..
            } => Some(ty.cast_i64(*c)),
            EValKind::Union { lhs, rhs, .. } => self
                .const_int_rec(*rhs, depth + 1)
                .or_else(|| self.const_int_rec(*lhs, depth + 1)),
            _ => None,
        }
    }

    /// Runs a single linear forward-topological DP pass computing optimal node
    /// choices and verifying dominance invariants.
    pub fn extract_best(&self, dom: &RegionDominance) -> Result<BestPlan, DangerSignal> {
        let n = self.nodes.len();
        let mut best_cost = vec![0u64; n];
        let mut best_choice = vec![0u32; n];
        let mut operands = Vec::new();

        for (idx, kind) in self.nodes.iter().enumerate() {
            let id = idx as EValId;
            match kind {
                EValKind::Root { .. } => {
                    best_cost[idx] = 0;
                    best_choice[idx] = id;
                }
                EValKind::Pure {
                    op, avail_region, ..
                } => {
                    let mut cost =
                        op_self_cost(op).saturating_mul(dom.region_weight(*avail_region));
                    operands.clear();
                    op.operands(&mut operands);
                    for &arg_raw in &operands {
                        let arg_id = op_id_to_eval(arg_raw);
                        if arg_id >= id {
                            return Err(DangerSignal::MalformedBinary {
                                detail: format!("non-topological pure operand {arg_id} >= {id}"),
                            });
                        }
                        let chosen_arg = best_choice[arg_id as usize];
                        let arg_avail = self.nodes[chosen_arg as usize].avail_region();
                        if !dom.dominates(arg_avail, *avail_region) {
                            return Err(DangerSignal::HoistedPastGuard {
                                node: id as NodeId,
                                guard: chosen_arg as NodeId,
                                region: *avail_region,
                            });
                        }
                        cost = cost.saturating_add(best_cost[arg_id as usize]);
                    }
                    best_cost[idx] = cost;
                    best_choice[idx] = id;
                }
                EValKind::Union {
                    lhs,
                    rhs,
                    avail_region,
                    ..
                } => {
                    let cl = best_choice[*lhs as usize];
                    let cr = best_choice[*rhs as usize];
                    let l_ok = dom.dominates(self.nodes[cl as usize].avail_region(), *avail_region);
                    let r_ok = dom.dominates(self.nodes[cr as usize].avail_region(), *avail_region);
                    let pick_lhs = match (l_ok, r_ok) {
                        (true, false) => true,
                        (false, true) => false,
                        (true, true) => {
                            let wl = best_cost[*lhs as usize];
                            let wr = best_cost[*rhs as usize];
                            wl < wr || (wl == wr && cl <= cr)
                        }
                        (false, false) => {
                            return Err(DangerSignal::HoistedPastGuard {
                                node: id as NodeId,
                                guard: cl as NodeId,
                                region: *avail_region,
                            });
                        }
                    };
                    if pick_lhs {
                        best_cost[idx] = best_cost[*lhs as usize];
                        best_choice[idx] = cl;
                    } else {
                        best_cost[idx] = best_cost[*rhs as usize];
                        best_choice[idx] = cr;
                    }
                }
            }
        }

        Ok(BestPlan {
            best_cost,
            best_choice,
        })
    }
}

/// Interns a pure operation in [`UnionDag`] via [`ScopedMap`] bounded at `barrier`.
pub(crate) fn intern_pure_bounded(
    dag: &mut UnionDag,
    lift_map: &mut ScopedMap<EValId>,
    dom: &RegionDominance,
    ty: ElemTy,
    op: Op,
    avail_region: RegionId,
    barrier: RegionId,
    orig: Option<NodeId>,
) -> EValId {
    intern_pure_bounded_with_sharing(
        dag,
        lift_map,
        dom,
        ty,
        op,
        avail_region,
        barrier,
        orig,
        true,
    )
}

/// Pressure-aware variant of [`intern_pure_bounded`] that skips `ScopedMap`
/// memoization when `share_in_scoped_map` is false so cheap pure ops stay
/// local to their demand-pull uses instead of stretching live ranges.
pub(crate) fn intern_pure_bounded_with_sharing(
    dag: &mut UnionDag,
    lift_map: &mut ScopedMap<EValId>,
    dom: &RegionDominance,
    ty: ElemTy,
    op: Op,
    avail_region: RegionId,
    barrier: RegionId,
    orig: Option<NodeId>,
    share_in_scoped_map: bool,
) -> EValId {
    let canon = canonicalize_pure_op(&op);
    if share_in_scoped_map
        && let Some((_, &hit)) =
            lift_map.get_dominating_until(ty, &canon, avail_region, barrier, &dom.parent)
    {
        return hit;
    }
    let ev = dag.add_pure(canon.clone(), ty, avail_region, orig);
    let depth = usize::try_from(dom.depth[avail_region]).unwrap_or(0);
    lift_map.insert_at_depth_if(
        depth,
        ScopedKey::new(ty, canon, avail_region),
        ev,
        share_in_scoped_map,
    );
    ev
}

fn intern_ci(
    dag: &mut UnionDag,
    lift_map: &mut ScopedMap<EValId>,
    dom: &RegionDominance,
    ty: ElemTy,
    c: i64,
    barrier: RegionId,
) -> EValId {
    intern_pure_bounded(
        dag,
        lift_map,
        dom,
        ty,
        Op::ConstInt(c),
        barrier,
        barrier,
        None,
    )
}

/// Performs single-pass bounded algebraic rewriting by appending immutable
/// [`EValKind::Union`] nodes without mutating prior e-classes.
pub(crate) fn eager_rewrite_union(
    dag: &mut UnionDag,
    lift_map: &mut ScopedMap<EValId>,
    dom: &RegionDominance,
    ev: EValId,
    barrier: RegionId,
    max_depth: u8,
    depth: u8,
) -> Result<EValId, DangerSignal> {
    if depth >= max_depth {
        return Ok(ev);
    }
    let Some(EValKind::Pure {
        op,
        ty,
        avail_region,
        ..
    }) = dag.get(ev).cloned()
    else {
        return Ok(ev);
    };

    let alt = if let Some(bin) =
        rewrite_binary_int(dag, lift_map, dom, ty, &op, avail_region, barrier)
    {
        Some(bin)
    } else {
        match &op {
            Op::Neg(x_raw) if !ty.is_float() => {
                let x = op_id_to_eval(*x_raw);
                if let Some(EValKind::Pure {
                    op: Op::Neg(inner), ..
                }) = dag.get(x)
                {
                    Some(op_id_to_eval(*inner))
                } else {
                    dag.const_int_of(x)
                        .map(|c| intern_ci(dag, lift_map, dom, ty, c.wrapping_neg(), barrier))
                }
            }
            Op::BitNot(x_raw) => {
                if let Some(EValKind::Pure {
                    op: Op::BitNot(inner),
                    ..
                }) = dag.get(op_id_to_eval(*x_raw))
                {
                    Some(op_id_to_eval(*inner))
                } else {
                    None
                }
            }
            Op::Select { cond, t_val, f_val } => {
                let (c, t, f) = (
                    op_id_to_eval(*cond),
                    op_id_to_eval(*t_val),
                    op_id_to_eval(*f_val),
                );
                if t == f {
                    Some(t)
                } else {
                    dag.const_int_of(c).map(|cv| if cv != 0 { t } else { f })
                }
            }
            Op::Cast { val, to, .. } if !to.is_float() && !to.is_ptr() && !to.is_mem_token() => dag
                .const_int_of(op_id_to_eval(*val))
                .map(|c| intern_ci(dag, lift_map, dom, ty, to.cast_i64(c), barrier)),
            _ => None,
        }
    };

    let Some(rhs) = alt else {
        return Ok(ev);
    };
    let rhs_rewritten =
        eager_rewrite_union(dag, lift_map, dom, rhs, barrier, max_depth, depth + 1)?;
    dag.add_union(ev, rhs_rewritten, avail_region)
}

fn rewrite_binary_int(
    dag: &mut UnionDag,
    lift_map: &mut ScopedMap<EValId>,
    dom: &RegionDominance,
    ty: ElemTy,
    op: &Op,
    avail: RegionId,
    barrier: RegionId,
) -> Option<EValId> {
    let (a, b, tag) = match op {
        Op::Add(a, b) if !ty.is_float() => (op_id_to_eval(*a), op_id_to_eval(*b), 0u8),
        Op::Sub(a, b) if !ty.is_float() => (op_id_to_eval(*a), op_id_to_eval(*b), 1u8),
        Op::Mul(a, b) if !ty.is_float() => (op_id_to_eval(*a), op_id_to_eval(*b), 2u8),
        Op::BitAnd(a, b) => (op_id_to_eval(*a), op_id_to_eval(*b), 3u8),
        Op::BitOr(a, b) => (op_id_to_eval(*a), op_id_to_eval(*b), 4u8),
        Op::BitXor(a, b) => (op_id_to_eval(*a), op_id_to_eval(*b), 5u8),
        Op::Min(a, b) | Op::Max(a, b) => {
            let (ea, eb) = (op_id_to_eval(*a), op_id_to_eval(*b));
            return (ea == eb).then_some(ea);
        }
        _ => return None,
    };
    let (ca, cb) = (dag.const_int_of(a), dag.const_int_of(b));
    if let (Some(x), Some(y)) = (ca, cb) {
        let res = match tag {
            0 => x.wrapping_add(y),
            1 => x.wrapping_sub(y),
            2 => x.wrapping_mul(y),
            3 => x & y,
            4 => x | y,
            _ => x ^ y,
        };
        return Some(intern_ci(dag, lift_map, dom, ty, res, barrier));
    }
    match tag {
        0 => (cb == Some(0))
            .then_some(a)
            .or((ca == Some(0)).then_some(b)),
        1 => {
            if cb == Some(0) {
                Some(a)
            } else if a == b {
                Some(intern_ci(dag, lift_map, dom, ty, 0, barrier))
            } else {
                None
            }
        }
        2 => {
            if ca == Some(0) || cb == Some(0) {
                Some(intern_ci(dag, lift_map, dom, ty, 0, barrier))
            } else if cb == Some(1) {
                Some(a)
            } else if ca == Some(1) {
                Some(b)
            } else {
                pow2_mul_to_shl(dag, lift_map, dom, ty, avail, barrier, a, b)
            }
        }
        3 => {
            if a == b || cb == Some(-1) {
                Some(a)
            } else if ca == Some(-1) {
                Some(b)
            } else if ca == Some(0) || cb == Some(0) {
                Some(intern_ci(dag, lift_map, dom, ty, 0, barrier))
            } else {
                None
            }
        }
        4 => (a == b || cb == Some(0))
            .then_some(a)
            .or((ca == Some(0)).then_some(b)),
        _ => {
            if a == b {
                Some(intern_ci(dag, lift_map, dom, ty, 0, barrier))
            } else if cb == Some(0) {
                Some(a)
            } else if ca == Some(0) {
                Some(b)
            } else {
                None
            }
        }
    }
}

fn pow2_mul_to_shl(
    dag: &mut UnionDag,
    lift_map: &mut ScopedMap<EValId>,
    dom: &RegionDominance,
    ty: ElemTy,
    avail_region: RegionId,
    barrier: RegionId,
    a: EValId,
    b: EValId,
) -> Option<EValId> {
    let bits = i64::from(ty.bits().max(1));
    for (x, c_id) in [(a, b), (b, a)] {
        let Some(c) = dag.const_int_of(c_id) else {
            continue;
        };
        if c > 1 && u64::try_from(c).is_ok_and(u64::is_power_of_two) {
            let sh = (c as u64).trailing_zeros() as i64;
            if sh > 0 && sh < bits {
                let sh_ev = intern_ci(dag, lift_map, dom, ElemTy::I64, sh, barrier);
                let shl_op = Op::Shl(eval_to_op_id(x), eval_to_op_id(sh_ev));
                return Some(intern_pure_bounded(
                    dag,
                    lift_map,
                    dom,
                    ty,
                    shl_op,
                    avail_region,
                    barrier,
                    None,
                ));
            }
        }
    }
    None
}
