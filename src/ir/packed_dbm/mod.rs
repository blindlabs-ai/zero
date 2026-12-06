//! Partitioned Variable-Pack Difference-Bound Matrices (`PackedDbm`) and
//! Alias-Group Read/Write Commutativity (`AliasZoneMap`).
//!
//! `PackedDbm` implements Antoine Mine's variable-packing decomposition over
//! [`SparseDbm`](crate::lattice::SparseDbm), dynamically partitioning arbitrary
//! numbers of SSA `NodeId` variables into disjoint relational packs of size at
//! most [`MAX_DBM_VARS`](crate::lattice::MAX_DBM_VARS) so shortest-path closure
//! runs in $O(k^3)$ per connected pack instead of $O(N^3)$ globally.
//!
//! `AliasZoneMap` partitions RVSDG memory operations by `BufDecl::alias_group`
//! and `BufAccess`, enforcing `Region::proof_guards` dominance so reads in
//! disjoint alias zones commute past unrelated writes while failing closed on
//! same-group hazards, data dependencies, and guard dominance boundaries.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::lattice::{DBM_INF, Interval, MAX_DBM_VARS, NodeId, SparseDbm, TOP_HI, TOP_LO};

mod alias;

pub use alias::{AliasZone, AliasZoneMap, CommuteVerdict, can_commute_ops};

/// Variable-pack partitioned Difference-Bound Matrix scaling beyond
/// [`MAX_DBM_VARS`].
///
/// Variables that never interact via binary difference constraints live in
/// independent [`SparseDbm`] packs. Binary constraints `u - v <= c` merge the
/// packs of `u` and `v` whenever their combined size stays within
/// `MAX_DBM_VARS`, and soundly fall back to unary interval tightening otherwise.
#[derive(Clone, Debug)]
pub struct PackedDbm {
    packs: Vec<SparseDbm>,
    var_to_pack: BTreeMap<NodeId, usize>,
    tracked_order: Vec<NodeId>,
    feasible: bool,
    all_closed: bool,
}

impl PartialEq for PackedDbm {
    fn eq(&self, other: &Self) -> bool {
        self.packs == other.packs
            && self.var_to_pack == other.var_to_pack
            && self.tracked_order == other.tracked_order
            && self.feasible == other.feasible
    }
}

impl Eq for PackedDbm {}

impl Default for PackedDbm {
    fn default() -> Self {
        Self::new()
    }
}

impl PackedDbm {
    fn with_feasible(feasible: bool) -> Self {
        Self {
            packs: Vec::new(),
            var_to_pack: BTreeMap::new(),
            tracked_order: Vec::new(),
            feasible,
            all_closed: true,
        }
    }

    /// Creates an empty, unconstrained `PackedDbm` (lattice top).
    #[must_use]
    pub fn new() -> Self {
        Self::with_feasible(true)
    }

    /// Creates an unconstrained `PackedDbm` (alias for [`Self::new`]).
    #[must_use]
    pub fn top() -> Self {
        Self::new()
    }

    /// Creates an unsatisfiable `PackedDbm` (lattice bottom).
    #[must_use]
    pub fn bottom() -> Self {
        Self::with_feasible(false)
    }

    /// Returns `true` if this abstract state is unsatisfiable.
    #[must_use]
    pub const fn is_bottom(&self) -> bool {
        !self.feasible
    }

    /// Returns the number of active disjoint variable packs.
    #[must_use]
    pub fn pack_count(&self) -> usize {
        self.packs.len()
    }

    /// Returns the largest variable count across all active packs (`0` if empty).
    #[must_use]
    pub fn max_pack_size(&self) -> usize {
        self.packs
            .iter()
            .map(|p| p.tracked_vars().len())
            .max()
            .unwrap_or(0)
    }

    /// Returns all currently tracked `NodeId` variables in insertion order.
    #[must_use]
    pub fn tracked_vars(&self) -> Vec<NodeId> {
        self.tracked_order.clone()
    }

    /// Ensures `node` is tracked in a pack, returning its slot index inside
    /// that pack or `None` if this DBM is bottom.
    pub fn track(&mut self, node: NodeId) -> Option<usize> {
        if !self.feasible {
            return None;
        }
        let p = self.ensure_pack_for(node);
        self.packs[p].track(node)
    }

    /// Returns the proven unary interval `[lo, hi]` for `u`, if tracked.
    #[must_use]
    pub fn unary_bounds(&self, u: NodeId) -> Option<Interval> {
        if !self.feasible {
            return Some(Interval::empty());
        }
        let &p = self.var_to_pack.get(&u)?;
        self.packs[p].unary_bounds(u)
    }

    fn mark_bottom(&mut self) -> bool {
        self.feasible = false;
        self.packs.clear();
        self.var_to_pack.clear();
        self.tracked_order.clear();
        self.all_closed = true;
        false
    }

    fn ensure_pack_for(&mut self, u: NodeId) -> usize {
        if let Some(&p) = self.var_to_pack.get(&u) {
            return p;
        }
        let mut pack = SparseDbm::top();
        let _ = pack.track(u);
        let idx = self.packs.len();
        self.packs.push(pack);
        self.var_to_pack.insert(u, idx);
        self.tracked_order.push(u);
        idx
    }

    fn raw_unary_128(&self, u: NodeId, is_upper: bool) -> i128 {
        if !self.feasible {
            return -1;
        }
        self.var_to_pack.get(&u).map_or(DBM_INF, |&p| {
            if is_upper {
                self.packs[p].raw_upper_128(u)
            } else {
                self.packs[p].raw_lower_neg_128(u)
            }
        })
    }

    fn raw_upper_128(&self, u: NodeId) -> i128 {
        self.raw_unary_128(u, true)
    }

    fn raw_lower_neg_128(&self, u: NodeId) -> i128 {
        self.raw_unary_128(u, false)
    }

    fn raw_diff_128(&self, u: NodeId, v: NodeId) -> i128 {
        self.diff_bound(u, v).unwrap_or(DBM_INF)
    }

    fn apply_pack_constraint(&mut self, pack_idx: usize, u: NodeId, v: NodeId, c: i128) -> bool {
        if !self.packs[pack_idx].add_constraint(u, v, c) {
            return self.mark_bottom();
        }
        true
    }

    fn add_unary_bound(&mut self, u: NodeId, bound: i128, is_upper: bool) -> bool {
        if !self.feasible {
            return false;
        }
        let p = self.ensure_pack_for(u);
        let ok = if is_upper {
            self.packs[p].add_upper(u, bound)
        } else {
            self.packs[p].add_lower(u, bound)
        };
        if !ok {
            return self.mark_bottom();
        }
        true
    }

    /// Adds unary lower bound `val(u) >= lo`.
    pub fn add_lower(&mut self, u: NodeId, lo: i128) -> bool {
        self.add_unary_bound(u, lo, false)
    }

    /// Adds unary upper bound `val(u) <= hi`.
    pub fn add_upper(&mut self, u: NodeId, hi: i128) -> bool {
        self.add_unary_bound(u, hi, true)
    }

    /// Adds difference constraint `val(u) - val(v) <= c`.
    ///
    /// If `u` and `v` belong to separate packs whose combined size is within
    /// `MAX_DBM_VARS`, the two packs are merged and closed incrementally. If
    /// merging would exceed `MAX_DBM_VARS`, sound unary interval tightening is
    /// applied across packs instead.
    pub fn add_diff(&mut self, u: NodeId, v: NodeId, c: i128) -> bool {
        if !self.feasible {
            return false;
        }
        if u == v {
            if c < 0 {
                return self.mark_bottom();
            }
            return true;
        }
        let pu = self.var_to_pack.get(&u).copied();
        let pv = self.var_to_pack.get(&v).copied();
        match (pu, pv) {
            (Some(p), Some(q)) if p == q => self.apply_pack_constraint(p, u, v, c),
            (Some(p), Some(q)) => {
                let hi_u = self.packs[p].raw_upper_128(u);
                let neg_lo_v = self.packs[q].raw_lower_neg_128(v);
                if hi_u < DBM_INF && neg_lo_v < DBM_INF && hi_u.saturating_add(neg_lo_v) <= c {
                    return true;
                }
                if self.packs[p].tracked_vars().len() + self.packs[q].tracked_vars().len()
                    <= MAX_DBM_VARS
                {
                    self.merge_and_constrain(p, q, u, v, c)
                } else {
                    self.tighten_cross_pack_unary(u, v, c)
                }
            }
            (Some(p), None) if self.packs[p].tracked_vars().len() < MAX_DBM_VARS => {
                self.var_to_pack.insert(v, p);
                self.tracked_order.push(v);
                self.apply_pack_constraint(p, u, v, c)
            }
            (None, Some(q)) if self.packs[q].tracked_vars().len() < MAX_DBM_VARS => {
                self.var_to_pack.insert(u, q);
                self.tracked_order.push(u);
                self.apply_pack_constraint(q, u, v, c)
            }
            (None, None) => {
                let mut pack = SparseDbm::top();
                if !pack.add_constraint(u, v, c) {
                    return self.mark_bottom();
                }
                let idx = self.packs.len();
                self.packs.push(pack);
                self.var_to_pack.insert(u, idx);
                self.var_to_pack.insert(v, idx);
                self.tracked_order.push(u);
                self.tracked_order.push(v);
                true
            }
            _ => self.tighten_cross_pack_unary(u, v, c),
        }
    }

    /// Alias for [`Self::add_diff`], matching [`SparseDbm::add_constraint`].
    pub fn add_constraint(&mut self, u: NodeId, v: NodeId, c: i128) -> bool {
        self.add_diff(u, v, c)
    }

    fn merge_and_constrain(&mut self, p: usize, q: usize, u: NodeId, v: NodeId, c: i128) -> bool {
        let (lo, hi) = if p < q { (p, q) } else { (q, p) };
        let hi_pack = self.packs.swap_remove(hi);
        if hi < self.packs.len() {
            for &w in self.packs[hi].tracked_vars() {
                self.var_to_pack.insert(w, hi);
            }
        }
        let (base, other) = if self.packs[lo].tracked_vars().len() >= hi_pack.tracked_vars().len() {
            (&self.packs[lo], &hi_pack)
        } else {
            (&hi_pack, &self.packs[lo])
        };
        let Some(mut merged) = base.meet(other) else {
            return self.mark_bottom();
        };
        for &w in other.tracked_vars() {
            let _ = merged.track(w);
        }
        for &w in hi_pack.tracked_vars() {
            self.var_to_pack.insert(w, lo);
        }
        self.packs[lo] = merged;
        if !self.packs[lo].is_closed() {
            self.all_closed = false;
        }
        self.apply_pack_constraint(lo, u, v, c)
    }

    fn tighten_cross_pack_unary(&mut self, u: NodeId, v: NodeId, c: i128) -> bool {
        let pu = self.ensure_pack_for(u);
        let pv = self.ensure_pack_for(v);
        let iv_u = self.packs[pu].unary_bounds(u);
        let iv_v = self.packs[pv].unary_bounds(v);
        if let Some(iv_v) = iv_v
            && self.packs[pv].raw_upper_128(v) < DBM_INF
        {
            if let Some(cand_hi) = iv_v.hi.checked_add(c) {
                if cand_hi < TOP_LO {
                    return self.mark_bottom();
                }
                if !self.packs[pu].add_upper(u, cand_hi) {
                    return self.mark_bottom();
                }
            }
        }
        if let Some(iv_u) = iv_u
            && self.packs[pu].raw_lower_neg_128(u) < DBM_INF
        {
            if let Some(cand_lo) = iv_u.lo.checked_sub(c) {
                if cand_lo > TOP_HI {
                    return self.mark_bottom();
                }
                if !self.packs[pv].add_lower(v, cand_lo) {
                    return self.mark_bottom();
                }
            }
        }
        true
    }

    /// Enforces `dst == src + offset` (`dst - src <= offset` and `src - dst <= -offset`).
    pub fn assign_offset(&mut self, dst: NodeId, src: NodeId, offset: i128) -> bool {
        if !self.feasible {
            return false;
        }
        if dst == src {
            if offset == 0 {
                return true;
            }
            return self.mark_bottom();
        }
        self.forget(dst);
        self.add_diff(dst, src, offset) && self.add_diff(src, dst, -offset)
    }

    /// Runs shortest-path closure independently on every dirty active pack.
    ///
    /// Exits in `O(1)` when all packs are already closed via incremental edge updates.
    /// Returns `false` if any pack discovers a negative-weight cycle.
    pub fn close(&mut self) -> bool {
        if !self.feasible {
            return false;
        }
        if self.all_closed {
            return true;
        }
        for pack in &mut self.packs {
            if !pack.is_closed() && !pack.close() {
                return self.mark_bottom();
            }
        }
        self.all_closed = true;
        true
    }

    /// Prunes all variables not in `keep`, preserving transitive bounds among kept
    /// variables while dropping dead packs in `O(1)`.
    pub fn prune_vars(&mut self, keep: &BTreeSet<NodeId>) {
        if !self.feasible {
            return;
        }
        if keep.is_empty() {
            self.packs.clear();
            self.var_to_pack.clear();
            self.tracked_order.clear();
            self.all_closed = true;
            return;
        }
        let mut new_packs = Vec::with_capacity(self.packs.len());
        let mut new_var_to_pack = BTreeMap::new();
        let mut all_closed = true;
        for mut pack in std::mem::take(&mut self.packs) {
            let vars = pack.tracked_vars();
            let kept_count = vars.iter().filter(|v| keep.contains(v)).count();
            if kept_count == 0 {
                continue;
            }
            if kept_count < vars.len() && !pack.restrict_to(keep) {
                self.mark_bottom();
                return;
            }
            if !pack.is_closed() {
                all_closed = false;
            }
            let new_idx = new_packs.len();
            for &v in pack.tracked_vars() {
                new_var_to_pack.insert(v, new_idx);
            }
            new_packs.push(pack);
        }
        self.packs = new_packs;
        self.var_to_pack = new_var_to_pack;
        self.tracked_order.retain(|v| keep.contains(v));
        self.all_closed = all_closed;
    }

    /// Projects away `v` while preserving all transitive relations among the
    /// remaining variables in `v`'s pack.
    pub fn forget(&mut self, v: NodeId) {
        if !self.feasible {
            return;
        }
        let Some(p) = self.var_to_pack.remove(&v) else {
            return;
        };
        self.tracked_order.retain(|&w| w != v);
        if !self.packs[p].remove_var(v) {
            self.mark_bottom();
            return;
        }
        if self.packs[p].tracked_vars().is_empty() {
            self.packs.swap_remove(p);
            if p < self.packs.len() {
                for &w in self.packs[p].tracked_vars() {
                    self.var_to_pack.insert(w, p);
                }
            }
        }
    }

    /// Returns the pack index of `u`, if `u` is currently tracked and feasible.
    #[must_use]
    pub fn pack_of(&self, u: NodeId) -> Option<usize> {
        if !self.feasible {
            return None;
        }
        self.var_to_pack.get(&u).copied()
    }

    /// Returns all variables sharing `u`'s relational pack (including `u`),
    /// or an empty slice if `u` is untracked or this DBM is bottom.
    #[must_use]
    pub fn same_pack_vars(&self, u: NodeId) -> &[NodeId] {
        if !self.feasible {
            return &[];
        }
        let Some(&pu) = self.var_to_pack.get(&u) else {
            return &[];
        };
        self.packs[pu].tracked_vars()
    }

    fn query_diff_bound(&self, u: NodeId, v: NodeId, cross_pack: bool) -> Option<i128> {
        if !self.feasible {
            return Some(-1);
        }
        if u == v {
            return Some(0);
        }
        let pu = self.var_to_pack.get(&u).copied()?;
        let pv = self.var_to_pack.get(&v).copied()?;
        if pu == pv {
            return self.packs[pu].diff_bound(u, v);
        }
        if !cross_pack {
            return None;
        }
        let hi_u = self.packs[pu].raw_upper_128(u);
        let neg_lo_v = self.packs[pv].raw_lower_neg_128(v);
        if hi_u < DBM_INF && neg_lo_v < DBM_INF {
            Some(hi_u.saturating_add(neg_lo_v))
        } else {
            None
        }
    }

    /// Returns the tightest proven difference bound `c` such that
    /// `val(u) - val(v) <= c` when `u` and `v` share a relational pack (or
    /// `u == v`), and `None` when they live in separate packs or are untracked.
    #[must_use]
    pub fn same_pack_diff_bound(&self, u: NodeId, v: NodeId) -> Option<i128> {
        self.query_diff_bound(u, v, false)
    }

    /// Returns the tightest proven difference bound `c` such that
    /// `val(u) - val(v) <= c`, if bounded.
    #[must_use]
    pub fn diff_bound(&self, u: NodeId, v: NodeId) -> Option<i128> {
        self.query_diff_bound(u, v, true)
    }

    /// Discharges `0 <= idx` and `idx + k <= len` (`k >= 1`) using relational
    /// bounds inside `idx`/`len`'s pack or cross-pack unary bounds.
    #[must_use]
    pub fn discharge_oob(&self, idx: NodeId, k: i128, len: NodeId) -> bool {
        if !self.feasible {
            return true;
        }
        if k < 1 {
            return false;
        }
        let Some(iv_idx) = self.unary_bounds(idx) else {
            return false;
        };
        if iv_idx.lo < 0 {
            return false;
        }
        self.diff_bound(idx, len)
            .is_some_and(|d| d <= k.saturating_neg())
    }

    fn push_pack(&mut self, pack: SparseDbm) {
        if pack.tracked_vars().is_empty() {
            return;
        }
        if !pack.is_closed() {
            self.all_closed = false;
        }
        let idx = self.packs.len();
        for &w in pack.tracked_vars() {
            self.var_to_pack.insert(w, idx);
            self.tracked_order.push(w);
        }
        self.packs.push(pack);
    }

    fn combine_packs(&self, other: &Self, is_widen: bool) -> Self {
        let common: Vec<NodeId> = self
            .tracked_order
            .iter()
            .copied()
            .filter(|v| other.var_to_pack.contains_key(v))
            .collect();
        if common.is_empty() {
            return Self::new();
        }

        let mut by_self: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut by_other: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (idx, &v) in common.iter().enumerate() {
            by_self.entry(self.var_to_pack[&v]).or_default().push(idx);
            by_other.entry(other.var_to_pack[&v]).or_default().push(idx);
        }

        let closed_out = !is_widen && self.all_closed && other.all_closed;
        let mut visited = vec![false; common.len()];
        let mut out = Self::new();
        out.all_closed = closed_out;
        for start in 0..common.len() {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            let mut queue = vec![start];
            let mut cursor = 0usize;
            while cursor < queue.len() {
                let cur = queue[cursor];
                cursor += 1;
                let v = common[cur];
                if let Some(mates) = by_self.get(&self.var_to_pack[&v]) {
                    for &m in mates {
                        if !visited[m] {
                            visited[m] = true;
                            queue.push(m);
                        }
                    }
                }
                if let Some(mates) = by_other.get(&other.var_to_pack[&v]) {
                    for &m in mates {
                        if !visited[m] {
                            visited[m] = true;
                            queue.push(m);
                        }
                    }
                }
            }

            if queue.len() <= MAX_DBM_VARS {
                let vars: Vec<NodeId> = queue.iter().map(|&i| common[i]).collect();
                let d = vars.len() + 1;
                let mut matrix = vec![DBM_INF; d * d];
                for i in 0..d {
                    matrix[i * d + i] = 0;
                }
                let combine = |a: i128, b: i128| -> i128 {
                    if is_widen {
                        if b <= a { a } else { DBM_INF }
                    } else {
                        a.max(b)
                    }
                };
                for (i_idx, &u) in vars.iter().enumerate() {
                    let i = i_idx + 1;
                    matrix[i * d] = combine(self.raw_upper_128(u), other.raw_upper_128(u));
                    matrix[i] = combine(self.raw_lower_neg_128(u), other.raw_lower_neg_128(u));
                    for (j_idx, &v) in vars.iter().enumerate() {
                        if i_idx == j_idx {
                            continue;
                        }
                        let j = j_idx + 1;
                        matrix[i * d + j] =
                            combine(self.raw_diff_128(u, v), other.raw_diff_128(u, v));
                    }
                }
                out.push_pack(SparseDbm::from_raw_parts(vars, matrix, true, closed_out));
            } else {
                let mut pairs = BTreeSet::new();
                for &idx in &queue {
                    let v = common[idx];
                    pairs.insert((self.var_to_pack[&v], other.var_to_pack[&v]));
                }
                for (ps, po) in pairs {
                    let combined = if is_widen {
                        self.packs[ps].widen(&other.packs[po])
                    } else {
                        self.packs[ps].join(&other.packs[po])
                    };
                    out.push_pack(combined);
                }
            }
        }
        out
    }

    /// Sound partitioned join over the connected pack components of common
    /// variables.
    #[must_use]
    pub fn join(&self, other: &Self) -> Self {
        if !self.feasible {
            return other.clone();
        }
        if !other.feasible {
            return self.clone();
        }
        self.combine_packs(other, false)
    }

    /// Pointwise DBM meet across packs with shortest-path closure.
    #[must_use]
    pub fn meet(&self, other: &Self) -> Option<Self> {
        if !self.feasible || !other.feasible {
            return None;
        }
        let mut out = self.clone();
        for pack in &other.packs {
            let vars = pack.tracked_vars();
            for &u in vars {
                let _ = out.track(u);
                let hi = pack.raw_upper_128(u);
                if hi < DBM_INF && !out.add_upper(u, hi) {
                    return None;
                }
                let neg_lo = pack.raw_lower_neg_128(u);
                if neg_lo < DBM_INF && !out.add_lower(u, neg_lo.saturating_neg()) {
                    return None;
                }
            }
            for &u in vars {
                for &v in vars {
                    if u != v
                        && let Some(c) = pack.diff_bound(u, v)
                        && !out.add_diff(u, v, c)
                    {
                        return None;
                    }
                }
            }
        }
        Some(out)
    }

    /// Standard Cousot/Mine DBM widening preserving stable relations even when
    /// variables promote from unary packs into a connected relational pack.
    #[must_use]
    pub fn widen(&self, next: &Self) -> Self {
        if !self.feasible {
            return next.clone();
        }
        if !next.feasible {
            return self.clone();
        }
        self.combine_packs(next, true)
    }

    /// Standard DBM narrowing applied per pack, preserving pack disjointness.
    #[must_use]
    pub fn narrow(&self, next: &Self) -> Self {
        if !self.feasible || !next.feasible {
            return Self::bottom();
        }
        let mut out = self.clone();
        for next_pack in &next.packs {
            let next_vars = next_pack.tracked_vars();
            if next_vars.is_empty() {
                continue;
            }
            let mut touched_out = BTreeSet::new();
            let mut untracked_count = 0usize;
            for &v in next_vars {
                if let Some(&ps) = out.var_to_pack.get(&v) {
                    touched_out.insert(ps);
                } else {
                    untracked_count += 1;
                }
            }
            if touched_out.is_empty() {
                out.push_pack(next_pack.clone());
                continue;
            }
            if touched_out.len() == 1 {
                let ps = *touched_out.iter().next().unwrap_or(&0);
                let combined_len = out.packs[ps].tracked_vars().len() + untracked_count;
                if combined_len <= MAX_DBM_VARS {
                    let narrowed = out.packs[ps].narrow(next_pack);
                    if narrowed.is_bottom() {
                        return Self::bottom();
                    }
                    for &v in narrowed.tracked_vars() {
                        if !out.var_to_pack.contains_key(&v) {
                            out.tracked_order.push(v);
                        }
                        out.var_to_pack.insert(v, ps);
                    }
                    out.packs[ps] = narrowed;
                    continue;
                }
            }
            for &u in next_vars {
                if let Some(&ps) = out.var_to_pack.get(&u)
                    && let (Some(iv_out), Some(iv_next)) =
                        (out.packs[ps].unary_bounds(u), next_pack.unary_bounds(u))
                {
                    if iv_out.lo == TOP_LO && iv_next.lo > TOP_LO && !out.add_lower(u, iv_next.lo) {
                        return Self::bottom();
                    }
                    if iv_out.hi == TOP_HI && iv_next.hi < TOP_HI && !out.add_upper(u, iv_next.hi) {
                        return Self::bottom();
                    }
                }
            }
            for &u in next_vars {
                for &v in next_vars {
                    if u == v {
                        continue;
                    }
                    if let (Some(pu), Some(pv)) = (
                        out.var_to_pack.get(&u).copied(),
                        out.var_to_pack.get(&v).copied(),
                    ) && pu == pv
                        && out.packs[pu].diff_bound(u, v).is_none()
                        && let Some(c) = next_pack.diff_bound(u, v)
                        && !out.packs[pu].add_constraint(u, v, c)
                    {
                        return Self::bottom();
                    }
                }
            }
            let new_vars: Vec<NodeId> = next_vars
                .iter()
                .copied()
                .filter(|v| !out.var_to_pack.contains_key(v))
                .collect();
            if !new_vars.is_empty() {
                let mut extra = SparseDbm::top();
                for &w in &new_vars {
                    let _ = extra.track(w);
                    if let Some(iv) = next_pack.unary_bounds(w) {
                        if iv.lo > TOP_LO && !extra.add_lower(w, iv.lo) {
                            return Self::bottom();
                        }
                        if iv.hi < TOP_HI && !extra.add_upper(w, iv.hi) {
                            return Self::bottom();
                        }
                    }
                }
                for &a in &new_vars {
                    for &b in &new_vars {
                        if a == b {
                            continue;
                        }
                        if let Some(c) = next_pack.diff_bound(a, b)
                            && !extra.add_constraint(a, b, c)
                        {
                            return Self::bottom();
                        }
                    }
                }
                out.push_pack(extra);
            }
        }
        out.all_closed = false;
        out
    }

    /// Semantic entailment (`self <= other`): returns `true` iff every unary and
    /// relational constraint in `other` is entailed by `self`, independent of
    /// pack layout and variable slot ordering.
    #[must_use]
    pub fn subsumes(&self, other: &Self) -> bool {
        if !self.feasible {
            return true;
        }
        if !other.feasible {
            return false;
        }
        for pack_other in &other.packs {
            let vars = pack_other.tracked_vars();
            for &u in vars {
                let hi_other = pack_other.raw_upper_128(u);
                if hi_other < DBM_INF && self.raw_upper_128(u) > hi_other {
                    return false;
                }
                let neg_lo_other = pack_other.raw_lower_neg_128(u);
                if neg_lo_other < DBM_INF && self.raw_lower_neg_128(u) > neg_lo_other {
                    return false;
                }
                for &v in vars {
                    if u == v {
                        continue;
                    }
                    if let Some(c_other) = pack_other.diff_bound(u, v) {
                        match self.diff_bound(u, v) {
                            Some(c_self) if c_self <= c_other => {}
                            _ => return false,
                        }
                    }
                }
            }
        }
        true
    }
}
