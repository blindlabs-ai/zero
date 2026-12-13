use std::collections::BTreeMap;

use crate::ir::packed_dbm::PackedDbm;
use crate::ir::rvsdg::{BufDecl, ElemTy, Node, Op};

use super::{CmpKind, NodeId, TOP_HI, TOP_LO, ValueDomain, gcd_u128};

/// Generation-tagged shadow-epoch allocation state for one buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AllocState {
    pub len: usize,
    pub alive: bool,
    pub init_mask: u64,
    pub generation: u32,
    pub all_init: bool,
}

impl AllocState {
    /// Returns a 64-bit initialization bitmask for `len` slots.
    #[must_use]
    pub const fn full_mask(len: usize) -> u64 {
        if len >= 64 {
            u64::MAX
        } else if len == 0 {
            0
        } else {
            (1u64 << len) - 1
        }
    }

    /// Creates an initial allocation state.
    #[must_use]
    pub const fn initial(len: usize, pre_init: bool) -> Self {
        Self {
            len,
            alive: true,
            init_mask: if pre_init { Self::full_mask(len) } else { 0 },
            generation: 1,
            all_init: pre_init,
        }
    }

    /// Returns `true` if slot `idx` is proven initialized.
    #[must_use]
    pub const fn is_slot_init(self, idx: usize) -> bool {
        if self.all_init {
            true
        } else if idx < 64 {
            ((self.init_mask >> idx) & 1) != 0
        } else {
            false
        }
    }

    /// Returns `true` if every slot in `lo..=hi` is proven initialized.
    #[must_use]
    pub const fn is_range_init(self, lo: i128, hi: i128) -> bool {
        if !self.alive || lo < 0 || lo > hi {
            return false;
        }
        if self.all_init {
            return true;
        }
        if hi >= 64 {
            return false;
        }
        let mut i = lo;
        while i <= hi {
            if !self.is_slot_init(i as usize) {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Marks slot `idx` as initialized.
    pub fn mark_init(&mut self, idx: usize) {
        if idx < 64 {
            self.init_mask |= 1u64 << idx;
            if self.len > 0 && self.len <= 64 && self.init_mask == Self::full_mask(self.len) {
                self.all_init = true;
            }
        }
    }

    /// Allocates or reallocates this buffer with a fresh generation tag.
    pub fn alloc(&mut self, len: usize) -> u32 {
        self.len = len;
        self.alive = true;
        self.init_mask = 0;
        self.all_init = false;
        self.generation = self.generation.wrapping_add(1);
        self.generation
    }

    /// Frees this buffer, returning `Err(generation)` on double-free.
    pub fn free(&mut self) -> Result<u32, u32> {
        if !self.alive {
            return Err(self.generation);
        }
        self.alive = false;
        self.init_mask = 0;
        self.all_init = false;
        self.generation = self.generation.wrapping_add(1);
        Ok(self.generation)
    }

    /// Sound join across branches: must be alive and initialized on both paths.
    #[must_use]
    pub const fn join(self, other: Self) -> Self {
        Self {
            len: if self.len < other.len {
                self.len
            } else {
                other.len
            },
            alive: self.alive && other.alive,
            init_mask: self.init_mask & other.init_mask,
            generation: if self.generation > other.generation {
                self.generation
            } else {
                other.generation
            },
            all_init: self.all_init && other.all_init,
        }
    }
}

/// Shadow-epoch memory state across all buffers and alias groups in a region.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShadowEpoch {
    pub allocs: BTreeMap<u8, AllocState>,
    pub alias_groups: BTreeMap<u8, u16>,
}

impl ShadowEpoch {
    /// Records an `Alloc` on buffer `buf`.
    pub fn alloc(&mut self, buf: u8, len: usize) -> u32 {
        let entry = self.allocs.entry(buf).or_insert(AllocState {
            len,
            alive: true,
            init_mask: 0,
            generation: 0,
            all_init: false,
        });
        entry.alloc(len)
    }

    /// Records a `Free` on buffer `buf`, returning `Err(gen)` on double-free.
    pub fn free(&mut self, buf: u8) -> Result<u32, u32> {
        match self.allocs.get_mut(&buf) {
            Some(st) => st.free(),
            None => Err(0),
        }
    }

    /// Sound lattice join across two control-flow paths.
    #[must_use]
    pub fn join(&self, other: &Self) -> Self {
        let mut allocs = BTreeMap::new();
        for (&buf, &a) in &self.allocs {
            if let Some(&b) = other.allocs.get(&buf) {
                allocs.insert(buf, a.join(b));
            }
        }
        Self {
            allocs,
            alias_groups: self.alias_groups.clone(),
        }
    }
}

/// Single unified Reduced-Product Abstract State carried across RVSDG regions
/// and passed directly into `zero-opt`, `zero-asm`, and `zero-tcb`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReducedState {
    pub values: BTreeMap<NodeId, ValueDomain>,
    pub dbm: PackedDbm,
    pub memory: ShadowEpoch,
    pub reachable: bool,
}

impl Default for ReducedState {
    fn default() -> Self {
        Self::top()
    }
}

impl ReducedState {
    /// Returns the reachable unconstrained state.
    #[must_use]
    pub fn top() -> Self {
        Self {
            values: BTreeMap::new(),
            dbm: PackedDbm::top(),
            memory: ShadowEpoch::default(),
            reachable: true,
        }
    }

    /// Returns the unreachable (bottom) state.
    #[must_use]
    pub fn bottom() -> Self {
        Self {
            values: BTreeMap::new(),
            dbm: PackedDbm::bottom(),
            memory: ShadowEpoch::default(),
            reachable: false,
        }
    }

    /// Returns `true` if this state is unreachable / unsatisfiable.
    #[must_use]
    pub const fn is_bottom(&self) -> bool {
        !self.reachable || self.dbm.is_bottom()
    }

    /// Looks up the abstract domain of `node` (defaulting to `ValueDomain::top()`).
    #[must_use]
    pub fn domain(&self, node: NodeId) -> ValueDomain {
        if self.is_bottom() {
            return ValueDomain::empty();
        }
        let base = self
            .values
            .get(&node)
            .copied()
            .unwrap_or_else(ValueDomain::top);
        if let Some(iv) = self.dbm.unary_bounds(node) {
            base.meet(ValueDomain::range(iv.lo, iv.hi))
        } else {
            base
        }
    }

    /// Inserts or intersects the domain of `node` and triggers reduced-product closure.
    pub fn meet_domain(&mut self, node: NodeId, dom: ValueDomain) {
        if self.is_bottom() {
            return;
        }
        let cur = self
            .values
            .get(&node)
            .copied()
            .unwrap_or_else(ValueDomain::top);
        let Some(merged) = cur.try_meet(dom) else {
            self.reachable = false;
            return;
        };
        self.values.insert(node, merged);
        self.reduce_node(node);
    }

    /// Synchronizes interval bounds between `ValueDomain` and `PackedDbm` for `node`.
    pub fn reduce_node(&mut self, node: NodeId) {
        if self.is_bottom() {
            return;
        }
        let Some(dom) = self.values.get(&node).copied() else {
            return;
        };
        let tightened = dom.tighten();
        if tightened.is_empty() {
            self.reachable = false;
            return;
        }
        if !self.dbm.add_lower(node, tightened.lo) {
            self.reachable = false;
            return;
        }
        if !self.dbm.add_upper(node, tightened.hi) {
            self.reachable = false;
            return;
        }
        if let Some(iv) = self.dbm.unary_bounds(node) {
            if let Some(final_dom) = tightened.try_meet(ValueDomain::range(iv.lo, iv.hi)) {
                self.values.insert(node, final_dom);
            } else {
                self.reachable = false;
            }
        } else {
            self.values.insert(node, tightened);
        }
    }

    /// Runs full reduced-product closure across all DBM-tracked variables.
    pub fn reduce(&mut self) {
        if self.is_bottom() {
            self.reachable = false;
            return;
        }
        if !self.dbm.close() {
            self.reachable = false;
            return;
        }
        let keys = self.dbm.tracked_vars();
        for node in keys {
            self.reduce_node(node);
            if !self.reachable {
                return;
            }
        }
    }

    /// Refines both `values` and `dbm` according to `cmp(lhs, rhs) == truth`.
    pub fn refine_cmp(&mut self, mut cmp: CmpKind, lhs: NodeId, rhs: NodeId, truth: bool) {
        if self.is_bottom() {
            return;
        }
        if !truth {
            cmp = cmp.negate();
        }
        let dl = self.domain(lhs);
        let dr = self.domain(rhs);
        let same_sign = (dl.is_nonneg() && dr.is_nonneg() && dl.hi <= TOP_HI && dr.hi <= TOP_HI)
            || (dl.hi < 0 && dr.hi < 0 && dl.lo >= TOP_LO && dr.lo >= TOP_LO);
        let from_unsigned_same_sign = cmp.is_unsigned() && same_sign;
        if from_unsigned_same_sign {
            cmp = cmp.as_signed();
        }
        let same_domain = (dl.hi <= i128::from(i64::MAX)
            && dr.hi <= i128::from(i64::MAX)
            && dl.lo >= i128::from(i64::MIN)
            && dr.lo >= i128::from(i64::MIN))
            || (dl.is_nonneg() && dr.is_nonneg() && dl.hi <= TOP_HI && dr.hi <= TOP_HI);
        match cmp {
            CmpKind::Eq => {
                if same_domain {
                    if let Some(both) = dl.try_meet(dr) {
                        self.values.insert(lhs, both);
                        self.values.insert(rhs, both);
                        if !self.dbm.add_constraint(lhs, rhs, 0)
                            || !self.dbm.add_constraint(rhs, lhs, 0)
                        {
                            self.reachable = false;
                            return;
                        }
                    } else {
                        self.reachable = false;
                        return;
                    }
                }
            }
            CmpKind::Ne => {
                if same_domain {
                    if let Some(c) = dr.is_const() {
                        if dl.is_const() == Some(c) {
                            self.reachable = false;
                            return;
                        }
                        if dl.lo == c {
                            self.meet_domain(lhs, ValueDomain::range(c.saturating_add(1), dl.hi));
                        } else if dl.hi == c {
                            self.meet_domain(lhs, ValueDomain::range(dl.lo, c.saturating_sub(1)));
                        }
                    } else if dl.is_const().is_some() {
                        self.refine_cmp(CmpKind::Ne, rhs, lhs, true);
                        return;
                    }
                }
            }
            CmpKind::Lt => {
                if from_unsigned_same_sign
                    || (dl.hi <= i128::from(i64::MAX)
                        && dr.hi <= i128::from(i64::MAX)
                        && dl.lo >= i128::from(i64::MIN)
                        && dr.lo >= i128::from(i64::MIN))
                {
                    self.meet_domain(lhs, ValueDomain::range(TOP_LO, dr.hi.saturating_sub(1)));
                    self.meet_domain(rhs, ValueDomain::range(dl.lo.saturating_add(1), TOP_HI));
                    if !self.dbm.add_constraint(lhs, rhs, -1) {
                        self.reachable = false;
                        return;
                    }
                }
            }
            CmpKind::Le => {
                if from_unsigned_same_sign
                    || (dl.hi <= i128::from(i64::MAX)
                        && dr.hi <= i128::from(i64::MAX)
                        && dl.lo >= i128::from(i64::MIN)
                        && dr.lo >= i128::from(i64::MIN))
                {
                    self.meet_domain(lhs, ValueDomain::range(TOP_LO, dr.hi));
                    self.meet_domain(rhs, ValueDomain::range(dl.lo, TOP_HI));
                    if !self.dbm.add_constraint(lhs, rhs, 0) {
                        self.reachable = false;
                        return;
                    }
                }
            }
            CmpKind::Gt => {
                let next = if from_unsigned_same_sign {
                    CmpKind::Ult
                } else {
                    CmpKind::Lt
                };
                self.refine_cmp(next, rhs, lhs, true);
                return;
            }
            CmpKind::Ge => {
                let next = if from_unsigned_same_sign {
                    CmpKind::Ule
                } else {
                    CmpKind::Le
                };
                self.refine_cmp(next, rhs, lhs, true);
                return;
            }
            CmpKind::Ult | CmpKind::Ule | CmpKind::Ugt | CmpKind::Uge => {
                if matches!(cmp, CmpKind::Ugt | CmpKind::Uge) {
                    self.refine_cmp(cmp.flip(), rhs, lhs, true);
                    return;
                }
                if let Some(c) = dr.is_const().filter(|&c| c >= 0 && c <= TOP_HI)
                    && (c <= i128::from(i64::MAX) || dl.is_nonneg())
                {
                    let max_u = match cmp {
                        CmpKind::Ult => c.saturating_sub(1),
                        CmpKind::Ule => c,
                        _ => TOP_HI,
                    };
                    self.meet_domain(lhs, ValueDomain::range(0, max_u));
                    let dbm_bound = if matches!(cmp, CmpKind::Ult) { -1 } else { 0 };
                    if !self.dbm.add_lower(lhs, 0) || !self.dbm.add_constraint(lhs, rhs, dbm_bound)
                    {
                        self.reachable = false;
                        return;
                    }
                }
            }
        }
        self.reduce();
    }

    fn merge_states(&self, other: &Self, widen: bool) -> Self {
        if self.is_bottom() {
            return other.clone();
        }
        if other.is_bottom() {
            return self.clone();
        }
        let mut values = BTreeMap::new();
        for (&node, &a) in &self.values {
            if let Some(&b) = other.values.get(&node) {
                let merged = if widen { a.widen(b) } else { a.join(b) };
                values.insert(node, merged);
            }
        }
        let dbm = if widen {
            self.dbm.widen(&other.dbm)
        } else {
            self.dbm.join(&other.dbm)
        };
        Self {
            values,
            dbm,
            memory: self.memory.join(&other.memory),
            reachable: true,
        }
    }

    /// Lattice join across two control-flow states.
    #[must_use]
    pub fn join(&self, other: &Self) -> Self {
        self.merge_states(other, false)
    }

    /// Lattice widening for `Theta` loop convergence.
    #[must_use]
    pub fn widen(&self, next: &Self) -> Self {
        self.merge_states(next, true)
    }

    /// Lattice narrowing for post-fixpoint `Theta` loop refinement.
    #[must_use]
    pub fn narrow(&self, next: &Self) -> Self {
        if self.is_bottom() || next.is_bottom() {
            return Self::bottom();
        }
        let mut values = BTreeMap::new();
        for (&node, &a) in &self.values {
            let b = next.values.get(&node).copied().unwrap_or(a);
            values.insert(node, a.narrow(b));
        }
        for (&node, &b) in &next.values {
            values.entry(node).or_insert(b);
        }
        let mut out = Self {
            values,
            dbm: self.dbm.narrow(&next.dbm),
            memory: next.memory.clone(),
            reachable: true,
        };
        out.reduce();
        out
    }

    /// Semantic entailment (`self <= other` in the abstract lattice):
    /// returns `true` iff every value, DBM, and shadow-epoch constraint of `other`
    /// holds in `self` (independent of DBM slot ordering).
    #[must_use]
    pub fn subsumes(&self, other: &Self) -> bool {
        if self.is_bottom() {
            return true;
        }
        if other.is_bottom() {
            return false;
        }
        for (&node, &dom_other) in &other.values {
            if !self.domain(node).is_subset_of(dom_other) {
                return false;
            }
        }
        if !self.dbm.subsumes(&other.dbm) {
            return false;
        }
        for (&buf, &alloc_other) in &other.memory.allocs {
            let Some(&alloc_self) = self.memory.allocs.get(&buf) else {
                return false;
            };
            if alloc_other.alive && !alloc_self.alive {
                return false;
            }
            if alloc_self.len < alloc_other.len {
                return false;
            }
            if alloc_other.all_init && !alloc_self.all_init {
                return false;
            }
            if !alloc_self.all_init
                && (alloc_self.init_mask & alloc_other.init_mask) != alloc_other.init_mask
            {
                return false;
            }
        }
        true
    }
}

/// Evaluates `a <kind> b` solely from relational `PackedDbm` difference bounds (`a - b <= c`).
#[must_use]
pub fn eval_dbm_cmp(dbm: &PackedDbm, kind: CmpKind, a: NodeId, b: NodeId) -> Option<bool> {
    let ab = dbm.diff_bound(a, b);
    let ba = dbm.diff_bound(b, a);
    match kind {
        CmpKind::Lt => {
            if ab.is_some_and(|c| c <= -1) {
                Some(true)
            } else if ba.is_some_and(|c| c <= 0) {
                Some(false)
            } else {
                None
            }
        }
        CmpKind::Le => {
            if ab.is_some_and(|c| c <= 0) {
                Some(true)
            } else if ba.is_some_and(|c| c <= -1) {
                Some(false)
            } else {
                None
            }
        }
        CmpKind::Gt => eval_dbm_cmp(dbm, CmpKind::Lt, b, a),
        CmpKind::Ge => eval_dbm_cmp(dbm, CmpKind::Le, b, a),
        CmpKind::Eq => {
            if ab.is_some_and(|c| c <= 0) && ba.is_some_and(|c| c <= 0) {
                Some(true)
            } else if ab.is_some_and(|c| c <= -1) || ba.is_some_and(|c| c <= -1) {
                Some(false)
            } else {
                None
            }
        }
        CmpKind::Ne => eval_dbm_cmp(dbm, CmpKind::Eq, a, b).map(|v| !v),
        CmpKind::Ult | CmpKind::Ule | CmpKind::Ugt | CmpKind::Uge => {
            let ua = dbm.unary_bounds(a)?;
            let ub = dbm.unary_bounds(b)?;
            let same_sign = (ua.lo >= 0 && ub.lo >= 0 && ua.hi <= TOP_HI && ub.hi <= TOP_HI)
                || (ua.hi < 0 && ub.hi < 0 && ua.lo >= TOP_LO && ub.lo >= TOP_LO);
            if same_sign {
                eval_dbm_cmp(dbm, kind.as_signed(), a, b)
            } else {
                None
            }
        }
    }
}

/// Soundly wraps an abstract integer `ValueDomain` into `ty`'s modular bitwidth
/// without unsoundly intersecting across wrap boundaries.
#[must_use]
pub fn wrap_domain_to_ty(dom: ValueDomain, ty: ElemTy) -> ValueDomain {
    if dom.is_empty() {
        return ValueDomain::empty();
    }
    if ty == ElemTy::Bool {
        return if dom.is_const() == Some(0) {
            ValueDomain::exact(0)
        } else if !dom.contains(0) {
            ValueDomain::exact(1)
        } else {
            ValueDomain::range(0, 1)
        };
    }
    let nat = ty.natural_domain();
    if !ty.is_int() {
        return dom.meet(nat);
    }
    if dom.is_subset_of(nat) {
        return dom;
    }
    if let Some(c) = dom.is_const() {
        return ValueDomain::exact(ty.cast_i128(c));
    }
    let bits = ty.bits();
    if bits == 0 || bits > 64 {
        return dom.meet(nat);
    }
    let period = 1i128 << u32::from(bits);
    let g = gcd_u128(dom.modulus.max(1).unsigned_abs(), period as u128);
    let (m, r) = if g > 1 && g <= (i128::MAX / 4) as u128 {
        let gi = g as i128;
        (gi, dom.rem.rem_euclid(gi))
    } else {
        (1, 0)
    };
    let (Some(d_lo), Some(d_hi)) = (dom.lo.checked_sub(nat.lo), dom.hi.checked_sub(nat.lo)) else {
        return ValueDomain::congruent(nat.lo, nat.hi, m, r);
    };
    let b_lo = d_lo.div_euclid(period);
    let b_hi = d_hi.div_euclid(period);
    if b_lo == b_hi {
        ValueDomain::congruent(ty.cast_i128(dom.lo), ty.cast_i128(dom.hi), m, r)
    } else {
        ValueDomain::congruent(nat.lo, nat.hi, m, r)
    }
}

/// Canonical reduced-product transfer function for a single RVSDG `Op` under `state`
/// without node-type metadata (uses conservative `64`-bit upper bound for bit-count ops).
#[must_use]
pub fn eval_op_domain(op: &Op, ty: ElemTy, state: &ReducedState, bufs: &[BufDecl]) -> ValueDomain {
    eval_op_domain_with_nodes(op, ty, state, bufs, None)
}

/// Canonical reduced-product transfer function for a single RVSDG `Op` under `state`,
/// resolving exact operand bitwidths from `nodes` for `Popcnt`/`Tzcnt`/`Lzcnt` when available.
#[must_use]
pub fn eval_op_domain_with_nodes(
    op: &Op,
    ty: ElemTy,
    state: &ReducedState,
    bufs: &[BufDecl],
    nodes: Option<&[Node]>,
) -> ValueDomain {
    let d = |id: NodeId| state.domain(id);
    match op {
        Op::ConstInt(v) => ValueDomain::exact(ty.cast_i128(i128::from(*v))),
        Op::ConstF32(_) | Op::ConstF64(_) | Op::MemInit | Op::BufPtr(_) => ty.natural_domain(),
        Op::Alloc { .. }
        | Op::Free { .. }
        | Op::Init { .. }
        | Op::Store { .. }
        | Op::SafetyAssert { .. }
        | Op::CheckGen { .. } => ValueDomain::exact(0),
        Op::SliceLen(b) => {
            if let Some(decl) = bufs.get(usize::from(*b))
                && let Some(len) = decl.known_len()
            {
                return ValueDomain::exact(len as i128);
            }
            ValueDomain::range(0, i128::from(i64::MAX))
        }
        Op::Load { buf, .. } => bufs
            .get(usize::from(*buf))
            .map(|b| {
                b.domain
                    .meet(b.elem_ty.natural_domain())
                    .meet(ty.natural_domain())
            })
            .unwrap_or_else(|| ty.natural_domain()),
        Op::BoundsCheck { idx, len } => {
            d(*idx).meet(ValueDomain::range(0, d(*len).hi.saturating_sub(1)))
        }
        Op::Add(a, b) => wrap_domain_to_ty(d(*a).eval_add(d(*b)), ty),
        Op::Sub(a, b) => {
            let mut res = d(*a).eval_sub(d(*b));
            if let Some(ab) = state.dbm.diff_bound(*a, *b) {
                res = res.meet(ValueDomain::range(i128::MIN, ab));
            }
            if let Some(ba) = state.dbm.diff_bound(*b, *a)
                && let Some(lo) = ba.checked_neg()
            {
                res = res.meet(ValueDomain::range(lo, i128::MAX));
            }
            wrap_domain_to_ty(res, ty)
        }
        Op::Mul(a, b) => wrap_domain_to_ty(d(*a).eval_mul(d(*b)), ty),
        Op::Div(a, b) => {
            let da = if ty.is_int() {
                wrap_domain_to_ty(d(*a), ty)
            } else {
                d(*a)
            };
            let db = if ty.is_int() {
                wrap_domain_to_ty(d(*b), ty)
            } else {
                d(*b)
            };
            wrap_domain_to_ty(da.eval_div(db), ty)
        }
        Op::Rem(a, b) => {
            let da = if ty.is_int() {
                wrap_domain_to_ty(d(*a), ty)
            } else {
                d(*a)
            };
            let db = if ty.is_int() {
                wrap_domain_to_ty(d(*b), ty)
            } else {
                d(*b)
            };
            wrap_domain_to_ty(da.eval_rem(db), ty)
        }
        Op::Shl(a, b) => wrap_domain_to_ty(d(*a).eval_shl(d(*b)), ty),
        Op::Shr(a, b) => wrap_domain_to_ty(d(*a).eval_shr(d(*b)), ty),
        Op::Ushr(a, b) => wrap_domain_to_ty(d(*a).eval_ushr(d(*b)), ty),
        Op::BitAnd(a, b) => wrap_domain_to_ty(d(*a).eval_bitand(d(*b)), ty),
        Op::BitOr(a, b) => wrap_domain_to_ty(d(*a).eval_bitor(d(*b)), ty),
        Op::BitXor(a, b) => wrap_domain_to_ty(d(*a).eval_bitxor(d(*b)), ty),
        Op::BitNot(a) => {
            let da = d(*a);
            if let Some(c) = da.is_const() {
                ValueDomain::exact(ty.cast_i128(!c))
            } else {
                ty.natural_domain()
            }
        }
        Op::Neg(a) => wrap_domain_to_ty(ValueDomain::exact(0).eval_sub(d(*a)), ty),
        Op::Popcnt(a) | Op::Tzcnt(a) | Op::Lzcnt(a) => {
            let max_bits = match nodes.and_then(|ns| ns.get(*a)) {
                Some(op_node) => op_node.ty.bits().max(1),
                None => ty.bits().max(64),
            };
            ValueDomain::range(0, i128::from(max_bits))
        }
        Op::Cmp(k, a, b) => {
            let da_raw = d(*a);
            let db_raw = d(*b);
            let base = if matches!(k, CmpKind::Eq | CmpKind::Ne) {
                // Evaluate 64-bit equality in both unsigned and signed carriers so neither
                // `[1, u64::MAX]` nor `[-5, 5]` loses precision across a wrap boundary.
                let da_u = wrap_domain_to_ty(da_raw, ElemTy::U64);
                let db_u = wrap_domain_to_ty(db_raw, ElemTy::U64);
                let da_i = wrap_domain_to_ty(da_raw, ElemTy::I64);
                let db_i = wrap_domain_to_ty(db_raw, ElemTy::I64);
                da_u.eval_cmp(*k, db_u).meet(da_i.eval_cmp(*k, db_i))
            } else if k.is_unsigned() {
                let da_u = wrap_domain_to_ty(da_raw, ElemTy::U64);
                let db_u = wrap_domain_to_ty(db_raw, ElemTy::U64);
                da_u.eval_cmp(*k, db_u)
            } else {
                let da_i = wrap_domain_to_ty(da_raw, ElemTy::I64);
                let db_i = wrap_domain_to_ty(db_raw, ElemTy::I64);
                da_i.eval_cmp(*k, db_i)
            };
            if base.is_const().is_some() {
                return base;
            }
            let same_u64 = (da_raw.is_nonneg()
                && db_raw.is_nonneg()
                && da_raw.hi <= TOP_HI
                && db_raw.hi <= TOP_HI)
                || (da_raw.hi < 0 && db_raw.hi < 0 && da_raw.lo >= TOP_LO && db_raw.lo >= TOP_LO);
            let eff_k = if k.is_unsigned() && same_u64 {
                k.as_signed()
            } else {
                *k
            };
            let both_i64 = da_raw.hi <= i128::from(i64::MAX)
                && db_raw.hi <= i128::from(i64::MAX)
                && da_raw.lo >= i128::from(i64::MIN)
                && db_raw.lo >= i128::from(i64::MIN);
            let dbm_safe = if k.is_unsigned() {
                eff_k != *k
            } else if matches!(k, CmpKind::Eq | CmpKind::Ne) {
                (da_raw.is_nonneg()
                    && db_raw.is_nonneg()
                    && da_raw.hi <= TOP_HI
                    && db_raw.hi <= TOP_HI)
                    || both_i64
            } else {
                both_i64
            };
            if dbm_safe && let Some(truth) = eval_dbm_cmp(&state.dbm, eff_k, *a, *b) {
                return ValueDomain::exact(i128::from(truth));
            }
            base
        }
        Op::Select { cond, t_val, f_val } => {
            let dc = d(*cond);
            let raw = if dc.is_const() == Some(0) {
                d(*f_val)
            } else if !dc.contains(0) {
                d(*t_val)
            } else {
                d(*t_val).join(d(*f_val))
            };
            wrap_domain_to_ty(raw, ty)
        }
        Op::Cast { val, to, .. } => wrap_domain_to_ty(d(*val), *to),
        Op::Fma(a, b, c) => {
            if ty.is_float() {
                ValueDomain::top()
            } else {
                wrap_domain_to_ty(d(*a).eval_mul(d(*b)).eval_add(d(*c)), ty)
            }
        }
        Op::Abs(a) => wrap_domain_to_ty(d(*a).eval_abs(), ty),
        Op::Min(a, b) => wrap_domain_to_ty(d(*a).eval_min(d(*b)), ty),
        Op::Max(a, b) => wrap_domain_to_ty(d(*a).eval_max(d(*b)), ty),
        Op::FSqrt(_) => ty.natural_domain(),
        Op::Broadcast { val, .. } | Op::Shuffle { lhs: val, .. } => wrap_domain_to_ty(d(*val), ty),
        Op::BarrettDiv { val, divisor, .. } => wrap_domain_to_ty(
            d(*val).eval_div(ValueDomain::exact(i128::from(*divisor))),
            ty,
        ),
        Op::MersenneRem { val, k } => {
            let dv = d(*val);
            let m = 1i128
                .checked_shl(u32::from(*k))
                .unwrap_or(TOP_HI)
                .saturating_sub(1);
            let raw = if dv.is_nonneg() && dv.hi < m {
                dv
            } else {
                ValueDomain::range(0, m.saturating_sub(1))
            };
            wrap_domain_to_ty(raw, ty)
        }
        Op::NarrowPack {
            lhs, rhs, dst_ty, ..
        } => wrap_domain_to_ty(d(*lhs).join(d(*rhs)), *dst_ty),
        Op::RegionArg { .. }
        | Op::Gamma { .. }
        | Op::Theta { .. }
        | Op::Project { .. }
        | Op::HostEffect { .. } => ty.natural_domain(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::rvsdg::Function;

    #[test]
    fn bitcount_domain_uses_operand_bitwidth_and_sound_none_fallback() {
        let mut f = Function::new("lzcnt_widths");
        let p_u64 = f.add_param("x64", ElemTy::U64, ElemTy::U64.natural_domain());
        let p_u8 = f.add_param("x8", ElemTy::U8, ElemTy::U8.natural_domain());
        let r = f.root_region;
        let lz64 = f.push_node(r, ElemTy::U32, Op::Lzcnt(p_u64));
        let lz8 = f.push_node(r, ElemTy::U32, Op::Lzcnt(p_u8));
        let tz64 = f.push_node(r, ElemTy::U32, Op::Tzcnt(p_u64));
        let pc64 = f.push_node(r, ElemTy::U32, Op::Popcnt(p_u64));

        let st = ReducedState::top();
        assert_eq!(
            eval_op_domain_with_nodes(&f.nodes[lz64].op, ElemTy::U32, &st, &[], Some(&f.nodes)),
            ValueDomain::range(0, 64)
        );
        assert_eq!(
            eval_op_domain_with_nodes(&f.nodes[tz64].op, ElemTy::U32, &st, &[], Some(&f.nodes)),
            ValueDomain::range(0, 64)
        );
        assert_eq!(
            eval_op_domain_with_nodes(&f.nodes[pc64].op, ElemTy::U32, &st, &[], Some(&f.nodes)),
            ValueDomain::range(0, 64)
        );
        assert_eq!(
            eval_op_domain_with_nodes(&f.nodes[lz8].op, ElemTy::U32, &st, &[], Some(&f.nodes)),
            ValueDomain::range(0, 8)
        );
        assert_eq!(
            eval_op_domain(&f.nodes[lz64].op, ElemTy::U32, &st, &[]),
            ValueDomain::range(0, 64)
        );
    }
}
