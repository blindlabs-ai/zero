//! Reduced-product abstract domain combining intervals, Extended-GCD
//! congruences, scoped per-region difference-bound matrices, and shadow-epoch
//! allocation state.

use std::collections::BTreeSet;

use crate::ir::witness::{PhysReg, RegClass};

/// Unique identifier for an SSA node within an RVSDG function.
pub type NodeId = usize;

/// Unique identifier for a region within an RVSDG function.
pub type RegionId = usize;

/// Maximum number of integer variables tracked simultaneously in one region DBM.
pub const MAX_DBM_VARS: usize = 32;

/// Sentinel representing `+infinity` in a difference-bound matrix.
pub const DBM_INF: i128 = i128::MAX / 4;

/// Canonical lower bound of the 64-bit signed/unsigned integer carrier (`i64::MIN as i128`).
pub const TOP_LO: i128 = i64::MIN as i128;

/// Canonical upper bound of the 64-bit signed/unsigned integer carrier (`u64::MAX as i128`).
pub const TOP_HI: i128 = u64::MAX as i128;

/// Comparison predicate shared across IR nodes, abstract evaluation, and witnesses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CmpKind {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Ult,
    Ule,
    Ugt,
    Uge,
}

impl CmpKind {
    const SYMS: [&'static str; 10] = ["==", "!=", "<", "<=", ">", ">=", "<u", "<=u", ">u", ">=u"];
    const NEGATE_MAP: [Self; 10] = [
        Self::Ne,
        Self::Eq,
        Self::Ge,
        Self::Gt,
        Self::Le,
        Self::Lt,
        Self::Uge,
        Self::Ugt,
        Self::Ule,
        Self::Ult,
    ];
    const FLIP_MAP: [Self; 10] = [
        Self::Eq,
        Self::Ne,
        Self::Gt,
        Self::Ge,
        Self::Lt,
        Self::Le,
        Self::Ugt,
        Self::Uge,
        Self::Ult,
        Self::Ule,
    ];

    const fn map_kind(self, table: [Self; 10]) -> Self {
        let idx = self as usize;
        if idx < table.len() { table[idx] } else { self }
    }

    /// Returns the logical negation of this comparison predicate.
    #[must_use]
    pub const fn negate(self) -> Self {
        self.map_kind(Self::NEGATE_MAP)
    }

    /// Swaps operand direction (`a op b` becomes `b op.flip() a`).
    #[must_use]
    pub const fn flip(self) -> Self {
        self.map_kind(Self::FLIP_MAP)
    }

    /// Returns `true` for unsigned integer comparisons.
    #[must_use]
    pub const fn is_unsigned(self) -> bool {
        matches!(self, Self::Ult | Self::Ule | Self::Ugt | Self::Uge)
    }

    /// Returns the signed (`signed = true`) or unsigned (`signed = false`) variant of `self`.
    #[must_use]
    pub const fn with_signedness(self, signed: bool) -> Self {
        match (self, signed) {
            (Self::Lt | Self::Ult, true) => Self::Lt,
            (Self::Lt | Self::Ult, false) => Self::Ult,
            (Self::Le | Self::Ule, true) => Self::Le,
            (Self::Le | Self::Ule, false) => Self::Ule,
            (Self::Gt | Self::Ugt, true) => Self::Gt,
            (Self::Gt | Self::Ugt, false) => Self::Ugt,
            (Self::Ge | Self::Uge, true) => Self::Ge,
            (Self::Ge | Self::Uge, false) => Self::Uge,
            (other, _) => other,
        }
    }

    /// Converts an unsigned comparison into its signed counterpart when signs agree.
    #[must_use]
    pub const fn as_signed(self) -> Self {
        self.with_signedness(true)
    }

    /// Converts a signed comparison into its unsigned counterpart.
    #[must_use]
    pub const fn as_unsigned(self) -> Self {
        self.with_signedness(false)
    }

    /// Evaluates the concrete comparison on two 64-bit integer values.
    #[must_use]
    pub const fn eval(self, a: i64, b: i64) -> bool {
        self.eval_i128(a as i128, b as i128)
    }

    /// Evaluates the concrete comparison on two `i128` carrier values
    /// (mathematical order for signed/Eq/Ne, 64-bit unsigned bit-pattern order for `U*`).
    #[must_use]
    pub const fn eval_i128(self, a: i128, b: i128) -> bool {
        match self {
            Self::Eq => a == b,
            Self::Ne => a != b,
            Self::Lt => a < b,
            Self::Le => a <= b,
            Self::Gt => a > b,
            Self::Ge => a >= b,
            Self::Ult => (a as u64) < (b as u64),
            Self::Ule => (a as u64) <= (b as u64),
            Self::Ugt => (a as u64) > (b as u64),
            Self::Uge => (a as u64) >= (b as u64),
        }
    }

    /// Returns the human-readable operator symbol.
    #[must_use]
    pub const fn sym(self) -> &'static str {
        let idx = self as usize;
        if idx < Self::SYMS.len() {
            Self::SYMS[idx]
        } else {
            "=="
        }
    }
}

/// Target hardware profile and register budget specification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ArchProfile {
    #[default]
    X86_64Avx2,
    X86_64Avx512,
    Aarch64Neon,
    Wasm32Simd128,
}

/// Physical register file budget for a target architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RegBudget {
    pub max_gprs: usize,
    pub max_vecs: usize,
    pub simd_bits: usize,
    pub lanes_i64: usize,
}

impl ArchProfile {
    const SPECS: [(&'static str, RegBudget); 4] = [
        (
            "x86_64-avx2",
            RegBudget {
                max_gprs: 14,
                max_vecs: 16,
                simd_bits: 256,
                lanes_i64: 4,
            },
        ),
        (
            "x86_64-avx512",
            RegBudget {
                max_gprs: 14,
                max_vecs: 32,
                simd_bits: 512,
                lanes_i64: 8,
            },
        ),
        (
            "aarch64-neon",
            RegBudget {
                max_gprs: 28,
                max_vecs: 32,
                simd_bits: 128,
                lanes_i64: 2,
            },
        ),
        (
            "wasm32-simd128",
            RegBudget {
                max_gprs: 32,
                max_vecs: 32,
                simd_bits: 128,
                lanes_i64: 2,
            },
        ),
    ];

    /// Returns the architectural register budget for this target.
    #[must_use]
    pub const fn budget(self) -> RegBudget {
        Self::SPECS[self as usize].1
    }

    /// Returns the canonical target profile name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        Self::SPECS[self as usize].0
    }

    /// Returns `true` if logical pool register `reg` is callee-saved under `self`.
    #[must_use]
    pub const fn is_callee_saved(self, reg: PhysReg) -> bool {
        match (self, reg.class) {
            // Logical GPR pool indices 8..=13 map to RBX, RBP, R12..R15 in `zero-asm`.
            (Self::X86_64Avx2 | Self::X86_64Avx512, RegClass::Gpr) => {
                reg.index >= 8 && reg.index <= 13
            }
            (Self::Aarch64Neon, RegClass::Gpr) => reg.index >= 19 && reg.index <= 28,
            (Self::Aarch64Neon, RegClass::Vec) => reg.index >= 8 && reg.index <= 15,
            _ => false,
        }
    }
}

/// Closed integer interval `[lo, hi]`. Empty iff `lo > hi`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Interval {
    pub lo: i128,
    pub hi: i128,
}

impl Interval {
    /// Returns the empty (bottom) interval.
    #[must_use]
    pub const fn empty() -> Self {
        Self { lo: 1, hi: 0 }
    }

    /// Returns the full carrier interval (`[TOP_LO, TOP_HI]`).
    #[must_use]
    pub const fn top() -> Self {
        Self {
            lo: TOP_LO,
            hi: TOP_HI,
        }
    }

    /// Returns `[lo, hi]`, or empty when `lo > hi`.
    #[must_use]
    pub const fn range(lo: i128, hi: i128) -> Self {
        if lo <= hi {
            Self { lo, hi }
        } else {
            Self::empty()
        }
    }

    /// Returns the singleton interval `[v, v]`.
    #[must_use]
    pub const fn exact(v: i128) -> Self {
        Self { lo: v, hi: v }
    }

    /// Returns `true` if this interval contains no integers.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.lo > self.hi
    }

    /// Returns `Some(c)` if this interval represents a single constant.
    #[must_use]
    pub const fn is_const(self) -> Option<i128> {
        if self.lo == self.hi {
            Some(self.lo)
        } else {
            None
        }
    }

    /// Returns `true` if `self` is non-empty and every member is `>= 0`.
    #[must_use]
    pub const fn is_nonneg(self) -> bool {
        !self.is_empty() && self.lo >= 0
    }

    /// Returns `true` if `v` lies inside `[lo, hi]`.
    #[must_use]
    pub const fn contains(self, v: i128) -> bool {
        !self.is_empty() && v >= self.lo && v <= self.hi
    }

    /// Returns `true` if every integer in `self` is also in `other`.
    #[must_use]
    pub const fn is_subset_of(self, other: Self) -> bool {
        self.is_empty() || (!other.is_empty() && self.lo >= other.lo && self.hi <= other.hi)
    }

    const fn combine_bounds(self, other: Self, is_meet: bool) -> Self {
        if self.is_empty() {
            return if is_meet { Self::empty() } else { other };
        }
        if other.is_empty() {
            return if is_meet { Self::empty() } else { self };
        }
        let pick_lo = if (self.lo < other.lo) ^ is_meet {
            self.lo
        } else {
            other.lo
        };
        let pick_hi = if (self.hi > other.hi) ^ is_meet {
            self.hi
        } else {
            other.hi
        };
        Self::range(pick_lo, pick_hi)
    }

    /// Interval join (least upper bound).
    #[must_use]
    pub const fn join(self, other: Self) -> Self {
        self.combine_bounds(other, false)
    }

    /// Interval meet (greatest lower bound).
    #[must_use]
    pub const fn meet(self, other: Self) -> Self {
        self.combine_bounds(other, true)
    }

    /// Standard Cousot interval widening (`self` widened by `next`).
    #[must_use]
    pub const fn widen(self, next: Self) -> Self {
        if self.is_empty() {
            return next;
        }
        if next.is_empty() {
            return self;
        }
        let lo = if next.lo < self.lo {
            if next.lo < TOP_LO { i128::MIN } else { TOP_LO }
        } else {
            self.lo
        };
        let hi = if next.hi > self.hi {
            if next.hi > TOP_HI { i128::MAX } else { TOP_HI }
        } else {
            self.hi
        };
        Self { lo, hi }
    }

    /// Standard Cousot interval narrowing (`self` narrowed by `next`).
    #[must_use]
    pub const fn narrow(self, next: Self) -> Self {
        if self.is_empty() || next.is_empty() {
            return Self::empty();
        }
        let lo = if self.lo == TOP_LO || self.lo == i128::MIN {
            next.lo
        } else {
            self.lo
        };
        let hi = if self.hi == TOP_HI || self.hi == i128::MAX {
            next.hi
        } else {
            self.hi
        };
        Self::range(lo, hi)
    }
}

/// Modular congruence `x == rem (mod modulus)` with `modulus >= 1` and `0 <= rem < modulus`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Congruence {
    pub modulus: i128,
    pub rem: i128,
}

impl Congruence {
    /// Returns the top congruence (`x == 0 (mod 1)`), matching every integer.
    #[must_use]
    pub const fn top() -> Self {
        Self { modulus: 1, rem: 0 }
    }

    /// Constructs a canonical congruence `x == rem (mod modulus)`.
    #[must_use]
    pub fn new(modulus: i128, rem: i128) -> Self {
        let m = if modulus > 1 { modulus } else { 1 };
        Self {
            modulus: m,
            rem: rem.rem_euclid(m),
        }
    }

    /// Returns `true` if `v == rem (mod modulus)`.
    #[must_use]
    pub fn contains(self, v: i128) -> bool {
        self.modulus <= 1 || v.rem_euclid(self.modulus) == self.rem
    }
}

pub(super) const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

pub(super) fn gcd_i128(a: i128, b: i128) -> i128 {
    let g = gcd_u128(a.unsigned_abs(), b.unsigned_abs());
    if g == 0 || g > i128::MAX as u128 {
        1
    } else {
        g as i128
    }
}

pub(super) const fn ext_gcd_i128(a: i128, b: i128) -> (i128, i128) {
    let (mut old_r, mut r) = (a, b);
    let (mut old_s, mut s) = (1i128, 0i128);
    while r != 0 {
        let q = old_r.wrapping_div(r);
        let nr = old_r.wrapping_sub(q.wrapping_mul(r));
        let ns = old_s.wrapping_sub(q.wrapping_mul(s));
        old_r = r;
        r = nr;
        old_s = s;
        s = ns;
    }
    if old_r < 0 {
        (old_r.wrapping_neg(), old_s.wrapping_neg())
    } else {
        (old_r, old_s)
    }
}

const BARRETT_SHIFTS: [u8; 7] = [20, 24, 28, 30, 32, 36, 40];

const fn barrett_step(
    du: u128,
    xm: u128,
    mq: u128,
    idx: usize,
    fallback: Option<(i64, u8)>,
) -> Option<(i64, u8)> {
    if idx >= BARRETT_SHIFTS.len() {
        return fallback;
    }
    let s = BARRETT_SHIFTS[idx];
    let ts = 1u128 << s;
    let m = ts.div_ceil(du);
    let err = m.saturating_mul(du).saturating_sub(ts);
    let lhs = mq
        .saturating_mul(err)
        .saturating_add((du - 1).saturating_mul(m));
    if lhs < ts && xm.saturating_mul(m) <= i64::MAX as u128 && m <= i64::MAX as u128 {
        if s <= 32 && m <= u32::MAX as u128 {
            return Some((m as i64, s));
        }
        let next_fb = if fallback.is_some() {
            fallback
        } else {
            Some((m as i64, s))
        };
        return barrett_step(du, xm, mq, idx + 1, next_fb);
    }
    barrett_step(du, xm, mq, idx + 1, fallback)
}

/// Computes exact unsigned Barrett multiplication parameters `(mul_const, shift)`
/// proving `(x * mul_const) >> shift == x / d` for all `0 <= x <= max_x`.
#[must_use]
pub const fn barrett_params(d: i64, max_x: i64) -> Option<(i64, u8)> {
    if d < 3 || (d as u64).is_power_of_two() || max_x < 0 {
        None
    } else {
        let du = d as u128;
        let xm = max_x as u128;
        barrett_step(du, xm, xm / du, 0, None)
    }
}

mod domain;
mod eval;

pub use domain::{Domain, ValueDomain};
pub use eval::{
    AllocState, ReducedState, ShadowEpoch, eval_dbm_cmp, eval_op_domain, eval_op_domain_with_nodes,
    wrap_domain_to_ty,
};

/// Scoped per-region Difference-Bound Matrix tracking up to `MAX_DBM_VARS`
/// integer variables plus synthetic zero vertex `0`.
///
/// Entry `(i, j)` stores `c` such that `val(i) - val(j) <= c`.
#[derive(Clone, Debug)]
pub struct SparseDbm {
    vars: Vec<NodeId>,
    matrix: Vec<i128>,
    feasible: bool,
    closed: bool,
}

impl PartialEq for SparseDbm {
    fn eq(&self, other: &Self) -> bool {
        self.vars == other.vars && self.matrix == other.matrix && self.feasible == other.feasible
    }
}

impl Eq for SparseDbm {}

impl Default for SparseDbm {
    fn default() -> Self {
        Self::top()
    }
}

impl SparseDbm {
    /// Returns the unconstrained top DBM.
    #[must_use]
    pub fn top() -> Self {
        Self {
            vars: Vec::new(),
            matrix: vec![0],
            feasible: true,
            closed: true,
        }
    }

    /// Returns the unsatisfiable bottom DBM.
    #[must_use]
    pub fn bottom() -> Self {
        Self {
            vars: Vec::new(),
            matrix: vec![0],
            feasible: false,
            closed: true,
        }
    }

    /// Returns `true` if this DBM has a negative-weight cycle.
    #[must_use]
    pub const fn is_bottom(&self) -> bool {
        !self.feasible
    }

    /// Returns `true` if this DBM is already shortest-path closed.
    #[must_use]
    pub const fn is_closed(&self) -> bool {
        self.closed
    }

    /// Returns the ordered list of tracked `NodeId`s (`1..=vars.len()`).
    #[must_use]
    pub fn tracked_vars(&self) -> &[NodeId] {
        &self.vars
    }

    fn dim(&self) -> usize {
        self.vars.len() + 1
    }

    fn slot_of(&self, node: NodeId) -> Option<usize> {
        self.vars.iter().position(|&n| n == node).map(|i| i + 1)
    }

    /// Ensures `node` is tracked in this DBM, returning its matrix index `1..=32`,
    /// or `None` if `MAX_DBM_VARS` is already full.
    pub fn track(&mut self, node: NodeId) -> Option<usize> {
        if !self.feasible {
            return None;
        }
        if let Some(slot) = self.slot_of(node) {
            return Some(slot);
        }
        if self.vars.len() >= MAX_DBM_VARS {
            return None;
        }
        let old_dim = self.dim();
        let new_dim = old_dim + 1;
        let mut next_mat = vec![DBM_INF; new_dim * new_dim];
        for i in 0..old_dim {
            for j in 0..old_dim {
                next_mat[i * new_dim + j] = self.matrix[i * old_dim + j];
            }
        }
        next_mat[(new_dim - 1) * new_dim + (new_dim - 1)] = 0;
        self.vars.push(node);
        self.matrix = next_mat;
        Some(new_dim - 1)
    }

    fn cell(&self, i: usize, j: usize) -> i128 {
        let d = self.dim();
        self.matrix[i * d + j]
    }

    fn set_cell(&mut self, i: usize, j: usize, val: i128) {
        let d = self.dim();
        self.matrix[i * d + j] = val;
    }

    pub(crate) fn raw_upper_128(&self, u: NodeId) -> i128 {
        if !self.feasible {
            return -1;
        }
        self.slot_of(u).map_or(DBM_INF, |iu| self.cell(iu, 0))
    }

    pub(crate) fn raw_lower_neg_128(&self, u: NodeId) -> i128 {
        if !self.feasible {
            return -1;
        }
        self.slot_of(u).map_or(DBM_INF, |iu| self.cell(0, iu))
    }

    pub(crate) fn from_raw_parts(
        vars: Vec<NodeId>,
        matrix: Vec<i128>,
        feasible: bool,
        closed: bool,
    ) -> Self {
        Self {
            vars,
            matrix,
            feasible,
            closed,
        }
    }

    fn compact_to_indices(&mut self, kept_indices: &[usize]) -> bool {
        if !self.closed && !self.close() {
            return false;
        }
        if kept_indices.len() == self.vars.len() {
            return true;
        }
        if kept_indices.is_empty() {
            self.vars.clear();
            self.matrix = vec![0];
            self.closed = true;
            return true;
        }
        let old_d = self.dim();
        let new_d = kept_indices.len() + 1;
        let mut new_vars = Vec::with_capacity(kept_indices.len());
        let mut new_matrix = vec![DBM_INF; new_d * new_d];
        new_matrix[0] = 0;
        for (ni, &oi_var) in kept_indices.iter().enumerate() {
            new_vars.push(self.vars[oi_var]);
            let oi = oi_var + 1;
            let dst_i = ni + 1;
            new_matrix[dst_i * new_d] = self.matrix[oi * old_d];
            new_matrix[dst_i] = self.matrix[oi];
            new_matrix[dst_i * new_d + dst_i] = 0;
            for (nj, &oj_var) in kept_indices.iter().enumerate() {
                if ni == nj {
                    continue;
                }
                let oj = oj_var + 1;
                new_matrix[dst_i * new_d + (nj + 1)] = self.matrix[oi * old_d + oj];
            }
        }
        self.vars = new_vars;
        self.matrix = new_matrix;
        self.closed = true;
        true
    }

    /// Restricts this DBM to variables in `keep`, closing first if needed.
    pub(crate) fn restrict_to(&mut self, keep: &BTreeSet<NodeId>) -> bool {
        if !self.feasible {
            return false;
        }
        let kept_indices: Vec<usize> = self
            .vars
            .iter()
            .enumerate()
            .filter_map(|(i, v)| keep.contains(v).then_some(i))
            .collect();
        self.compact_to_indices(&kept_indices)
    }

    /// Removes `node` from this DBM while preserving transitive constraints among remaining vars.
    pub(crate) fn remove_var(&mut self, node: NodeId) -> bool {
        if !self.feasible {
            return false;
        }
        let Some(pos) = self.vars.iter().position(|&n| n == node) else {
            return true;
        };
        let kept_indices: Vec<usize> = (0..self.vars.len()).filter(|&i| i != pos).collect();
        self.compact_to_indices(&kept_indices)
    }

    fn relax_via(&mut self, u: usize, v: usize, weight: i128) {
        let d = self.dim();
        for i in 0..d {
            let iu = self.cell(i, u);
            if iu >= DBM_INF {
                continue;
            }
            let iu_w = iu.saturating_add(weight);
            for j in 0..d {
                let vj = self.cell(v, j);
                if vj >= DBM_INF {
                    continue;
                }
                let cand = iu_w.saturating_add(vj);
                if cand < self.cell(i, j) {
                    self.set_cell(i, j, cand);
                }
            }
        }
    }

    fn add_edge_idx(&mut self, u: usize, v: usize, c: i128) -> bool {
        if !self.feasible {
            return false;
        }
        if u == v {
            if c < 0 {
                self.feasible = false;
                return false;
            }
            return true;
        }
        if self.cell(u, v) <= c {
            return true;
        }
        let rev = self.cell(v, u);
        if rev < DBM_INF && c.saturating_add(rev) < 0 {
            self.feasible = false;
            return false;
        }
        self.relax_via(u, v, c);
        for k in 0..self.dim() {
            if self.cell(k, k) < 0 {
                self.feasible = false;
                return false;
            }
        }
        true
    }

    /// Runs full Floyd-Warshall shortest-path closure (e.g., after `widen` or `narrow`).
    /// Returns `false` if a negative cycle is detected (infeasible).
    pub fn close(&mut self) -> bool {
        if !self.feasible {
            return false;
        }
        if self.closed {
            return true;
        }
        let d = self.dim();
        if d <= 1 {
            self.closed = true;
            return true;
        }
        if d == 2 {
            let lo_neg = self.cell(0, 1);
            let hi = self.cell(1, 0);
            if lo_neg < DBM_INF && hi < DBM_INF && lo_neg.saturating_add(hi) < 0 {
                self.feasible = false;
                return false;
            }
            self.closed = true;
            return true;
        }
        for k in 0..d {
            self.relax_via(k, k, 0);
            if self.cell(k, k) < 0 {
                self.feasible = false;
                return false;
            }
        }
        self.closed = true;
        true
    }

    /// Adds difference constraint `val(u) - val(v) <= c` with incremental shortest-path closure.
    /// Returns `false` if a negative cycle is created (infeasible).
    pub fn add_constraint(&mut self, u: NodeId, v: NodeId, c: i128) -> bool {
        let Some(iu) = self.track(u) else {
            return self.feasible;
        };
        let Some(iv) = self.track(v) else {
            return self.feasible;
        };
        self.add_edge_idx(iu, iv, c)
    }

    /// Adds unary upper bound `val(u) <= hi` (`val(u) - 0 <= hi`).
    pub fn add_upper(&mut self, u: NodeId, hi: i128) -> bool {
        let Some(iu) = self.track(u) else {
            return self.feasible;
        };
        self.add_edge_idx(iu, 0, hi)
    }

    /// Adds unary lower bound `val(u) >= lo` (`0 - val(u) <= -lo`).
    pub fn add_lower(&mut self, u: NodeId, lo: i128) -> bool {
        let Some(iu) = self.track(u) else {
            return self.feasible;
        };
        self.add_edge_idx(0, iu, lo.saturating_neg())
    }

    /// Enforces `dst == src + offset` (`dst - src <= offset` and `src - dst <= -offset`).
    pub fn assign_offset(&mut self, dst: NodeId, src: NodeId, offset: i128) -> bool {
        if dst == src {
            return offset == 0 && self.feasible;
        }
        self.forget(dst);
        let Some(id) = self.track(dst) else {
            return self.feasible;
        };
        let Some(is) = self.track(src) else {
            return self.feasible;
        };
        self.add_edge_idx(id, is, offset) && self.add_edge_idx(is, id, -offset)
    }

    /// Projects away `node` while preserving all transitive relations among other variables.
    pub fn forget(&mut self, node: NodeId) {
        let Some(idx) = self.slot_of(node) else {
            return;
        };
        let d = self.dim();
        for k in 0..d {
            if k != idx {
                self.set_cell(idx, k, DBM_INF);
                self.set_cell(k, idx, DBM_INF);
            }
        }
        self.set_cell(idx, idx, 0);
    }

    /// Returns the tightest proven bound `c` for `val(u) - val(v) <= c`, if bounded.
    #[must_use]
    pub fn diff_bound(&self, u: NodeId, v: NodeId) -> Option<i128> {
        if !self.feasible {
            return Some(-1);
        }
        if u == v {
            return Some(0);
        }
        let iu = self.slot_of(u)?;
        let iv = self.slot_of(v)?;
        let c = self.cell(iu, iv);
        if c < DBM_INF { Some(c) } else { None }
    }

    /// Returns proven unary `[lo, hi]` bounds for `u` implied by this DBM.
    #[must_use]
    pub fn unary_bounds(&self, u: NodeId) -> Option<Interval> {
        if !self.feasible {
            return Some(Interval::empty());
        }
        let iu = self.slot_of(u)?;
        let hi_raw = self.cell(iu, 0);
        let lo_neg = self.cell(0, iu);
        let lo = if lo_neg < DBM_INF {
            lo_neg.saturating_neg()
        } else {
            TOP_LO
        };
        let hi = if hi_raw < DBM_INF { hi_raw } else { TOP_HI };
        Some(Interval::range(lo, hi))
    }

    /// Discharges `0 <= idx + offset` and `idx + k <= len` (`k >= 1`) using DBM relations.
    #[must_use]
    pub fn discharge_oob(&self, idx: NodeId, k: i128, len: NodeId) -> bool {
        if !self.feasible {
            return true;
        }
        if k < 1 {
            return false;
        }
        let Some(iu) = self.slot_of(idx) else {
            return false;
        };
        let nonneg = self.cell(0, iu) <= 0;
        let Some(il) = self.slot_of(len) else {
            return false;
        };
        let below_len = self.cell(iu, il) <= k.saturating_neg();
        nonneg && below_len
    }

    fn merge_common(&self, other: &Self, widen: bool) -> Self {
        if !self.feasible {
            return other.clone();
        }
        if !other.feasible {
            return self.clone();
        }
        let mut out = Self::top();
        for &v in &self.vars {
            if other.slot_of(v).is_some() {
                let _ = out.track(v);
            }
        }
        let common = out.vars.clone();
        let d = out.dim();
        for i in 0..d {
            for j in 0..d {
                if i == j {
                    continue;
                }
                let si = if i == 0 {
                    0
                } else {
                    self.slot_of(common[i - 1]).unwrap_or(0)
                };
                let sj = if j == 0 {
                    0
                } else {
                    self.slot_of(common[j - 1]).unwrap_or(0)
                };
                let oi = if i == 0 {
                    0
                } else {
                    other.slot_of(common[i - 1]).unwrap_or(0)
                };
                let oj = if j == 0 {
                    0
                } else {
                    other.slot_of(common[j - 1]).unwrap_or(0)
                };
                let a = self.cell(si, sj);
                let b = other.cell(oi, oj);
                let val = if widen {
                    if b <= a { a } else { DBM_INF }
                } else {
                    a.max(b)
                };
                out.set_cell(i, j, val);
            }
        }
        out.closed = !widen && self.closed && other.closed;
        out
    }

    /// Pointwise DBM join over variables tracked in both states.
    #[must_use]
    pub fn join(&self, other: &Self) -> Self {
        self.merge_common(other, false)
    }

    /// Pointwise DBM meet with shortest-path closure.
    #[must_use]
    pub fn meet(&self, other: &Self) -> Option<Self> {
        if !self.feasible || !other.feasible {
            return None;
        }
        let mut out = self.clone();
        for (i, &u) in other.vars.iter().enumerate() {
            let iu = i + 1;
            let hi = other.cell(iu, 0);
            if hi < DBM_INF && !out.add_upper(u, hi) {
                return None;
            }
            let neg_lo = other.cell(0, iu);
            if neg_lo < DBM_INF && !out.add_lower(u, neg_lo.saturating_neg()) {
                return None;
            }
            for (j, &v) in other.vars.iter().enumerate() {
                if i == j {
                    continue;
                }
                let c = other.cell(iu, j + 1);
                if c < DBM_INF && !out.add_constraint(u, v, c) {
                    return None;
                }
            }
        }
        Some(out)
    }

    /// Standard Mine DBM widening: preserves stable constraints, drops unstable ones to `DBM_INF`.
    #[must_use]
    pub fn widen(&self, next: &Self) -> Self {
        self.merge_common(next, true)
    }

    /// Standard DBM narrowing: replaces `DBM_INF` entries with `next` bounds.
    #[must_use]
    pub fn narrow(&self, next: &Self) -> Self {
        if !self.feasible || !next.feasible {
            return Self::bottom();
        }
        let mut out = self.clone();
        for &v in &next.vars {
            let _ = out.track(v);
        }
        let d = out.dim();
        let vars = out.vars.clone();
        for i in 0..d {
            for j in 0..d {
                if i == j {
                    continue;
                }
                let oi = if i == 0 {
                    Some(0)
                } else {
                    next.slot_of(vars[i - 1])
                };
                let oj = if j == 0 {
                    Some(0)
                } else {
                    next.slot_of(vars[j - 1])
                };
                if let (Some(ni), Some(nj)) = (oi, oj) {
                    if out.cell(i, j) >= DBM_INF && next.cell(ni, nj) < DBM_INF {
                        out.set_cell(i, j, next.cell(ni, nj));
                    }
                }
            }
        }
        out.closed = false;
        out
    }

    /// Semantic entailment: returns `true` iff every relation in `other` is
    /// satisfied (at least as tightly) by `self`, independent of `vars` slot order.
    #[must_use]
    pub fn subsumes(&self, other: &Self) -> bool {
        if !self.feasible {
            return true;
        }
        if !other.feasible {
            return false;
        }
        for (i, &u) in other.vars.iter().enumerate() {
            let oi = i + 1;
            let hi_other = other.cell(oi, 0);
            if hi_other < DBM_INF {
                let Some(si) = self.slot_of(u) else {
                    return false;
                };
                if self.cell(si, 0) > hi_other {
                    return false;
                }
            }
            let neg_lo_other = other.cell(0, oi);
            if neg_lo_other < DBM_INF {
                let Some(si) = self.slot_of(u) else {
                    return false;
                };
                if self.cell(0, si) > neg_lo_other {
                    return false;
                }
            }
            for (j, &v) in other.vars.iter().enumerate() {
                if i == j {
                    continue;
                }
                let c_other = other.cell(oi, j + 1);
                if c_other < DBM_INF {
                    match self.diff_bound(u, v) {
                        Some(c_self) if c_self <= c_other => {}
                        _ => return false,
                    }
                }
            }
        }
        true
    }
}
