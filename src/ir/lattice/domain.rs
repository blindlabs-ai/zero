use crate::ir::rvsdg::ElemTy;

use super::{
    CmpKind, Congruence, Interval, TOP_HI, TOP_LO, ext_gcd_i128, gcd_i128, gcd_u128,
    wrap_domain_to_ty,
};

const MAX_CONG_MOD: i128 = i128::MAX / 4;

/// Combined interval and modular congruence value domain (`Interval x Congruence`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ValueDomain {
    pub lo: i128,
    pub hi: i128,
    pub modulus: i128,
    pub rem: i128,
}

impl Default for ValueDomain {
    fn default() -> Self {
        Self::top()
    }
}

impl ValueDomain {
    /// Empty (bottom) value domain.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            lo: 1,
            hi: 0,
            modulus: 1,
            rem: 0,
        }
    }

    /// Top value domain covering `[TOP_LO, TOP_HI]` (`[i64::MIN, u64::MAX]`).
    #[must_use]
    pub const fn top() -> Self {
        Self {
            lo: TOP_LO,
            hi: TOP_HI,
            modulus: 1,
            rem: 0,
        }
    }

    /// Unconstrained interval `[lo, hi]`.
    #[must_use]
    pub const fn range(lo: i128, hi: i128) -> Self {
        if lo <= hi {
            Self {
                lo,
                hi,
                modulus: 1,
                rem: 0,
            }
        } else {
            Self::empty()
        }
    }

    /// Singleton value `v`.
    #[must_use]
    pub const fn exact(v: i128) -> Self {
        Self {
            lo: v,
            hi: v,
            modulus: 1,
            rem: 0,
        }
    }

    /// Constructs a tightened `ValueDomain` from `[lo, hi]` and `x == rem (mod modulus)`.
    #[must_use]
    pub fn congruent(lo: i128, hi: i128, modulus: i128, rem: i128) -> Self {
        if lo > hi {
            return Self::empty();
        }
        if lo == hi {
            let c = Congruence::new(modulus, rem);
            return if c.contains(lo) {
                Self::exact(lo)
            } else {
                Self::empty()
            };
        }
        let c = Congruence::new(modulus, rem);
        Self {
            lo,
            hi,
            modulus: c.modulus,
            rem: c.rem,
        }
        .tighten()
    }

    /// Extracts the `Interval` projection.
    #[must_use]
    pub const fn interval(self) -> Interval {
        Interval::range(self.lo, self.hi)
    }

    /// Extracts the `Congruence` projection.
    #[must_use]
    pub const fn congruence(self) -> Congruence {
        Congruence {
            modulus: self.modulus,
            rem: self.rem,
        }
    }

    /// Returns `true` if no integer belongs to this domain.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.lo > self.hi
    }

    /// Returns `Some(c)` if this domain denotes a single constant integer.
    #[must_use]
    pub const fn is_const(self) -> Option<i128> {
        if self.lo != self.hi || self.modulus < 1 {
            return None;
        }
        if self.modulus == 1 {
            return Some(self.lo);
        }
        let r = self.lo % self.modulus;
        let euclid = if r < 0 { r + self.modulus } else { r };
        if euclid == self.rem {
            Some(self.lo)
        } else {
            None
        }
    }

    /// Returns `true` if non-empty and all values are `>= 0`.
    #[must_use]
    pub const fn is_nonneg(self) -> bool {
        !self.is_empty() && self.lo >= 0
    }

    /// Returns `true` if non-empty and fits in `0..=u32::MAX`.
    #[must_use]
    pub const fn fits_u32(self) -> bool {
        !self.is_empty() && self.lo >= 0 && self.hi <= u32::MAX as i128
    }

    /// Returns `true` if non-empty and fits in `i32::MIN..=i32::MAX`.
    #[must_use]
    pub const fn fits_i32(self) -> bool {
        !self.is_empty() && self.lo >= i32::MIN as i128 && self.hi <= i32::MAX as i128
    }

    /// Returns `true` if `v` satisfies both interval and congruence constraints.
    #[must_use]
    pub fn contains(self, v: i128) -> bool {
        !self.is_empty()
            && v >= self.lo
            && v <= self.hi
            && (self.modulus <= 1 || v.rem_euclid(self.modulus) == self.rem)
    }

    /// Returns `true` if every integer in `self` is contained in `other`.
    #[must_use]
    pub fn is_subset_of(self, other: Self) -> bool {
        if self.is_empty() {
            return true;
        }
        if other.is_empty() || self.lo < other.lo || self.hi > other.hi {
            return false;
        }
        if other.modulus <= 1 {
            return true;
        }
        if let Some(c) = self.is_const() {
            return other.contains(c);
        }
        self.modulus > 1
            && self.modulus % other.modulus == 0
            && self.rem.rem_euclid(other.modulus) == other.rem
    }

    /// Returns the proven remainder modulo `d` if uniquely determined.
    #[must_use]
    pub fn rem_mod(self, d: i128) -> Option<i128> {
        if d <= 0 || self.is_empty() {
            None
        } else if let Some(c) = self.is_const() {
            Some(c.rem_euclid(d))
        } else if self.modulus > 1 && self.modulus % d == 0 {
            Some(self.rem.rem_euclid(d))
        } else {
            None
        }
    }

    /// Tightens `[lo, hi]` inward to the nearest integers satisfying `x == rem (mod modulus)`.
    #[must_use]
    pub fn tighten(self) -> Self {
        if self.is_empty() {
            return Self::empty();
        }
        if self.modulus <= 1 {
            return Self {
                lo: self.lo,
                hi: self.hi,
                modulus: 1,
                rem: 0,
            };
        }
        let m = self.modulus;
        let r = self.rem.rem_euclid(m);
        let delta_lo = (r - self.lo.rem_euclid(m)).rem_euclid(m);
        let delta_hi = (self.hi.rem_euclid(m) - r).rem_euclid(m);
        let Some(nlo) = self.lo.checked_add(delta_lo) else {
            return Self::empty();
        };
        let Some(nhi) = self.hi.checked_sub(delta_hi) else {
            return Self::empty();
        };
        if nlo > nhi {
            Self::empty()
        } else if nlo == nhi {
            Self::exact(nlo)
        } else {
            Self {
                lo: nlo,
                hi: nhi,
                modulus: m,
                rem: r,
            }
        }
    }

    /// Exact `i128` Extended-GCD Chinese Remainder Theorem intersection.
    /// Returns `None` if the intervals are disjoint or congruences are incompatible.
    #[must_use]
    pub fn try_meet(self, other: Self) -> Option<Self> {
        if self.is_empty() || other.is_empty() {
            return None;
        }
        let lo = self.lo.max(other.lo);
        let hi = self.hi.min(other.hi);
        if lo > hi {
            return None;
        }
        let m1 = self.modulus.max(1);
        let m2 = other.modulus.max(1);
        let r1 = self.rem.rem_euclid(m1);
        let r2 = other.rem.rem_euclid(m2);
        let (g_raw, u) = ext_gcd_i128(m1, m2);
        let g = g_raw.max(1);
        let Some(diff) = r2.checked_sub(r1) else {
            return None;
        };
        if diff.rem_euclid(g) != 0 {
            return None;
        }
        let m2_g = (m2 / g).max(1);
        let (modulus, rem) = if let Some(lcm) = m1.checked_mul(m2_g)
            && lcm >= 1
            && lcm <= MAX_CONG_MOD
            && let Some(ku) = (diff / g).rem_euclid(m2_g).checked_mul(u.rem_euclid(m2_g))
            && let Some(mk) = m1.checked_mul(ku.rem_euclid(m2_g))
            && let Some(r_raw) = r1.checked_add(mk)
        {
            (lcm, r_raw.rem_euclid(lcm))
        } else if m2 > m1 {
            (m2, r2)
        } else {
            (m1, r1)
        };
        let tightened = Self {
            lo,
            hi,
            modulus,
            rem,
        }
        .tighten();
        if tightened.is_empty() {
            None
        } else {
            Some(tightened)
        }
    }

    /// Lattice meet (`try_meet` collapsing unsatisfiable pairs to `empty()`).
    #[must_use]
    pub fn meet(self, other: Self) -> Self {
        self.try_meet(other).unwrap_or_else(Self::empty)
    }

    /// Lattice join (least upper bound over interval + congruence).
    #[must_use]
    pub fn join(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        let lo = self.lo.min(other.lo);
        let hi = self.hi.max(other.hi);
        let mr = |d: Self| -> (u128, i128) {
            if d.lo == d.hi {
                (0u128, d.lo)
            } else {
                (d.modulus.max(1) as u128, d.rem)
            }
        };
        let (m1, r1) = mr(self);
        let (m2, r2) = mr(other);
        let g = gcd_u128(gcd_u128(m1, m2), r1.abs_diff(r2));
        if g > 1 && g <= MAX_CONG_MOD as u128 {
            let gi = g as i128;
            Self::congruent(lo, hi, gi, r1.rem_euclid(gi))
        } else if lo == hi {
            Self::exact(lo)
        } else {
            Self::range(lo, hi)
        }
    }

    /// Loop widening on `ValueDomain`.
    #[must_use]
    pub fn widen(self, next: Self) -> Self {
        if self.is_empty() {
            return next;
        }
        if next.is_empty() {
            return self;
        }
        let iv = self.interval().widen(next.interval());
        let joined = self.join(next);
        Self::congruent(iv.lo, iv.hi, joined.modulus, joined.rem)
    }

    /// Loop narrowing on `ValueDomain`.
    #[must_use]
    pub fn narrow(self, next: Self) -> Self {
        if self.is_empty() || next.is_empty() {
            return Self::empty();
        }
        let iv = self.interval().narrow(next.interval());
        let (m, r) = if self.modulus <= 1 && next.modulus > 1 {
            (next.modulus, next.rem)
        } else {
            (self.modulus, self.rem)
        };
        Self::congruent(iv.lo, iv.hi, m, r)
    }

    fn eval_add_sub_impl(self, rhs: Self, is_sub: bool) -> Self {
        if self.is_empty() || rhs.is_empty() {
            return Self::empty();
        }
        let apply = |a: i128, b: i128| -> Option<i128> {
            if is_sub {
                a.checked_sub(b)
            } else {
                a.checked_add(b)
            }
        };
        let (lo_opt, hi_opt) = if is_sub {
            (apply(self.lo, rhs.hi), apply(self.hi, rhs.lo))
        } else {
            (apply(self.lo, rhs.lo), apply(self.hi, rhs.hi))
        };
        let (Some(lo), Some(hi)) = (lo_opt, hi_opt) else {
            return Self::top();
        };
        let (m, r_opt) = match (self.is_const(), rhs.is_const()) {
            (Some(a), Some(b)) => (1i128, apply(a, b)),
            (None, Some(b)) => (self.modulus.max(1), apply(self.rem, b)),
            (Some(a), None) => (rhs.modulus.max(1), apply(a, rhs.rem)),
            (None, None) => (
                gcd_i128(self.modulus, rhs.modulus),
                apply(self.rem, rhs.rem),
            ),
        };
        match r_opt {
            Some(r128) => Self::congruent(lo, hi, m, r128.rem_euclid(m.max(1))),
            None => Self::range(lo, hi),
        }
    }

    /// Abstract addition `self + rhs` using overflow-checked `i128` arithmetic.
    #[must_use]
    pub fn eval_add(self, rhs: Self) -> Self {
        self.eval_add_sub_impl(rhs, false)
    }

    /// Abstract subtraction `self - rhs` using overflow-checked `i128` arithmetic.
    #[must_use]
    pub fn eval_sub(self, rhs: Self) -> Self {
        self.eval_add_sub_impl(rhs, true)
    }

    fn scale_cong(d: Self, c: i128) -> (i128, i128) {
        if c == 0 {
            return (1, 0);
        }
        let Some(ac) = c.checked_abs() else {
            return (1, 0);
        };
        if let Some(mo) = d.modulus.max(1).checked_mul(ac)
            && mo > 1
            && mo <= MAX_CONG_MOD
            && let Some(rc) = d.rem.checked_mul(c)
        {
            return (mo, rc.rem_euclid(mo));
        }
        if ac > 1 && ac <= MAX_CONG_MOD {
            (ac, 0)
        } else {
            (1, 0)
        }
    }

    /// Abstract multiplication `self * rhs` using overflow-checked `i128` arithmetic.
    #[must_use]
    pub fn eval_mul(self, rhs: Self) -> Self {
        if self.is_empty() || rhs.is_empty() {
            return Self::empty();
        }
        if self.is_const() == Some(0) || rhs.is_const() == Some(0) {
            return Self::exact(0);
        }
        let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
            self.lo.checked_mul(rhs.lo),
            self.lo.checked_mul(rhs.hi),
            self.hi.checked_mul(rhs.lo),
            self.hi.checked_mul(rhs.hi),
        ) else {
            return Self::top();
        };
        let lo = p0.min(p1).min(p2.min(p3));
        let hi = p0.max(p1).max(p2.max(p3));
        let (m, r) = if let Some(k) = rhs.is_const() {
            Self::scale_cong(self, k)
        } else if let Some(k) = self.is_const() {
            Self::scale_cong(rhs, k)
        } else {
            let m1 = self.modulus.max(1) as u128;
            let r1 = self.rem.unsigned_abs();
            let m2 = rhs.modulus.max(1) as u128;
            let r2 = rhs.rem.unsigned_abs();
            if let (Some(m1m2), Some(m1r2), Some(m2r1), Some(r1r2)) = (
                m1.checked_mul(m2),
                m1.checked_mul(r2),
                m2.checked_mul(r1),
                r1.checked_mul(r2),
            ) {
                let g = gcd_u128(m1m2, gcd_u128(m1r2, m2r1));
                if g > 1 && g <= MAX_CONG_MOD as u128 {
                    (g as i128, (r1r2 % g) as i128)
                } else {
                    (1, 0)
                }
            } else {
                (1, 0)
            }
        };
        Self::congruent(lo, hi, m, r)
    }

    /// Abstract squaring `self * self` using overflow-checked `i128` arithmetic.
    #[must_use]
    pub fn eval_square(self) -> Self {
        if self.is_empty() {
            return Self::empty();
        }
        let (Some(a), Some(b)) = (self.lo.checked_mul(self.lo), self.hi.checked_mul(self.hi))
        else {
            return Self::top();
        };
        let lo = if self.lo <= 0 && self.hi >= 0 {
            if self.contains(0) {
                0
            } else {
                let pos = self.rem;
                let neg = pos - self.modulus;
                match (pos.checked_mul(pos), neg.checked_mul(neg)) {
                    (Some(p2), Some(n2)) => p2.min(n2),
                    _ => 0,
                }
            }
        } else {
            a.min(b)
        };
        let hi = a.max(b);
        let (mi, ri) = if self.modulus > 1 {
            let m = self.modulus;
            let r = self.rem.rem_euclid(m);
            if let (Some(two_r), Some(two_m), Some(r_sq)) =
                (r.checked_mul(2), m.checked_mul(2), r.checked_mul(r))
                && let Some(m_plus_2r) = m.checked_add(two_r)
            {
                let g = gcd_u128(m_plus_2r.unsigned_abs(), two_m.unsigned_abs());
                if let Some(lifted) = (m as u128).checked_mul(g)
                    && lifted > 1
                    && lifted <= MAX_CONG_MOD as u128
                {
                    let li = lifted as i128;
                    (li, r_sq.rem_euclid(li))
                } else {
                    (m, r_sq.rem_euclid(m))
                }
            } else {
                (1, 0)
            }
        } else {
            (1, 0)
        };
        Self::congruent(lo, hi, mi, ri)
    }

    /// Abstract integer division `self / rhs`, guarding div-by-zero and `MIN / -1`.
    #[must_use]
    pub fn eval_div(self, rhs: Self) -> Self {
        let a = self.tighten();
        let b = rhs.tighten();
        if a.is_empty() || b.is_empty() {
            return Self::empty();
        }
        if b.contains(0) || (a.lo == i128::MIN && b.contains(-1)) {
            return Self::top();
        }
        if let (Some(x), Some(y)) = (a.is_const(), b.is_const()) {
            return Self::exact(x / y);
        }
        let mut lo = i128::MAX;
        let mut hi = i128::MIN;
        let mut samples = [b.lo, b.hi, 0, 0];
        let mut count = 2usize;
        if b.lo < 0 && b.hi > 0 {
            let (neg_near, pos_near) = if b.modulus > 1 && b.rem > 0 {
                (b.rem - b.modulus, b.rem)
            } else {
                (-1, 1)
            };
            if !b.contains(neg_near) || !b.contains(pos_near) {
                return Self::top();
            }
            samples[count] = neg_near;
            samples[count + 1] = pos_near;
            count = 4;
        }
        for &d in &samples[..count] {
            if d == 0 || !b.contains(d) {
                continue;
            }
            for x in [a.lo, a.hi] {
                if let Some(q) = x.checked_div(d) {
                    lo = lo.min(q);
                    hi = hi.max(q);
                }
            }
        }
        if lo <= hi {
            Self::range(lo, hi)
        } else {
            Self::top()
        }
    }

    /// Abstract remainder `self % rhs`.
    #[must_use]
    pub fn eval_rem(self, rhs: Self) -> Self {
        let a = self.tighten();
        let b = rhs.tighten();
        if a.is_empty() || b.is_empty() {
            return Self::empty();
        }
        if b.contains(0) || (a.lo == i128::MIN && b.contains(-1)) {
            return Self::top();
        }
        if let (Some(x), Some(y)) = (a.is_const(), b.is_const()) {
            return Self::exact(x % y);
        }
        if let Some(d) = b.is_const().filter(|&d| d > 0) {
            if !a.is_nonneg() {
                return Self::range(-(d - 1), d - 1);
            }
            if a.hi < d {
                return a;
            }
            let g = gcd_i128(a.modulus, d);
            return if g > 1 {
                let r0 = a.rem.rem_euclid(g);
                let max_hi = r0 + ((d - 1 - r0) / g) * g;
                Self::congruent(r0, max_hi, g, r0)
            } else {
                Self::range(0, d - 1)
            };
        }
        let max_abs_u =
            b.lo.unsigned_abs()
                .max(b.hi.unsigned_abs())
                .saturating_sub(1);
        let max_abs = if max_abs_u > TOP_HI as u128 {
            TOP_HI
        } else {
            max_abs_u as i128
        };
        if a.is_nonneg() {
            Self::range(0, a.hi.min(max_abs))
        } else {
            Self::range(-max_abs, max_abs)
        }
    }

    /// Abstract shift-left `self << rhs` with explicit shift-bounds checking (`0..64`)
    /// and overflow-checked `i128` arithmetic.
    #[must_use]
    pub fn eval_shl(self, rhs: Self) -> Self {
        if self.is_empty() || rhs.is_empty() {
            return Self::empty();
        }
        if rhs.lo < 0 || rhs.hi >= 64 {
            return Self::top();
        }
        if let (Some(a), Some(s)) = (self.is_const(), rhs.is_const()) {
            return a
                .checked_mul(1i128 << (s as u32))
                .map_or_else(Self::top, Self::exact);
        }
        if let Some(s) = rhs.is_const() {
            let su = s as u32;
            let scale = 1i128 << su;
            let (Some(lo), Some(hi)) = (self.lo.checked_mul(scale), self.hi.checked_mul(scale))
            else {
                return Self::top();
            };
            let (m, r) = Self::scale_cong(self, scale);
            return Self::congruent(lo, hi, m, r);
        }
        if self.is_nonneg() && rhs.hi <= 62 {
            if let (Some(lo), Some(hi)) = (
                self.lo.checked_mul(1i128 << (rhs.lo as u32)),
                self.hi.checked_mul(1i128 << (rhs.hi as u32)),
            ) {
                let m = if rhs.lo > 0 && rhs.lo < 62 {
                    1i128 << (rhs.lo as u32)
                } else {
                    1
                };
                return Self::congruent(lo, hi, m, 0);
            }
        }
        Self::top()
    }

    /// Abstract 64-bit signed arithmetic shift-right `self >> rhs` (`0..64`).
    #[must_use]
    pub fn eval_shr(self, rhs: Self) -> Self {
        if self.is_empty() || rhs.is_empty() {
            return Self::empty();
        }
        if rhs.lo < 0 || rhs.hi >= 64 {
            return Self::top();
        }
        let lhs = if self.lo < i128::from(i64::MIN) || self.hi > i128::from(i64::MAX) {
            wrap_domain_to_ty(self, ElemTy::I64)
        } else {
            self
        };
        if let (Some(a), Some(s)) = (lhs.is_const(), rhs.is_const()) {
            return Self::exact(a >> (s as u32));
        }
        if let Some(s) = rhs.is_const() {
            let su = s as u32;
            let exact_div = lhs.is_nonneg()
                && su > 0
                && su < 63
                && lhs.modulus > 1
                && lhs.modulus % (1i128 << su) == 0;
            let (m, r) = if exact_div {
                (lhs.modulus >> su, lhs.rem >> su)
            } else {
                (1, 0)
            };
            return Self::congruent(lhs.lo >> su, lhs.hi >> su, m, r);
        }
        let c0 = lhs.lo >> (rhs.lo as u32);
        let c1 = lhs.lo >> (rhs.hi as u32);
        let c2 = lhs.hi >> (rhs.lo as u32);
        let c3 = lhs.hi >> (rhs.hi as u32);
        Self::range(c0.min(c1).min(c2.min(c3)), c0.max(c1).max(c2.max(c3)))
    }

    /// Abstract logical (unsigned) shift-right `(self as u64) >> rhs` (`0..64`).
    #[must_use]
    pub fn eval_ushr(self, rhs: Self) -> Self {
        if self.is_empty() || rhs.is_empty() {
            return Self::empty();
        }
        if rhs.lo < 0 || rhs.hi >= 64 {
            return Self::top();
        }
        if rhs.is_const() == Some(0) && self.is_subset_of(ElemTy::U64.natural_domain()) {
            return self;
        }
        let lhs = wrap_domain_to_ty(self, ElemTy::U64);
        if let (Some(a), Some(s)) = (lhs.is_const(), rhs.is_const()) {
            return Self::exact(i128::from((a as u64) >> (s as u32)));
        }
        if let Some(s) = rhs.is_const() {
            let su = s as u32;
            let exact_div =
                su > 0 && su < 64 && lhs.modulus > 1 && lhs.modulus % (1i128 << su) == 0;
            let (m, r) = if exact_div {
                (lhs.modulus >> su, lhs.rem >> su)
            } else {
                (1, 0)
            };
            return Self::congruent(lhs.lo >> su, lhs.hi >> su, m, r);
        }
        Self::range(lhs.lo >> (rhs.hi as u32), lhs.hi >> (rhs.lo as u32))
    }

    fn eval_const_bitwise(a: i128, b: i128, bits: u64) -> i128 {
        if a >= 0 && b >= 0 && a <= TOP_HI && b <= TOP_HI {
            i128::from(bits)
        } else {
            i128::from(bits as i64)
        }
    }

    /// Abstract bitwise AND `self & rhs`.
    #[must_use]
    pub fn eval_bitand(self, rhs: Self) -> Self {
        if self.is_empty() || rhs.is_empty() {
            return Self::empty();
        }
        if let (Some(a), Some(b)) = (self.is_const(), rhs.is_const()) {
            return Self::exact(Self::eval_const_bitwise(a, b, (a as u64) & (b as u64)));
        }
        let (lo, hi) = if self.is_nonneg() && rhs.is_nonneg() {
            (0, self.hi.min(rhs.hi))
        } else if rhs.is_nonneg() {
            (0, rhs.hi)
        } else if self.is_nonneg() {
            (0, self.hi)
        } else {
            (TOP_LO, TOP_HI)
        };
        let pow2_cong = |d: Self, mask: i128| -> Option<(i128, i128)> {
            if d.modulus > 1 && (d.modulus as u128).is_power_of_two() {
                Some((d.modulus, d.rem & (mask & (d.modulus - 1))))
            } else {
                None
            }
        };
        let (m, r) = rhs
            .is_const()
            .and_then(|c| pow2_cong(self, c))
            .or_else(|| self.is_const().and_then(|c| pow2_cong(rhs, c)))
            .unwrap_or((1, 0));
        Self::congruent(lo, hi, m, r)
    }

    fn eval_or_xor(self, rhs: Self, is_xor: bool) -> Self {
        if self.is_empty() || rhs.is_empty() {
            return Self::empty();
        }
        if let (Some(a), Some(b)) = (self.is_const(), rhs.is_const()) {
            let bits = if is_xor {
                (a as u64) ^ (b as u64)
            } else {
                (a as u64) | (b as u64)
            };
            return Self::exact(Self::eval_const_bitwise(a, b, bits));
        }
        if self.is_nonneg() && rhs.is_nonneg() && self.hi <= TOP_HI && rhs.hi <= TOP_HI {
            let v = (self.hi as u64) | (rhs.hi as u64);
            let hi = if v == 0 {
                0
            } else {
                let bits = 64 - v.leading_zeros();
                ((1u128 << bits) - 1) as i128
            };
            let lo = if is_xor { 0 } else { self.lo.max(rhs.lo) };
            let (m, r) = Self::pow2_or_xor_cong(self, rhs, is_xor);
            Self::congruent(lo, hi, m, r)
        } else {
            Self::top()
        }
    }

    fn pow2_or_xor_cong(a: Self, b: Self, is_xor: bool) -> (i128, i128) {
        let p2 = |m: i128| -> i128 {
            if m <= 1 {
                1
            } else {
                1i128 << (m.trailing_zeros().min(64))
            }
        };
        let g = p2(a.modulus).min(p2(b.modulus));
        if g > 1 {
            let mask = g - 1;
            let rem = if is_xor {
                (a.rem ^ b.rem) & mask
            } else {
                (a.rem | b.rem) & mask
            };
            (g, rem)
        } else {
            (1, 0)
        }
    }

    /// Abstract bitwise OR `self | rhs`.
    #[must_use]
    pub fn eval_bitor(self, rhs: Self) -> Self {
        self.eval_or_xor(rhs, false)
    }

    /// Abstract bitwise XOR `self ^ rhs`.
    #[must_use]
    pub fn eval_bitxor(self, rhs: Self) -> Self {
        self.eval_or_xor(rhs, true)
    }

    /// Abstract absolute value `abs(self)`.
    #[must_use]
    pub fn eval_abs(self) -> Self {
        if self.is_empty() {
            return Self::empty();
        }
        if self.lo >= 0 {
            return self;
        }
        if self.hi <= 0 {
            if self.lo == i128::MIN {
                return Self::top();
            }
            return Self::range(-self.hi, -self.lo);
        }
        let max_mag = self.lo.unsigned_abs().max(self.hi.unsigned_abs());
        if max_mag <= i128::MAX as u128 {
            Self::range(0, max_mag as i128)
        } else {
            Self::top()
        }
    }

    fn eval_extremum(self, rhs: Self, take_max: bool) -> Self {
        if self.is_empty() || rhs.is_empty() {
            return Self::empty();
        }
        let lo = if take_max {
            self.lo.max(rhs.lo)
        } else {
            self.lo.min(rhs.lo)
        };
        let hi = if take_max {
            self.hi.max(rhs.hi)
        } else {
            self.hi.min(rhs.hi)
        };
        let joined = self.join(rhs);
        Self::congruent(lo, hi, joined.modulus, joined.rem)
    }

    /// Abstract minimum `min(self, rhs)`.
    #[must_use]
    pub fn eval_min(self, rhs: Self) -> Self {
        self.eval_extremum(rhs, false)
    }

    /// Abstract maximum `max(self, rhs)`.
    #[must_use]
    pub fn eval_max(self, rhs: Self) -> Self {
        self.eval_extremum(rhs, true)
    }

    /// Abstract comparison `self <kind> rhs`, returning `[0, 1]` or exact `0`/`1`.
    #[must_use]
    pub fn eval_cmp(self, kind: CmpKind, rhs: Self) -> Self {
        if self.is_empty() || rhs.is_empty() {
            return Self::empty();
        }
        if let (Some(a), Some(b)) = (self.is_const(), rhs.is_const()) {
            return Self::exact(i128::from(kind.eval_i128(a, b)));
        }
        let same_sign_u64 =
            (self.is_nonneg() && rhs.is_nonneg() && self.hi <= TOP_HI && rhs.hi <= TOP_HI)
                || (self.hi < 0 && rhs.hi < 0 && self.lo >= TOP_LO && rhs.lo >= TOP_LO);
        let decide = |t: bool, f: bool| -> Option<bool> {
            if t {
                Some(true)
            } else if f {
                Some(false)
            } else {
                None
            }
        };
        let same_domain = (self.hi <= i128::from(i64::MAX)
            && rhs.hi <= i128::from(i64::MAX)
            && self.lo >= i128::from(i64::MIN)
            && rhs.lo >= i128::from(i64::MIN))
            || (self.is_nonneg() && rhs.is_nonneg() && self.hi <= TOP_HI && rhs.hi <= TOP_HI);
        let res = match kind {
            CmpKind::Eq => same_domain
                .then(|| self.try_meet(rhs).is_none().then_some(false))
                .flatten(),
            CmpKind::Ne => same_domain
                .then(|| self.try_meet(rhs).is_none().then_some(true))
                .flatten(),
            CmpKind::Lt => decide(self.hi < rhs.lo, self.lo >= rhs.hi),
            CmpKind::Le => decide(self.hi <= rhs.lo, self.lo > rhs.hi),
            CmpKind::Gt => decide(self.lo > rhs.hi, self.hi <= rhs.lo),
            CmpKind::Ge => decide(self.lo >= rhs.hi, self.hi < rhs.lo),
            _ if same_sign_u64 => return self.eval_cmp(kind.as_signed(), rhs),
            _ if self.is_nonneg()
                && self.hi <= i128::from(i64::MAX)
                && rhs.hi < 0
                && rhs.lo >= TOP_LO =>
            {
                Some(matches!(kind, CmpKind::Ult | CmpKind::Ule))
            }
            _ if self.hi < 0
                && self.lo >= TOP_LO
                && rhs.is_nonneg()
                && rhs.hi <= i128::from(i64::MAX) =>
            {
                Some(matches!(kind, CmpKind::Ugt | CmpKind::Uge))
            }
            _ => None,
        };
        res.map_or_else(|| Self::range(0, 1), |b| Self::exact(i128::from(b)))
    }
}

/// Alias matching the classical domain name used across the compiler pipeline.
pub type Domain = ValueDomain;
