//! Arithmetic, division/Barrett/Mersenne, shift, and bitwise equality-saturation rules.

use crate::ir::{AxiomId, ElemTy, NodeId, Op, SideCondition, ValueDomain, barrett_params};

use super::super::egraph::{EClassId, EGraph, ENode};
use super::{ActionSink, RhsTree};

fn unsigned_barrett_fits(eg: &EGraph, ty: ElemTy, x: EClassId, dx: ValueDomain) -> bool {
    if !ty.is_int() || !dx.is_nonneg() || dx.hi < 0 {
        return false;
    }
    if ty.bits() < 64 && dx.hi > ty.natural_domain().hi {
        return false;
    }
    if ty == ElemTy::U64
        && let Some(cls) = eg.classes[eg.find(x)].as_ref()
    {
        for nd in &cls.nodes {
            match nd {
                ENode::Op(Op::Cast { val, .. }) if !eg.domain(*val).is_nonneg() => return false,
                ENode::Op(Op::Div(a, _) | Op::Rem(a, _)) if !eg.domain(*a).is_nonneg() => {
                    return false;
                }
                _ => {}
            }
        }
    }
    true
}

fn emit_barrett_rewrite(
    eg: &EGraph,
    sink: &mut ActionSink<'_>,
    x: EClassId,
    params: (i64, i64, bool, bool),
    range_sc: SideCondition,
) {
    let (d_i64, max_x, signed, is_rem) = params;
    let Some((m, s)) = barrett_params(d_i64, max_x) else {
        return;
    };
    let bdiv = RhsTree::BarrettDiv {
        val: x,
        divisor: d_i64,
        mul_const: m,
        shift: s,
        signed,
    };
    let tree = if is_rem {
        let prod = RhsTree::bin(Op::Mul, Box::new(bdiv), RhsTree::ci(sink.ty, d_i64));
        RhsTree::bin(Op::Sub, RhsTree::ec(x), Box::new(prod))
    } else {
        bdiv
    };
    let axiom = if signed {
        AxiomId::BarrettSigned
    } else {
        AxiomId::BarrettUnsigned
    };
    let sc = vec![
        range_sc,
        SideCondition::BarrettValid {
            divisor: d_i64,
            max_x,
            mul_const: m,
            shift: s,
        },
    ];
    sink.tree(eg.domain(sink.cid), tree, axiom, sc);
}

fn is_load_ec(eg: &EGraph, ec: EClassId) -> bool {
    eg.classes[eg.find(ec)].as_ref().is_some_and(|c| {
        c.nodes
            .iter()
            .any(|n| matches!(n, ENode::Op(Op::Load { .. })))
    })
}

pub(super) fn match_arith_op(eg: &EGraph, op: &Op, sink: &mut ActionSink<'_>) {
    let ty = sink.ty;
    let cid = sink.cid;
    match op {
        Op::Add(a, b) => {
            if !ty.is_float() {
                if eg.const_of(*b) == Some(0) {
                    sink.alias(*a, AxiomId::AddZero, vec![]);
                } else if eg.const_of(*a) == Some(0) {
                    sink.alias(*b, AxiomId::AddZero, vec![]);
                } else if let (Some(ca), Some(cb)) = (eg.const_of(*a), eg.const_of(*b)) {
                    sink.const_int(ca.wrapping_add(cb), AxiomId::CseIdentical, vec![]);
                }
            }
            if ty == ElemTy::F32 && crate::cli::fp_contract::fp_contract_allows_tree_fma() {
                for (m, c) in [(*a, *b), (*b, *a)] {
                    if let Some(mcls) = eg.classes[eg.find(m)].as_ref() {
                        for mnd in &mcls.nodes {
                            if let ENode::Op(Op::Mul(x, y)) = mnd
                                && is_load_ec(eg, *x)
                                && is_load_ec(eg, *y)
                            {
                                sink.tree(
                                    eg.domain(cid),
                                    RhsTree::Leaf(Op::Fma(*x, *y, c)),
                                    AxiomId::FmaFuse,
                                    vec![],
                                );
                            }
                        }
                    }
                }
            }
        }
        Op::Sub(a, b) => {
            if !ty.is_float() {
                if eg.const_of(*b) == Some(0) {
                    sink.alias(*a, AxiomId::SubZero, vec![]);
                } else if eg.find(*a) == eg.find(*b) {
                    sink.const_int(0, AxiomId::SubSelf, vec![]);
                } else if let (Some(ca), Some(cb)) = (eg.const_of(*a), eg.const_of(*b)) {
                    sink.const_int(ca.wrapping_sub(cb), AxiomId::CseIdentical, vec![]);
                }
            }
        }
        Op::Mul(a, b) => {
            if ty.is_float() {
                return;
            }
            for (x, c_ec) in [(*a, *b), (*b, *a)] {
                let Some(c) = eg.const_of(c_ec) else {
                    continue;
                };
                if c == 0 {
                    sink.const_int(0, AxiomId::MulZero, vec![]);
                } else if c == 1 {
                    sink.alias(x, AxiomId::MulOne, vec![]);
                } else if c > 1 && u64::try_from(c).is_ok_and(u64::is_power_of_two) {
                    let sh = (c as u64).trailing_zeros() as i64;
                    if sh < i64::from(ty.bits().max(1)) {
                        let t = RhsTree::bin(Op::Shl, RhsTree::ec(x), RhsTree::ci(ElemTy::I64, sh));
                        sink.tree(eg.domain(cid), t, AxiomId::MulPow2, vec![]);
                    }
                } else if !ty.is_float()
                    && ty.bits() >= 8
                    && matches!(c, 3 | 5 | 7 | 9)
                    && eg.const_of(x).is_none()
                {
                    let (sh, ctor): (i64, fn(NodeId, NodeId) -> Op) = match c {
                        3 => (1, Op::Add),
                        5 => (2, Op::Add),
                        7 => (3, Op::Sub),
                        _ => (3, Op::Add),
                    };
                    let shifted =
                        RhsTree::bin(Op::Shl, RhsTree::ec(x), RhsTree::ci(ElemTy::I64, sh));
                    let t = RhsTree::bin(ctor, Box::new(shifted), RhsTree::ec(x));
                    sink.tree(eg.domain(cid), t, AxiomId::MulSmallConstShiftAdd, vec![]);
                }
            }
            if let (Some(ca), Some(cb)) = (eg.const_of(*a), eg.const_of(*b)) {
                sink.const_int(ca.wrapping_mul(cb), AxiomId::CseIdentical, vec![]);
            }
        }
        Op::Div(x, d_ec) | Op::Rem(x, d_ec) => {
            let is_rem = matches!(op, Op::Rem(..));
            let Some(d) = eg.const_of(*d_ec) else {
                return;
            };
            if d == 1 {
                if is_rem {
                    sink.const_int(0, AxiomId::MulOne, vec![]);
                } else {
                    sink.alias(*x, AxiomId::MulOne, vec![]);
                }
                return;
            }
            let dx = eg.domain(*x);
            let Some(ox) = eg.origin(*x) else {
                return;
            };
            let nonneg_fits = unsigned_barrett_fits(eg, ty, *x, dx);
            if is_rem {
                if nonneg_fits
                    && let Some(r) = dx.rem_mod(d)
                    && ty.cast_i128(i128::from(r as i64)) == r
                {
                    let sc = vec![SideCondition::Congruent {
                        node: ox,
                        modulus: dx.modulus,
                        rem: dx.rem,
                    }];
                    sink.const_int(r, AxiomId::CrtMeet, sc);
                    return;
                }
                if nonneg_fits && dx.hi < d {
                    sink.alias(*x, AxiomId::RemPow2, vec![SideCondition::NonNeg(ox)]);
                    return;
                }
            } else if nonneg_fits && dx.hi < d {
                sink.const_int(0, AxiomId::DivPow2, vec![SideCondition::NonNeg(ox)]);
                return;
            }
            if d > 1
                && let Ok(du) = u64::try_from(d)
                && du.is_power_of_two()
                && nonneg_fits
            {
                let sc = vec![SideCondition::NonNeg(ox)];
                if is_rem {
                    let t = RhsTree::bin(
                        Op::BitAnd,
                        RhsTree::ec(*x),
                        RhsTree::ci(ty, (du - 1) as i64),
                    );
                    sink.tree(eg.domain(cid), t, AxiomId::RemPow2, sc);
                } else {
                    let sh = du.trailing_zeros() as i64;
                    let t = RhsTree::bin(Op::Ushr, RhsTree::ec(*x), RhsTree::ci(ElemTy::I64, sh));
                    sink.tree(eg.domain(cid), t, AxiomId::DivPow2, sc);
                }
                return;
            }
            if is_rem
                && d >= 3
                && let Ok(du) = u64::try_from(d)
                && let Some(du1) = du.checked_add(1)
                && du1.is_power_of_two()
            {
                let k = du1.trailing_zeros() as u8;
                let fits = if ty == ElemTy::U64 && k >= 33 {
                    dx.is_nonneg() && dx.hi <= i128::from(u64::MAX)
                } else if k >= 32 {
                    nonneg_fits && dx.is_nonneg() && dx.hi <= i128::from(i64::MAX)
                } else {
                    nonneg_fits
                        && dx.is_nonneg()
                        && dx.hi <= i128::from(i64::MAX)
                        && (dx.hi as u128) < (1u128 << (2 * u32::from(k))) - 1
                };
                if k >= 2 && fits {
                    let sc = vec![
                        SideCondition::NonNeg(ox),
                        SideCondition::MersenneValid { k, max_x: dx.hi },
                    ];
                    sink.tree(
                        eg.domain(cid),
                        RhsTree::Leaf(Op::MersenneRem { val: *x, k }),
                        AxiomId::MersenneRem,
                        sc,
                    );
                    return;
                }
            }
            if ty.is_int()
                && d >= 3
                && let Ok(d_i64) = i64::try_from(d)
                && !(d_i64 as u64).is_power_of_two()
            {
                if nonneg_fits
                    && dx.hi <= i128::from(i64::MAX)
                    && let Ok(max_x) = i64::try_from(dx.hi)
                {
                    emit_barrett_rewrite(
                        eg,
                        sink,
                        *x,
                        (d_i64, max_x, false, is_rem),
                        SideCondition::NonNeg(ox),
                    );
                } else if !nonneg_fits && ty.is_signed() {
                    let max_abs = dx.lo.unsigned_abs().max(dx.hi.unsigned_abs());
                    if max_abs <= i64::MAX as u128
                        && let Ok(max_x) = i64::try_from(max_abs)
                    {
                        let sc = SideCondition::InRange {
                            node: ox,
                            lo: dx.lo,
                            hi: dx.hi,
                        };
                        emit_barrett_rewrite(eg, sink, *x, (d_i64, max_x, true, is_rem), sc);
                    }
                }
            }
        }
        Op::Shl(x, s_ec) | Op::Shr(x, s_ec) | Op::Ushr(x, s_ec) => {
            if eg.const_of(*s_ec) == Some(0) {
                sink.alias(*x, AxiomId::ShiftZero, vec![]);
            } else if let Some(s) = eg.const_of(*s_ec) {
                let bits = i128::from(ty.bits().max(1));
                let Some(xcls) = eg.classes[eg.find(*x)].as_ref() else {
                    return;
                };
                for xn in &xcls.nodes {
                    let ENode::Op(xop) = xn else {
                        continue;
                    };
                    let coalesce: Option<(fn(NodeId, NodeId) -> Op, EClassId, EClassId)> =
                        match (op, xop) {
                            (Op::Shl(..), Op::Shl(base, k)) => Some((Op::Shl, *base, *k)),
                            (Op::Ushr(..), Op::Ushr(base, k)) => Some((Op::Ushr, *base, *k)),
                            (Op::Shr(..), Op::Shr(base, k)) => Some((Op::Shr, *base, *k)),
                            _ => None,
                        };
                    if let Some((ctor, base, k_ec)) = coalesce {
                        if let Some(k) = eg.const_of(k_ec)
                            && s > 0
                            && k > 0
                            && s + k < bits
                        {
                            let t = RhsTree::bin(
                                ctor,
                                RhsTree::ec(base),
                                RhsTree::ci(ElemTy::I64, (s + k) as i64),
                            );
                            sink.tree(eg.domain(cid), t, AxiomId::ShiftCoalesce, vec![]);
                        }
                        continue;
                    }
                    match (op, xop) {
                        (Op::Shl(..), Op::Ushr(base, k_ec))
                            if eg.const_of(*k_ec) == Some(s) && s > 0 && s < bits =>
                        {
                            let mask = ty.cast_i64((!0u64 << (s as u32)) as i64);
                            let t =
                                RhsTree::bin(Op::BitAnd, RhsTree::ec(*base), RhsTree::ci(ty, mask));
                            sink.tree(eg.domain(cid), t, AxiomId::ShiftMaskAlign, vec![]);
                        }
                        (Op::Ushr(..), Op::Shl(base, k_ec))
                            if eg.const_of(*k_ec) == Some(s)
                                && s > 0
                                && s < bits
                                && (ty == ElemTy::I64 || ty.is_unsigned()) =>
                        {
                            let wmask = if bits >= 64 {
                                u64::MAX
                            } else {
                                (1u64 << (bits as u32)) - 1
                            };
                            let mask = (wmask >> (s as u32)) as i64;
                            let t =
                                RhsTree::bin(Op::BitAnd, RhsTree::ec(*base), RhsTree::ci(ty, mask));
                            sink.tree(eg.domain(cid), t, AxiomId::ShiftMaskAlign, vec![]);
                        }
                        _ => {}
                    }
                }
            }
        }
        Op::BitAnd(a, b) => {
            if eg.find(*a) == eg.find(*b) {
                sink.alias(*a, AxiomId::CseIdentical, vec![]);
                return;
            }
            for (val, m_ec) in [(*a, *b), (*b, *a)] {
                let Some(m) = eg.const_of(m_ec) else {
                    continue;
                };
                if m == 0 {
                    sink.const_int(0, AxiomId::MaskRedundant, vec![]);
                } else if m == -1
                    || (ty.is_int() && ty.is_unsigned() && m == ty.natural_domain().hi)
                {
                    sink.alias(val, AxiomId::MaskRedundant, vec![]);
                } else if m > 0
                    && let Ok(mu) = u64::try_from(m)
                    && mu.wrapping_add(1).is_power_of_two()
                {
                    if let Some(vcls) = eg.classes[eg.find(val)].as_ref() {
                        for vn in &vcls.nodes {
                            if let ENode::Op(Op::Ushr(x, k_ec)) = vn
                                && let Some(k) = eg.const_of(*k_ec)
                                && (0..64).contains(&k)
                                && eg.domain(*x).is_nonneg()
                                && let Ok(dx_hi) = u64::try_from(eg.domain(*x).hi)
                                && (dx_hi >> (k as u32)) <= mu
                            {
                                let t = RhsTree::bin(
                                    Op::Ushr,
                                    RhsTree::ec(*x),
                                    RhsTree::ci(ElemTy::I64, k as i64),
                                );
                                sink.tree(
                                    eg.domain(cid).meet(ValueDomain::range(0, m)),
                                    t,
                                    AxiomId::ShiftMask,
                                    vec![],
                                );
                            }
                        }
                    }
                    let dv = eg.domain(val);
                    if dv.is_nonneg()
                        && dv.hi <= m
                        && let Some(ov) = eg.origin(val)
                    {
                        sink.alias(
                            val,
                            AxiomId::MaskRedundant,
                            vec![SideCondition::InRange {
                                node: ov,
                                lo: 0,
                                hi: m,
                            }],
                        );
                    }
                }
            }
        }
        Op::BitXor(a, b) => {
            if eg.find(*a) == eg.find(*b) {
                sink.const_int(0, AxiomId::XorSelf, vec![]);
            } else if eg.const_of(*b) == Some(0) {
                sink.alias(*a, AxiomId::CseIdentical, vec![]);
            }
        }
        _ => {}
    }
}
