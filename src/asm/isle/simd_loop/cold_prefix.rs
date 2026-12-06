//! Outer cold/passthrough `Op::Gamma` classification for `simd_loop` detection.

use crate::ir::{BufAccess, CmpKind, Function, NodeId, Op, RegionId};
use crate::monoid::is_pure_passthrough;

use super::detect::{empty_guard_matches_fn, is_discharged_safety_assert, region_any_op};
use super::offset_plan::SimdOuterCtx;
use super::{CountedLoopSpec, InvariantRef};

pub(super) fn store_buf_unaliased_mut(func: &Function, buf: u8) -> bool {
    let Some(b) = func.bufs.get(usize::from(buf)) else {
        return false;
    };
    !b.elem_ty.is_float()
        && b.access == BufAccess::MutNoAlias
        && !func
            .bufs
            .iter()
            .enumerate()
            .any(|(i, other)| i != usize::from(buf) && other.alias_group == b.alias_group)
}

fn region_ok_for_outer_gamma(func: &Function, reg_id: RegionId) -> bool {
    for &nid in &func.regions[reg_id].nodes {
        match &func.nodes[nid].op {
            Op::Theta { .. }
            | Op::Div(..)
            | Op::Rem(..)
            | Op::Alloc { .. }
            | Op::Free { .. }
            | Op::Init { .. }
            | Op::CheckGen { .. } => return false,
            Op::SafetyAssert { .. } if !is_discharged_safety_assert(func, &func.nodes[nid].op) => {
                return false;
            }
            Op::Store { buf, .. } if !store_buf_unaliased_mut(func, *buf) => return false,
            Op::Load { buf, .. } => {
                let Some(b) = func.bufs.get(usize::from(*buf)) else {
                    return false;
                };
                if b.elem_ty.is_float()
                    || !matches!(
                        b.access,
                        BufAccess::ReadOnly | BufAccess::LookupTable(_) | BufAccess::MutNoAlias
                    )
                {
                    return false;
                }
            }
            Op::Gamma { branches, .. }
                if branches.len() != 2
                    || !branches.iter().all(|&b| region_ok_for_outer_gamma(func, b)) =>
            {
                return false;
            }
            _ => {}
        }
    }
    true
}

/// Returns `true` if `nid` is a non-loop 2-branch `Op::Gamma` whose branches can be lowered
/// safely before or after a vectorizable `Op::Theta` (pure passthrough, cold `HostEffect`,
/// or unaliased scalar/buffer diamond without `Theta`/`Div`/`Rem`).
pub(in crate::asm::isle) fn is_outer_non_loop_gamma(func: &Function, nid: NodeId) -> bool {
    let Op::Gamma { branches, .. } = &func.nodes[nid].op else {
        return false;
    };
    if branches.len() != 2 {
        return false;
    }
    if branches
        .iter()
        .all(|&b| is_pure_passthrough(func, &func.regions[b]))
    {
        return true;
    }
    !branches
        .iter()
        .any(|&b| region_any_op(func, b, &|op| matches!(op, Op::Theta { .. })))
        && branches.iter().all(|&b| region_ok_for_outer_gamma(func, b))
}

/// Folds or pairs two compound `BitAnd(Cmp(iv < b0), Cmp(iv < b1))` upper bounds.
pub(super) fn merge_compound_bounds(
    ck: CmpKind,
    b0: InvariantRef,
    b1: InvariantRef,
) -> (InvariantRef, Option<InvariantRef>) {
    if b0 == b1 {
        return (b0, None);
    }
    match (b0, b1) {
        (InvariantRef::Const(c0), InvariantRef::Const(c1)) => {
            let m = if ck == CmpKind::Ult {
                (c0 as u64).min(c1 as u64) as i64
            } else {
                c0.min(c1)
            };
            (InvariantRef::Const(m), None)
        }
        _ => (b0, Some(b1)),
    }
}

fn bound_statically_gt_init(cmp_kind: CmpKind, i_init: InvariantRef, bound: InvariantRef) -> bool {
    match (i_init, bound) {
        (InvariantRef::Const(lo), InvariantRef::Const(hi)) => {
            if cmp_kind == CmpKind::Ult {
                (lo as u64) < (hi as u64)
            } else {
                lo < hi
            }
        }
        _ => false,
    }
}

/// Validates an empty-skip `Gamma` guard against single, compound (`bound2`),
/// or lockstep dual-IV (`guard_pairs`) upper bounds.
pub(in crate::asm::isle) fn empty_guard_matches_compound(
    func: &Function,
    pred: NodeId,
    expect_pos_on_true: bool,
    spec: &CountedLoopSpec,
    ctx: &SimdOuterCtx,
) -> bool {
    let resolve = |n: NodeId| ctx.resolve_invariant(func, n);
    if spec.guard_pairs.len() == 2 && expect_pos_on_true {
        let (i0, b0) = spec.guard_pairs[0];
        let (i1, b1) = spec.guard_pairs[1];
        if let Op::BitAnd(pa, pb) = func.nodes[pred].op {
            let pair_ok = |x: (InvariantRef, InvariantRef), y: (InvariantRef, InvariantRef)| {
                empty_guard_matches_fn(func, pa, true, x.0, x.1, spec.cmp_kind, &resolve)
                    && empty_guard_matches_fn(func, pb, true, y.0, y.1, spec.cmp_kind, &resolve)
            };
            if pair_ok((i0, b0), (i1, b1)) || pair_ok((i1, b1), (i0, b0)) {
                return true;
            }
        }
        if bound_statically_gt_init(spec.cmp_kind, i1, b1)
            && empty_guard_matches_fn(func, pred, true, i0, b0, spec.cmp_kind, &resolve)
        {
            return true;
        }
        if bound_statically_gt_init(spec.cmp_kind, i0, b0)
            && empty_guard_matches_fn(func, pred, true, i1, b1, spec.cmp_kind, &resolve)
        {
            return true;
        }
        return false;
    }
    let Some(b2) = spec.bound2 else {
        return empty_guard_matches_fn(
            func,
            pred,
            expect_pos_on_true,
            spec.i_init,
            spec.bound,
            spec.cmp_kind,
            &resolve,
        );
    };
    if expect_pos_on_true && let Op::BitAnd(pa, pb) = func.nodes[pred].op {
        let pair_ok = |x: InvariantRef, y: InvariantRef| {
            empty_guard_matches_fn(func, pa, true, spec.i_init, x, spec.cmp_kind, &resolve)
                && empty_guard_matches_fn(func, pb, true, spec.i_init, y, spec.cmp_kind, &resolve)
        };
        if pair_ok(spec.bound, b2) || pair_ok(b2, spec.bound) {
            return true;
        }
    }
    if bound_statically_gt_init(spec.cmp_kind, spec.i_init, b2)
        && empty_guard_matches_fn(
            func,
            pred,
            expect_pos_on_true,
            spec.i_init,
            spec.bound,
            spec.cmp_kind,
            &resolve,
        )
    {
        return true;
    }
    if bound_statically_gt_init(spec.cmp_kind, spec.i_init, spec.bound)
        && empty_guard_matches_fn(
            func,
            pred,
            expect_pos_on_true,
            spec.i_init,
            b2,
            spec.cmp_kind,
            &resolve,
        )
    {
        return true;
    }
    false
}
