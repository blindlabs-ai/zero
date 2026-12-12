//! Outer cold/passthrough `Op::Gamma` classification for `simd_loop` detection.

use std::collections::BTreeSet;

use crate::ir::{BufAccess, CmpKind, Function, NodeId, Op, Region, RegionId};
use crate::monoid::is_pure_passthrough;

use super::detect::{empty_guard_matches_fn, is_discharged_safety_assert, region_any_op};
use super::offset_plan::{
    ExtendedIvMatch, SimdOuterCtx, collect_secondary_locksteps, iv_used_only_as_mem_idx_or_next,
    match_single_iv_cmp_ext, match_stepped_iv_cmp, theta_slot_has_project,
};
use super::plan::const_int_val;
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
    if let Some(stride) = spec.shadow_stride
        && expect_pos_on_true
        && let Op::BitAnd(pa, pb) = func.nodes[pred].op
        && (shadow_outer_guard_pair_ok(func, pa, pb, stride, spec, &resolve)
            || shadow_outer_guard_pair_ok(func, pb, pa, stride, spec, &resolve))
    {
        return true;
    }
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

fn collect_min_leaves_raw(func: &Function, nid: NodeId, depth: usize, out: &mut Vec<NodeId>) {
    if depth >= 16 {
        return;
    }
    if let Op::Min(a, b) = func.nodes[nid].op {
        collect_min_leaves_raw(func, a, depth + 1, out);
        collect_min_leaves_raw(func, b, depth + 1, out);
    } else {
        out.push(nid);
    }
}

fn collect_slice_len_min_bufs(
    func: &Function,
    nid: NodeId,
    depth: usize,
    out: &mut BTreeSet<u8>,
) -> bool {
    if depth >= 16 {
        return false;
    }
    match func.nodes[nid].op {
        Op::Min(a, b) => {
            collect_slice_len_min_bufs(func, a, depth + 1, out)
                && collect_slice_len_min_bufs(func, b, depth + 1, out)
        }
        Op::SliceLen(buf) => {
            out.insert(buf);
            true
        }
        _ => false,
    }
}

fn lim_bounds_all_strided_bufs(
    func: &Function,
    lim_i: InvariantRef,
    lim_s_nid: NodeId,
    stride: u64,
) -> bool {
    if stride < 2 || !stride.is_power_of_two() {
        return false;
    }
    let InvariantRef::RootNode(lim_root) = lim_i else {
        return false;
    };
    let mut s_bufs = BTreeSet::new();
    if !collect_slice_len_min_bufs(func, lim_s_nid, 0, &mut s_bufs) || s_bufs.is_empty() {
        return false;
    }
    let mut leaves = Vec::new();
    collect_min_leaves_raw(func, lim_root, 0, &mut leaves);
    let shift = i64::from(stride.trailing_zeros());
    let stride_i = stride as i64;
    s_bufs.iter().all(|&buf| {
        leaves.iter().any(|&leaf| match func.nodes[leaf].op {
            Op::Ushr(sl, sh) => {
                matches!(func.nodes[sl].op, Op::SliceLen(b) if b == buf)
                    && const_int_val(func, sh) == Some(shift)
            }
            Op::Div(sl, dv) => {
                matches!(func.nodes[sl].op, Op::SliceLen(b) if b == buf)
                    && const_int_val(func, dv) == Some(stride_i)
            }
            _ => false,
        })
    })
}

fn shadow_outer_guard_pair_ok(
    func: &Function,
    main_pred: NodeId,
    shadow_pred: NodeId,
    stride: u64,
    spec: &CountedLoopSpec,
    resolve: &dyn Fn(NodeId) -> Option<InvariantRef>,
) -> bool {
    if !empty_guard_matches_fn(
        func,
        main_pred,
        true,
        spec.i_init,
        spec.bound,
        spec.cmp_kind,
        resolve,
    ) {
        return false;
    }
    let Op::Cmp(ck, lhs, rhs) = func.nodes[shadow_pred].op else {
        return false;
    };
    let (c_node, lim_s_nid) = match ck {
        CmpKind::Ult | CmpKind::Lt => (lhs, rhs),
        CmpKind::Ugt | CmpKind::Gt => (rhs, lhs),
        _ => return false,
    };
    const_int_val(func, c_node) == Some((stride - 1) as i64)
        && lim_bounds_all_strided_bufs(func, spec.bound, lim_s_nid, stride)
}

fn match_shadow_iv_cmp(
    func: &Function,
    theta_node: NodeId,
    body: RegionId,
    breg: &Region,
    cmp_nid: NodeId,
    inputs: &[NodeId],
    ctx: &SimdOuterCtx,
) -> Option<(CmpKind, usize, Option<usize>, InvariantRef, u64)> {
    let (cmp_kind, s_slot, lim_slot, s_init, bound, stride) =
        match_stepped_iv_cmp(func, body, breg, cmp_nid, inputs, ctx, true)?;
    if s_init != InvariantRef::Const(0) || theta_slot_has_project(func, theta_node, s_slot) {
        return None;
    }
    let tb_s = breg.arguments[s_slot];
    let next_s = breg.results[s_slot + 1];
    if !iv_used_only_as_mem_idx_or_next(func, breg, tb_s, next_s) {
        return None;
    }
    Some((cmp_kind, s_slot, lim_slot, bound, stride))
}

/// Recognizes `(i_next < lim_i) & (base_next < lim_s - (S - 1))` where `base` is
/// a `0, += S` shadow IV and `lim_i <= SliceLen(buf) >> log2(S)` already implies
/// the shadow bound, returning a primary-IV `ExtendedIvMatch` with `shadow_iv`.
pub(super) fn match_shadow_iv_pair(
    func: &Function,
    theta_node: NodeId,
    body: RegionId,
    breg: &Region,
    inputs: &[NodeId],
    ctx: &SimdOuterCtx,
    c0: NodeId,
    c1: NodeId,
) -> Option<ExtendedIvMatch> {
    let ((ck_i, i_slot, lim_i_slot, i_init, lim_i), (ck_s, s_slot, lim_s_slot, bound_s, stride)) =
        if let (Some(main), Some(sh)) = (
            match_single_iv_cmp_ext(func, body, breg, c0, inputs, ctx),
            match_shadow_iv_cmp(func, theta_node, body, breg, c1, inputs, ctx),
        ) {
            (main, sh)
        } else if let (Some(main), Some(sh)) = (
            match_single_iv_cmp_ext(func, body, breg, c1, inputs, ctx),
            match_shadow_iv_cmp(func, theta_node, body, breg, c0, inputs, ctx),
        ) {
            (main, sh)
        } else {
            return None;
        };
    if ck_i != ck_s || i_slot == s_slot || i_init != InvariantRef::Const(0) {
        return None;
    }
    let InvariantRef::RootNode(sub_nid) = bound_s else {
        return None;
    };
    let Op::Sub(lim_s_nid, c_sm1) = func.nodes[sub_nid].op else {
        return None;
    };
    if const_int_val(func, c_sm1) != Some((stride - 1) as i64)
        || !lim_bounds_all_strided_bufs(func, lim_i, lim_s_nid, stride)
    {
        return None;
    }
    let mut skip_slots = vec![i_slot, s_slot];
    if let Some(ls) = lim_i_slot {
        skip_slots.push(ls);
    }
    if let Some(ls) = lim_s_slot
        && !skip_slots.contains(&ls)
    {
        skip_slots.push(ls);
    }
    let lockstep_ivs =
        collect_secondary_locksteps(func, theta_node, breg, inputs, ctx, &mut skip_slots);
    Some(ExtendedIvMatch {
        cmp_kind: ck_i,
        i_slot,
        alt_iv: None,
        skip_slots,
        i_init,
        bound: lim_i,
        bound2: None,
        primary_shift: InvariantRef::Const(0),
        lockstep_ivs,
        dual_trip: None,
        guard_pairs: Vec::new(),
        shadow_iv: Some((breg.arguments[s_slot], stride)),
    })
}
