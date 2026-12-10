//! Compositional `VecAlgebra` combinator classifier shared across `opt` and `asm`
//! (`FusedMapFold`, `PopcountBitmap`, `ArgMax`, `PrefixScan`, `TwoAccFold`, plus
//! promoted `BytePredScan`).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op};

use super::classes::{classify_byte_pred_scan, classify_early_exit_byte_pred_scan_ext};
use super::classify::{
    active_non_iv_mut_slots_with_select, extract_iv_and_bounds, locate_theta_site, scan_theta_body,
};
use super::const_eval::{
    const_eval_i64, is_post_exit_cold_gamma, resolve_to_root, unwrap_cast_only,
    unwrap_guarded_load, unwrap_idx_and_cast, unwrap_ring_idx,
};
use super::diagnose::{diagnose_failure_reason, expr_has_non_assoc_acc_use};
use super::helpers::{build_slice_args, certify_bounds_with_dbm, dag_references_node};
use super::types::{
    AdlerSpec, AlgebraFoldOp, BodyInventory, BoundsOracle, CanonVecAlgebraKind,
    CanonVecAlgebraPlan, IvSpec, MonoidEpilogueOp, MonoidSliceArg, ThetaLoc, WhyNotMonoid,
};

fn collect_delayed_load_slots(
    func: &Function,
    loc: &ThetaLoc,
    inv: &BodyInventory,
    iv: &IvSpec,
) -> (
    BTreeSet<usize>,
    BTreeMap<NodeId, (u8, ElemTy)>,
    BTreeSet<NodeId>,
) {
    let mut slots = BTreeSet::new();
    let mut arg_bufs = BTreeMap::new();
    let mut gammas = BTreeSet::new();
    if iv.init_val <= 0 {
        return (slots, arg_bufs, gammas);
    }
    let breg = &func.regions[loc.theta_body];
    for &slot in &inv.mut_slots {
        if slot == iv.iv_slot || iv.extra_iv_slots.iter().any(|&(es, _)| es == slot) {
            continue;
        }
        let tb_arg = breg.arguments[slot];
        let next_val = breg.results[slot + 1];
        let Some((buf, next_idx)) = unwrap_guarded_load(func, next_val) else {
            continue;
        };
        let next_idx_core = unwrap_idx_and_cast(func, next_idx);
        if next_idx_core != iv.tb_i && !iv.extra_iv_slots.iter().any(|&(_, tb)| next_idx_core == tb)
        {
            continue;
        }
        let Some(decl) = func.bufs.get(usize::from(buf)) else {
            continue;
        };
        let init_root = resolve_to_root(func, loc, loc.theta_inputs[slot]);
        let Some(init_ld) = init_root.and_then(|r| unwrap_guarded_load(func, r)) else {
            continue;
        };
        let init_idx_ok = const_eval_i64(func, unwrap_idx_and_cast(func, init_ld.1))
            .is_some_and(|c| c == iv.init_val - 1);
        if init_ld.0 != buf || !init_idx_ok {
            continue;
        }
        let verified_g = match func.nodes[unwrap_cast_only(func, next_val)].op {
            Op::Project { owner, .. } if inv.inner_gammas.contains(&owner) => Some(owner),
            _ => inv.inner_gammas.iter().copied().find(|&g| {
                matches!(func.nodes[g].op, Op::Gamma { pred, .. } if dag_references_node(func, pred, tb_arg))
            }),
        };
        if let Some(g_node) = verified_g {
            gammas.insert(g_node);
        }
        slots.insert(slot);
        arg_bufs.insert(tb_arg, (buf, decl.elem_ty));
    }
    (slots, arg_bufs, gammas)
}

/// Classifies an un-normalized RVSDG `Function` into a compositional `CanonVecAlgebraPlan`
/// (covering OOS `FusedMapFold`, `PopcountBitmap`, `ArgMax`, `PrefixScan`, `TwoAccFold`,
/// and promoted `BytePredScan`).
pub fn classify_vec_algebra_raw(
    func: &Function,
    oracle: Option<&dyn BoundsOracle>,
    allow_tzcnt_lzcnt: bool,
) -> Result<CanonVecAlgebraPlan, WhyNotMonoid> {
    if func.validate().is_err() {
        return Err(WhyNotMonoid::InvalidFunction);
    }
    let Some(loc) = locate_theta_site(func) else {
        return Err(WhyNotMonoid::NoCountedTheta);
    };
    if !loc
        .post_exit_gammas
        .iter()
        .all(|&g| is_post_exit_cold_gamma(func, g))
    {
        return Err(WhyNotMonoid::UnsupportedControlFlow);
    }
    let Some(inv) = scan_theta_body(func, loc.theta_body, &loc.theta_inputs) else {
        return Err(diagnose_failure_reason(func));
    };
    let Some(iv) = extract_iv_and_bounds(func, &loc) else {
        return Err(WhyNotMonoid::NonCanonicalInductionVar);
    };
    if iv.iv_stride != 1 {
        return Err(WhyNotMonoid::NonCanonicalInductionVar);
    }

    if iv.early_flag.is_some() {
        let active_muts = active_non_iv_mut_slots_with_select(func, &loc, &inv, &iv);
        if !inv.stores.is_empty() || !active_muts.is_empty() {
            return Err(WhyNotMonoid::UnsupportedControlFlow);
        }
        if let Some(mono) =
            classify_early_exit_byte_pred_scan_ext(func, oracle, &loc, &inv, &iv, true)
        {
            let slice_args = mono.slice_args.clone();
            return Ok(CanonVecAlgebraPlan {
                kind: CanonVecAlgebraKind::BytePredScan(mono),
                loc,
                iv,
                slice_args,
                acc_slots: Vec::new(),
                epilogue_op: MonoidEpilogueOp::FirstMatchIndexOrBound,
                delayed_arg_bufs: BTreeMap::new(),
            });
        }
        return Err(diagnose_failure_reason(func));
    }

    let (delayed_slots, delayed_arg_bufs, verified_gammas) =
        collect_delayed_load_slots(func, &loc, &inv, &iv);
    let theta_reg = func.nodes[loc.theta_node].region;
    let mut ops_buf = Vec::new();
    for &nid in &func.regions[theta_reg].nodes {
        if let Op::Project { owner, index } = func.nodes[nid].op
            && owner == loc.theta_node
            && (delayed_slots.contains(&index)
                || iv.extra_iv_slots.iter().any(|&(es, _)| es == index))
        {
            let used = func.nodes.iter().any(|n| {
                ops_buf.clear();
                n.op.operands(&mut ops_buf);
                ops_buf.contains(&nid)
            }) || func.regions.iter().any(|r| r.results.contains(&nid));
            if used {
                return Err(WhyNotMonoid::UnsupportedControlFlow);
            }
        }
    }

    let non_iv_mut_slots: Vec<usize> = inv
        .mut_slots
        .iter()
        .copied()
        .filter(|s| {
            *s != iv.iv_slot
                && !iv.extra_iv_slots.iter().any(|&(es, _)| es == *s)
                && !delayed_slots.contains(s)
        })
        .collect();

    let ctx = AlgCtx {
        func,
        oracle,
        loc: &loc,
        inv: &inv,
        iv: &iv,
        allow_tzcnt_lzcnt,
    };

    if non_iv_mut_slots.len() == 1 && inv.stores.len() <= 1 {
        let acc_slot = non_iv_mut_slots[0];
        let res = classify_single_acc(&ctx, acc_slot, &delayed_arg_bufs, &verified_gammas);
        if matches!(res, Err(WhyNotMonoid::NonAssociativeOp))
            && inv.stores.is_empty()
            && inv.inner_gammas.is_empty()
            && delayed_slots.is_empty()
            && iv.extra_iv_slots.is_empty()
            && let Some(mono) = classify_byte_pred_scan(func, oracle, &loc, &inv, &iv, acc_slot)
        {
            let slice_args = mono.slice_args.clone();
            return Ok(CanonVecAlgebraPlan {
                kind: CanonVecAlgebraKind::BytePredScan(mono),
                loc,
                iv,
                slice_args,
                acc_slots: vec![acc_slot],
                epilogue_op: MonoidEpilogueOp::FirstMatchIndexOrBound,
                delayed_arg_bufs: BTreeMap::new(),
            });
        }
        return res;
    }

    if non_iv_mut_slots.len() == 2
        && inv.stores.is_empty()
        && delayed_slots.is_empty()
        && iv.extra_iv_slots.is_empty()
    {
        let (s0, s1) = (non_iv_mut_slots[0], non_iv_mut_slots[1]);
        if inv.loads.is_empty() {
            return Err(WhyNotMonoid::UnsupportedControlFlow);
        }
        if let Some(plan) = find_ordered_pair(s0, s1, |a, b| try_argmax_ordered(&ctx, a, b)) {
            return Ok(plan);
        }
        if !inv.inner_gammas.is_empty() {
            return Err(WhyNotMonoid::UnsupportedControlFlow);
        }
        return find_ordered_pair(s0, s1, |a, b| try_two_acc_ordered(&ctx, a, b))
            .ok_or(WhyNotMonoid::NonAssociativeOp);
    }

    if non_iv_mut_slots.len() > 2 {
        return Err(WhyNotMonoid::MultiStateRecurrence);
    }
    Err(diagnose_failure_reason(func))
}

fn match_assoc_update(
    func: &Function,
    next_acc: NodeId,
    tb_acc: NodeId,
) -> Option<(AlgebraFoldOp, NodeId)> {
    match func.nodes[next_acc].op {
        Op::Add(a, b) if a == tb_acc => Some((AlgebraFoldOp::Add, b)),
        Op::Add(a, b) if b == tb_acc => Some((AlgebraFoldOp::Add, a)),
        Op::Mul(a, b) if a == tb_acc => Some((AlgebraFoldOp::Mul, b)),
        Op::Mul(a, b) if b == tb_acc => Some((AlgebraFoldOp::Mul, a)),
        Op::BitOr(a, b) if a == tb_acc => Some((AlgebraFoldOp::BitOr, b)),
        Op::BitOr(a, b) if b == tb_acc => Some((AlgebraFoldOp::BitOr, a)),
        Op::BitAnd(a, b) if a == tb_acc => Some((AlgebraFoldOp::BitAnd, b)),
        Op::BitAnd(a, b) if b == tb_acc => Some((AlgebraFoldOp::BitAnd, a)),
        Op::BitXor(a, b) if a == tb_acc => Some((AlgebraFoldOp::BitXor, b)),
        Op::BitXor(a, b) if b == tb_acc => Some((AlgebraFoldOp::BitXor, a)),
        Op::Min(a, b) if a == tb_acc => Some((AlgebraFoldOp::Min, b)),
        Op::Min(a, b) if b == tb_acc => Some((AlgebraFoldOp::Min, a)),
        Op::Max(a, b) if a == tb_acc => Some((AlgebraFoldOp::Max, b)),
        Op::Max(a, b) if b == tb_acc => Some((AlgebraFoldOp::Max, a)),
        Op::Select { cond, t_val, f_val } => {
            let Op::Cmp(ck, l, r) = func.nodes[cond].op else {
                return None;
            };
            let (ul, ur) = (unwrap_cast_only(func, l), unwrap_cast_only(func, r));
            let rhs = if t_val == tb_acc {
                f_val
            } else if f_val == tb_acc {
                t_val
            } else {
                return None;
            };
            let urhs = unwrap_cast_only(func, rhs);
            let is_min = match ck {
                CmpKind::Lt | CmpKind::Le | CmpKind::Ult | CmpKind::Ule
                    if ul == tb_acc && ur == urhs =>
                {
                    t_val == tb_acc
                }
                CmpKind::Gt | CmpKind::Ge | CmpKind::Ugt | CmpKind::Uge
                    if ul == urhs && ur == tb_acc =>
                {
                    t_val == tb_acc
                }
                _ => return None,
            };
            Some((
                if is_min {
                    AlgebraFoldOp::Min
                } else {
                    AlgebraFoldOp::Max
                },
                rhs,
            ))
        }
        _ => None,
    }
}

fn unify_loaded_ty(prev: Option<ElemTy>, ty: ElemTy) -> Option<ElemTy> {
    let Some(p) = prev else {
        return Some(ty);
    };
    if p.bytes() == ty.bytes() {
        return Some(p);
    }
    let can_widen = |narrow: ElemTy, wide: ElemTy| {
        matches!(
            (narrow, wide),
            (ElemTy::I8 | ElemTy::U8, ElemTy::I16 | ElemTy::U16)
                | (ElemTy::U16, ElemTy::I32 | ElemTy::U32)
                | (ElemTy::U32, ElemTy::I64 | ElemTy::U64)
        )
    };
    if can_widen(p, ty) {
        Some(ty)
    } else if can_widen(ty, p) {
        Some(p)
    } else {
        None
    }
}

fn validate_pure_map_dag(
    func: &Function,
    loc: &ThetaLoc,
    iv: &IvSpec,
    root: NodeId,
    forbidden: &[NodeId],
    delayed_arg_bufs: &BTreeMap<NodeId, (u8, ElemTy)>,
    allow_tzcnt_lzcnt: bool,
) -> Option<(ElemTy, u8)> {
    let mut stack = vec![root];
    let mut visited = BTreeSet::new();
    let mut loaded_ty: Option<ElemTy> = None;
    let mut op_count: u8 = 0;

    while let Some(nid) = stack.pop() {
        if !visited.insert(nid) {
            continue;
        }
        if forbidden.contains(&nid) || nid == iv.tb_i {
            return None;
        }
        let node = func.nodes.get(nid)?;
        if node.region != loc.theta_body {
            if matches!(node.op, Op::ConstInt(_) | Op::SliceLen(_)) {
                continue;
            }
            resolve_to_root(func, loc, nid)?;
            continue;
        }
        match &node.op {
            Op::RegionArg { index, .. } => {
                if let Some(&(_buf, ty)) = delayed_arg_bufs.get(&nid) {
                    loaded_ty = Some(unify_loaded_ty(loaded_ty, ty)?);
                } else if *index == iv.iv_slot
                    || iv.extra_iv_slots.iter().any(|&(es, _)| es == *index)
                    || func.regions[loc.theta_body].results[*index + 1] != nid
                {
                    return None;
                }
            }
            Op::ConstInt(_) => {}
            Op::Load { buf, idx, .. } => {
                let idx_core = unwrap_ring_idx(func, *idx);
                if idx_core != iv.tb_i && !iv.extra_iv_slots.iter().any(|&(_, tb)| idx_core == tb) {
                    return None;
                }
                let ty = func.bufs.get(usize::from(*buf))?.elem_ty;
                loaded_ty = Some(unify_loaded_ty(loaded_ty, ty)?);
            }
            Op::BoundsCheck { .. } | Op::Div(..) | Op::Rem(..) => return None,
            Op::Cast { val, to, .. } if to.is_int() => stack.push(*val),
            Op::Tzcnt(a) | Op::Lzcnt(a) if allow_tzcnt_lzcnt => {
                op_count = op_count.saturating_add(1);
                stack.push(*a);
            }
            Op::BitNot(a) | Op::Neg(a) | Op::Popcnt(a) | Op::Abs(a) => {
                op_count = op_count.saturating_add(1);
                stack.push(*a);
            }
            Op::Add(a, b)
            | Op::Sub(a, b)
            | Op::Mul(a, b)
            | Op::BitAnd(a, b)
            | Op::BitOr(a, b)
            | Op::BitXor(a, b)
            | Op::Min(a, b)
            | Op::Max(a, b)
            | Op::Cmp(_, a, b)
            | Op::Shl(a, b)
            | Op::Shr(a, b)
            | Op::Ushr(a, b) => {
                op_count = op_count.saturating_add(1);
                stack.push(*a);
                stack.push(*b);
            }
            Op::Select { cond, t_val, f_val } => {
                op_count = op_count.saturating_add(1);
                stack.push(*cond);
                stack.push(*t_val);
                stack.push(*f_val);
            }
            _ => return None,
        }
    }

    loaded_ty.map(|ty| (ty, op_count))
}

fn certify_inv_slices(
    func: &Function,
    oracle: Option<&dyn BoundsOracle>,
    iv: &IvSpec,
    inv: &BodyInventory,
) -> Result<Vec<MonoidSliceArg>, WhyNotMonoid> {
    let Some(slices) = build_slice_args(func, &inv.loads, &inv.stores) else {
        return Err(WhyNotMonoid::UnboundedOrUnsafeSlice);
    };
    let bufs: Vec<u8> = slices.iter().map(|s| s.buf).collect();
    if !certify_bounds_with_dbm(func, oracle, iv.tb_i, &iv.bound_nodes, &bufs, iv.iv_stride) {
        return Err(WhyNotMonoid::UnboundedOrUnsafeSlice);
    }
    Ok(slices)
}

struct AlgCtx<'a> {
    func: &'a Function,
    oracle: Option<&'a dyn BoundsOracle>,
    loc: &'a ThetaLoc,
    inv: &'a BodyInventory,
    iv: &'a IvSpec,
    allow_tzcnt_lzcnt: bool,
}

fn classify_single_acc(
    ctx: &AlgCtx<'_>,
    acc_slot: usize,
    delayed_arg_bufs: &BTreeMap<NodeId, (u8, ElemTy)>,
    verified_gammas: &BTreeSet<NodeId>,
) -> Result<CanonVecAlgebraPlan, WhyNotMonoid> {
    let AlgCtx {
        func,
        oracle,
        loc,
        inv,
        iv,
        allow_tzcnt_lzcnt,
    } = *ctx;
    if inv
        .inner_gammas
        .iter()
        .any(|g| !verified_gammas.contains(g))
        || inv.loads.is_empty()
        || inv.stores.len() > 1
    {
        return Err(WhyNotMonoid::UnsupportedControlFlow);
    }
    let breg = &func.regions[loc.theta_body];
    let tb_acc = breg.arguments[acc_slot];
    let next_acc = breg.results[acc_slot + 1];
    let acc_ty = func.nodes[tb_acc].ty;
    if !acc_ty.is_int() || acc_ty == ElemTy::Bool {
        return Err(WhyNotMonoid::NonAssociativeOp);
    }

    let Some((fold_op, rhs)) = match_assoc_update(func, next_acc, tb_acc) else {
        return Err(WhyNotMonoid::NonAssociativeOp);
    };
    if (inv.stores.is_empty() && expr_has_non_assoc_acc_use(func, rhs, tb_acc))
        || dag_references_node(func, rhs, tb_acc)
    {
        return Err(WhyNotMonoid::NonAssociativeOp);
    }
    let Some((elem_ty, map_ops)) = validate_pure_map_dag(
        func,
        loc,
        iv,
        rhs,
        &[tb_acc],
        delayed_arg_bufs,
        allow_tzcnt_lzcnt,
    ) else {
        return Err(WhyNotMonoid::NonAssociativeOp);
    };
    let slice_args = certify_inv_slices(func, oracle, iv, inv)?;

    let (kind, epilogue_op, out_delayed) =
        if let Some(&(out_buf, s_idx, s_val)) = inv.stores.first() {
            if !delayed_arg_bufs.is_empty()
                || !iv.extra_iv_slots.is_empty()
                || unwrap_idx_and_cast(func, s_idx) != iv.tb_i
            {
                return Err(WhyNotMonoid::NonCanonicalInductionVar);
            }
            let store_core = unwrap_cast_only(func, s_val);
            let inclusive = if store_core == next_acc {
                true
            } else if store_core == tb_acc {
                false
            } else {
                return Err(WhyNotMonoid::NonAssociativeOp);
            };
            (
                CanonVecAlgebraKind::PrefixScan {
                    op: fold_op,
                    elem_ty,
                    acc_ty,
                    acc_slot,
                    out_buf,
                    inclusive,
                    rhs,
                },
                MonoidEpilogueOp::None,
                BTreeMap::new(),
            )
        } else {
            let unwrapped = unwrap_cast_only(func, rhs);
            if fold_op == AlgebraFoldOp::Add
                && let Op::Popcnt(inner) = func.nodes[unwrapped].op
            {
                if !delayed_arg_bufs.is_empty() || !iv.extra_iv_slots.is_empty() {
                    return Err(WhyNotMonoid::UnsupportedControlFlow);
                }
                let slice_count = inv
                    .loads
                    .iter()
                    .map(|&(b, _)| b)
                    .collect::<BTreeSet<u8>>()
                    .len();
                (
                    CanonVecAlgebraKind::PopcountBitmap {
                        elem_ty,
                        acc_ty,
                        acc_slot,
                        inner,
                        slice_count,
                    },
                    MonoidEpilogueOp::Identity,
                    BTreeMap::new(),
                )
            } else {
                (
                    CanonVecAlgebraKind::FusedMapFold {
                        op: fold_op,
                        elem_ty,
                        acc_ty,
                        acc_slot,
                        rhs,
                        map_ops,
                    },
                    MonoidEpilogueOp::Identity,
                    delayed_arg_bufs.clone(),
                )
            }
        };

    Ok(CanonVecAlgebraPlan {
        kind,
        loc: loc.clone(),
        iv: iv.clone(),
        slice_args,
        acc_slots: vec![acc_slot],
        epilogue_op,
        delayed_arg_bufs: out_delayed,
    })
}

fn find_ordered_pair<F>(s0: usize, s1: usize, mut try_fn: F) -> Option<CanonVecAlgebraPlan>
where
    F: FnMut(usize, usize) -> Option<CanonVecAlgebraPlan>,
{
    try_fn(s0, s1).or_else(|| try_fn(s1, s0))
}

fn extract_select_or_gamma(func: &Function, nid: NodeId) -> Option<(NodeId, NodeId, NodeId)> {
    match func.nodes[nid].op {
        Op::Select { cond, t_val, f_val } => Some((cond, t_val, f_val)),
        Op::Project { owner, index } => {
            let Op::Gamma { pred, branches, .. } = &func.nodes[owner].op else {
                return None;
            };
            if branches.len() != 2 {
                return None;
            }
            let r0 = *func.regions[branches[0]].results.get(index)?;
            let r1 = *func.regions[branches[1]].results.get(index)?;
            Some((*pred, r1, r0))
        }
        _ => None,
    }
}

fn try_argmax_ordered(
    ctx: &AlgCtx<'_>,
    val_slot: usize,
    idx_slot: usize,
) -> Option<CanonVecAlgebraPlan> {
    let AlgCtx {
        func,
        oracle,
        loc,
        inv,
        iv,
        allow_tzcnt_lzcnt,
    } = *ctx;
    let breg = &func.regions[loc.theta_body];
    let tb_val = breg.arguments[val_slot];
    let next_val = breg.results[val_slot + 1];
    let tb_idx = breg.arguments[idx_slot];
    let next_idx = breg.results[idx_slot + 1];

    let (cond_v, tv, fv) = extract_select_or_gamma(func, next_val)?;
    let (cond_i, ti, fi) = extract_select_or_gamma(func, next_idx)?;
    if cond_v != cond_i {
        return None;
    }

    let (cand_val, update_on_true) =
        if fv == tb_val && fi == tb_idx && unwrap_cast_only(func, ti) == iv.tb_i {
            (tv, true)
        } else if tv == tb_val && ti == tb_idx && unwrap_cast_only(func, fi) == iv.tb_i {
            (fv, false)
        } else {
            return None;
        };

    let empty_delayed = BTreeMap::new();
    let (elem_ty, _) = validate_pure_map_dag(
        func,
        loc,
        iv,
        cand_val,
        &[tb_val, tb_idx],
        &empty_delayed,
        allow_tzcnt_lzcnt,
    )?;
    let Op::Cmp(ck, l, r) = func.nodes[cond_v].op else {
        return None;
    };
    let ul = unwrap_cast_only(func, l);
    let ur = unwrap_cast_only(func, r);
    let u_cand = unwrap_cast_only(func, cand_val);

    let cand_on_lhs = if ul == u_cand && ur == tb_val {
        true
    } else if ur == u_cand && ul == tb_val {
        false
    } else {
        return None;
    };

    let is_lt_op = matches!(ck, CmpKind::Lt | CmpKind::Ult | CmpKind::Le | CmpKind::Ule);
    let is_gt_op = matches!(ck, CmpKind::Gt | CmpKind::Ugt | CmpKind::Ge | CmpKind::Uge);
    if !is_lt_op && !is_gt_op {
        return None;
    }
    let signed = matches!(ck, CmpKind::Lt | CmpKind::Le | CmpKind::Gt | CmpKind::Ge);
    let strict_cmp = matches!(ck, CmpKind::Lt | CmpKind::Ult | CmpKind::Gt | CmpKind::Ugt);
    let cand_less = if cand_on_lhs { is_lt_op } else { is_gt_op };
    let is_min = if update_on_true {
        cand_less
    } else {
        !cand_less
    };
    let strict = if update_on_true {
        strict_cmp
    } else {
        !strict_cmp
    };

    let slice_args = certify_inv_slices(func, oracle, iv, inv).ok()?;
    Some(CanonVecAlgebraPlan {
        kind: CanonVecAlgebraKind::ArgMax {
            elem_ty,
            idx_ty: func.nodes[tb_idx].ty,
            val_slot,
            idx_slot,
            is_min,
            signed,
            strict,
            cand_val,
        },
        loc: loc.clone(),
        iv: iv.clone(),
        slice_args,
        acc_slots: vec![val_slot, idx_slot],
        epilogue_op: MonoidEpilogueOp::Identity,
        delayed_arg_bufs: BTreeMap::new(),
    })
}

fn try_two_acc_ordered(
    ctx: &AlgCtx<'_>,
    slot1: usize,
    slot2: usize,
) -> Option<CanonVecAlgebraPlan> {
    let AlgCtx {
        func,
        oracle,
        loc,
        inv,
        iv,
        allow_tzcnt_lzcnt,
    } = *ctx;
    let breg = &func.regions[loc.theta_body];
    let tb1 = breg.arguments[slot1];
    let next1 = breg.results[slot1 + 1];
    let tb2 = breg.arguments[slot2];
    let next2 = breg.results[slot2 + 1];

    let (op1, rhs1) = match_assoc_update(func, next1, tb1)?;
    let (op2, rhs2) = match_assoc_update(func, next2, tb2)?;

    let empty_delayed = BTreeMap::new();
    let (elem_ty, _) = validate_pure_map_dag(
        func,
        loc,
        iv,
        rhs1,
        &[tb1, tb2],
        &empty_delayed,
        allow_tzcnt_lzcnt,
    )?;

    let adler = if !dag_references_node(func, rhs2, tb1) && !dag_references_node(func, rhs2, tb2) {
        let _ = validate_pure_map_dag(
            func,
            loc,
            iv,
            rhs2,
            &[tb1, tb2],
            &empty_delayed,
            allow_tzcnt_lzcnt,
        )?;
        None
    } else if op1 == AlgebraFoldOp::Add && op2 == AlgebraFoldOp::Add {
        Some(parse_adler_feed(func, rhs2, next1, tb1, tb2)?)
    } else {
        return None;
    };

    let slice_args = certify_inv_slices(func, oracle, iv, inv).ok()?;
    Some(CanonVecAlgebraPlan {
        kind: CanonVecAlgebraKind::TwoAccFold {
            op1,
            op2,
            elem_ty,
            acc1_ty: func.nodes[tb1].ty,
            acc2_ty: func.nodes[tb2].ty,
            slot1,
            slot2,
            rhs1,
            rhs2,
            adler,
        },
        loc: loc.clone(),
        iv: iv.clone(),
        slice_args,
        acc_slots: vec![slot1, slot2],
        epilogue_op: MonoidEpilogueOp::Identity,
        delayed_arg_bufs: BTreeMap::new(),
    })
}

fn parse_adler_feed(
    func: &Function,
    root: NodeId,
    next1: NodeId,
    tb1: NodeId,
    tb2: NodeId,
) -> Option<AdlerSpec> {
    let mut k_next1 = 0i64;
    let mut k_tb1 = 0i64;
    let mut c_off = 0i64;
    let mut stack = vec![root];
    while let Some(nid) = stack.pop() {
        if nid == tb2 {
            return None;
        }
        if nid == next1 {
            k_next1 += 1;
            continue;
        }
        if nid == tb1 {
            k_tb1 += 1;
            continue;
        }
        match func.nodes.get(nid)?.op {
            Op::Cast { val, to, .. } if to.is_int() => stack.push(val),
            Op::Add(a, b) => {
                stack.push(a);
                stack.push(b);
            }
            Op::ConstInt(c) => c_off = c_off.wrapping_add(c),
            _ => return None,
        }
    }
    ((k_next1 + k_tb1) > 0).then_some(AdlerSpec {
        k_next1,
        k_tb1,
        c_off,
    })
}
