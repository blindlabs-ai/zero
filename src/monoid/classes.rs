//! Structural class matchers for `AssocFold`, `BytePredScan`, and
//! `MaskedRingStride`.

use std::collections::BTreeSet;

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op};

use super::byte_class::extract_byte_class_pred_from_expr;
use super::classify::{
    active_non_iv_mut_slots, extract_iv_and_bounds, locate_theta_site, scan_theta_body,
};
use super::const_eval::{
    const_i64, is_safe_post_exit_gamma, resolve_to_root, unwrap_cast_only, unwrap_gamma_branch_arg,
    unwrap_guarded_load, unwrap_idx_and_cast, unwrap_inner_gamma_arg, unwrap_ring_idx,
};
use super::consts::MONOID_VEC_WIDTH_32;
use super::epilogue::detect_fold_epilogue;
use super::helpers::{build_slice_args, certify_bounds_with_dbm, dag_references_node};
use super::lut::classify_lut16_map;
use super::types::{
    BodyInventory, BoundsOracle, CanonMonoidPlan, IvSpec, MonoidEpilogueOp, MonoidFoldOp,
    MonoidVecKind, ThetaLoc,
};

/// Classifies an un-normalized RVSDG `Function` into a canonical `CanonMonoidPlan`
/// in `O(V)` time without cloning or normalizing `func`.
pub fn classify_monoid_theta_raw(
    func: &Function,
    oracle: Option<&dyn BoundsOracle>,
) -> Option<CanonMonoidPlan> {
    let loc = locate_theta_site(func)?;
    if !loc
        .post_exit_gammas
        .iter()
        .all(|&g| is_safe_post_exit_gamma(func, g))
    {
        return None;
    }
    let inv = scan_theta_body(func, loc.theta_body, &loc.theta_inputs)?;
    let iv = extract_iv_and_bounds(func, &loc)?;
    if iv.init_val != 0 || !iv.extra_iv_slots.is_empty() {
        return None;
    }

    let non_iv_mut_slots = active_non_iv_mut_slots(func, &loc, &inv, &iv);
    if iv.early_flag.is_some() {
        if inv.stores.is_empty() && non_iv_mut_slots.is_empty() {
            return classify_early_exit_byte_pred_scan(func, oracle, &loc, &inv, &iv);
        }
        return None;
    }

    if !inv.stores.is_empty() && non_iv_mut_slots.is_empty() {
        return classify_lut16_map(func, oracle, &loc, &inv, &iv);
    }
    if inv.stores.is_empty() && non_iv_mut_slots.len() == 1 {
        let acc_slot = non_iv_mut_slots[0];
        if let Some(plan) = classify_byte_pred_scan(func, oracle, &loc, &inv, &iv, acc_slot) {
            return Some(plan);
        }
        if let Some(plan) = classify_masked_ring_stride(func, oracle, &loc, &inv, &iv, acc_slot) {
            return Some(plan);
        }
        return classify_assoc_fold(func, oracle, &loc, &inv, &iv, acc_slot);
    }
    None
}

fn classify_assoc_fold(
    func: &Function,
    oracle: Option<&dyn BoundsOracle>,
    loc: &ThetaLoc,
    inv: &BodyInventory,
    iv: &IvSpec,
    acc_slot: usize,
) -> Option<CanonMonoidPlan> {
    if iv.iv_stride != 1 || !inv.inner_gammas.is_empty() || inv.loads.len() != 1 {
        return None;
    }
    let breg = &func.regions[loc.theta_body];
    let tb_acc = breg.arguments[acc_slot];
    let next_acc = breg.results[acc_slot + 1];
    let acc_ty = func.nodes[tb_acc].ty;
    if !acc_ty.is_int() || acc_ty == ElemTy::Bool {
        return None;
    }

    let (raw_op, rhs) = match func.nodes[next_acc].op {
        Op::BitOr(a, b) if a == tb_acc => (MonoidFoldOp::BitOr, b),
        Op::BitOr(a, b) if b == tb_acc => (MonoidFoldOp::BitOr, a),
        Op::BitAnd(a, b) if a == tb_acc => (MonoidFoldOp::BitAnd, b),
        Op::BitAnd(a, b) if b == tb_acc => (MonoidFoldOp::BitAnd, a),
        Op::BitXor(a, b) if a == tb_acc => (MonoidFoldOp::BitXor, b),
        Op::BitXor(a, b) if b == tb_acc => (MonoidFoldOp::BitXor, a),
        Op::Add(a, b) if a == tb_acc => (MonoidFoldOp::Add, b),
        Op::Add(a, b) if b == tb_acc => (MonoidFoldOp::Add, a),
        _ => return None,
    };

    let unwrapped_rhs = unwrap_cast_only(func, rhs);
    let fold_op =
        if raw_op == MonoidFoldOp::Add && matches!(func.nodes[unwrapped_rhs].op, Op::Popcnt(_)) {
            MonoidFoldOp::Popcnt
        } else {
            raw_op
        };

    let elem_ty = verify_pure_load_rhs(func, iv, rhs, tb_acc, fold_op)?;
    let slice_args = build_slice_args(func, &inv.loads, &inv.stores)?;
    let linear_bufs: Vec<u8> = slice_args.iter().map(|s| s.buf).collect();
    if !certify_bounds_with_dbm(func, oracle, iv.tb_i, &iv.bound_nodes, &linear_bufs, 1) {
        return None;
    }

    let init_root = resolve_to_root(func, loc, loc.theta_inputs[acc_slot])?;
    let init_acc_const = const_i64(func, init_root);
    let (high_bit_only, epilogue_op) = detect_fold_epilogue(func, loc, acc_slot, fold_op, elem_ty)?;

    Some(CanonMonoidPlan {
        kind: MonoidVecKind::AssocFold {
            op: fold_op,
            elem_bits: elem_ty.bits(),
            acc_bits: acc_ty.bits(),
            high_bit_only,
        },
        loc: loc.clone(),
        theta_body: loc.theta_body,
        vec_width_bytes: MONOID_VEC_WIDTH_32,
        branchless_inner: true,
        iv_slot: iv.iv_slot,
        tb_i: iv.tb_i,
        init_iv: 0,
        iv_stride: 1,
        signed_cmp: iv.signed_cmp,
        bound_nodes: iv.bound_nodes.clone(),
        dbm_bound_certified: true,
        slice_args,
        acc_slot: Some(acc_slot),
        init_acc: Some(init_root),
        init_acc_const,
        target_node: None,
        mask_node: None,
        early_flag: None,
        epilogue_op,
    })
}

fn verify_pure_load_rhs(
    func: &Function,
    iv: &IvSpec,
    rhs: NodeId,
    tb_acc: NodeId,
    fold_op: MonoidFoldOp,
) -> Option<ElemTy> {
    let mut cur = unwrap_cast_only(func, rhs);
    if fold_op == MonoidFoldOp::Popcnt {
        let Op::Popcnt(inner) = func.nodes[cur].op else {
            return None;
        };
        cur = unwrap_cast_only(func, inner);
    }
    let Op::Load { buf, idx, .. } = func.nodes[cur].op else {
        return None;
    };
    if cur == tb_acc || unwrap_idx_and_cast(func, idx) != iv.tb_i {
        return None;
    }
    let ty = func.bufs.get(usize::from(buf))?.elem_ty;
    match fold_op {
        MonoidFoldOp::BitOr | MonoidFoldOp::BitAnd | MonoidFoldOp::BitXor if ty == ElemTy::U8 => {
            Some(ty)
        }
        MonoidFoldOp::Add if ty == ElemTy::U16 => Some(ty),
        MonoidFoldOp::Popcnt if ty == ElemTy::U64 => Some(ty),
        _ => None,
    }
}

struct BytePredAcc {
    slot: Option<usize>,
    init: Option<NodeId>,
    init_const: Option<i64>,
    tb_acc: Option<NodeId>,
}

fn build_byte_pred_scan_plan(
    func: &Function,
    oracle: Option<&dyn BoundsOracle>,
    loc: &ThetaLoc,
    inv: &BodyInventory,
    iv: &IvSpec,
    acc: BytePredAcc,
    match_cond: (NodeId, bool),
    allow_byte_class: bool,
) -> Option<CanonMonoidPlan> {
    if iv.iv_stride != 1 || inv.loads.len() != 1 || !inv.stores.is_empty() {
        return None;
    }
    let (buf, l_idx) = inv.loads[0];
    let l_core = unwrap_idx_and_cast(
        func,
        unwrap_inner_gamma_arg(func, loc.theta_body, unwrap_idx_and_cast(func, l_idx)),
    );
    if l_core != iv.tb_i {
        return None;
    }
    let decl = func.bufs.get(usize::from(buf))?;
    if !matches!(decl.elem_ty, ElemTy::U8 | ElemTy::I8) {
        return None;
    }

    let eq_target = extract_eq_target(func, loc, match_cond.0, match_cond.1, &acc);
    let target_node = match eq_target {
        Some(t) => Some(t),
        None if allow_byte_class => {
            extract_byte_class_pred_from_expr(func, loc.theta_body, match_cond.0, iv.tb_i)?;
            None
        }
        None => return None,
    };
    let slice_args = build_slice_args(func, &inv.loads, &inv.stores)?;
    if !certify_bounds_with_dbm(func, oracle, iv.tb_i, &iv.bound_nodes, &[buf], 1) {
        return None;
    }

    Some(CanonMonoidPlan {
        kind: MonoidVecKind::BytePredScan { elem_bits: 8 },
        loc: loc.clone(),
        theta_body: loc.theta_body,
        vec_width_bytes: MONOID_VEC_WIDTH_32,
        branchless_inner: false,
        iv_slot: iv.iv_slot,
        tb_i: iv.tb_i,
        init_iv: iv.init_val,
        iv_stride: 1,
        signed_cmp: iv.signed_cmp,
        bound_nodes: iv.bound_nodes.clone(),
        dbm_bound_certified: true,
        slice_args,
        acc_slot: acc.slot,
        init_acc: acc.init,
        init_acc_const: acc.init_const,
        target_node,
        mask_node: None,
        early_flag: iv.early_flag,
        epilogue_op: MonoidEpilogueOp::FirstMatchIndexOrBound,
    })
}

/// Classifies a `Select`/`Gamma`-accumulated `BytePredScan` first-match index loop.
pub fn classify_byte_pred_scan(
    func: &Function,
    oracle: Option<&dyn BoundsOracle>,
    loc: &ThetaLoc,
    inv: &BodyInventory,
    iv: &IvSpec,
    acc_slot: usize,
) -> Option<CanonMonoidPlan> {
    if iv.iv_stride != 1 || inv.loads.len() != 1 || !inv.stores.is_empty() {
        return None;
    }
    let breg = &func.regions[loc.theta_body];
    let tb_acc = breg.arguments[acc_slot];
    let next_acc = breg.results[acc_slot + 1];

    let (cond, t_val, f_val) = match func.nodes[next_acc].op {
        Op::Select { cond, t_val, f_val } if inv.inner_gammas.is_empty() => (cond, t_val, f_val),
        Op::Project { owner, index } if inv.inner_gammas == [owner] => {
            let Op::Gamma { pred, branches, .. } = &func.nodes[owner].op else {
                return None;
            };
            if branches.len() != 2 {
                return None;
            }
            let r0 = unwrap_gamma_branch_arg(
                func,
                owner,
                branches[0],
                unwrap_cast_only(func, *func.regions[branches[0]].results.get(index)?),
            );
            let r1 = unwrap_gamma_branch_arg(
                func,
                owner,
                branches[1],
                unwrap_cast_only(func, *func.regions[branches[1]].results.get(index)?),
            );
            (*pred, r1, r0)
        }
        _ => return None,
    };

    let (match_cond, update_on_true) =
        if unwrap_cast_only(func, t_val) == iv.tb_i && f_val == tb_acc {
            (cond, true)
        } else if unwrap_cast_only(func, f_val) == iv.tb_i && t_val == tb_acc {
            (cond, false)
        } else {
            return None;
        };

    let init_root = resolve_to_root(func, loc, loc.theta_inputs[acc_slot])?;
    let init_const = const_i64(func, init_root);
    build_byte_pred_scan_plan(
        func,
        oracle,
        loc,
        inv,
        iv,
        BytePredAcc {
            slot: Some(acc_slot),
            init: Some(init_root),
            init_const,
            tb_acc: Some(tb_acc),
        },
        (match_cond, update_on_true),
        false,
    )
}

/// Classifies an early-exit `BytePredScan` loop guarded by an `EarlyFlagSpec`.
pub fn classify_early_exit_byte_pred_scan(
    func: &Function,
    oracle: Option<&dyn BoundsOracle>,
    loc: &ThetaLoc,
    inv: &BodyInventory,
    iv: &IvSpec,
) -> Option<CanonMonoidPlan> {
    classify_early_exit_byte_pred_scan_ext(func, oracle, loc, inv, iv, false)
}

/// Extended early-exit `BytePredScan` classifier; when `allow_byte_class` is `true`,
/// accepts compound `ConstSet` (`1..=4`) and contiguous `Range` (`0 <= hi - lo <= 254`)
/// predicates with `target_node = None`.
pub fn classify_early_exit_byte_pred_scan_ext(
    func: &Function,
    oracle: Option<&dyn BoundsOracle>,
    loc: &ThetaLoc,
    inv: &BodyInventory,
    iv: &IvSpec,
    allow_byte_class: bool,
) -> Option<CanonMonoidPlan> {
    let ef = iv.early_flag?;
    let (match_cond, update_on_true) = if let Some(cmp_node) = ef.direct_cmp {
        match func.nodes.get(cmp_node)?.op {
            Op::Cmp(CmpKind::Eq, _, _) => (cmp_node, true),
            Op::Cmp(CmpKind::Ne, _, _) => (cmp_node, false),
            _ if allow_byte_class => (cmp_node, false),
            _ => return None,
        }
    } else {
        let Op::Gamma { pred, .. } = &func.nodes[ef.gamma_node].op else {
            return None;
        };
        (*pred, ef.early_br == 1)
    };
    let init_acc_const = ef.flag_slot.map(|_| 1);
    build_byte_pred_scan_plan(
        func,
        oracle,
        loc,
        inv,
        iv,
        BytePredAcc {
            slot: ef.flag_slot,
            init: None,
            init_const: init_acc_const,
            tb_acc: None,
        },
        (match_cond, update_on_true),
        allow_byte_class,
    )
}

fn extract_eq_target(
    func: &Function,
    loc: &ThetaLoc,
    cond: NodeId,
    update_on_true: bool,
    acc: &BytePredAcc,
) -> Option<NodeId> {
    let want_ck = if update_on_true {
        CmpKind::Eq
    } else {
        CmpKind::Ne
    };
    let mut terms = Vec::new();
    let mut stack = vec![cond];
    let mut seen = BTreeSet::new();
    while let Some(nid) = stack.pop() {
        if !seen.insert(nid) {
            return None;
        }
        match func.nodes[nid].op {
            Op::BitAnd(a, b) if func.nodes[nid].ty == ElemTy::Bool => {
                stack.push(a);
                stack.push(b);
            }
            Op::Cmp(ck, l, r) => terms.push((ck, l, r)),
            _ => return None,
        }
    }

    let is_sentinel = |other: NodeId| -> bool {
        const_i64(func, other).is_some()
            || (acc.init.is_some() && resolve_to_root(func, loc, other) == acc.init)
    };
    let mut target = None;
    for (ck, l, r) in terms {
        if ck != want_ck {
            return None;
        }
        let ul = unwrap_cast_only(func, l);
        let ur = unwrap_cast_only(func, r);
        if let Some(tb_a) = acc.tb_acc
            && ((ul == tb_a && is_sentinel(ur)) || (ur == tb_a && is_sentinel(ul)))
        {
            continue;
        }
        let tgt = match (
            unwrap_guarded_load(func, ul).is_some(),
            unwrap_guarded_load(func, ur).is_some(),
        ) {
            (true, false) => resolve_to_root(func, loc, ur)?,
            (false, true) => resolve_to_root(func, loc, ul)?,
            _ => return None,
        };
        if target.is_some() {
            return None;
        }
        target = Some(tgt);
    }
    target
}

fn classify_masked_ring_stride(
    func: &Function,
    _oracle: Option<&dyn BoundsOracle>,
    loc: &ThetaLoc,
    inv: &BodyInventory,
    iv: &IvSpec,
    acc_slot: usize,
) -> Option<CanonMonoidPlan> {
    if iv.iv_stride != 1 || !inv.stores.is_empty() || inv.loads.is_empty() {
        return None;
    }
    let breg = &func.regions[loc.theta_body];
    let tb_acc = breg.arguments[acc_slot];
    let next_acc = breg.results[acc_slot + 1];
    let acc_ty = func.nodes[tb_acc].ty;
    if acc_ty.bits() != 64 {
        return None;
    }

    let add_expr = match &func.nodes[next_acc].op {
        Op::Add(a, b) if *a == tb_acc => *b,
        Op::Add(a, b) if *b == tb_acc => *a,
        Op::Project { owner, index } => {
            let Op::Gamma {
                inputs, branches, ..
            } = &func.nodes[*owner].op
            else {
                return None;
            };
            if branches.len() != 2 {
                return None;
            }
            let r0 = *func.regions[branches[0]].results.get(*index)?;
            let r1 = *func.regions[branches[1]].results.get(*index)?;
            let Op::RegionArg { index: g_idx, .. } = func.nodes[r0].op else {
                return None;
            };
            if *inputs.get(g_idx)? != tb_acc {
                return None;
            }
            let acc_br1 = func.regions[branches[1]].arguments[g_idx];
            match func.nodes[r1].op {
                Op::Add(a, b) if a == acc_br1 => b,
                Op::Add(a, b) if b == acc_br1 => a,
                _ => return None,
            }
        }
        _ => return None,
    };

    let mut ring_base = None;
    let mut ring_mask = None;
    let mut elem_ty: Option<ElemTy> = None;
    for &(buf, idx) in &inv.loads {
        let (base, mask) = match_masked_ring_idx(func, loc, idx, iv.tb_i)?;
        if ring_base.is_some_and(|p| p != base) || ring_mask.is_some_and(|p| p != mask) {
            return None;
        }
        ring_base = Some(base);
        ring_mask = Some(mask);
        let ty = func.bufs.get(usize::from(buf))?.elem_ty;
        if ty != ElemTy::U16 {
            return None;
        }
        elem_ty = Some(ty);
    }

    if dag_references_node(func, add_expr, tb_acc) {
        return None;
    }

    let slice_args = build_slice_args(func, &inv.loads, &inv.stores)?;
    let init_root = resolve_to_root(func, loc, loc.theta_inputs[acc_slot])?;
    let init_acc_const = const_i64(func, init_root);
    let target_node = resolve_to_root(func, loc, ring_base?)?;
    let mask_node = resolve_to_root(func, loc, ring_mask?)?;

    Some(CanonMonoidPlan {
        kind: MonoidVecKind::MaskedRingStride {
            op: MonoidFoldOp::Add,
            elem_bits: elem_ty?.bits(),
            acc_bits: acc_ty.bits(),
        },
        loc: loc.clone(),
        theta_body: loc.theta_body,
        vec_width_bytes: MONOID_VEC_WIDTH_32,
        branchless_inner: true,
        iv_slot: iv.iv_slot,
        tb_i: iv.tb_i,
        init_iv: 0,
        iv_stride: 1,
        signed_cmp: iv.signed_cmp,
        bound_nodes: iv.bound_nodes.clone(),
        dbm_bound_certified: true,
        slice_args,
        acc_slot: Some(acc_slot),
        init_acc: Some(init_root),
        init_acc_const,
        target_node: Some(target_node),
        mask_node: Some(mask_node),
        early_flag: None,
        epilogue_op: MonoidEpilogueOp::Identity,
    })
}

fn match_masked_ring_idx(
    func: &Function,
    loc: &ThetaLoc,
    idx: NodeId,
    tb_i: NodeId,
) -> Option<(NodeId, NodeId)> {
    let body = loc.theta_body;
    let un_body = |n: NodeId| {
        unwrap_idx_and_cast(
            func,
            unwrap_inner_gamma_arg(func, body, unwrap_idx_and_cast(func, n)),
        )
    };
    let idx_no_bc = un_body(idx);
    let Op::BitAnd(lhs, rhs) = func.nodes[idx_no_bc].op else {
        return None;
    };
    let try_order = |expr_raw: NodeId, mask_raw: NodeId| -> Option<(NodeId, NodeId)> {
        let mask_node = un_body(mask_raw);
        let core = un_body(expr_raw);
        let base = match func.nodes[core].op {
            Op::Add(a, b) if un_body(a) == tb_i => un_body(b),
            Op::Add(a, b) if un_body(b) == tb_i => un_body(a),
            _ => return None,
        };
        let _ = resolve_to_root(func, loc, base)?;
        let _ = resolve_to_root(func, loc, mask_node)?;
        Some((base, mask_node))
    };
    let _ = unwrap_ring_idx(func, idx_no_bc);
    try_order(lhs, rhs).or_else(|| try_order(rhs, lhs))
}
