//! Structural RVSDG `Theta` classifier for 2-buffer and 1-slice two-offset
//! early-exit byte mismatch/equality scan loops (`vpcmpeqb + vpmovmskb + tzcnt`).

use std::collections::BTreeSet;

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind};
use crate::monoid::{
    BodyInventory, BoundsOracle, EarlyFlagSpec, IvSpec, ThetaLoc, active_non_iv_mut_slots,
    build_slice_args, certify_bounds_with_dbm, collect_min_bound_leaves, const_eval_i64, const_i64,
    extract_iv_and_bounds, locate_theta_site, resolve_to_root, scan_theta_body, unwrap_cast_only,
    unwrap_gamma_branch_arg, unwrap_idx_and_cast,
};
use crate::opt::fixpoint::FunctionFixpoint;
use crate::opt::monoid_vec::types::{BytePredKind, TwoBufByteScanPlan, TwoBufByteTransform};

use super::classify::classify_with_norm;
use super::twobuf_compound::{
    normalize_twobuf_compound_clone, outer_guards_prove_buf_bound, outer_guards_prove_len_eq,
};
use super::twobuf_xform::{match_byte_cmp_xform, simplify_guarded_step_cmps};

/// Classifies an RVSDG `Function` into a [`TwoBufByteScanPlan`] without running
/// mutating pre-normalization (safe to call directly from `asm::isle`).
#[must_use]
pub fn classify_twobuf_byte_scan_raw(
    func: &Function,
    oracle: Option<&dyn BoundsOracle>,
) -> Option<TwoBufByteScanPlan> {
    if func.validate().is_err() {
        return None;
    }
    let loc = locate_theta_site(func)?;
    if let Some(plan) = classify_twobuf_byte_scan_inner(func, oracle, &loc) {
        return Some(plan);
    }
    let norm = normalize_twobuf_compound_clone(func, &loc)?;
    let norm_loc = locate_theta_site(&norm)?;
    classify_twobuf_byte_scan_inner(&norm, oracle, &norm_loc)
}

fn classify_twobuf_byte_scan_inner(
    func: &Function,
    oracle: Option<&dyn BoundsOracle>,
    loc: &ThetaLoc,
) -> Option<TwoBufByteScanPlan> {
    let inv = scan_theta_body(func, loc.theta_body, &loc.theta_inputs)?;
    if inv.loads.len() != 2 || !inv.stores.is_empty() {
        return None;
    }

    let (buf_a, idx_a) = inv.loads[0];
    let (buf_b, idx_b) = inv.loads[1];
    let decl_a = func.bufs.get(usize::from(buf_a))?;
    let decl_b = func.bufs.get(usize::from(buf_b))?;
    if decl_a.elem_ty != decl_b.elem_ty || !matches!(decl_a.elem_ty, ElemTy::U8 | ElemTy::I8) {
        return None;
    }
    let elem_ty = decl_a.elem_ty;

    let (iv, folded_ef, iv_step_on_early, load_base) = extract_iv_and_folded_cmp(func, loc)?;
    if iv.iv_stride != 1 || !iv.extra_iv_slots.is_empty() {
        return None;
    }

    let off_a = extract_load_offset(func, loc, idx_a, load_base, oracle)?;
    let off_b = extract_load_offset(func, loc, idx_b, load_base, oracle)?;
    if !certify_two_load_bounds(func, oracle, loc, &iv, (buf_a, off_a), (buf_b, off_b)) {
        return None;
    }

    let (ld_a, ld_b) = find_two_load_nodes(func, loc.theta_body)?;
    let early_flag = iv.early_flag.or(folded_ef);
    let flag_slot = early_flag.and_then(|ef| ef.flag_slot);
    let active: Vec<usize> = active_non_iv_mut_slots(func, loc, &inv, &iv)
        .into_iter()
        .filter(|&s| Some(s) != flag_slot && !is_dead_mutated_slot(func, loc, s))
        .collect();
    if active.len() > 1 {
        return None;
    }
    let acc_slot = active.first().copied();

    let (early_exit, early_has_cmp) = match early_flag {
        Some(ef) => (
            Some(extract_early_exit_on_eq(
                func,
                loc,
                &inv,
                &iv,
                ef,
                (ld_a, ld_b),
                (buf_a, buf_b),
            )?),
            true,
        ),
        None => (None, false),
    };

    let acc_res = match acc_slot {
        Some(slot) => {
            let (aeq, init, ax_a, ax_b) = validate_acc_slot(
                func,
                loc,
                &inv,
                &iv,
                slot,
                (ld_a, ld_b),
                (buf_a, buf_b),
                early_has_cmp,
            )?;
            if let Some((eeq, ex_a, ex_b)) = early_exit
                && (aeq != eeq || ax_a != ex_a || ax_b != ex_b)
            {
                return None;
            }
            Some((aeq, init, ax_a, ax_b))
        }
        None => None,
    };

    let (exit_on_eq, xform_a, xform_b) = match (early_exit, acc_res) {
        (Some((eeq, x_a, x_b)), _) => (eeq, x_a, x_b),
        (None, Some((aeq, _, x_a, x_b))) => (aeq, x_a, x_b),
        (None, None) => return None,
    };
    let init_acc = acc_res.map(|(_, init, _, _)| init);

    if !validate_used_theta_slots(func, loc, iv.iv_slot, acc_slot, flag_slot, early_has_cmp) {
        return None;
    }

    let slice_args = build_slice_args(func, &inv.loads, &inv.stores)?;
    Some(TwoBufByteScanPlan {
        pred: BytePredKind::TwoBufMismatch {
            exit_on_eq,
            buf_a,
            buf_b,
            off_a,
            off_b,
            xform_a,
            xform_b,
        },
        loc: loc.clone(),
        theta_body: loc.theta_body,
        elem_ty,
        iv_slot: iv.iv_slot,
        tb_i: iv.tb_i,
        init_iv: iv.init_val,
        signed_cmp: iv.signed_cmp,
        bound_nodes: iv.bound_nodes,
        slice_args,
        acc_slot,
        init_acc,
        early_flag,
        iv_step_on_early,
        exit_on_eq,
    })
}

/// Classifies an RVSDG `Function` into a [`TwoBufByteScanPlan`] with algebraic
/// pre-normalization.
#[must_use]
pub fn classify_twobuf_byte_scan(func: &Function) -> Option<TwoBufByteScanPlan> {
    classify_with_norm(func, None, classify_twobuf_byte_scan_raw)
}

/// Classifies an RVSDG `Function` into a [`TwoBufByteScanPlan`] backed by a
/// [`FunctionFixpoint`] bounds oracle.
#[must_use]
pub fn classify_twobuf_byte_scan_with_fixpoint(
    func: &Function,
    fix: &FunctionFixpoint,
) -> Option<TwoBufByteScanPlan> {
    classify_with_norm(func, Some(fix), classify_twobuf_byte_scan_raw)
}

fn unwrap_load_arg(func: &Function, body: RegionId, nid: NodeId) -> NodeId {
    let casted = unwrap_idx_and_cast(func, nid);
    match func.nodes.get(casted).map(|n| &n.op) {
        Some(Op::RegionArg { region, .. }) => match func.regions.get(*region).map(|r| &r.kind) {
            Some(RegionKind::GammaBranch { gamma_node, .. })
                if func
                    .nodes
                    .get(*gamma_node)
                    .is_some_and(|g| g.region == body) =>
            {
                unwrap_idx_and_cast(
                    func,
                    unwrap_gamma_branch_arg(func, *gamma_node, *region, casted),
                )
            }
            _ => casted,
        },
        _ => casted,
    }
}

fn find_two_load_nodes(func: &Function, body: RegionId) -> Option<(NodeId, NodeId)> {
    let mut found = Vec::with_capacity(2);
    for &nid in &func.regions[body].nodes {
        match &func.nodes[nid].op {
            Op::Load { .. } => found.push(nid),
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    for &bn in &func.regions[br].nodes {
                        if matches!(func.nodes[bn].op, Op::Load { .. }) {
                            found.push(bn);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    (found.len() == 2).then(|| (found[0], found[1]))
}

fn collect_bool_and_conjuncts(
    func: &Function,
    body: RegionId,
    root: NodeId,
) -> Option<Vec<NodeId>> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    let mut seen = BTreeSet::new();
    while let Some(nid) = stack.pop() {
        if !seen.insert(nid) || seen.len() > 32 || func.nodes[nid].region != body {
            return None;
        }
        match func.nodes[nid].op {
            Op::BitAnd(a, b) if func.nodes[nid].ty == ElemTy::Bool => {
                stack.push(b);
                stack.push(a);
            }
            _ => out.push(nid),
        }
    }
    Some(out)
}

fn match_plus_one_add(func: &Function, nid: NodeId, arg: NodeId) -> bool {
    let Some(node) = func.nodes.get(nid) else {
        return false;
    };
    matches!(
        node.op,
        Op::Add(a, b)
            if (a == arg && const_i64(func, b) == Some(1))
                || (b == arg && const_i64(func, a) == Some(1))
    )
}

fn extract_conditional_iv_step(
    func: &Function,
    body: RegionId,
    res_node: NodeId,
    tb_arg: NodeId,
    cmp_node: NodeId,
) -> Option<NodeId> {
    match func.nodes[res_node].op {
        Op::Select { cond, t_val, f_val } => {
            let is_neg = match (&func.nodes[cond].op, &func.nodes[cmp_node].op) {
                (Op::BitNot(inner), _) => *inner == cmp_node,
                (Op::Cmp(ck1, l1, r1), Op::Cmp(ck2, l2, r2))
                    if matches!(
                        (*ck1, *ck2),
                        (CmpKind::Eq, CmpKind::Ne) | (CmpKind::Ne, CmpKind::Eq)
                    ) =>
                {
                    (*l1 == *l2 && *r1 == *r2) || (*l1 == *r2 && *r1 == *l2)
                }
                _ => false,
            };
            if cond == cmp_node
                && unwrap_cast_only(func, f_val) == tb_arg
                && match_plus_one_add(func, t_val, tb_arg)
            {
                Some(t_val)
            } else if is_neg
                && unwrap_cast_only(func, t_val) == tb_arg
                && match_plus_one_add(func, f_val, tb_arg)
            {
                Some(f_val)
            } else {
                None
            }
        }
        Op::Project { owner, index } if func.nodes[owner].region == body => {
            let Op::Gamma { pred, branches, .. } = &func.nodes[owner].op else {
                return None;
            };
            if *pred != cmp_node || branches.len() != 2 {
                return None;
            }
            let r0 = unwrap_gamma_branch_arg(
                func,
                owner,
                branches[0],
                *func.regions[branches[0]].results.get(index)?,
            );
            let r1 = unwrap_gamma_branch_arg(
                func,
                owner,
                branches[1],
                *func.regions[branches[1]].results.get(index)?,
            );
            if r0 == tb_arg && match_plus_one_add(func, r1, tb_arg) {
                Some(r1)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn extract_guarded_folded_cmp(
    func: &Function,
    loc: &ThetaLoc,
) -> Option<(IvSpec, Option<EarlyFlagSpec>, bool, NodeId)> {
    let breg = &func.regions[loc.theta_body];
    let cont_root = *breg.results.first()?;
    let Op::Project {
        owner: gamma_id,
        index: proj_idx,
    } = func.nodes.get(cont_root)?.op
    else {
        return None;
    };
    if func.nodes[gamma_id].region != loc.theta_body {
        return None;
    }
    let Op::Gamma {
        pred,
        inputs,
        branches,
        ..
    } = &func.nodes[gamma_id].op
    else {
        return None;
    };
    if branches.len() != 2
        || breg
            .nodes
            .iter()
            .any(|&n| matches!(func.nodes[n].op, Op::Load { .. }))
    {
        return None;
    }
    let (br0, br1) = (&func.regions[branches[0]], &func.regions[branches[1]]);
    let false_res =
        unwrap_gamma_branch_arg(func, gamma_id, branches[0], *br0.results.get(proj_idx)?);
    if const_i64(func, false_res) != Some(0)
        || br0.nodes.iter().any(|&n| {
            matches!(
                func.nodes[n].op,
                Op::Load { .. } | Op::Store { .. } | Op::HostEffect { .. } | Op::Theta { .. }
            )
        })
    {
        return None;
    }
    let cmp_node = *br1.results.get(proj_idx)?;
    if !matches!(
        func.nodes.get(cmp_node)?.op,
        Op::Cmp(CmpKind::Eq | CmpKind::Ne, _, _)
    ) || br1.nodes.iter().any(|&n| {
        matches!(
            func.nodes[n].op,
            Op::Store { .. } | Op::HostEffect { .. } | Op::Theta { .. }
        )
    }) {
        return None;
    }
    for (slot, &res0) in br0.results.iter().enumerate() {
        if slot == proj_idx {
            continue;
        }
        let res1 = *br1.results.get(slot)?;
        let u0 = unwrap_gamma_branch_arg(func, gamma_id, branches[0], res0);
        let u1 = unwrap_gamma_branch_arg(func, gamma_id, branches[1], res1);
        if u0 != u1 || !inputs.contains(&u0) {
            return None;
        }
    }

    let mut tmp = func.clone();
    tmp.regions[loc.theta_body].results[0] = *pred;
    let mut iv = extract_iv_with_outer_bounds(&tmp, loc)?;
    if iv.early_flag.is_some() || iv.iv_stride != 1 || !iv.extra_iv_slots.is_empty() {
        return None;
    }
    let next_i = breg.results[iv.iv_slot + 1];
    if !match_plus_one_add(func, next_i, iv.tb_i) {
        return None;
    }
    iv.init_val = iv.init_val.checked_add(1)?;
    let ef = EarlyFlagSpec {
        gamma_node: gamma_id,
        cont_br: 1,
        early_br: 0,
        flag_slot: None,
        direct_cmp: Some(cmp_node),
    };
    Some((iv, Some(ef), false, next_i))
}

fn resolve_to_outer_or_root(func: &Function, loc: &ThetaLoc, mut nid: NodeId) -> Option<NodeId> {
    if let Some(root) = resolve_to_root(func, loc, nid) {
        return Some(root);
    }
    let breg = &func.regions[loc.theta_body];
    for _ in 0..64 {
        let node = func.nodes.get(nid)?;
        if let Op::RegionArg { region, index } = node.op {
            if region == loc.theta_body && breg.results.get(index + 1).copied() == Some(nid) {
                nid = *loc.theta_inputs.get(index)?;
                continue;
            }
            if let RegionKind::GammaBranch { gamma_node, .. } = func.regions.get(region)?.kind
                && loc.outer_gamma_chain.iter().any(|&(g, _)| g == gamma_node)
                && let Op::Gamma { inputs, .. } = &func.nodes.get(gamma_node)?.op
            {
                nid = *inputs.get(index)?;
                continue;
            }
            return None;
        }
        let in_outer_cont = node.region == func.root_region
            || loc.outer_gamma_chain.iter().any(|&(g, br)| {
                matches!(&func.nodes[g].op, Op::Gamma { branches, .. } if branches.get(br) == Some(&node.region))
            });
        return in_outer_cont.then_some(nid);
    }
    None
}

pub(super) fn extract_iv_with_outer_bounds(func: &Function, loc: &ThetaLoc) -> Option<IvSpec> {
    if let Some(iv) = extract_iv_and_bounds(func, loc) {
        return Some(iv);
    }
    let cont_root = *func.regions[loc.theta_body].results.first()?;
    let mut terms = Vec::new();
    collect_guard_terms(func, cont_root, true, 0, &mut terms);
    let mut patches = Vec::new();
    for nid in terms {
        if let Op::Cmp(ck @ (CmpKind::Ult | CmpKind::Lt | CmpKind::Ule | CmpKind::Le), lhs, rhs) =
            func.nodes[nid].op
            && resolve_to_root(func, loc, rhs).is_none()
            && let Some(outer_b) = resolve_to_outer_or_root(func, loc, rhs)
        {
            patches.push((nid, ck, lhs, rhs, outer_b));
        }
    }
    if patches.is_empty() {
        return None;
    }
    let mut tmp = func.clone();
    let mut dummy_map = Vec::with_capacity(patches.len());
    for (nid, ck, lhs, rhs, outer_b) in patches {
        let dummy = tmp.push_node(tmp.root_region, tmp.nodes[rhs].ty, Op::ConstInt(1i64 << 60));
        tmp.nodes[nid].op = Op::Cmp(ck, lhs, dummy);
        dummy_map.push((dummy, outer_b));
    }
    let mut iv = extract_iv_and_bounds(&tmp, loc)?;
    for b in &mut iv.bound_nodes {
        if let Some(&(_, outer_b)) = dummy_map.iter().find(|&&(d, _)| d == *b) {
            *b = outer_b;
        }
    }
    Some(iv)
}

fn extract_iv_and_folded_cmp(
    func: &Function,
    loc: &ThetaLoc,
) -> Option<(IvSpec, Option<EarlyFlagSpec>, bool, NodeId)> {
    let breg = &func.regions[loc.theta_body];
    if let Some(iv) = extract_iv_with_outer_bounds(func, loc) {
        let step_on_early = match iv.early_flag {
            Some(ef) if ef.direct_cmp.is_none() => {
                let next_i = breg.results[iv.iv_slot + 1];
                if let Op::Project { owner, index } = func.nodes[next_i].op
                    && owner == ef.gamma_node
                    && let Op::Gamma { branches, .. } = &func.nodes[owner].op
                    && let Some(&early_reg) = branches.get(ef.early_br)
                    && let Some(&er) = func.regions[early_reg].results.get(index)
                {
                    unwrap_gamma_branch_arg(func, owner, early_reg, er) != iv.tb_i
                } else {
                    true
                }
            }
            Some(_) => true,
            None => false,
        };
        let tb_i = iv.tb_i;
        return Some((iv, None, step_on_early, tb_i));
    }

    if let Some(res) = extract_guarded_folded_cmp(func, loc) {
        return Some(res);
    }

    let cont_root = *breg.results.first()?;
    let conjuncts = collect_bool_and_conjuncts(func, loc.theta_body, cont_root)?;
    let mut eq_cmps = Vec::new();
    let mut rem = Vec::new();
    for nid in conjuncts {
        if matches!(func.nodes[nid].op, Op::Cmp(CmpKind::Eq | CmpKind::Ne, _, _)) {
            eq_cmps.push(nid);
        } else {
            rem.push(nid);
        }
    }
    if eq_cmps.len() != 1 || rem.is_empty() {
        return None;
    }
    let cmp_node = eq_cmps[0];
    let mut flag_slot = None;
    let mut ops = Vec::new();
    for (slot, &res) in breg.results.iter().skip(1).enumerate() {
        if res != cmp_node {
            continue;
        }
        let tb_arg = breg.arguments[slot];
        if flag_slot.is_some()
            || func.nodes[tb_arg].ty != ElemTy::Bool
            || const_i64(func, loc.theta_inputs[slot]) != Some(1)
            || breg.results.contains(&tb_arg)
        {
            return None;
        }
        for &nid in &breg.nodes {
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            if ops.contains(&tb_arg) {
                return None;
            }
        }
        flag_slot = Some(slot);
    }

    let mut tmp = func.clone();
    if let Some(fs) = flag_slot {
        tmp.regions[loc.theta_body].results[fs + 1] = breg.arguments[fs];
    }
    let mut acc = rem[0];
    for &nxt in &rem[1..] {
        acc = tmp.push_node(loc.theta_body, ElemTy::Bool, Op::BitAnd(acc, nxt));
    }
    tmp.regions[loc.theta_body].results[0] = acc;

    let mut conditional_slots = Vec::new();
    let mut step_rewrites = Vec::new();
    for slot in 0..loc.theta_inputs.len() {
        let res_node = breg.results[slot + 1];
        let tb_arg = breg.arguments[slot];
        if let Some(step_add) =
            extract_conditional_iv_step(func, loc.theta_body, res_node, tb_arg, cmp_node)
        {
            tmp.regions[loc.theta_body].results[slot + 1] = step_add;
            conditional_slots.push(slot);
            step_rewrites.push((res_node, step_add));
        }
    }
    for (old_n, new_n) in step_rewrites {
        for &nid in &rem {
            if let Op::Cmp(ck, l, r) = tmp.nodes[nid].op {
                let nl = if l == old_n { new_n } else { l };
                let nr = if r == old_n { new_n } else { r };
                if nl != l || nr != r {
                    tmp.nodes[nid].op = Op::Cmp(ck, nl, nr);
                }
            }
        }
    }
    simplify_guarded_step_cmps(func, loc, &mut tmp, &rem);

    let iv = extract_iv_with_outer_bounds(&tmp, loc)?;
    if iv.early_flag.is_some() {
        return None;
    }
    let step_on_early = !conditional_slots.contains(&iv.iv_slot);
    let tb_i = iv.tb_i;
    let ef = EarlyFlagSpec {
        gamma_node: cmp_node,
        cont_br: 1,
        early_br: 0,
        flag_slot,
        direct_cmp: Some(cmp_node),
    };
    Some((iv, Some(ef), step_on_early, tb_i))
}

fn is_dead_mutated_slot(func: &Function, loc: &ThetaLoc, slot: usize) -> bool {
    let parent_reg = func.nodes[loc.theta_node].region;
    if func.regions[parent_reg].nodes.iter().any(|&nid| {
        matches!(
            func.nodes[nid].op,
            Op::Project { owner, index } if owner == loc.theta_node && index == slot
        )
    }) {
        return false;
    }
    let breg = &func.regions[loc.theta_body];
    let tb_arg = breg.arguments[slot];
    let mut tainted = BTreeSet::from([tb_arg]);
    let mut ops = Vec::new();
    loop {
        let prev_len = tainted.len();
        for &nid in &breg.nodes {
            if tainted.contains(&nid) {
                continue;
            }
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            if !ops.iter().any(|op| tainted.contains(op)) {
                continue;
            }
            if matches!(
                func.nodes[nid].op,
                Op::Load { .. }
                    | Op::Store { .. }
                    | Op::HostEffect { .. }
                    | Op::SafetyAssert { .. }
                    | Op::BoundsCheck { .. }
                    | Op::Alloc { .. }
                    | Op::Free { .. }
                    | Op::CheckGen { .. }
                    | Op::Init { .. }
                    | Op::Gamma { .. }
                    | Op::Theta { .. }
            ) {
                return false;
            }
            tainted.insert(nid);
        }
        if tainted.len() == prev_len {
            break;
        }
    }
    !breg
        .results
        .iter()
        .enumerate()
        .any(|(idx, r)| idx != slot + 1 && tainted.contains(r))
}

fn extract_early_exit_on_eq(
    func: &Function,
    loc: &ThetaLoc,
    inv: &BodyInventory,
    iv: &IvSpec,
    ef: EarlyFlagSpec,
    loads: (NodeId, NodeId),
    bufs: (u8, u8),
) -> Option<(bool, TwoBufByteTransform, TwoBufByteTransform)> {
    if let Some(cmp_node) = ef.direct_cmp {
        let (ck, xa, xb) = match_byte_cmp_xform(func, loc, inv, iv, cmp_node, loads, bufs)?;
        Some((ck == CmpKind::Ne, xa, xb))
    } else {
        let Op::Gamma { pred, .. } = &func.nodes.get(ef.gamma_node)?.op else {
            return None;
        };
        let (ck, xa, xb) = match_byte_cmp_xform(func, loc, inv, iv, *pred, loads, bufs)?;
        Some(((ck == CmpKind::Eq) == (ef.early_br == 1), xa, xb))
    }
}

fn is_sentinel_eq(
    func: &Function,
    loc: &ThetaLoc,
    nid: NodeId,
    tb_acc: NodeId,
    init_root: NodeId,
) -> bool {
    let Op::Cmp(CmpKind::Eq, l, r) = func.nodes[nid].op else {
        return false;
    };
    let other = if l == tb_acc {
        r
    } else if r == tb_acc {
        l
    } else {
        return false;
    };
    if other == init_root || resolve_to_root(func, loc, other) == Some(init_root) {
        return true;
    }
    match (const_eval_i64(func, other), const_eval_i64(func, init_root)) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

fn sentinel_unreachable_by_iv(
    func: &Function,
    loc: &ThetaLoc,
    iv: &IvSpec,
    init_root: NodeId,
) -> bool {
    let mut leaves = Vec::new();
    for &b in &iv.bound_nodes {
        collect_min_bound_leaves(func, b, &mut leaves);
    }
    if leaves
        .iter()
        .any(|&lb| same_root_or_const(func, loc, lb, init_root, false))
    {
        return true;
    }
    if let Some(init_c) = const_eval_i64(func, init_root) {
        if init_c < iv.init_val {
            return true;
        }
        if leaves
            .iter()
            .filter_map(|&lb| const_eval_i64(func, lb))
            .any(|lc| lc <= init_c)
        {
            return true;
        }
    }
    false
}

fn validate_acc_slot(
    func: &Function,
    loc: &ThetaLoc,
    inv: &BodyInventory,
    iv: &IvSpec,
    acc_slot: usize,
    loads: (NodeId, NodeId),
    bufs: (u8, u8),
    early_has_cmp: bool,
) -> Option<(bool, NodeId, TwoBufByteTransform, TwoBufByteTransform)> {
    let breg = &func.regions[loc.theta_body];
    let tb_acc = breg.arguments[acc_slot];
    let next_acc = breg.results[acc_slot + 1];
    let (cond, t_val, f_val) = match func.nodes[next_acc].op {
        Op::Select { cond, t_val, f_val } if inv.inner_gammas.is_empty() => (cond, t_val, f_val),
        Op::Project { owner, index } if inv.inner_gammas.contains(&owner) => {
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

    let update_on_true = if unwrap_cast_only(func, t_val) == iv.tb_i && f_val == tb_acc {
        true
    } else if unwrap_cast_only(func, f_val) == iv.tb_i && t_val == tb_acc {
        false
    } else {
        return None;
    };

    let init_root = resolve_to_root(func, loc, loc.theta_inputs[acc_slot])?;

    if let Some((ck, xa, xb)) = match_byte_cmp_xform(func, loc, inv, iv, cond, loads, bufs) {
        if !early_has_cmp {
            return None;
        }
        let exit_on_eq = (ck == CmpKind::Eq) == update_on_true;
        return Some((exit_on_eq, init_root, xa, xb));
    }

    if update_on_true
        && let Op::BitAnd(c1, c2) = func.nodes[cond].op
        && let Some((byte_c, sent_c)) = if is_sentinel_eq(func, loc, c1, tb_acc, init_root) {
            Some((c2, c1))
        } else if is_sentinel_eq(func, loc, c2, tb_acc, init_root) {
            Some((c1, c2))
        } else {
            None
        }
    {
        let _ = sent_c;
        if !sentinel_unreachable_by_iv(func, loc, iv, init_root) {
            return None;
        }
        let (ck, xa, xb) = match_byte_cmp_xform(func, loc, inv, iv, byte_c, loads, bufs)?;
        let exit_on_eq = ck == CmpKind::Eq;
        return Some((exit_on_eq, init_root, xa, xb));
    }

    None
}

pub(super) fn is_theta_proj_live_to_root(
    func: &Function,
    loc: &ThetaLoc,
    proj_nid: NodeId,
) -> bool {
    let parent_reg = func.nodes[loc.theta_node].region;
    let mut frontier = vec![proj_nid];
    let mut cur_reg = parent_reg;
    let mut ops = Vec::new();
    let used_in_reg_nodes = |reg_id: RegionId, ids: &[NodeId], ops: &mut Vec<NodeId>| {
        for &nid in &func.regions[reg_id].nodes {
            ops.clear();
            func.nodes[nid].op.operands(ops);
            if ops.iter().any(|op_id| ids.contains(op_id)) {
                return true;
            }
        }
        false
    };
    for &(gamma_id, _) in loc.outer_gamma_chain.iter().rev() {
        if used_in_reg_nodes(cur_reg, &frontier, &mut ops) {
            return true;
        }
        let next_reg = func.nodes[gamma_id].region;
        let mut next_frontier = Vec::new();
        for (pos, &res_id) in func.regions[cur_reg].results.iter().enumerate() {
            if frontier.contains(&res_id) {
                for &nid in &func.regions[next_reg].nodes {
                    if let Op::Project { owner, index } = func.nodes[nid].op
                        && owner == gamma_id
                        && index == pos
                    {
                        next_frontier.push(nid);
                    }
                }
            }
        }
        if next_frontier.is_empty() {
            return false;
        }
        frontier = next_frontier;
        cur_reg = next_reg;
    }
    used_in_reg_nodes(cur_reg, &frontier, &mut ops)
        || frontier
            .iter()
            .any(|id| func.regions[cur_reg].results.contains(id))
}

fn validate_used_theta_slots(
    func: &Function,
    loc: &ThetaLoc,
    iv_slot: usize,
    acc_slot: Option<usize>,
    flag_slot: Option<usize>,
    early_has_cmp: bool,
) -> bool {
    let parent_reg = func.nodes[loc.theta_node].region;
    for &nid in &func.regions[parent_reg].nodes {
        if let Op::Project { owner, index } = func.nodes[nid].op
            && owner == loc.theta_node
            && !func.nodes[nid].ty.is_mem_token()
            && is_theta_proj_live_to_root(func, loc, nid)
        {
            if index == iv_slot && !early_has_cmp {
                return false;
            }
            if index != iv_slot && Some(index) != acc_slot && Some(index) != flag_slot {
                return false;
            }
        }
    }
    true
}

fn extract_load_offset(
    func: &Function,
    loc: &ThetaLoc,
    raw_idx: NodeId,
    tb_i: NodeId,
    oracle: Option<&dyn BoundsOracle>,
) -> Option<Option<NodeId>> {
    let idx = unwrap_load_arg(func, loc.theta_body, raw_idx);
    if idx == tb_i {
        return Some(None);
    }
    let Op::Add(a, b) = func.nodes[idx].op else {
        return None;
    };
    let au = unwrap_load_arg(func, loc.theta_body, a);
    let bu = unwrap_load_arg(func, loc.theta_body, b);
    let raw_off = if au == tb_i {
        b
    } else if bu == tb_i {
        a
    } else {
        return None;
    };
    let off_inner = unwrap_load_arg(func, loc.theta_body, raw_off);
    let off_root = resolve_to_root(func, loc, off_inner)?;
    if let Some(c) = const_eval_i64(func, off_root) {
        if c == 0 {
            return Some(None);
        }
        if c < 0 || c > i64::from(i32::MAX) {
            return None;
        }
    } else {
        let non_neg = matches!(func.nodes[off_root].ty, ElemTy::U64 | ElemTy::U32)
            || oracle
                .and_then(|o| o.node_domain(off_root))
                .is_some_and(|d| !d.is_empty() && d.lo >= 0);
        if !non_neg {
            return None;
        }
    }
    Some(Some(off_root))
}

fn is_buf_len_node(func: &Function, nid: NodeId, buf_id: u8, known_len: Option<usize>) -> bool {
    let u = unwrap_cast_only(func, nid);
    if matches!(func.nodes[u].op, Op::SliceLen(b) if b == buf_id) {
        return true;
    }
    if let Some(klen) = known_len
        && let Some(c) = const_eval_i64(func, u)
        && c >= 0
        && usize::try_from(c).is_ok_and(|cu| cu <= klen)
    {
        return true;
    }
    false
}

pub(super) fn same_root_or_const(
    func: &Function,
    loc: &ThetaLoc,
    a: NodeId,
    b: NodeId,
    strip_bounds: bool,
) -> bool {
    let unwrap = |n| {
        if strip_bounds {
            unwrap_idx_and_cast(func, n)
        } else {
            unwrap_cast_only(func, n)
        }
    };
    let au = unwrap(a);
    let bu = unwrap(b);
    if au == bu {
        return true;
    }
    match (
        resolve_to_root(func, loc, au),
        resolve_to_root(func, loc, bu),
    ) {
        (Some(ra), Some(rb)) if ra == rb => true,
        _ => matches!(
            (const_eval_i64(func, au), const_eval_i64(func, bu)),
            (Some(x), Some(y)) if x == y
        ),
    }
}

fn collect_guard_terms(
    func: &Function,
    nid: NodeId,
    want_and: bool,
    depth: u8,
    out: &mut Vec<NodeId>,
) {
    if depth >= 16 {
        return;
    }
    match func.nodes[nid].op {
        Op::BitAnd(a, b) if want_and && func.nodes[nid].ty == ElemTy::Bool => {
            collect_guard_terms(func, a, want_and, depth + 1, out);
            collect_guard_terms(func, b, want_and, depth + 1, out);
        }
        Op::BitOr(a, b) if !want_and && func.nodes[nid].ty == ElemTy::Bool => {
            collect_guard_terms(func, a, want_and, depth + 1, out);
            collect_guard_terms(func, b, want_and, depth + 1, out);
        }
        _ => out.push(nid),
    }
}

fn outer_guards_prove_off_le_len(
    func: &Function,
    loc: &ThetaLoc,
    off_root: NodeId,
    buf_id: u8,
    known_len: Option<usize>,
) -> bool {
    let mut terms = Vec::new();
    for &(gamma_id, cont_br) in &loc.outer_gamma_chain {
        let Op::Gamma { pred, .. } = func.nodes[gamma_id].op else {
            continue;
        };
        terms.clear();
        collect_guard_terms(func, pred, cont_br == 1, 0, &mut terms);
        for &term in &terms {
            let Op::Cmp(ck, l, r) = func.nodes[term].op else {
                continue;
            };
            let is_le = if cont_br == 1 {
                matches!(ck, CmpKind::Ule | CmpKind::Ult | CmpKind::Le | CmpKind::Lt)
            } else {
                matches!(ck, CmpKind::Ugt | CmpKind::Uge | CmpKind::Gt | CmpKind::Ge)
            };
            let is_ge = if cont_br == 1 {
                matches!(ck, CmpKind::Uge | CmpKind::Ugt | CmpKind::Ge | CmpKind::Gt)
            } else {
                matches!(ck, CmpKind::Ult | CmpKind::Ule | CmpKind::Lt | CmpKind::Le)
            };
            if is_le
                && same_root_or_const(func, loc, l, off_root, false)
                && is_buf_len_node(func, r, buf_id, known_len)
            {
                return true;
            }
            if is_ge
                && is_buf_len_node(func, l, buf_id, known_len)
                && same_root_or_const(func, loc, r, off_root, false)
            {
                return true;
            }
        }
    }
    false
}

fn outer_guards_prove_lim_le_sub(
    func: &Function,
    loc: &ThetaLoc,
    lim: NodeId,
    off_root: NodeId,
    buf_id: u8,
    known_len: Option<usize>,
) -> bool {
    let mut terms = Vec::new();
    for &(gamma_id, cont_br) in &loc.outer_gamma_chain {
        let Op::Gamma { pred, .. } = func.nodes[gamma_id].op else {
            continue;
        };
        if cont_br != 1 {
            continue;
        }
        terms.clear();
        collect_guard_terms(func, pred, true, 0, &mut terms);
        for &term in &terms {
            let Op::Cmp(ck, l, r) = func.nodes[term].op else {
                continue;
            };
            let (lhs, rhs) = match ck {
                CmpKind::Ule | CmpKind::Ult | CmpKind::Le | CmpKind::Lt => (l, r),
                CmpKind::Uge | CmpKind::Ugt | CmpKind::Ge | CmpKind::Gt => (r, l),
                _ => continue,
            };
            if same_root_or_const(func, loc, lhs, lim, false)
                && let Op::Sub(len_n, sub_off) = func.nodes[unwrap_cast_only(func, rhs)].op
                && is_buf_len_node(func, len_n, buf_id, known_len)
                && same_root_or_const(func, loc, sub_off, off_root, false)
            {
                return true;
            }
        }
    }
    false
}

fn certify_offset_bound(
    func: &Function,
    oracle: Option<&dyn BoundsOracle>,
    loc: &ThetaLoc,
    iv: &IvSpec,
    buf_id: u8,
    off_root: NodeId,
) -> bool {
    let Some(decl) = func.bufs.get(usize::from(buf_id)) else {
        return false;
    };
    let known_len = decl.known_len();
    let off_le_len = known_len.is_some_and(|kl| {
        const_eval_i64(func, off_root).is_some_and(|c| c >= 0 && (c as usize) <= kl)
            || oracle
                .and_then(|o| o.node_domain(off_root))
                .is_some_and(|d| !d.is_empty() && d.lo >= 0 && d.hi <= kl as i128)
    }) || outer_guards_prove_off_le_len(func, loc, off_root, buf_id, known_len)
        || oracle.is_some_and(|o| {
            func.nodes.iter().any(|n| {
                matches!(n.op, Op::SliceLen(b) if b == buf_id) && o.any_entry_dbm_le(off_root, n.id)
            })
        });

    let mut leaves = Vec::new();
    for &b in &iv.bound_nodes {
        collect_min_bound_leaves(func, b, &mut leaves);
    }

    for &lb in &leaves {
        if let Some(kl) = known_len
            && let (Some(oc), Some(lc)) = (const_eval_i64(func, off_root), const_eval_i64(func, lb))
            && oc >= 0
            && lc >= 0
            && oc
                .checked_add(lc)
                .is_some_and(|sum| usize::try_from(sum).is_ok_and(|u| u <= kl))
        {
            return true;
        }
        if !off_le_len {
            continue;
        }
        if let Op::Sub(len_n, sub_off) = func.nodes[unwrap_cast_only(func, lb)].op
            && (is_buf_len_node(func, len_n, buf_id, known_len)
                || unwrap_len_buf_node(func, len_n)
                    .is_some_and(|other| outer_guards_prove_len_eq(func, loc, other, buf_id)))
            && same_root_or_const(func, loc, sub_off, off_root, false)
        {
            return true;
        }
        if outer_guards_prove_lim_le_sub(func, loc, lb, off_root, buf_id, known_len) {
            return true;
        }
    }
    false
}

fn unwrap_len_buf_node(func: &Function, nid: NodeId) -> Option<u8> {
    match func.nodes.get(unwrap_cast_only(func, nid))?.op {
        Op::SliceLen(b) => Some(b),
        _ => None,
    }
}

fn certify_two_load_bounds(
    func: &Function,
    oracle: Option<&dyn BoundsOracle>,
    loc: &ThetaLoc,
    iv: &IvSpec,
    load_a: (u8, Option<NodeId>),
    load_b: (u8, Option<NodeId>),
) -> bool {
    for (buf, off) in [load_a, load_b] {
        let ok = match off {
            None => {
                certify_bounds_with_dbm(func, oracle, iv.tb_i, &iv.bound_nodes, &[buf], 1)
                    || outer_guards_prove_buf_bound(func, loc, &iv.bound_nodes, buf)
            }
            Some(off_root) => certify_offset_bound(func, oracle, loc, iv, buf, off_root),
        };
        if !ok {
            return false;
        }
    }
    true
}
