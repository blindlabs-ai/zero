//! RVSDG `Op::Theta` decomposition into loop-free prefix, k-step body, and epilogue
//! encoded via `rvsdg_bv::encode_function_bv_bounded_with_partition`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId, ValueDomain};
use crate::tv::rvsdg_bv::{
    EncodedFunctionBv, SharedBvInputs, encode_function_bv_bounded_with_partition,
};
use crate::tv::smt2::{
    SmtBuilder, TvError, bv_u64, bvadd, bvne, bvsle, bvule, bvult, smt_and, smt_ite, smt_not,
    smt_or,
};

use super::step_ir_clone::{clone_body_step, clone_epilogue, clone_prefix_enter, clone_zero_trip};

/// Describes the unique `Op::Theta` in `Function` (bare or guarded by a 2-arm `Gamma`).
#[derive(Clone, Debug)]
pub(crate) struct IrThetaPlan {
    pub theta_nid: NodeId,
    pub guard_gamma: Option<IrGammaGuard>,
    /// Indices into `theta.inputs` whose `ElemTy` is non-`MemToken`.
    pub scalar_slots: Vec<usize>,
    /// `ElemTy` for each `theta.inputs` slot.
    pub slot_tys: Vec<ElemTy>,
    /// `true` iff `body.results[slot + 1] == body.arguments[slot]`.
    pub invariant_slots: Vec<bool>,
}

#[derive(Clone, Debug)]
pub(crate) struct IrGammaGuard {
    pub gamma_nid: NodeId,
    pub pred: NodeId,
    pub inputs: Vec<NodeId>,
    pub branches: Vec<RegionId>,
    pub loop_br_idx: usize,
}

/// Loop-free `Function` views extracted from `ir` around the single `Op::Theta`.
pub(crate) struct IrLoopSlices {
    pub plan: IrThetaPlan,
    pub zero_trip_fn: Option<Function>,
    pub prefix_enter_fn: Function,
    pub body_step_fn: Function,
    pub epilogue_fn: Function,
}

/// Result of encoding `k >= 1` sequential steps of `Theta.body`.
pub(crate) struct IrKStepOut {
    pub step_conts: Vec<String>,
    pub next_slots: Vec<String>,
    pub next_mems: Vec<String>,
    pub bound_preconds: Vec<String>,
}

/// Locates the unique `Op::Theta` in `ir` (directly in root or inside a 2-branch `Gamma`).
pub(crate) fn find_ir_theta_plan(ir: &Function) -> Result<IrThetaPlan, TvError> {
    if ir
        .nodes
        .iter()
        .any(|n| matches!(n.op, Op::HostEffect { .. }))
    {
        return Err(TvError::UnsupportedIr(
            "HostEffect in inductive Theta function".to_owned(),
        ));
    }
    let theta_nids: Vec<NodeId> = ir
        .nodes
        .iter()
        .filter(|n| matches!(n.op, Op::Theta { .. }))
        .map(|n| n.id)
        .collect();
    if theta_nids.len() != 1 {
        return Err(TvError::UnsupportedIr(format!(
            "expected exactly 1 Op::Theta for inductive lockstep, found {}",
            theta_nids.len()
        )));
    }
    let theta_nid = theta_nids[0];
    let theta_node = &ir.nodes[theta_nid];
    let Op::Theta { inputs, body, .. } = &theta_node.op else {
        unreachable!();
    };

    let guard_gamma = if theta_node.region == ir.root_region {
        None
    } else {
        let root_gamma = ir.regions[ir.root_region]
            .nodes
            .iter()
            .copied()
            .find(|&nid| {
                if let Op::Gamma { branches, .. } = &ir.nodes[nid].op {
                    branches.len() == 2 && branches.contains(&theta_node.region)
                } else {
                    false
                }
            });
        let Some(gamma_nid) = root_gamma else {
            return Err(TvError::UnsupportedIr(
                "Op::Theta is neither in root_region nor direct 2-arm Gamma branch".to_owned(),
            ));
        };
        let Op::Gamma {
            pred,
            inputs: g_in,
            branches,
            ..
        } = &ir.nodes[gamma_nid].op
        else {
            unreachable!();
        };
        let loop_br_idx = usize::from(branches[1] == theta_node.region);
        Some(IrGammaGuard {
            gamma_nid,
            pred: *pred,
            inputs: g_in.clone(),
            branches: branches.clone(),
            loop_br_idx,
        })
    };

    let slot_tys: Vec<ElemTy> = inputs.iter().map(|&id| ir.nodes[id].ty).collect();
    let scalar_slots: Vec<usize> = slot_tys
        .iter()
        .enumerate()
        .filter(|(_, ty)| !ty.is_mem_token())
        .map(|(i, _)| i)
        .collect();
    let breg = &ir.regions[*body];
    let invariant_slots: Vec<bool> = (0..inputs.len())
        .map(|s| breg.results.get(s + 1) == breg.arguments.get(s))
        .collect();

    Ok(IrThetaPlan {
        theta_nid,
        guard_gamma,
        scalar_slots,
        slot_tys,
        invariant_slots,
    })
}

/// Decomposes `ir` around its single `Op::Theta` into loop-free `Function` views.
pub(crate) fn build_ir_segments(ir: &Function) -> Result<IrLoopSlices, TvError> {
    let plan = find_ir_theta_plan(ir)?;
    let zero_trip_fn = plan
        .guard_gamma
        .as_ref()
        .map(|_| clone_zero_trip(ir, &plan));
    let prefix_enter_fn = clone_prefix_enter(ir, &plan);
    let body_step_fn = clone_body_step(ir, &plan);
    let epilogue_fn = clone_epilogue(ir, &plan);
    Ok(IrLoopSlices {
        plan,
        zero_trip_fn,
        prefix_enter_fn,
        body_step_fn,
        epilogue_fn,
    })
}

/// Encodes `prefix_enter_fn`, returning `(enter_cond, init_scalar_slots, init_mems, bounds, enter_limit)`.
pub(crate) fn encode_ir_prefix(
    builder: &mut SmtBuilder,
    slices: &IrLoopSlices,
    inputs: &SharedBvInputs,
    tag: &str,
) -> Result<
    (
        String,
        Vec<String>,
        Vec<String>,
        Vec<String>,
        Option<String>,
    ),
    TvError,
> {
    let (out, _slots, bounds, _) = encode_function_bv_bounded_with_partition(
        builder,
        &slices.prefix_enter_fn,
        tag,
        inputs,
        1,
    )?;
    let enter_cond = if let Some(guard) = &slices.plan.guard_gamma {
        let pred_bv = &out.returns[0];
        let cond_expr = if guard.loop_br_idx == 1 {
            smt_not(&bvsle(pred_bv, &bv_u64(0, 64)))
        } else {
            bvsle(pred_bv, &bv_u64(0, 64))
        };
        builder.define_bool(&format!("{tag}_enter"), &cond_expr)
    } else {
        "true".to_owned()
    };
    let scalar_slots: Vec<String> = slices
        .plan
        .scalar_slots
        .iter()
        .map(|&s| out.returns[s + 1].clone())
        .collect();
    let enter_limit = out.returns.get(1 + slices.plan.slot_tys.len()).cloned();
    Ok((
        enter_cond,
        scalar_slots,
        out.final_mems,
        bounds,
        enter_limit,
    ))
}

/// Encodes `zero_trip_fn` (for `!enter_cond`).
pub(crate) fn encode_ir_zero_trip(
    builder: &mut SmtBuilder,
    slices: &IrLoopSlices,
    inputs: &SharedBvInputs,
    tag: &str,
) -> Result<Option<EncodedFunctionBv>, TvError> {
    let Some(zt) = &slices.zero_trip_fn else {
        return Ok(None);
    };
    let (out, _, _, _) = encode_function_bv_bounded_with_partition(builder, zt, tag, inputs, 1)?;
    Ok(Some(out))
}

pub(crate) fn extract_u64_add_const(
    nodes: &[crate::ir::Node],
    mut nid: NodeId,
    arg_id: NodeId,
) -> Option<u64> {
    for _ in 0..8 {
        if let Op::Cast { val, to, .. } = nodes[nid].op
            && matches!(to, ElemTy::U64 | ElemTy::I64)
            && matches!(nodes[val].ty, ElemTy::U64 | ElemTy::I64)
        {
            nid = val;
        } else {
            break;
        }
    }
    if !matches!(nodes[nid].ty, ElemTy::U64 | ElemTy::I64) {
        return None;
    }
    if let Op::Add(l, r) = nodes[nid].op {
        if l == arg_id
            && let Op::ConstInt(c) = nodes[r].op
            && c > 0
        {
            return Some(c as u64);
        }
        if r == arg_id
            && let Op::ConstInt(c) = nodes[l].op
            && c > 0
        {
            return Some(c as u64);
        }
    }
    None
}

fn collect_conjuncts(nodes: &[crate::ir::Node], nid: NodeId, out: &mut Vec<NodeId>) {
    let mut stack = vec![nid];
    let mut seen = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        match nodes[cur].op {
            Op::BitAnd(a, b) if nodes[a].ty == ElemTy::Bool && nodes[b].ty == ElemTy::Bool => {
                stack.push(a);
                stack.push(b);
            }
            Op::Cmp(CmpKind::Ne, a, b)
                if nodes[a].ty == ElemTy::Bool && matches!(nodes[b].op, Op::ConstInt(0)) =>
            {
                stack.push(a);
            }
            Op::Cmp(CmpKind::Ne, a, b)
                if nodes[b].ty == ElemTy::Bool && matches!(nodes[a].op, Op::ConstInt(0)) =>
            {
                stack.push(b);
            }
            _ => out.push(cur),
        }
    }
}

fn cmp_complement(k: CmpKind) -> CmpKind {
    match k {
        CmpKind::Eq => CmpKind::Ne,
        CmpKind::Ne => CmpKind::Eq,
        CmpKind::Lt => CmpKind::Ge,
        CmpKind::Le => CmpKind::Gt,
        CmpKind::Gt => CmpKind::Le,
        CmpKind::Ge => CmpKind::Lt,
        CmpKind::Ult => CmpKind::Uge,
        CmpKind::Ule => CmpKind::Ugt,
        CmpKind::Ugt => CmpKind::Ule,
        CmpKind::Uge => CmpKind::Ult,
    }
}

fn cont_implies_cond(
    nodes: &[crate::ir::Node],
    conjuncts: &[NodeId],
    cond: NodeId,
    want_true: bool,
) -> bool {
    if want_true && conjuncts.contains(&cond) {
        return true;
    }
    if !want_true
        && conjuncts
            .iter()
            .any(|&c| matches!(nodes[c].op, Op::BitNot(i) if i == cond))
    {
        return true;
    }
    if want_true && let Op::BitNot(inner) = nodes[cond].op {
        return cont_implies_cond(nodes, conjuncts, inner, false);
    }
    if let Op::Cmp(k1, a, b) = nodes[cond].op {
        let target = if want_true { k1 } else { cmp_complement(k1) };
        for &c in conjuncts {
            if let Op::Cmp(k2, x, y) = nodes[c].op {
                if k2 == target && x == a && y == b {
                    return true;
                }
                if matches!(target, CmpKind::Eq | CmpKind::Ne) && k2 == target && x == b && y == a {
                    return true;
                }
            }
        }
    }
    false
}

/// Returns `Some(delta)` iff whenever `Theta` continues (`cont_nid != 0`),
/// slot `orig_slot` provably advances by constant `delta` (`arg_id + delta`).
fn linear_step_under_cont(body_fn: &Function, orig_slot: usize) -> Option<u64> {
    let breg = &body_fn.regions[body_fn.root_region];
    let arg_id = *breg.arguments.get(orig_slot)?;
    let res_id = *breg.results.get(orig_slot + 1)?;
    if !matches!(body_fn.nodes[arg_id].ty, ElemTy::U64 | ElemTy::I64) {
        return None;
    }
    let nodes = &body_fn.nodes;
    if let Some(c) = extract_u64_add_const(nodes, res_id, arg_id) {
        return Some(c);
    }
    if let Op::Select { cond, t_val, f_val } = nodes[res_id].op {
        let mut conjuncts = Vec::new();
        collect_conjuncts(nodes, breg.results[0], &mut conjuncts);
        if cont_implies_cond(nodes, &conjuncts, cond, true)
            && let Some(c) = extract_u64_add_const(nodes, t_val, arg_id)
        {
            return Some(c);
        }
        if cont_implies_cond(nodes, &conjuncts, cond, false)
            && let Some(c) = extract_u64_add_const(nodes, f_val, arg_id)
        {
            return Some(c);
        }
    }
    None
}

struct HoistedUltBound {
    slot_pos: usize,
    delta: u64,
    lim_smt: String,
    p_fit: String,
}

fn invariant_lim_to_smt(
    slices: &IrLoopSlices,
    base_inputs: &SharedBvInputs,
    sym_slots: &[String],
    mut nid: NodeId,
) -> Option<String> {
    let body_fn = &slices.body_step_fn;
    for _ in 0..8 {
        let Op::Cast { val, to, .. } = body_fn.nodes[nid].op else {
            break;
        };
        if !matches!(to, ElemTy::U64 | ElemTy::I64)
            || !matches!(body_fn.nodes[val].ty, ElemTy::U64 | ElemTy::I64)
        {
            return None;
        }
        nid = val;
    }
    if !matches!(body_fn.nodes[nid].ty, ElemTy::U64 | ElemTy::I64) {
        return None;
    }
    match &body_fn.nodes[nid].op {
        Op::SliceLen(b) => base_inputs.buf_lens.get(usize::from(*b)).cloned(),
        Op::ConstInt(c) => Some(bv_u64(*c as u64, 64)),
        Op::RegionArg { region, index } if *region == body_fn.root_region => {
            let n_theta = slices.plan.slot_tys.len();
            if *index >= n_theta {
                return base_inputs.scalar_args.get(*index - n_theta).cloned();
            }
            slices
                .plan
                .scalar_slots
                .iter()
                .position(|&s| s == *index && slices.plan.invariant_slots[s])
                .map(|pos| sym_slots[pos].clone())
        }
        _ => None,
    }
}

fn prepare_hoisted_step_fn(
    builder: &mut SmtBuilder,
    slices: &IrLoopSlices,
    base_inputs: &SharedBvInputs,
    sym_slots: &[String],
    lin_deltas: &[Option<u64>],
    k: usize,
    tag: &str,
) -> Option<(Function, Vec<HoistedUltBound>)> {
    if k <= 1 {
        return None;
    }
    let body = &slices.body_step_fn;
    let nodes = &body.nodes;
    let breg = &body.regions[body.root_region];
    let cont_nid = breg.results[0];
    if nodes[cont_nid].ty != ElemTy::Bool || body.return_tys.first().copied() != Some(ElemTy::Bool)
    {
        return None;
    }
    let mut conjuncts = Vec::new();
    collect_conjuncts(nodes, cont_nid, &mut conjuncts);
    if conjuncts.is_empty() {
        return None;
    }

    let mut kept = Vec::new();
    let mut hoisted = Vec::new();
    for (c_idx, &c) in conjuncts.iter().enumerate() {
        let mut matched = None;
        if let Op::Cmp(CmpKind::Ult, lhs, rhs) = nodes[c].op
            && matches!(nodes[lhs].ty, ElemTy::U64 | ElemTy::I64)
            && matches!(nodes[rhs].ty, ElemTy::U64 | ElemTy::I64)
        {
            let others: Vec<NodeId> = conjuncts
                .iter()
                .enumerate()
                .filter_map(|(j, &n)| (j != c_idx).then_some(n))
                .collect();
            let eff_lhs = if let Op::Select { cond, t_val, f_val } = nodes[lhs].op {
                if cont_implies_cond(nodes, &others, cond, true) {
                    t_val
                } else if cont_implies_cond(nodes, &others, cond, false) {
                    f_val
                } else {
                    lhs
                }
            } else {
                lhs
            };
            if let Some(lim_smt) = invariant_lim_to_smt(slices, base_inputs, sym_slots, rhs) {
                for (slot_pos, &orig_slot) in slices.plan.scalar_slots.iter().enumerate() {
                    if let Some(delta) = lin_deltas[slot_pos]
                        && (k as u64).checked_mul(delta).is_some()
                        && extract_u64_add_const(nodes, eff_lhs, breg.arguments[orig_slot])
                            == Some(delta)
                    {
                        matched = Some((slot_pos, delta, lim_smt));
                        break;
                    }
                }
            }
        }
        if let Some((slot_pos, delta, lim_smt)) = matched {
            let k_delta = (k as u64) * delta;
            let end_bv = bvadd(&sym_slots[slot_pos], &bv_u64(k_delta, 64));
            let p_fit = builder.define_bool(
                &format!("{tag}_pfit_{}", hoisted.len()),
                &smt_and(&[
                    bvult(&sym_slots[slot_pos], &end_bv),
                    bvule(&end_bv, &lim_smt),
                ]),
            );
            hoisted.push(HoistedUltBound {
                slot_pos,
                delta,
                lim_smt,
                p_fit,
            });
        } else {
            kept.push(c);
        }
    }
    if hoisted.is_empty() {
        return None;
    }

    let mut step_fn = body.clone();
    let root = step_fn.root_region;
    let new_cont = if let Some(&first) = kept.first() {
        let mut acc = first;
        for &c in &kept[1..] {
            acc = step_fn.push_node(root, ElemTy::Bool, Op::BitAnd(acc, c));
        }
        acc
    } else {
        step_fn.push_node(root, ElemTy::Bool, Op::ConstInt(1))
    };
    let mut new_results = step_fn.regions[root].results.clone();
    new_results[0] = new_cont;
    step_fn.set_results(root, new_results.clone());

    let mut reach = BTreeSet::new();
    let mut work: Vec<NodeId> = new_results;
    for &nid in &step_fn.regions[root].nodes {
        if matches!(
            step_fn.nodes[nid].op,
            Op::Load { .. }
                | Op::Store { .. }
                | Op::Div(..)
                | Op::Rem(..)
                | Op::HostEffect { .. }
                | Op::Theta { .. }
                | Op::Gamma { .. }
        ) {
            work.push(nid);
        }
    }
    while let Some(cur) = work.pop() {
        if !reach.insert(cur) {
            continue;
        }
        let mut ops = Vec::new();
        step_fn.nodes[cur].op.operands(&mut ops);
        work.extend(ops);
    }
    step_fn.regions[root]
        .nodes
        .retain(|nid| reach.contains(nid));
    Some((step_fn, hoisted))
}

/// Encodes `k >= 1` sequential iterations of `body_step_fn` from `(sym_slots, sym_mems)`.
pub(crate) fn encode_ir_k_steps(
    builder: &mut SmtBuilder,
    slices: &IrLoopSlices,
    base_inputs: &SharedBvInputs,
    sym_slots: &[String],
    sym_mems: &[String],
    k: usize,
    tag: &str,
) -> Result<IrKStepOut, TvError> {
    let cont_nid = slices.body_step_fn.regions[slices.body_step_fn.root_region].results[0];
    // Pure counted loops (bare Ult/Lt bound check) cannot early-exit before k-1
    // under P_inv (i + k <= lim); skipping cur_alive ITEs avoids QF_ABVFP blowup.
    let gate_early_exit = !matches!(
        slices.body_step_fn.nodes[cont_nid].op,
        Op::Cmp(CmpKind::Ult | CmpKind::Lt, _, _)
    );
    let lin_deltas: Vec<Option<u64>> = slices
        .plan
        .scalar_slots
        .iter()
        .map(|&s| linear_step_under_cont(&slices.body_step_fn, s))
        .collect();
    let hoisted_opt =
        prepare_hoisted_step_fn(builder, slices, base_inputs, sym_slots, &lin_deltas, k, tag);
    let step_fn_ref = hoisted_opt
        .as_ref()
        .map_or(&slices.body_step_fn, |(f, _)| f);
    let mut raw_slots = sym_slots.to_vec();
    let mut raw_mems = sym_mems.to_vec();
    let mut cur_slots = sym_slots.to_vec();
    let mut cur_mems = sym_mems.to_vec();
    let mut step_conts = Vec::with_capacity(k);
    let mut bound_preconds = Vec::new();
    let mut cur_alive: Option<String> = None;
    for step in 0..k {
        let mut scalar_args = raw_slots.clone();
        scalar_args.extend_from_slice(&base_inputs.scalar_args);
        let step_in = SharedBvInputs {
            scalar_args,
            buf_lens: base_inputs.buf_lens.clone(),
            initial_mems: raw_mems.clone(),
            host_effects: BTreeMap::new(),
        };
        let (out, _, bounds, _) = encode_function_bv_bounded_with_partition(
            builder,
            step_fn_ref,
            &format!("{tag}_k{step}"),
            &step_in,
            1,
        )?;
        let cont_expr = if let Some((_, hoisted)) = &hoisted_opt {
            let mut parts = vec![bvne(&out.returns[0], &bv_u64(0, 64))];
            for b in hoisted {
                let off = (step as u64 + 1) * b.delta;
                let idx_next = bvadd(&sym_slots[b.slot_pos], &bv_u64(off, 64));
                let cmp = bvult(&idx_next, &b.lim_smt);
                if step + 1 < k {
                    parts.push(smt_or(&[b.p_fit.clone(), cmp]));
                } else {
                    parts.push(cmp);
                }
            }
            smt_and(&parts)
        } else {
            bvne(&out.returns[0], &bv_u64(0, 64))
        };
        let cont_pred = builder.define_bool(&format!("{tag}_cont_{step}"), &cont_expr);
        step_conts.push(cont_pred.clone());
        let next_raw_slots: Vec<String> = slices
            .plan
            .scalar_slots
            .iter()
            .map(|&s| out.returns[s + 1].clone())
            .collect();
        let next_raw_mems = out.final_mems;
        let next_lin_slots = |builder: &mut SmtBuilder, next_raw: &[String]| -> Vec<String> {
            next_raw
                .iter()
                .enumerate()
                .map(|(idx, s)| {
                    if let Some(delta) = lin_deltas[idx]
                        && let Some(off) = (step as u64 + 1).checked_mul(delta)
                    {
                        builder.define_bv(
                            &format!("{tag}_lin{step}_{idx}"),
                            64,
                            &bvadd(&sym_slots[idx], &bv_u64(off, 64)),
                        )
                    } else {
                        s.clone()
                    }
                })
                .collect()
        };
        if gate_early_exit && let Some(alive) = cur_alive.as_ref() {
            for b in bounds {
                bound_preconds.push(smt_or(&[smt_not(alive), b]));
            }
            for (idx, out_s) in next_raw_slots.iter().enumerate() {
                if out_s != &cur_slots[idx] {
                    let ite = smt_ite(alive, out_s, &cur_slots[idx]);
                    cur_slots[idx] = builder.define_bv(&format!("{tag}_k{step}_s{idx}"), 64, &ite);
                }
            }
            for (idx, out_m) in next_raw_mems.iter().enumerate() {
                if out_m != &cur_mems[idx] {
                    let ite = smt_ite(alive, out_m, &cur_mems[idx]);
                    cur_mems[idx] = builder.define_array(&format!("{tag}_k{step}_m{idx}"), &ite);
                }
            }
            if step + 1 < k {
                raw_slots = next_lin_slots(builder, &next_raw_slots);
                raw_mems = next_raw_mems;
                cur_alive = Some(builder.define_bool(
                    &format!("{tag}_alive_{step}"),
                    &smt_and(&[alive.clone(), cont_pred]),
                ));
            }
        } else {
            bound_preconds.extend(bounds);
            if step + 1 < k {
                raw_slots = next_lin_slots(builder, &next_raw_slots);
                raw_mems = next_raw_mems.clone();
                if gate_early_exit {
                    cur_alive = Some(cont_pred);
                }
            }
            cur_slots = next_raw_slots;
            cur_mems = next_raw_mems;
        }
    }
    Ok(IrKStepOut {
        step_conts,
        next_slots: cur_slots,
        next_mems: cur_mems,
        bound_preconds,
    })
}

/// Encodes `epilogue_fn` from `(orig_inputs, exit_slots, exit_mems)`.
pub(crate) fn encode_ir_epilogue(
    builder: &mut SmtBuilder,
    slices: &IrLoopSlices,
    orig_inputs: &SharedBvInputs,
    exit_slots: &[String],
    exit_mems: &[String],
    tag: &str,
) -> Result<EncodedFunctionBv, TvError> {
    let mut scalar_args = orig_inputs.scalar_args.clone();
    scalar_args.extend_from_slice(exit_slots);
    let epi_in = SharedBvInputs {
        scalar_args,
        buf_lens: orig_inputs.buf_lens.clone(),
        initial_mems: exit_mems.to_vec(),
        host_effects: BTreeMap::new(),
    };
    let (out, _, _, _) =
        encode_function_bv_bounded_with_partition(builder, &slices.epilogue_fn, tag, &epi_in, 1)?;
    Ok(out)
}

/// Conjoins `all(step_conts)` as the `k`-step loop-continue condition.
pub(crate) fn conjoin_k_conts(conts: &[String]) -> String {
    if conts.len() == 1 {
        conts[0].clone()
    } else {
        smt_and(conts)
    }
}

/// Ensures `ValueDomain` bounds exist for loop-carried symbolic slots in `body_step_fn`.
pub(crate) fn assert_slot_domains(
    builder: &mut SmtBuilder,
    slices: &IrLoopSlices,
    sym_slots: &[String],
) {
    let breg = &slices.body_step_fn.regions[slices.body_step_fn.root_region];
    for (slot_pos, &orig_slot) in slices.plan.scalar_slots.iter().enumerate() {
        let ty = slices.plan.slot_tys[orig_slot];
        let arg_id = breg.arguments[orig_slot];
        let dom = slices.body_step_fn.nodes[arg_id]
            .domain_hint
            .map_or_else(|| ty.natural_domain(), |h| h.meet(ty.natural_domain()));
        let _ = ValueDomain::top();
        builder.assert_value_domain(&sym_slots[slot_pos], ty, dom);
    }
}
