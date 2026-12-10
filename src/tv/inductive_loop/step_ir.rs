//! RVSDG `Op::Theta` decomposition into loop-free prefix, k-step body, and epilogue
//! encoded via `rvsdg_bv::encode_function_bv_bounded_with_partition`.

use std::collections::BTreeMap;

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId, ValueDomain};
use crate::tv::rvsdg_bv::{
    EncodedFunctionBv, SharedBvInputs, encode_function_bv_bounded_with_partition,
};
use crate::tv::smt2::{
    SmtBuilder, TvError, bv_u64, bvne, bvsle, smt_and, smt_ite, smt_not, smt_or,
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
            &slices.body_step_fn,
            &format!("{tag}_k{step}"),
            &step_in,
            1,
        )?;
        let cont_pred = builder.define_bool(
            &format!("{tag}_cont_{step}"),
            &bvne(&out.returns[0], &bv_u64(0, 64)),
        );
        step_conts.push(cont_pred.clone());
        let next_raw_slots: Vec<String> = slices
            .plan
            .scalar_slots
            .iter()
            .map(|&s| out.returns[s + 1].clone())
            .collect();
        let next_raw_mems = out.final_mems;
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
                raw_slots = next_raw_slots;
                raw_mems = next_raw_mems;
                cur_alive = Some(builder.define_bool(
                    &format!("{tag}_alive_{step}"),
                    &smt_and(&[alive.clone(), cont_pred]),
                ));
            }
        } else {
            bound_preconds.extend(bounds);
            if step + 1 < k {
                raw_slots = next_raw_slots.clone();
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
