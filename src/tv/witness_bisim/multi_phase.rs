//! Compositional multi-phase inductive `Op::Theta` verification (`+0` TCB).

use std::collections::{BTreeMap, BTreeSet};

use super::ir_slice::{locate_theta_context, slice_function_for_region};
use super::multi_phase_cfg::{DecodedCfg, exec_dag_topo_with_delta};
use super::multi_phase_delta::try_verify_phase_factored;
use super::multi_phase_inv::{
    build_phase_cut, check_gamma_base_ret_arms, check_phase_state_inv, check_ret_arms_match,
    step_ir_n,
};
use super::multi_phase_probe::{PhaseIrCut, build_multi_phase_plan, eval_ir_r_lim};
use super::schema::{UntrustedWitness, WitnessBisimReceipt, WitnessLoopCutpoint};
use super::theta_gamma::encode_gamma_theta_base;
use super::verify::{init_local_state, run_negated_check};
use crate::ir::{Function, NodeId};
use crate::tv::rvsdg_bv::{allocate_shared_inputs, encode_function_bv};
use crate::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, Z3Session, bv_u64, bvne, bvsle, smt_and, smt_ite, smt_not,
    smt_or,
};

pub(super) fn verify_multi_phase_theta(
    ir: &Function,
    text: &[u8],
    w: &UntrustedWitness,
    cp: &WitnessLoopCutpoint,
    cfg: &DecodedCfg,
    sess: &mut Z3Session,
    timeout_ms: u32,
    fn_uses_fp: bool,
    total_ms: &mut u64,
    max_ms: &mut u64,
) -> Result<WitnessBisimReceipt, TvError> {
    let ctx = locate_theta_context(ir, cp.theta_node)?;
    let stop_all: BTreeSet<usize> = cfg.phases.iter().map(|p| p.header_pc).collect();
    let (plan, has_base_ret) = build_multi_phase_plan(ir, text, w, cp, &ctx, cfg)?;

    // Query 0: Base case entry_pc -> {H_0..H_{m-1}} U {Ret}
    let base_uses_fp = fn_uses_fp && has_base_ret;
    let mut b_base = SmtBuilder::new();
    if base_uses_fp {
        b_base.mark_uses_fp();
    }
    let inputs_b = allocate_shared_inputs(&mut b_base, ir)?;
    let init_b = init_local_state(&mut b_base, ir, w, &inputs_b)?;
    let base_dag = exec_dag_topo_with_delta(
        &mut b_base,
        ir,
        text,
        w.code_len,
        cfg,
        w.entry_pc,
        init_b,
        &stop_all,
        None,
        Some((plan.cfg.phases[0].r_i_hw, 1)),
        "mpb",
    )?;
    let root_nodes = &ir.regions[ir.root_region].nodes;
    let mut base_nodes: Vec<NodeId> = vec![cp.carry_slots[plan.shape.iv_slot].init_node];
    for &si in &plan.shape.acc_slots {
        base_nodes.push(cp.carry_slots[si].init_node);
    }
    base_nodes.extend(plan.shape.lim_nodes.iter().copied());
    let (base_ir, skip_info) = if let Some(gw) = &ctx.gamma_wrap {
        let (bir, info) =
            encode_gamma_theta_base(ir, cp, &ctx, gw, &base_nodes, &mut b_base, &inputs_b)?;
        (bir, Some(info))
    } else {
        let b_fn =
            slice_function_for_region(ir, true, &[], &root_nodes[..ctx.anchor_pos], &base_nodes)?;
        (
            encode_function_bv(&mut b_base, &b_fn, "bir", &inputs_b)?,
            None,
        )
    };
    let off = usize::from(skip_info.is_some());
    let init_ir_idx = base_ir.returns[off].clone();
    let init_ir_accs: Vec<String> = (0..plan.shape.acc_slots.len())
        .map(|ai| base_ir.returns[off + 1 + ai].clone())
        .collect();
    let lim_start = off + 1 + plan.shape.acc_slots.len();
    let init_ir_rlim = eval_ir_r_lim(
        &mut b_base,
        &base_ir.returns[lim_start..],
        plan.shape.signed_cmp,
        "bir_lim",
    );
    let base_cut = PhaseIrCut {
        idx: init_ir_idx,
        accs: init_ir_accs,
        r_lim: init_ir_rlim.clone(),
        mems: base_ir.final_mems.clone(),
        lens: inputs_b.buf_lens.clone(),
        lim_extras: plan
            .shape
            .lim_nodes
            .iter()
            .enumerate()
            .map(|(k, &ln)| {
                (
                    ln,
                    plan.shape.lim_ty,
                    plan.shape.lim_ty.natural_domain(),
                    base_ir.returns[lim_start + k].clone(),
                )
            })
            .collect(),
    };
    let take_run_opt = skip_info.as_ref().map(|info| {
        let is_le0 = bvsle(&base_ir.returns[0], &bv_u64(0, 64));
        if info.gw.branch_idx == 0 {
            is_le0
        } else {
            smt_not(&is_le0)
        }
    });
    let mut base_checks = Vec::new();
    if !base_dag.trap_conds.is_empty() {
        base_checks.push(smt_not(&smt_or(&base_dag.trap_conds)));
    }
    let mut base_step_cache: BTreeMap<usize, (String, Vec<String>, Vec<String>)> = BTreeMap::new();
    for (pk, phase) in cfg.phases.iter().enumerate() {
        if let Some(arms) = base_dag.stopped.get(&phase.header_pc) {
            for (ai, (cond, st, delta)) in arms.iter().enumerate() {
                if !base_step_cache.contains_key(delta) {
                    let (ni, na, nm, _) =
                        step_ir_n(&mut b_base, &plan, &base_cut, *delta, &format!("bd{delta}"))?;
                    base_step_cache.insert(*delta, (ni, na, nm));
                }
                let (ni, na, nm) = &base_step_cache[delta];
                let inv = check_phase_state_inv(
                    &mut b_base,
                    st,
                    &plan,
                    pk,
                    ni,
                    na,
                    &init_ir_rlim,
                    nm,
                    &inputs_b.buf_lens,
                    false,
                    &format!("bh{pk}_{ai}"),
                )?;
                let gated = match &take_run_opt {
                    Some(tr) => smt_and(&[tr.clone(), inv]),
                    None => inv,
                };
                base_checks.push(smt_ite(cond, &gated, "true"));
            }
        }
    }
    if !base_dag.ret_arms.is_empty() {
        let mut cache_ret: BTreeMap<usize, (String, Vec<String>, Vec<String>)> = BTreeMap::new();
        for (_, _, delta) in &base_dag.ret_arms {
            if !cache_ret.contains_key(delta) {
                let (ni, na, nm, _) =
                    step_ir_n(&mut b_base, &plan, &base_cut, *delta, &format!("br{delta}"))?;
                cache_ret.insert(*delta, (ni, na, nm));
            }
        }
        let run_eqs = check_ret_arms_match(
            &mut b_base,
            &plan,
            &base_dag.ret_arms,
            &|_b, d| {
                let (ni, na, nm) = &cache_ret[&d];
                Ok((
                    ni.clone(),
                    na.clone(),
                    init_ir_rlim.clone(),
                    nm.clone(),
                    inputs_b.buf_lens.clone(),
                ))
            },
            "bret",
        )?;
        if let Some(ref info) = skip_info {
            let take_run = take_run_opt.as_ref().expect("take_run");
            let combined = check_gamma_base_ret_arms(
                &mut b_base,
                &plan,
                info,
                take_run,
                &inputs_b,
                &base_dag.ret_arms,
                &run_eqs,
                "bg",
            )?;
            base_checks.extend(combined);
        } else {
            base_checks.extend(run_eqs);
        }
    }
    let v_base = run_negated_check(
        sess,
        &mut b_base,
        &smt_not(&smt_and(&base_checks)),
        timeout_ms,
        base_uses_fp,
        total_ms,
        max_ms,
    )?;
    if v_base != TvVerdict::ProvenEquivalent {
        return Ok(WitnessBisimReceipt {
            verified_steps: w.steps.len(),
            total_z3_ms: *total_ms,
            max_step_ms: *max_ms,
            verdict: v_base,
        });
    }

    // Queries 1..=m: Inductive Loop Step + Inter-Phase Exit Transitions for each phase P_k
    for (pk, phase) in cfg.phases.iter().enumerate() {
        let factored = try_verify_phase_factored(
            ir, text, w, cfg, &plan, pk, sess, timeout_ms, total_ms, max_ms,
        )?;
        if let Some(receipt) = factored {
            if receipt.verdict != TvVerdict::ProvenEquivalent {
                return Ok(receipt);
            }
        } else {
            let mut b_step = SmtBuilder::new();
            if !ir
                .nodes
                .iter()
                .any(|n| matches!(n.op, crate::ir::Op::Popcnt(_)))
            {
                b_step.enable_simd_bv_tactic();
            }
            let (cut_st, cut_ir) =
                build_phase_cut(&mut b_step, &format!("p{pk}"), &plan, pk, false)?;
            let exit_set: BTreeSet<usize> = phase.exit_pcs.iter().copied().collect();
            let mut step_stops = exit_set;
            step_stops.insert(phase.header_pc);
            let step_dag = exec_dag_topo_with_delta(
                &mut b_step,
                ir,
                text,
                w.code_len,
                cfg,
                phase.header_pc,
                cut_st,
                &step_stops,
                Some(phase.header_pc),
                None,
                &format!("s{pk}"),
            )?;
            let stride_u = usize::try_from(plan.phase_strides[pk]).unwrap_or(usize::MAX);
            let (next_idx, next_accs, next_mems, last_cont) =
                step_ir_n(&mut b_step, &plan, &cut_ir, stride_u, &format!("si{pk}"))?;
            let ir_cont_true = last_cont
                .map(|c| bvne(&c, &bv_u64(0, 64)))
                .unwrap_or_else(|| "true".to_owned());

            let back_arms = step_dag.stopped.get(&phase.header_pc).ok_or_else(|| {
                TvError::LoweringStructure(format!("phase {pk} missing back-edge arms"))
            })?;
            let mut step_checks = Vec::new();
            if !step_dag.trap_conds.is_empty() {
                step_checks.push(smt_not(&smt_or(&step_dag.trap_conds)));
            }
            for (ai, (cond, st, _)) in back_arms.iter().enumerate() {
                let inv = check_phase_state_inv(
                    &mut b_step,
                    st,
                    &plan,
                    pk,
                    &next_idx,
                    &next_accs,
                    &cut_ir.r_lim,
                    &next_mems,
                    &cut_ir.lens,
                    false,
                    &format!("sb{pk}_{ai}"),
                )?;
                step_checks.push(smt_ite(
                    cond,
                    &smt_and(&[ir_cont_true.clone(), inv]),
                    "true",
                ));
            }
            for &epc in &phase.exit_pcs {
                if let Some(arms) = step_dag.stopped.get(&epc) {
                    for (ai, (cond, st, _)) in arms.iter().enumerate() {
                        let inv = check_phase_state_inv(
                            &mut b_step,
                            st,
                            &plan,
                            pk,
                            &next_idx,
                            &next_accs,
                            &cut_ir.r_lim,
                            &next_mems,
                            &cut_ir.lens,
                            true,
                            &format!("sx{pk}_{epc}_{ai}"),
                        )?;
                        step_checks.push(smt_ite(cond, &inv, "true"));
                    }
                }
            }
            let v_step = run_negated_check(
                sess,
                &mut b_step,
                &smt_not(&smt_and(&step_checks)),
                timeout_ms,
                false,
                total_ms,
                max_ms,
            )?;
            if v_step != TvVerdict::ProvenEquivalent {
                return Ok(WitnessBisimReceipt {
                    verified_steps: w.steps.len(),
                    total_z3_ms: *total_ms,
                    max_step_ms: *max_ms,
                    verdict: v_step,
                });
            }
        }

        // Inter-phase exit transitions from each epc -> {H_j | j > k} U {Ret}
        let later_stops: BTreeSet<usize> =
            cfg.phases[pk + 1..].iter().map(|p| p.header_pc).collect();
        for &epc in &phase.exit_pcs {
            let mut b_probe_ep = SmtBuilder::new();
            let (probe_st, _) =
                build_phase_cut(&mut b_probe_ep, &format!("xp{pk}"), &plan, pk, true)?;
            let probe_dag = exec_dag_topo_with_delta(
                &mut b_probe_ep,
                ir,
                text,
                w.code_len,
                cfg,
                epc,
                probe_st,
                &later_stops,
                None,
                Some((phase.r_i_hw, 1usize << plan.phase_shifts[pk])),
                &format!("xp{pk}"),
            )?;
            let ep_uses_fp = fn_uses_fp && !probe_dag.ret_arms.is_empty();
            let mut b_ep = SmtBuilder::new();
            if ep_uses_fp {
                b_ep.mark_uses_fp();
            }
            let (ep_st, ep_cut) = build_phase_cut(&mut b_ep, &format!("ex{pk}"), &plan, pk, true)?;
            let ep_dag = exec_dag_topo_with_delta(
                &mut b_ep,
                ir,
                text,
                w.code_len,
                cfg,
                epc,
                ep_st,
                &later_stops,
                None,
                Some((phase.r_i_hw, 1usize << plan.phase_shifts[pk])),
                &format!("e{pk}"),
            )?;
            let mut ep_checks = Vec::new();
            if !ep_dag.trap_conds.is_empty() {
                ep_checks.push(smt_not(&smt_or(&ep_dag.trap_conds)));
            }
            let mut delta_cache: BTreeMap<usize, (String, Vec<String>, Vec<String>)> =
                BTreeMap::new();
            for j in (pk + 1)..cfg.phases.len() {
                if let Some(arms) = ep_dag.stopped.get(&cfg.phases[j].header_pc) {
                    for (ai, (cond, st, delta)) in arms.iter().enumerate() {
                        if !delta_cache.contains_key(delta) {
                            let (ni, na, nm, _) = step_ir_n(
                                &mut b_ep,
                                &plan,
                                &ep_cut,
                                *delta,
                                &format!("ed{pk}_{delta}"),
                            )?;
                            delta_cache.insert(*delta, (ni, na, nm));
                        }
                        let (ni, na, nm) = &delta_cache[delta];
                        let inv = check_phase_state_inv(
                            &mut b_ep,
                            st,
                            &plan,
                            j,
                            ni,
                            na,
                            &ep_cut.r_lim,
                            nm,
                            &ep_cut.lens,
                            false,
                            &format!("eh{pk}_{j}_{ai}"),
                        )?;
                        ep_checks.push(smt_ite(cond, &inv, "true"));
                    }
                }
            }
            if !ep_dag.ret_arms.is_empty() {
                for (_, _, delta) in &ep_dag.ret_arms {
                    if !delta_cache.contains_key(delta) {
                        let (ni, na, nm, _) = step_ir_n(
                            &mut b_ep,
                            &plan,
                            &ep_cut,
                            *delta,
                            &format!("er{pk}_{delta}"),
                        )?;
                        delta_cache.insert(*delta, (ni, na, nm));
                    }
                }
                let ret_eqs = check_ret_arms_match(
                    &mut b_ep,
                    &plan,
                    &ep_dag.ret_arms,
                    &|_b, d| {
                        let (ni, na, nm) = &delta_cache[&d];
                        Ok((
                            ni.clone(),
                            na.clone(),
                            ep_cut.r_lim.clone(),
                            nm.clone(),
                            ep_cut.lens.clone(),
                        ))
                    },
                    &format!("epret{pk}"),
                )?;
                ep_checks.extend(ret_eqs);
            }
            let v_ep = run_negated_check(
                sess,
                &mut b_ep,
                &smt_not(&smt_and(&ep_checks)),
                timeout_ms,
                ep_uses_fp,
                total_ms,
                max_ms,
            )?;
            if v_ep != TvVerdict::ProvenEquivalent {
                return Ok(WitnessBisimReceipt {
                    verified_steps: w.steps.len(),
                    total_z3_ms: *total_ms,
                    max_step_ms: *max_ms,
                    verdict: v_ep,
                });
            }
        }
    }

    Ok(WitnessBisimReceipt {
        verified_steps: w.steps.len(),
        total_z3_ms: *total_ms,
        max_step_ms: *max_ms,
        verdict: TvVerdict::ProvenEquivalent,
    })
}
