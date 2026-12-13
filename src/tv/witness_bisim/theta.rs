//! 3-part local inductive `Op::Theta` cutpoint bisimulation (`+0` TCB).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{ElemTy, Function, NodeId, ValueDomain};
use crate::tv::rvsdg_bv::{SharedBvInputs, allocate_shared_inputs, encode_function_bv};
use crate::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, Z3Session, bv_u64, bveq, bvne, bvsle, smt_and, smt_ite,
    smt_not, smt_or,
};

use super::ir_slice::{ThetaContext, locate_theta_context, slice_function_for_region};
use super::multi_phase::verify_multi_phase_theta;
use super::multi_phase_cfg::build_decoded_cfg;
use super::schema::{
    UntrustedWitness, WitnessBisimReceipt, WitnessBlockSpan, WitnessLoc, WitnessLoopCutpoint,
};
use super::step_mem::LocalState;
use super::theta_exit::{ThetaExitCtx, verify_theta_exit};
use super::theta_gamma::{
    CutSpec, CutState, append_gamma_base_checks, build_cut_state, check_state_matches_ir,
    collect_const_regs, encode_gamma_theta_base,
};
use super::theta_inv::{
    BaseInvProbe, append_base_outer_checks, collect_outer_refs_plan, domain_pred,
    refine_proven_domains,
};
use super::verify::{exec_dag_to_stops, init_local_state, run_negated_check};

pub(super) fn verify_single_theta(
    ir: &Function,
    text: &[u8],
    w: &UntrustedWitness,
    cp: &WitnessLoopCutpoint,
    blk_map: &BTreeMap<usize, &WitnessBlockSpan>,
    sess: &mut Z3Session,
    timeout_ms: u32,
    uses_fp: bool,
    total_ms: &mut u64,
    max_ms: &mut u64,
) -> Result<WitnessBisimReceipt, TvError> {
    let ret_uses_ymm = ir.return_tys.iter().any(|t| matches!(t, ElemTy::F32));
    if let Ok(cfg) = build_decoded_cfg(text, w.code_len, w.entry_pc, ret_uses_ymm)
        && (cfg.phases.len() > 1
            || cfg.has_cold_back_jump
            || (cfg.phases.len() == 1
                && (cfg.phases[0].header_pc != cp.header_pc || cfg.phases[0].live_in_ymms != 0)))
    {
        return verify_multi_phase_theta(
            ir, text, w, cp, &cfg, sess, timeout_ms, uses_fp, total_ms, max_ms,
        );
    }
    let root_nodes = &ir.regions[ir.root_region].nodes;
    let ctx: ThetaContext = locate_theta_context(ir, cp.theta_node)?;
    let exit_pc = blk_map[&cp.exit_block_id].pc_start;

    let outer_plan = collect_outer_refs_plan(ir, cp, &ctx, w)?;

    // 1. Base case: entry_pc -> header_pc (and exit_pc/Ret when Gamma-wrapped)
    let mut b_base = SmtBuilder::new();
    if uses_fp {
        b_base.mark_uses_fp();
    }
    let inputs = allocate_shared_inputs(&mut b_base, ir)?;
    let mut base_nodes: Vec<NodeId> = cp.carry_slots.iter().map(|s| s.init_node).collect();
    base_nodes.extend(outer_plan.inv_outer_locs.iter().map(|&(nid, ..)| nid));
    let (base_ir, skip_info) = if let Some(gw) = &ctx.gamma_wrap {
        let (b_ir, info) =
            encode_gamma_theta_base(ir, cp, &ctx, gw, &base_nodes, &mut b_base, &inputs)?;
        (b_ir, Some(info))
    } else {
        let b_fn =
            slice_function_for_region(ir, true, &[], &root_nodes[..ctx.anchor_pos], &base_nodes)?;
        (
            encode_function_bv(&mut b_base, &b_fn, "base_ir", &inputs)?,
            None,
        )
    };
    let init = init_local_state(&mut b_base, ir, w, &inputs)?;
    let stop_pcs: BTreeSet<usize> = if ctx.gamma_wrap.is_some() {
        [cp.header_pc, exit_pc].into_iter().collect()
    } else {
        [cp.header_pc].into_iter().collect()
    };
    let base_dag = exec_dag_to_stops(
        &mut b_base,
        ir,
        text,
        w.code_len,
        w.entry_pc,
        init,
        &stop_pcs,
        None,
        "base_hw",
    )?;
    let hdr_arms = base_dag.stopped.get(&cp.header_pc).ok_or_else(|| {
        TvError::LoweringStructure(format!("entry never reached header_pc {}", cp.header_pc))
    })?;
    let pre_st = LocalState::merge_arms(&mut b_base, "base_hdr", hdr_arms)?;
    let mut base_checks = Vec::new();
    if !base_dag.trap_conds.is_empty() {
        base_checks.push(smt_not(&smt_or(&base_dag.trap_conds)));
    }
    let skip_st_opt = if let Some(ref info) = skip_info {
        append_gamma_base_checks(
            ir,
            cp,
            &ctx,
            info,
            &base_ir,
            &base_dag,
            hdr_arms,
            &pre_st,
            exit_pc,
            &mut b_base,
            &inputs,
            &mut base_checks,
        )?
    } else {
        base_checks.push(check_state_matches_ir(
            &pre_st,
            cp,
            &base_ir.returns,
            &base_ir.final_mems,
            None,
        )?);
        None
    };

    // Discover invariants preserved from pre_st
    let buf_ptr_regs: Vec<(usize, u8)> = pre_st
        .regs
        .iter()
        .enumerate()
        .filter_map(|(r, rv)| rv.ptr.and_then(|(bi, o)| (o == 0).then_some((bi, r as u8))))
        .collect();
    let mut buf_len_locs = Vec::new();
    for (bi, lbv) in inputs.buf_lens.iter().enumerate() {
        for r in 0..16u8 {
            if pre_st.regs[usize::from(r)].bv == *lbv {
                buf_len_locs.push((bi, WitnessLoc::Gpr(r)));
            }
        }
        for (&soff, sv) in &pre_st.stack {
            if sv.bv == *lbv && soff < 0 {
                buf_len_locs.push((bi, WitnessLoc::StackSlot((-soff) as u16)));
            }
        }
    }
    let mut inv_outer_locs = outer_plan.inv_outer_locs.clone();
    let stack_keys: Vec<i64> = pre_st.stack.keys().copied().collect();
    let mut const_regs =
        collect_const_regs(&pre_st, &buf_ptr_regs, &buf_len_locs, &inv_outer_locs, cp);
    let hdr_cond = skip_info.as_ref().map(|info| {
        let is_le0 = bvsle(&base_ir.returns[0], &bv_u64(0, 64));
        if info.gw.branch_idx == 0 {
            is_le0
        } else {
            smt_not(&is_le0)
        }
    });
    append_base_outer_checks(
        &ctx,
        cp,
        &outer_plan,
        &base_ir,
        &pre_st,
        hdr_cond.as_ref(),
        skip_st_opt.as_ref(),
        &const_regs,
        &mut base_checks,
    )?;

    let v_base = run_negated_check(
        sess,
        &mut b_base.clone(),
        &smt_not(&smt_and(&base_checks)),
        timeout_ms,
        uses_fp,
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
    let mut exit_outer_locs = inv_outer_locs.clone();

    // 2. 1-Step Inductive Body: header_pc -> {header_pc, exit_pc}
    let body_reg = &ir.regions[cp.body_region];
    let body_stops: BTreeSet<usize> = [cp.header_pc, exit_pc].into_iter().collect();
    let mut v_body = TvVerdict::ProvenEquivalent;
    let mut carry_doms: Vec<ValueDomain> = cp
        .carry_slots
        .iter()
        .map(|s| s.elem_ty.natural_domain())
        .collect();
    for round in 0..2 {
        if round == 1 {
            let mut probe = BaseInvProbe {
                b_base: &b_base,
                base_checks: &base_checks,
                timeout_ms,
                uses_fp,
                total_ms,
                max_ms,
            };
            let (refined_carries, refined_exit) = refine_proven_domains(
                sess,
                &mut probe,
                ir,
                cp,
                &pre_st,
                hdr_cond.as_ref(),
                skip_st_opt.as_ref(),
                &mut inv_outer_locs,
            )?;
            let has_tight = cp
                .carry_slots
                .iter()
                .zip(&refined_carries)
                .any(|(s, &d)| !s.elem_ty.is_mem_token() && d != s.elem_ty.natural_domain())
                || inv_outer_locs
                    .iter()
                    .any(|&(_, ty, dom, _)| dom != ty.natural_domain());
            if !has_tight {
                break;
            }
            carry_doms = refined_carries;
            exit_outer_locs = refined_exit;
        }
        let cur_carry_doms = carry_doms.clone();
        for attempt in 0..2 {
            let mut b_body = SmtBuilder::new();
            if uses_fp {
                b_body.mark_uses_fp();
            }
            let spec = CutSpec {
                ir,
                cp,
                rsp_off: pre_st.rsp_off,
                stack_keys: &stack_keys,
                buf_ptr_regs: &buf_ptr_regs,
                buf_len_locs: &buf_len_locs,
                inv_outer_locs: &inv_outer_locs,
                const_regs: &const_regs,
            };
            let CutState {
                st: cut_st,
                slot_syms,
                mems: cut_mems,
                lens: body_lens,
                preserved: preserved_body,
                outer_syms,
            } = build_cut_state(&mut b_body, "ind", &spec)?;
            for ((slot, sym), &dom) in cp.carry_slots.iter().zip(&slot_syms).zip(&cur_carry_doms) {
                if !slot.elem_ty.is_mem_token() && dom != slot.elem_ty.natural_domain() {
                    b_body.assert_value_domain(sym, slot.elem_ty, dom);
                }
            }
            let mut body_extra: Vec<(NodeId, ElemTy, ValueDomain)> = cp
                .carry_slots
                .iter()
                .zip(&cur_carry_doms)
                .map(|(s, &d)| (s.arg_node, s.elem_ty, d))
                .collect();
            let mut body_scalars: Vec<String> = cp
                .carry_slots
                .iter()
                .zip(&slot_syms)
                .filter(|(s, _)| !s.elem_ty.is_mem_token())
                .map(|(_, v)| v.clone())
                .collect();
            for (&(nid, ty, dom, _), sym) in inv_outer_locs.iter().zip(&outer_syms) {
                body_extra.push((nid, ty, dom));
                body_scalars.push(sym.clone());
            }
            let body_fn = slice_function_for_region(
                ir,
                false,
                &body_extra,
                &body_reg.nodes,
                &body_reg.results,
            )?;
            let body_inputs = SharedBvInputs {
                scalar_args: body_scalars,
                buf_lens: body_lens,
                initial_mems: cut_mems,
                host_effects: BTreeMap::new(),
            };
            let body_ir = encode_function_bv(&mut b_body, &body_fn, "ind_ir", &body_inputs)?;
            let body_dag = exec_dag_to_stops(
                &mut b_body,
                ir,
                text,
                w.code_len,
                cp.header_pc,
                cut_st.clone(),
                &body_stops,
                Some(cp.header_pc),
                "ind_hw",
            )?;
            let ir_cont_true = bvne(&body_ir.returns[0], &bv_u64(0, 64));
            let ir_cont_false = bveq(&body_ir.returns[0], &bv_u64(0, 64));
            let back_arms = body_dag
                .stopped
                .get(&cp.header_pc)
                .ok_or_else(|| TvError::LoweringStructure("Theta missing back-edge".to_owned()))?;
            let exit_arms = body_dag
                .stopped
                .get(&exit_pc)
                .ok_or_else(|| TvError::LoweringStructure("Theta missing exit edge".to_owned()))?;
            let back_cond = smt_or(&back_arms.iter().map(|(c, _)| c.clone()).collect::<Vec<_>>());
            let exit_cond = smt_or(&exit_arms.iter().map(|(c, _)| c.clone()).collect::<Vec<_>>());
            let next_back = LocalState::merge_arms(&mut b_body, "ind_bk", back_arms)?;
            let next_exit = LocalState::merge_arms(&mut b_body, "ind_ex", exit_arms)?;
            let before_const = const_regs.len();
            let before_len = buf_len_locs.len();
            const_regs.retain(|&(r, c)| {
                next_back.regs[usize::from(r)].concrete == Some(c)
                    && next_exit.regs[usize::from(r)].concrete == Some(c)
            });
            buf_len_locs.retain(|&(_, loc)| {
                cut_st.read_loc(loc).ok().is_some_and(|cv| {
                    next_back.read_loc(loc).ok().as_deref() == Some(cv.as_str())
                        && next_exit.read_loc(loc).ok().as_deref() == Some(cv.as_str())
                })
            });
            if attempt == 0 && (const_regs.len() < before_const || buf_len_locs.len() < before_len)
            {
                continue;
            }
            let check_step = |next: &LocalState, include_inv: bool| -> Result<String, TvError> {
                if next.rsp_off != cut_st.rsp_off {
                    return Err(TvError::LoweringStructure(
                        "Theta altered rsp_off".to_owned(),
                    ));
                }
                let mut c = vec![check_state_matches_ir(
                    next,
                    cp,
                    &body_ir.returns[1..],
                    &body_ir.final_mems,
                    None,
                )?];
                for (loc, pv) in &preserved_body {
                    c.push(bveq(&next.read_loc(*loc)?, pv));
                }
                if include_inv {
                    for (slot, &dom) in cp.carry_slots.iter().zip(&cur_carry_doms) {
                        if !slot.elem_ty.is_mem_token() && dom != slot.elem_ty.natural_domain() {
                            c.push(domain_pred(&next.read_loc(slot.loc)?, slot.elem_ty, dom));
                        }
                    }
                }
                Ok(smt_and(&c))
            };
            let mut ind_conj = vec![
                bveq(&back_cond, &ir_cont_true),
                bveq(&exit_cond, &ir_cont_false),
                smt_ite(&back_cond, &check_step(&next_back, true)?, "true"),
                smt_ite(&exit_cond, &check_step(&next_exit, false)?, "true"),
            ];
            if !body_dag.trap_conds.is_empty() {
                ind_conj.push(smt_not(&smt_or(&body_dag.trap_conds)));
            }
            v_body = run_negated_check(
                sess,
                &mut b_body,
                &smt_not(&smt_and(&ind_conj)),
                timeout_ms,
                uses_fp,
                total_ms,
                max_ms,
            )?;
            break;
        }
        if v_body == TvVerdict::ProvenEquivalent {
            break;
        }
    }
    if v_body != TvVerdict::ProvenEquivalent {
        return Ok(WitnessBisimReceipt {
            verified_steps: w.steps.len(),
            total_z3_ms: *total_ms,
            max_step_ms: *max_ms,
            verdict: v_body,
        });
    }

    // 3. Post-exit chaining: exit_pc -> Ret
    verify_theta_exit(
        &ThetaExitCtx {
            ir,
            text,
            code_len: w.code_len,
            verified_steps: w.steps.len(),
            cp,
            ctx: &ctx,
            exit_pc,
            rsp_off: pre_st.rsp_off,
            stack_keys: &stack_keys,
            buf_ptr_regs: &buf_ptr_regs,
            buf_len_locs: &buf_len_locs,
            inv_outer_locs: &exit_outer_locs,
            const_regs: &const_regs,
            skip_st_opt: &skip_st_opt,
            cfg: None,
        },
        sess,
        timeout_ms,
        uses_fp,
        total_ms,
        max_ms,
    )
}
