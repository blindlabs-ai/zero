//! 3-part local inductive `Op::Theta` cutpoint bisimulation (`+0` TCB).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{ElemTy, Function, NodeId, Op, ValueDomain};
use crate::tv::rvsdg_bv::{SharedBvInputs, allocate_shared_inputs, encode_function_bv};
use crate::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, Z3Session, bv_u64, bveq, bvne, smt_and, smt_ite, smt_not,
    smt_or,
};

use super::ir_slice::{
    ThetaContext, collect_outer_refs, collect_outer_refs_in_nodes, locate_theta_context,
    slice_function_for_region,
};
use super::schema::{
    UntrustedWitness, WitnessBisimReceipt, WitnessBlockSpan, WitnessLoc, WitnessLoopCutpoint,
};
use super::step_mem::LocalState;
use super::theta_exit::{ThetaExitCtx, verify_theta_exit};
use super::theta_gamma::{
    CutSpec, CutState, append_gamma_base_checks, build_cut_state, check_state_matches_ir,
    collect_const_regs, encode_gamma_theta_base,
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
    let root_nodes = &ir.regions[ir.root_region].nodes;
    let ctx: ThetaContext = locate_theta_context(ir, cp.theta_node)?;
    let exit_pc = blk_map[&cp.exit_block_id].pc_start;

    // 1. Base case: entry_pc -> header_pc (and exit_pc/Ret when Gamma-wrapped)
    let mut b_base = SmtBuilder::new();
    if uses_fp {
        b_base.mark_uses_fp();
    }
    let inputs = allocate_shared_inputs(&mut b_base, ir)?;
    let init_nodes: Vec<NodeId> = cp.carry_slots.iter().map(|s| s.init_node).collect();
    let (base_ir, skip_info) = if let Some(gw) = &ctx.gamma_wrap {
        let (b_ir, info) =
            encode_gamma_theta_base(ir, cp, &ctx, gw, &init_nodes, &mut b_base, &inputs)?;
        (b_ir, Some(info))
    } else {
        let b_fn =
            slice_function_for_region(ir, true, &[], &root_nodes[..ctx.anchor_pos], &init_nodes)?;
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
    let mut outer_refs = BTreeSet::new();
    collect_outer_refs(ir, cp.body_region, ir.root_region, &mut outer_refs);
    if let Some(gw) = &ctx.gamma_wrap {
        collect_outer_refs(ir, cp.body_region, gw.br_run, &mut outer_refs);
    }
    let post_non_proj: Vec<NodeId> = root_nodes[ctx.anchor_pos + 1..]
        .iter()
        .copied()
        .filter(|&nid| {
            !matches!(ir.nodes[nid].op, Op::Project { owner, .. } if owner == ctx.owner_node)
        })
        .collect();
    collect_outer_refs_in_nodes(ir, &post_non_proj, ir.root_region, &mut outer_refs);
    for &rid in &ir.regions[ir.root_region].results {
        if ir.nodes[rid].region == ir.root_region
            && !matches!(ir.nodes[rid].op, Op::Project { owner, .. } if owner == ctx.owner_node)
            && !post_non_proj.contains(&rid)
        {
            outer_refs.insert(rid);
        }
    }
    let mut inv_outer_locs = Vec::new();
    for nid in outer_refs {
        let n = &ir.nodes[nid];
        if matches!(
            n.op,
            Op::ConstInt(_) | Op::ConstF32(_) | Op::MemInit | Op::BufPtr(_) | Op::SliceLen(_)
        ) || matches!(n.op, Op::Project { owner, .. } if owner == ctx.owner_node)
        {
            continue;
        }
        let root_buf = ir.params.iter().any(|p| {
            p.buf.is_some()
                && ir.regions[ir.root_region]
                    .arguments
                    .iter()
                    .position(|&a| a == nid)
                    == ir.params.iter().position(|q| std::ptr::eq(q, p))
        });
        if !n.ty.is_mem_token() && !root_buf {
            let loc = w.node_locs.get(&nid).copied().or_else(|| {
                ctx.gamma_wrap.as_ref().and_then(|gw| {
                    ir.regions[gw.br_run]
                        .arguments
                        .iter()
                        .position(|&a| a == nid)
                        .and_then(|k| w.node_locs.get(&gw.g_inputs[k]).copied())
                })
            });
            let Some(l) = loc else {
                return Err(TvError::LoweringStructure(format!(
                    "outer ref {nid} missing loc"
                )));
            };
            inv_outer_locs.push((nid, n.ty, n.ty.natural_domain(), l));
        }
    }
    let stack_keys: Vec<i64> = pre_st.stack.keys().copied().collect();
    let mut const_regs =
        collect_const_regs(&pre_st, &buf_ptr_regs, &buf_len_locs, &inv_outer_locs, cp);
    let hdr_cond = skip_info
        .as_ref()
        .map(|_| smt_or(&hdr_arms.iter().map(|(c, _)| c.clone()).collect::<Vec<_>>()));
    for &(r, c) in &const_regs {
        let eq = bveq(&pre_st.regs[usize::from(r)].bv, &bv_u64(c, 64));
        base_checks.push(match &hdr_cond {
            Some(hc) => smt_ite(hc, &eq, "true"),
            None => eq,
        });
        if let Some((skip_cond, skip_st)) = &skip_st_opt
            && skip_st.regs[usize::from(r)].concrete == Some(c)
        {
            let sk_eq = bveq(&skip_st.regs[usize::from(r)].bv, &bv_u64(c, 64));
            base_checks.push(smt_ite(skip_cond, &sk_eq, "true"));
        }
    }

    let v_base = run_negated_check(
        sess,
        &mut b_base,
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

    // 2. 1-Step Inductive Body: header_pc -> {header_pc, exit_pc}
    let body_reg = &ir.regions[cp.body_region];
    let body_stops: BTreeSet<usize> = [cp.header_pc, exit_pc].into_iter().collect();
    let mut v_body = TvVerdict::ProvenEquivalent;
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
        let mut body_extra: Vec<(NodeId, ElemTy, ValueDomain)> = cp
            .carry_slots
            .iter()
            .map(|s| (s.arg_node, s.elem_ty, s.elem_ty.natural_domain()))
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
        let body_fn =
            slice_function_for_region(ir, false, &body_extra, &body_reg.nodes, &body_reg.results)?;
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
        if attempt == 0 && (const_regs.len() < before_const || buf_len_locs.len() < before_len) {
            continue;
        }
        let check_step = |next: &LocalState| -> Result<String, TvError> {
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
            Ok(smt_and(&c))
        };
        let mut ind_conj = vec![
            bveq(&back_cond, &ir_cont_true),
            bveq(&exit_cond, &ir_cont_false),
            smt_ite(&back_cond, &check_step(&next_back)?, "true"),
            smt_ite(&exit_cond, &check_step(&next_exit)?, "true"),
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
            inv_outer_locs: &inv_outer_locs,
            const_regs: &const_regs,
            skip_st_opt: &skip_st_opt,
        },
        sess,
        timeout_ms,
        uses_fp,
        total_ms,
        max_ms,
    )
}
