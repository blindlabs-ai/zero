//! Post-exit chaining (`exit_pc -> Ret`) for `Op::Theta` bisimulation (`+0` TCB).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BufAccess, ElemTy, Function, NodeId, Op, ValueDomain};
use crate::tv::rvsdg_bv::{SharedBvInputs, encode_function_bv};
use crate::tv::smt2::{SmtBuilder, TvError, Z3Session, bveq, smt_and, smt_ite, smt_not, smt_or};

use super::ir_slice::{ThetaContext, slice_function_for_region};
use super::multi_phase_cfg::{DecodedCfg, exec_dag_topo};
use super::schema::{WitnessBisimReceipt, WitnessLoc, WitnessLoopCutpoint};
use super::step_mem::LocalState;
use super::theta_gamma::{CutSpec, CutState, build_cut_state};
use super::verify::{exec_dag_to_stops, extract_hw_returns, run_negated_check, val_eq_for_ty};

pub(super) struct ThetaExitCtx<'a> {
    pub(super) ir: &'a Function,
    pub(super) text: &'a [u8],
    pub(super) code_len: usize,
    pub(super) verified_steps: usize,
    pub(super) cp: &'a WitnessLoopCutpoint,
    pub(super) ctx: &'a ThetaContext,
    pub(super) exit_pc: usize,
    pub(super) rsp_off: i64,
    pub(super) stack_keys: &'a [i64],
    pub(super) buf_ptr_regs: &'a [(usize, u8)],
    pub(super) buf_len_locs: &'a [(usize, WitnessLoc)],
    pub(super) inv_outer_locs: &'a [(NodeId, ElemTy, ValueDomain, WitnessLoc)],
    pub(super) const_regs: &'a [(u8, u64)],
    pub(super) skip_st_opt: &'a Option<(String, LocalState)>,
    pub(super) cfg: Option<&'a DecodedCfg>,
}

/// Builds the post-Theta IR slice and `SharedBvInputs` from exit cutpoint symbols.
pub(super) fn build_theta_post_fn(
    ir: &Function,
    cp: &WitnessLoopCutpoint,
    ctx: &ThetaContext,
    inv_outer_locs: &[(NodeId, ElemTy, ValueDomain, WitnessLoc)],
    exit_slots: &[String],
    exit_mems: Vec<String>,
    exit_lens: Vec<String>,
    exit_outer: &[String],
    b_exit: &mut SmtBuilder,
) -> Result<(Function, SharedBvInputs), TvError> {
    let root_nodes = &ir.regions[ir.root_region].nodes;
    let mut exit_extra = Vec::new();
    let mut exit_scalars: Vec<String> = Vec::new();
    let mut root_s_i = 0usize;
    let root_args = &ir.regions[ir.root_region].arguments;
    for (idx, &arg_id) in root_args.iter().enumerate() {
        let is_buf =
            ir.params.get(idx).and_then(|p| p.buf).is_some() || ir.nodes[arg_id].ty.is_mem_token();
        if !is_buf {
            let sym = inv_outer_locs
                .iter()
                .position(|&(oid, _, _, _)| oid == arg_id)
                .map_or_else(
                    || b_exit.declare_bv(&format!("post_ra{root_s_i}"), 64),
                    |k| exit_outer[k].clone(),
                );
            exit_scalars.push(sym);
            root_s_i += 1;
        }
    }
    for (k, &(oid, ty, dom, _)) in inv_outer_locs.iter().enumerate() {
        if !root_args.contains(&oid) && !ty.is_mem_token() {
            exit_extra.push((oid, ty, dom));
            exit_scalars.push(exit_outer[k].clone());
        }
    }
    let mut post_nodes = Vec::new();
    for &nid in &root_nodes[ctx.anchor_pos + 1..] {
        if let Op::Project { owner, index } = ir.nodes[nid].op
            && owner == ctx.owner_node
        {
            let slot_idx = if let Some(gw) = &ctx.gamma_wrap {
                match ir.nodes[ir.regions[gw.br_run].results[index]].op {
                    Op::Project {
                        owner: to,
                        index: ti,
                    } if to == cp.theta_node => ti,
                    _ => index,
                }
            } else {
                index
            };
            let ty = cp.carry_slots[slot_idx].elem_ty;
            exit_extra.push((nid, ty, ty.natural_domain()));
            if !ty.is_mem_token() {
                exit_scalars.push(exit_slots[slot_idx].clone());
            }
        } else {
            post_nodes.push(nid);
        }
    }
    let exit_fn = slice_function_for_region(
        ir,
        true,
        &exit_extra,
        &post_nodes,
        &ir.regions[ir.root_region].results,
    )?;
    let exit_inputs = SharedBvInputs {
        scalar_args: exit_scalars,
        buf_lens: exit_lens,
        initial_mems: exit_mems,
        host_effects: BTreeMap::new(),
    };
    Ok((exit_fn, exit_inputs))
}

/// Verifies that symbolic execution from `exit_pc` to `Ret` matches the post-loop IR slice.
pub(super) fn verify_theta_exit(
    ec: &ThetaExitCtx<'_>,
    sess: &mut Z3Session,
    timeout_ms: u32,
    uses_fp: bool,
    total_ms: &mut u64,
    max_ms: &mut u64,
) -> Result<WitnessBisimReceipt, TvError> {
    let ir = ec.ir;
    let cp = ec.cp;
    let exit_const_regs: Vec<(u8, u64)> = match ec.skip_st_opt {
        Some((_, skip_st)) => ec
            .const_regs
            .iter()
            .copied()
            .filter(|&(r, c)| skip_st.regs[usize::from(r)].concrete == Some(c))
            .collect(),
        None => ec.const_regs.to_vec(),
    };
    let mut b_exit = SmtBuilder::new();
    if uses_fp {
        b_exit.mark_uses_fp();
    }
    let exit_spec = CutSpec {
        ir,
        cp,
        rsp_off: ec.rsp_off,
        stack_keys: ec.stack_keys,
        buf_ptr_regs: ec.buf_ptr_regs,
        buf_len_locs: ec.buf_len_locs,
        inv_outer_locs: ec.inv_outer_locs,
        const_regs: &exit_const_regs,
    };
    let CutState {
        st: exit_st,
        slot_syms: exit_slots,
        mems: exit_mems,
        lens: exit_lens,
        outer_syms: exit_outer,
        ..
    } = build_cut_state(&mut b_exit, "post", &exit_spec)?;
    let (exit_fn, exit_inputs) = build_theta_post_fn(
        ir,
        cp,
        ec.ctx,
        ec.inv_outer_locs,
        &exit_slots,
        exit_mems,
        exit_lens,
        &exit_outer,
        &mut b_exit,
    )?;
    let exit_ir = encode_function_bv(&mut b_exit, &exit_fn, "post_ir", &exit_inputs)?;
    let exit_dag = if let Some(cfg) = ec.cfg {
        exec_dag_topo(
            &mut b_exit,
            ir,
            ec.text,
            ec.code_len,
            cfg,
            ec.exit_pc,
            exit_st,
            &BTreeSet::new(),
            None,
            "post_hw",
        )?
    } else {
        exec_dag_to_stops(
            &mut b_exit,
            ir,
            ec.text,
            ec.code_len,
            ec.exit_pc,
            exit_st,
            &BTreeSet::new(),
            None,
            "post_hw",
        )?
    };
    if exit_dag.ret_arms.is_empty() {
        return Err(TvError::LoweringStructure(
            "Theta exit reached no Ret".to_owned(),
        ));
    }
    let mut post_eqs = Vec::new();
    for (idx, (cond, st)) in exit_dag.ret_arms.iter().enumerate() {
        if st.rsp_off != 0 {
            return Err(TvError::LoweringStructure(format!(
                "unbalanced rsp_off {} at Ret",
                st.rsp_off
            )));
        }
        let hw_rets = extract_hw_returns(&mut b_exit, ir, st, &format!("post_ret{idx}"));
        let mut conj = Vec::new();
        for (k, (ir_r, hw_r)) in exit_ir.returns.iter().zip(&hw_rets).enumerate() {
            let rty = ir
                .return_tys
                .iter()
                .copied()
                .filter(|t| !t.is_mem_token())
                .nth(k)
                .unwrap_or(ElemTy::I64);
            conj.push(val_eq_for_ty(ir_r, hw_r, rty));
        }
        for (bi, decl) in ir.bufs.iter().enumerate() {
            if matches!(decl.access, BufAccess::MutNoAlias) && st.mems[bi] != exit_ir.final_mems[bi]
            {
                conj.push(bveq(&st.mems[bi], &exit_ir.final_mems[bi]));
            }
        }
        post_eqs.push(smt_ite(cond, &smt_and(&conj), "true"));
    }
    let no_post_traps = if exit_dag.trap_conds.is_empty() {
        "true".to_owned()
    } else {
        smt_not(&smt_or(&exit_dag.trap_conds))
    };
    let v_exit = run_negated_check(
        sess,
        &mut b_exit,
        &smt_not(&smt_and(&[no_post_traps, smt_and(&post_eqs)])),
        timeout_ms,
        uses_fp,
        total_ms,
        max_ms,
    )?;
    Ok(WitnessBisimReceipt {
        verified_steps: ec.verified_steps,
        total_z3_ms: *total_ms,
        max_step_ms: *max_ms,
        verdict: v_exit,
    })
}
