//! Cut-state construction, invariant checking, and IR stepping for multi-phase TV (`+0` TCB).

use std::collections::BTreeMap;

use crate::ir::{BufAccess, ElemTy, NodeId, Op, ValueDomain};
use crate::tv::rvsdg_bv::{SharedBvInputs, encode_function_bv};
use crate::tv::smt2::{
    SmtBuilder, TvError, bv_u64, bvand, bveq, bvlshr, bvsge, bvshl, bvslt, bvsub, bvule, bvult,
    smt_and, smt_ite,
};

use super::ir_slice::{slice_function_for_region, slice_with_arg_aliases};
use super::multi_phase_probe::{MultiPhasePlan, PhaseIrCut, eval_hw_acc};
use super::schema::WitnessLoc;
use super::step_mem::{LocalState, LocalVal};
use super::theta_exit::build_theta_post_fn;
use super::theta_gamma::GammaSkipInfo;
use super::verify::{extract_hw_returns, val_eq_for_ty};

pub(super) fn build_phase_cut(
    b: &mut SmtBuilder,
    tag: &str,
    plan: &MultiPhasePlan<'_>,
    pk: usize,
    is_exit: bool,
) -> Result<(LocalState, PhaseIrCut), TvError> {
    build_phase_cut_opt(b, tag, plan, pk, is_exit, true)
}

pub(super) fn build_phase_cut_opt(
    b: &mut SmtBuilder,
    tag: &str,
    plan: &MultiPhasePlan<'_>,
    pk: usize,
    is_exit: bool,
    constrain_accs: bool,
) -> Result<(LocalState, PhaseIrCut), TvError> {
    let phase = &plan.cfg.phases[pk];
    let shift = plan.phase_shifts[pk];
    let stride = plan.phase_strides[pk];
    let align_mask = plan.phase_align_masks[pk];

    let idx = b.declare_bv(&format!("{tag}_idx"), 64);
    b.assert_value_domain(&idx, plan.shape.lim_ty, plan.shape.lim_ty.natural_domain());
    let mut accs = Vec::with_capacity(plan.shape.acc_slots.len());
    for (ai, &si) in plan.shape.acc_slots.iter().enumerate() {
        if constrain_accs {
            let ty = plan.cp.carry_slots[si].elem_ty;
            let s = b.declare_bv(&format!("{tag}_acc{ai}"), 64);
            b.assert_value_domain(&s, ty, ty.natural_domain());
            accs.push(s);
        } else {
            accs.push(bv_u64(0, 64));
        }
    }
    let r_lim = b.declare_bv(&format!("{tag}_lim"), 64);
    if plan.shape.signed_cmp {
        b.assert(&bvsge(&r_lim, &bv_u64(0, 64)));
    }
    let mems: Vec<String> = (0..plan.ir.bufs.len())
        .map(|bi| b.declare_array(&format!("{tag}_m{bi}")))
        .collect();
    let mut lens = Vec::with_capacity(plan.ir.bufs.len());
    for (bi, d) in plan.ir.bufs.iter().enumerate() {
        lens.push(match d.known_len() {
            Some(k) => b.define_bv(&format!("{tag}_l{bi}"), 64, &bv_u64(k as u64, 64)),
            None => {
                let s = b.declare_bv(&format!("{tag}_l{bi}"), 64);
                b.assert(&bvule(&s, &bv_u64(i64::MAX as u64, 64)));
                s
            }
        });
    }

    let mut regs: [LocalVal; 16] =
        std::array::from_fn(|r| LocalVal::sym(b.declare_bv(&format!("{tag}_sr{r}"), 64)));
    let mut ymms: [String; 16] =
        std::array::from_fn(|r| b.declare_bv(&format!("{tag}_sy{r}"), 256));
    let stack: BTreeMap<i64, LocalVal> = plan
        .stack_keys
        .iter()
        .map(|&s| {
            (
                s,
                LocalVal::sym(b.declare_bv(&format!("{tag}_stk{}", s.unsigned_abs()), 64)),
            )
        })
        .collect();

    for &(bi, pr) in &plan.buf_ptr_regs {
        let base = 0x0040_1000u64 + (bi as u64) * 0x10000u64;
        let bv = b.define_bv(&format!("{tag}_bp{bi}_{pr}"), 64, &bv_u64(base, 64));
        regs[usize::from(pr)] = LocalVal::ptr_val(bv, bi, 0, Some(base));
    }
    for &(bi, loc) in &plan.buf_len_locs {
        if let WitnessLoc::Gpr(r) = loc {
            regs[usize::from(r)] = LocalVal::sym(lens[bi].clone());
        }
    }
    for &(cr, cv) in &plan.const_regs {
        regs[usize::from(cr)] = LocalVal::imm(b, &format!("{tag}_cr{cr}"), cv);
    }
    for (&cy, cv) in &plan.const_ymms {
        if (phase.live_in_ymms & (1 << cy)) != 0 {
            ymms[usize::from(cy)] = cv.clone();
        }
    }

    let hw_ri = regs[usize::from(phase.r_i_hw)].bv.clone();
    let shifted_ri = if shift == 0 {
        hw_ri.clone()
    } else {
        bvshl(&hw_ri, &bv_u64(u64::from(shift), 64))
    };
    b.assert(&bveq(&idx, &shifted_ri));
    if shift > 0 {
        b.assert(&bveq(
            &bvlshr(&shifted_ri, &bv_u64(u64::from(shift), 64)),
            &hw_ri,
        ));
    }
    if align_mask != 0 {
        b.assert(&bveq(&bvand(&idx, &bv_u64(align_mask, 64)), &bv_u64(0, 64)));
    }

    regs[usize::from(plan.r_lim_hw)] = LocalVal::sym(r_lim.clone());
    if phase.bound_reg != plan.r_lim_hw {
        let rlim_scaled = if shift == 0 {
            r_lim.clone()
        } else {
            bvlshr(&r_lim, &bv_u64(u64::from(shift), 64))
        };
        if phase.is_ule {
            b.assert(&bvule(&bv_u64(phase.hw_step, 64), &rlim_scaled));
            b.assert(&bveq(
                &regs[usize::from(phase.bound_reg)].bv,
                &bvsub(&rlim_scaled, &bv_u64(phase.hw_step, 64)),
            ));
        } else {
            b.assert(&bveq(&regs[usize::from(phase.bound_reg)].bv, &rlim_scaled));
        }
    }

    b.assert(&bvule(&idx, &r_lim));
    if is_exit {
        b.assert(&bvult(&bvsub(&r_lim, &idx), &bv_u64(stride, 64)));
    } else {
        b.assert(&bvule(&bv_u64(stride, 64), &bvsub(&r_lim, &idx)));
    }

    let mut st = LocalState {
        regs,
        ymms,
        flags: super::step_alu::LocalFlags::fresh(b, tag),
        rsp_off: plan.rsp_off,
        stack,
        vec_stack: BTreeMap::new(),
        mems: mems.clone(),
    };
    for &(bi, loc) in &plan.buf_len_locs {
        if !matches!(loc, WitnessLoc::Gpr(_)) {
            st.write_loc(
                b,
                loc,
                LocalVal::sym(lens[bi].clone()),
                &format!("{tag}_bl"),
            )?;
        }
    }

    if constrain_accs {
        for (ai, &si) in plan.shape.acc_slots.iter().enumerate() {
            let ty = plan.cp.carry_slots[si].elem_ty;
            let (ref gprs, ref y_regs) = plan.phase_accs[pk].slot_regs[ai];
            let hw_acc = eval_hw_acc(
                b,
                &st,
                gprs,
                y_regs,
                plan.phase_accs[pk].scalar_ymm_mask,
                ty,
                &format!("{tag}_ha{ai}"),
            );
            b.assert(&val_eq_for_ty(&hw_acc, &accs[ai], ty));
        }
    }

    let mut lim_extras = Vec::new();
    if plan.shape.lim_nodes.len() == 1 {
        let ln = plan.shape.lim_nodes[0];
        lim_extras.push((
            ln,
            plan.shape.lim_ty,
            plan.shape.lim_ty.natural_domain(),
            r_lim.clone(),
        ));
    } else {
        let n0 = plan.shape.lim_nodes[0];
        let n1 = plan.shape.lim_nodes[1];
        let s0 = b.declare_bv(&format!("{tag}_ln0"), 64);
        let s1 = b.declare_bv(&format!("{tag}_ln1"), 64);
        let lt = if plan.shape.signed_cmp {
            bvslt(&s0, &s1)
        } else {
            bvult(&s0, &s1)
        };
        b.assert(&bveq(&smt_ite(&lt, &s0, &s1), &r_lim));
        lim_extras.push((
            n0,
            plan.shape.lim_ty,
            plan.shape.lim_ty.natural_domain(),
            s0,
        ));
        lim_extras.push((
            n1,
            plan.shape.lim_ty,
            plan.shape.lim_ty.natural_domain(),
            s1,
        ));
    }

    Ok((
        st,
        PhaseIrCut {
            idx,
            accs,
            r_lim,
            mems,
            lens,
            lim_extras,
        },
    ))
}

pub(super) fn check_phase_state_inv(
    b: &mut SmtBuilder,
    st: &LocalState,
    plan: &MultiPhasePlan<'_>,
    pk: usize,
    ir_idx: &str,
    ir_accs: &[String],
    ir_r_lim: &str,
    ir_mems: &[String],
    ir_lens: &[String],
    is_exit: bool,
    tag: &str,
) -> Result<String, TvError> {
    let view = PhaseIrCut {
        idx: ir_idx.to_owned(),
        accs: ir_accs.to_vec(),
        r_lim: ir_r_lim.to_owned(),
        mems: ir_mems.to_vec(),
        lens: ir_lens.to_vec(),
        lim_extras: Vec::new(),
    };
    check_phase_state_inv_opt(b, st, plan, pk, &view, is_exit, true, tag)
}

pub(super) fn check_phase_state_inv_opt(
    b: &mut SmtBuilder,
    st: &LocalState,
    plan: &MultiPhasePlan<'_>,
    pk: usize,
    ir_cut: &PhaseIrCut,
    is_exit: bool,
    check_accs: bool,
    tag: &str,
) -> Result<String, TvError> {
    let ir_idx = &ir_cut.idx;
    let ir_accs = &ir_cut.accs;
    let ir_r_lim = &ir_cut.r_lim;
    let ir_mems = &ir_cut.mems;
    let ir_lens = &ir_cut.lens;
    let phase = &plan.cfg.phases[pk];
    let shift = plan.phase_shifts[pk];
    let stride = plan.phase_strides[pk];
    let align_mask = plan.phase_align_masks[pk];
    let mut c = Vec::new();

    if st.rsp_off != plan.rsp_off {
        return Err(TvError::LoweringStructure(
            "phase altered rsp_off".to_owned(),
        ));
    }
    let hw_ri = &st.regs[usize::from(phase.r_i_hw)].bv;
    let shifted_ri = if shift == 0 {
        hw_ri.clone()
    } else {
        bvshl(hw_ri, &bv_u64(u64::from(shift), 64))
    };
    c.push(bveq(ir_idx, &shifted_ri));
    if shift > 0 {
        c.push(bveq(
            &bvlshr(&shifted_ri, &bv_u64(u64::from(shift), 64)),
            hw_ri,
        ));
    }
    if align_mask != 0 {
        c.push(bveq(
            &bvand(ir_idx, &bv_u64(align_mask, 64)),
            &bv_u64(0, 64),
        ));
    }
    c.push(bveq(&st.regs[usize::from(plan.r_lim_hw)].bv, ir_r_lim));
    if phase.bound_reg != plan.r_lim_hw {
        let rlim_scaled = if shift == 0 {
            ir_r_lim.to_owned()
        } else {
            bvlshr(ir_r_lim, &bv_u64(u64::from(shift), 64))
        };
        if phase.is_ule {
            c.push(bvule(&bv_u64(phase.hw_step, 64), &rlim_scaled));
            c.push(bveq(
                &st.regs[usize::from(phase.bound_reg)].bv,
                &bvsub(&rlim_scaled, &bv_u64(phase.hw_step, 64)),
            ));
        } else {
            c.push(bveq(
                &st.regs[usize::from(phase.bound_reg)].bv,
                &rlim_scaled,
            ));
        }
    }
    c.push(bvule(ir_idx, ir_r_lim));
    if is_exit {
        c.push(bvult(&bvsub(ir_r_lim, ir_idx), &bv_u64(stride, 64)));
    } else {
        c.push(bvule(&bv_u64(stride, 64), &bvsub(ir_r_lim, ir_idx)));
    }
    if check_accs {
        for (ai, &si) in plan.shape.acc_slots.iter().enumerate() {
            let ty = plan.cp.carry_slots[si].elem_ty;
            let (ref gprs, ref y_regs) = plan.phase_accs[pk].slot_regs[ai];
            let hw_acc = eval_hw_acc(
                b,
                st,
                gprs,
                y_regs,
                plan.phase_accs[pk].scalar_ymm_mask,
                ty,
                &format!("{tag}_ca{ai}"),
            );
            c.push(val_eq_for_ty(&hw_acc, &ir_accs[ai], ty));
        }
    }
    for &(bi, pr) in &plan.buf_ptr_regs {
        let base = 0x0040_1000u64 + (bi as u64) * 0x10000u64;
        c.push(bveq(&st.regs[usize::from(pr)].bv, &bv_u64(base, 64)));
    }
    for &(bi, loc) in &plan.buf_len_locs {
        c.push(bveq(&st.read_loc(loc)?, &ir_lens[bi]));
    }
    for &(cr, cv) in &plan.const_regs {
        c.push(bveq(&st.regs[usize::from(cr)].bv, &bv_u64(cv, 64)));
    }
    for (&cy, cv) in &plan.const_ymms {
        if (phase.live_in_ymms & (1 << cy)) != 0 {
            c.push(bveq(&st.ymms[usize::from(cy)], cv));
        }
    }
    for (bi, m) in ir_mems.iter().enumerate() {
        if st.mems[bi] != *m {
            c.push(bveq(&st.mems[bi], m));
        }
    }
    Ok(smt_and(&c))
}

pub(super) fn step_ir_n(
    b: &mut SmtBuilder,
    plan: &MultiPhasePlan<'_>,
    cut: &PhaseIrCut,
    n_steps: usize,
    tag: &str,
) -> Result<(String, Vec<String>, Vec<String>, Option<String>), TvError> {
    if n_steps == 0 {
        return Ok((cut.idx.clone(), cut.accs.clone(), cut.mems.clone(), None));
    }
    let body_reg = &plan.ir.regions[plan.cp.body_region];
    let mut extra: Vec<(NodeId, ElemTy, ValueDomain)> = plan
        .cp
        .carry_slots
        .iter()
        .map(|s| (s.arg_node, s.elem_ty, s.elem_ty.natural_domain()))
        .collect();
    for &(nid, ty, dom, _) in &cut.lim_extras {
        extra.push((nid, ty, dom));
    }
    let body_fn =
        slice_function_for_region(plan.ir, false, &extra, &body_reg.nodes, &body_reg.results)?;
    let mut cur_idx = cut.idx.clone();
    let mut cur_accs = cut.accs.clone();
    let mut cur_mems = cut.mems.clone();
    let mut last_cont = None;
    let lim_syms: Vec<String> = cut
        .lim_extras
        .iter()
        .map(|(_, _, _, s)| s.clone())
        .collect();
    for step in 0..n_steps {
        let mut scalars = Vec::new();
        for (slot_idx, slot) in plan.cp.carry_slots.iter().enumerate() {
            if slot.elem_ty.is_mem_token() {
                continue;
            }
            if slot_idx == plan.shape.iv_slot {
                scalars.push(cur_idx.clone());
            } else {
                let ai = plan
                    .shape
                    .acc_slots
                    .iter()
                    .position(|&s| s == slot_idx)
                    .expect("acc");
                scalars.push(cur_accs[ai].clone());
            }
        }
        scalars.extend(lim_syms.iter().cloned());
        let inputs = SharedBvInputs {
            scalar_args: scalars,
            buf_lens: cut.lens.clone(),
            initial_mems: cur_mems,
            host_effects: BTreeMap::new(),
        };
        let step_ir = encode_function_bv(b, &body_fn, &format!("{tag}_st{step}"), &inputs)?;
        last_cont = Some(step_ir.returns[0].clone());
        let mut non_mem_k = 1usize;
        for (slot_idx, slot) in plan.cp.carry_slots.iter().enumerate() {
            if slot.elem_ty.is_mem_token() {
                continue;
            }
            let val = step_ir.returns[non_mem_k].clone();
            non_mem_k += 1;
            if slot_idx == plan.shape.iv_slot {
                cur_idx = val;
            } else {
                let ai = plan
                    .shape
                    .acc_slots
                    .iter()
                    .position(|&s| s == slot_idx)
                    .expect("acc");
                cur_accs[ai] = val;
            }
        }
        cur_mems = step_ir.final_mems;
    }
    Ok((cur_idx, cur_accs, cur_mems, last_cont))
}

fn hw_ret_matches_ir(
    b: &mut SmtBuilder,
    plan: &MultiPhasePlan<'_>,
    st: &LocalState,
    ir_rets: &[String],
    ir_mems: &[String],
    tag: &str,
) -> Vec<String> {
    let hw_rets = extract_hw_returns(b, plan.ir, st, tag);
    let mut conj = Vec::new();
    for (k, (ir_r, hw_r)) in ir_rets.iter().zip(&hw_rets).enumerate() {
        let rty = plan
            .ir
            .return_tys
            .iter()
            .copied()
            .filter(|t| !t.is_mem_token())
            .nth(k)
            .unwrap_or(ElemTy::I64);
        conj.push(val_eq_for_ty(ir_r, hw_r, rty));
    }
    for (bi, decl) in plan.ir.bufs.iter().enumerate() {
        if matches!(decl.access, BufAccess::MutNoAlias) && st.mems[bi] != ir_mems[bi] {
            conj.push(bveq(&st.mems[bi], &ir_mems[bi]));
        }
    }
    conj
}

pub(super) fn check_ret_arms_match(
    b: &mut SmtBuilder,
    plan: &MultiPhasePlan<'_>,
    ret_arms: &[(String, LocalState, usize)],
    cut_from_ir: &dyn Fn(
        &mut SmtBuilder,
        usize,
    ) -> Result<
        (String, Vec<String>, String, Vec<String>, Vec<String>),
        TvError,
    >,
    tag: &str,
) -> Result<Vec<String>, TvError> {
    let mut eqs = Vec::new();
    for (idx, (cond, st, delta)) in ret_arms.iter().enumerate() {
        if st.rsp_off != 0 {
            return Err(TvError::LoweringStructure(format!(
                "unbalanced rsp_off {} at Ret",
                st.rsp_off
            )));
        }
        let (ir_idx, ir_accs, ir_rlim, ir_mems, ir_lens) = cut_from_ir(b, *delta)?;
        let mut exit_slots = vec![bv_u64(0, 64); plan.cp.carry_slots.len()];
        exit_slots[plan.shape.iv_slot] = ir_idx.clone();
        for (ai, &si) in plan.shape.acc_slots.iter().enumerate() {
            exit_slots[si] = ir_accs[ai].clone();
        }
        let (post_fn, post_inputs) = build_theta_post_fn(
            plan.ir,
            plan.cp,
            plan.ctx,
            &[],
            &exit_slots,
            ir_mems,
            ir_lens,
            &[],
            b,
        )?;
        let post_ir = encode_function_bv(b, &post_fn, &format!("{tag}_pir{idx}"), &post_inputs)?;
        let mut conj = vec![bveq(&ir_idx, &ir_rlim)];
        conj.extend(hw_ret_matches_ir(
            b,
            plan,
            st,
            &post_ir.returns,
            &post_ir.final_mems,
            &format!("{tag}_ret{idx}"),
        ));
        eqs.push(smt_ite(cond, &smt_and(&conj), "true"));
    }
    Ok(eqs)
}

pub(super) fn check_gamma_base_ret_arms(
    b: &mut SmtBuilder,
    plan: &MultiPhasePlan<'_>,
    info: &GammaSkipInfo<'_>,
    take_run: &str,
    inputs: &SharedBvInputs,
    ret_arms: &[(String, LocalState, usize)],
    run_eqs: &[String],
    tag: &str,
) -> Result<Vec<String>, TvError> {
    let root_nodes = &plan.ir.regions[plan.ir.root_region].nodes;
    let br_skip = &plan.ir.regions[info.gw.br_skip];
    let mut full_nodes = root_nodes[..plan.ctx.anchor_pos].to_vec();
    full_nodes.extend_from_slice(&br_skip.nodes);
    let mut full_aliases = info.skip_aliases.clone();
    for &nid in &root_nodes[plan.ctx.anchor_pos + 1..] {
        if let Op::Project { owner, index } = plan.ir.nodes[nid].op
            && owner == info.gw.gamma_node
        {
            full_aliases.push((nid, br_skip.results[index]));
        } else {
            full_nodes.push(nid);
        }
    }
    let full_fn = slice_with_arg_aliases(
        plan.ir,
        true,
        &[],
        &full_aliases,
        &full_nodes,
        &plan.ir.regions[plan.ir.root_region].results,
    )?;
    let full_ir = encode_function_bv(b, &full_fn, &format!("{tag}_skfull"), inputs)?;
    let mut eqs = Vec::with_capacity(ret_arms.len());
    for (idx, ((cond, st, _), run_eq)) in ret_arms.iter().zip(run_eqs).enumerate() {
        let skip_conj = hw_ret_matches_ir(
            b,
            plan,
            st,
            &full_ir.returns,
            &full_ir.final_mems,
            &format!("{tag}_skret{idx}"),
        );
        let skip_eq = smt_ite(cond, &smt_and(&skip_conj), "true");
        eqs.push(smt_ite(take_run, run_eq, &skip_eq));
    }
    Ok(eqs)
}
