//! Stride-`k` `MainAndTail` inductive lockstep verification (`Invariant I2`).

use std::collections::{BTreeSet, HashMap};
use std::time::Instant;

use crate::ir::{CmpKind, ElemTy, EquivWitness, Function, Node, NodeId, Op};
use crate::monoid::unwrap_cast_only;
use crate::tv::rvsdg_bv::{EncodedFunctionBv, SharedBvInputs, return_values_equal};
use crate::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, bv_u64, bvadd, bvne, bvsle, bvule, bvult, extract, smt_and,
    smt_not, smt_or,
};
use crate::tv::x86_decode::{ExecState, Z3ProofScope};

use super::frame::{FrameMap, SlotLoc, build_frame_eqs, build_p_inv, synthesize_frame_map};
use super::frame_eval::{
    X86PinLoc, build_x86_pin_eqs, collect_x86_pins, is_x86_loc_unmodified, x86_pin_matches_state,
};
use super::step_ir::{
    IrLoopSlices, assert_slot_domains, conjoin_k_conts, encode_ir_epilogue, encode_ir_k_steps,
};
use super::step_x86::{
    X86LoopSeg, X86SegmentOut, alloc_symbolic_exec_state, merge_arms, merge_ret_arms,
    step_x86_segment,
};
use super::{
    InductiveTvReport, Z3Pool, check_loop_o0_and_o2, check_o3_exit, count_smt_nodes,
    first_body_gamma_split, seed_x86_step_state,
};

fn is_add_one_of(nodes: &[Node], nid: NodeId, arg_id: NodeId) -> bool {
    let mut u = nid;
    for _ in 0..8 {
        if let Op::Cast { val, to, .. } = nodes[u].op
            && to.is_int()
        {
            u = val;
        } else {
            break;
        }
    }
    matches!(
        nodes[u].op,
        Op::Add(l, r)
            if (l == arg_id && matches!(nodes[r].op, Op::ConstInt(1)))
                || (r == arg_id && matches!(nodes[l].op, Op::ConstInt(1)))
    )
}

fn guarded_step_cond(nodes: &[Node], nid: NodeId, arg_id: NodeId) -> Option<NodeId> {
    if let Op::Select { cond, t_val, f_val } = nodes[nid].op
        && f_val == arg_id
        && is_add_one_of(nodes, t_val, arg_id)
    {
        Some(cond)
    } else {
        None
    }
}

fn limit_node_to_smt(
    slices: &IrLoopSlices,
    base_inputs: &SharedBvInputs,
    pro_ir_slots: &[String],
    nid: NodeId,
    depth: u8,
) -> Option<String> {
    if depth > 8 {
        return None;
    }
    let body_fn = &slices.body_step_fn;
    match &body_fn.nodes[nid].op {
        Op::SliceLen(b) => base_inputs.buf_lens.get(usize::from(*b)).cloned(),
        Op::ConstInt(c) => Some(bv_u64(*c as u64, 64)),
        Op::Cast { val, to, .. } if to.is_int() => {
            limit_node_to_smt(slices, base_inputs, pro_ir_slots, *val, depth + 1)
        }
        Op::RegionArg { region, index } if *region == body_fn.root_region => {
            let n_theta = slices.plan.slot_tys.len();
            if *index < n_theta {
                slices
                    .plan
                    .scalar_slots
                    .iter()
                    .position(|&s| s == *index && slices.plan.invariant_slots[s])
                    .map(|pos| pro_ir_slots[pos].clone())
            } else {
                base_inputs.scalar_args.get(*index - n_theta).cloned()
            }
        }
        _ => None,
    }
}

fn recover_guarded_zip_ind_limit(
    slices: &IrLoopSlices,
    base_inputs: &SharedBvInputs,
    pro_ir_slots: &[String],
    frame: &mut FrameMap,
) {
    if frame.ind_slot_pos.is_some() && frame.limit_slot_pos.is_some() {
        return;
    }
    let body_fn = &slices.body_step_fn;
    let breg = &body_fn.regions[body_fn.root_region];
    let nodes = &body_fn.nodes;
    let Some(ind_pos) = frame.ind_slot_pos.or_else(|| {
        slices.plan.scalar_slots.iter().position(|&orig_slot| {
            let arg_id = breg.arguments[orig_slot];
            let res_id = breg.results[orig_slot + 1];
            guarded_step_cond(nodes, res_id, arg_id).is_some()
        })
    }) else {
        return;
    };
    let orig_slot = slices.plan.scalar_slots[ind_pos];
    let arg_id = breg.arguments[orig_slot];
    let res_id = breg.results[orig_slot + 1];

    let mut work = vec![breg.results[0]];
    if let Some(cond) = guarded_step_cond(nodes, res_id, arg_id) {
        work.push(cond);
    }
    let mut visited = BTreeSet::new();
    let mut exprs: Vec<String> = Vec::new();
    if let Some(existing) = &frame.limit_expr {
        exprs.push(existing.clone());
    }
    let mut any_signed = frame.limit_signed;
    while let Some(cur) = work.pop() {
        if !visited.insert(cur) {
            continue;
        }
        match nodes[cur].op {
            Op::BitAnd(a, b) => {
                work.push(a);
                work.push(b);
            }
            Op::Cmp(CmpKind::Ne, a, b) => {
                if matches!(nodes[b].op, Op::ConstInt(0)) {
                    work.push(a);
                } else if matches!(nodes[a].op, Op::ConstInt(0)) {
                    work.push(b);
                }
            }
            Op::Cmp(kind @ (CmpKind::Ult | CmpKind::Lt), l, r) => {
                let lu = unwrap_cast_only(body_fn, l);
                let mut is_iv = lu == arg_id || lu == res_id || is_add_one_of(nodes, lu, arg_id);
                if !is_iv && let Some(c2) = guarded_step_cond(nodes, lu, arg_id) {
                    is_iv = true;
                    work.push(c2);
                }
                if is_iv
                    && let Some(lim_smt) =
                        limit_node_to_smt(slices, base_inputs, pro_ir_slots, r, 0)
                    && !exprs.contains(&lim_smt)
                {
                    any_signed |= kind == CmpKind::Lt;
                    exprs.push(lim_smt);
                }
            }
            _ => {}
        }
    }
    if exprs.is_empty() {
        return;
    }
    let mut combined = exprs[0].clone();
    for e in &exprs[1..] {
        let le = if any_signed {
            bvsle(&combined, e)
        } else {
            bvule(&combined, e)
        };
        combined = format!("(ite {le} {combined} {e})");
    }
    frame.ind_slot_pos = Some(ind_pos);
    frame.limit_expr = Some(combined);
    frame.limit_signed = any_signed;
}

fn push_guarded_disjunction(slices: &mut Vec<String>, guard: &str, bad_preds: Vec<String>) {
    if bad_preds.is_empty() {
        return;
    }
    let body = if bad_preds.len() == 1 {
        bad_preds.into_iter().next().expect("len == 1")
    } else {
        smt_or(&bad_preds)
    };
    if guard == "true" {
        slices.push(body);
    } else {
        slices.push(smt_and(&[guard.to_owned(), body]));
    }
}

fn push_ret_eq_bad_preds(
    bad_preds: &mut Vec<String>,
    ret_tys: &[ElemTy],
    ir_rets: &[String],
    x_rets: &[String],
    ir_mems: &[String],
    x_mems: &[String],
) {
    for ((ir_r, x_r), &ty) in ir_rets.iter().zip(x_rets.iter()).zip(ret_tys.iter()) {
        bad_preds.push(smt_not(&return_values_equal(ir_r, x_r, ty)));
    }
    for (im, xm) in ir_mems.iter().zip(x_mems.iter()) {
        if im != xm {
            bad_preds.push(bvne(im, xm));
        }
    }
}

fn push_o1_hdr_bad_preds(
    b: &mut SmtBuilder,
    bad_preds: &mut Vec<String>,
    slices: &IrLoopSlices,
    enter_cond: &str,
    pro_ir_slots: &[String],
    cut_ir_slots: &[String],
    cut_ir_mems: &[String],
    frame: &FrameMap,
    st: &ExecState,
    tag: &str,
) {
    for eq in build_frame_eqs(b, slices, frame, cut_ir_slots, st, tag) {
        bad_preds.push(smt_not(&eq));
    }
    for (im, xm) in cut_ir_mems.iter().zip(st.mems.iter()) {
        if im != xm {
            bad_preds.push(bvne(im, xm));
        }
    }
    for pred in build_p_inv(slices, frame, enter_cond, pro_ir_slots, cut_ir_slots, &[]) {
        if pred != "true" {
            bad_preds.push(smt_not(&pred));
        }
    }
    for eq in build_x86_pin_eqs(&frame.x86_pins, st) {
        bad_preds.push(smt_not(&eq));
    }
}

pub(super) fn check_o1_base(
    pool: &Z3Pool,
    base_builder: &SmtBuilder,
    ir: &Function,
    slices: &IrLoopSlices,
    frame_main: &FrameMap,
    tail_frame: Option<(usize, &FrameMap)>,
    enter_cond: &str,
    pro_ir_slots: &[String],
    pro_ir_mems: &[String],
    zt_out: Option<&EncodedFunctionBv>,
    pro_x86_out: &X86SegmentOut,
    loop_hdr_pc: usize,
    simd_bv: bool,
) -> Result<(TvVerdict, usize), TvError> {
    check_o1_base_with_pre_tail(
        pool,
        base_builder,
        ir,
        slices,
        frame_main,
        tail_frame,
        enter_cond,
        pro_ir_slots,
        pro_ir_mems,
        zt_out,
        pro_x86_out,
        loop_hdr_pc,
        None,
        simd_bv,
    )
}

fn check_o1_base_with_pre_tail(
    pool: &Z3Pool,
    base_builder: &SmtBuilder,
    ir: &Function,
    slices: &IrLoopSlices,
    frame_main: &FrameMap,
    tail_frame: Option<(usize, &FrameMap)>,
    enter_cond: &str,
    pro_ir_slots: &[String],
    pro_ir_mems: &[String],
    zt_out: Option<&EncodedFunctionBv>,
    pro_x86_out: &X86SegmentOut,
    loop_hdr_pc: usize,
    pre_tail_ctx: Option<(&SharedBvInputs, usize)>,
    simd_bv: bool,
) -> Result<(TvVerdict, usize), TvError> {
    let mut b = base_builder.clone();
    let mut slices_o1 = Vec::new();
    let traps_pro = if pro_x86_out.trap_conds.is_empty() {
        "false".to_owned()
    } else {
        smt_or(&pro_x86_out.trap_conds)
    };
    let hdr_arms = pro_x86_out.stop_exits.get(&loop_hdr_pc).ok_or_else(|| {
        TvError::LoweringStructure("x86 prologue never reaches loop header".to_owned())
    })?;
    let (has_main, pro_main_st) = merge_arms(&mut b, "o1_enter", hdr_arms)?;
    let tail_opt = if let Some((t_pc, t_frame)) = tail_frame
        && let Some(t_arms) = pro_x86_out.stop_exits.get(&t_pc)
    {
        let (ht, st) = merge_arms(&mut b, "o1_tail", t_arms)?;
        Some((ht, st, t_frame))
    } else {
        None
    };
    let (has_ret_pro, ret_pro_x86, mem_pro_x86) =
        merge_ret_arms(&mut b, ir, "o1_zt", &pro_x86_out.ret_arms);
    let any_hdr = match &tail_opt {
        Some((ht, _, _)) => smt_or(&[has_main.clone(), ht.clone()]),
        None => has_main.clone(),
    };
    let ret_tys: Vec<ElemTy> = ir
        .return_tys
        .iter()
        .copied()
        .filter(|t| !t.is_mem_token())
        .collect();
    let pre_tail_inputs = pre_tail_ctx.and_then(|(bi, stride)| {
        let multi_arm = tail_frame.is_some_and(|(t_pc, _)| {
            pro_x86_out.stop_exits.get(&t_pc).is_some_and(|arms| {
                arms.len() >= 2
                    && arms.windows(2).any(|w| {
                        w[0].1
                            .regs
                            .iter()
                            .zip(&w[1].1.regs)
                            .any(|(a, b)| a.bv != b.bv)
                    })
            })
        });
        let merged_ind_probe = frame_main.ind_slot_pos.is_some_and(|ind_pos| {
            matches!(
                (
                    frame_main.slot_locs.get(ind_pos),
                    tail_opt.as_ref().and_then(|(_, _, tf)| tf.slot_locs.get(ind_pos)),
                ),
                (Some(SlotLoc::Gpr(rm)), Some(SlotLoc::Gpr(rt)))
                    if tail_opt.as_ref().unwrap().1.regs[usize::from(*rt)].bv
                        != pro_main_st.regs[usize::from(*rm)].bv
            )
        });
        let tail_touches_xmm = tail_opt.as_ref().is_some_and(|(_, t_st, _)| {
            t_st.ymms
                .iter()
                .any(|y| y.starts_with("xpro_") || y.starts_with("o1_tail_mg_ymm"))
        });
        let has_probe = stride == 32 && tail_touches_xmm && (multi_arm || merged_ind_probe);
        has_probe.then_some(bi)
    });

    if let Some(base_inputs) = pre_tail_inputs {
        if enter_cond != "true" {
            let not_enter = smt_not(enter_cond);
            let mut bad_not_enter = vec![traps_pro.clone(), any_hdr.clone(), smt_not(&has_ret_pro)];
            if let Some(zt) = zt_out {
                push_ret_eq_bad_preds(
                    &mut bad_not_enter,
                    &ret_tys,
                    &zt.returns,
                    &ret_pro_x86,
                    &zt.final_mems,
                    &mem_pro_x86,
                );
            }
            push_guarded_disjunction(&mut slices_o1, &not_enter, bad_not_enter);
        }
        push_guarded_disjunction(
            &mut slices_o1,
            enter_cond,
            vec![traps_pro, smt_not(&smt_or(&[any_hdr, has_ret_pro.clone()]))],
        );

        let (ht, t_st, t_frame) = tail_opt.as_ref().expect("tail_opt checked above");
        let enter_main = smt_and(&[enter_cond.to_owned(), has_main.clone()]);
        let mut bad_main = vec![ht.clone(), has_ret_pro.clone()];
        push_o1_hdr_bad_preds(
            &mut b,
            &mut bad_main,
            slices,
            enter_cond,
            pro_ir_slots,
            pro_ir_slots,
            pro_ir_mems,
            frame_main,
            &pro_main_st,
            "o1",
        );
        push_guarded_disjunction(&mut slices_o1, &enter_main, bad_main);

        let lim_bv_opt = frame_main
            .limit_slot_pos
            .map(|lim_pos| &pro_ir_slots[lim_pos])
            .or(frame_main.limit_expr.as_ref());
        let (Some(ind_pos), Some(lim_bv)) = (frame_main.ind_slot_pos, lim_bv_opt) else {
            return Err(TvError::LoweringStructure(
                "16B pre-tail probe requires induction and limit expressions".to_owned(),
            ));
        };
        let i0 = &pro_ir_slots[ind_pos];
        let step_end_16 = bvadd(i0, &bv_u64(16, 64));
        let no_ovf_16 = bvult(i0, &step_end_16);
        let in_lim_16 = if frame_main.limit_signed {
            bvsle(&step_end_16, lim_bv)
        } else {
            bvule(&step_end_16, lim_bv)
        };
        let has_16_ir = b.define_bool("o1_has16", &smt_and(&[no_ovf_16, in_lim_16]));
        let enter_non_main = smt_and(&[enter_cond.to_owned(), smt_not(&has_main)]);

        let enter_tail_0 = smt_and(&[enter_non_main.clone(), smt_not(&has_16_ir)]);
        let mut bad_tail_0 = vec![smt_not(ht), has_ret_pro.clone()];
        push_o1_hdr_bad_preds(
            &mut b,
            &mut bad_tail_0,
            slices,
            enter_cond,
            pro_ir_slots,
            pro_ir_slots,
            pro_ir_mems,
            t_frame,
            t_st,
            "o1t0",
        );
        push_guarded_disjunction(&mut slices_o1, &enter_tail_0, bad_tail_0);

        let enter_16 = smt_and(&[enter_non_main, has_16_ir]);
        let steps_16 = encode_ir_k_steps(
            &mut b,
            slices,
            base_inputs,
            pro_ir_slots,
            pro_ir_mems,
            16,
            "o1_pre16",
        )?;
        if !steps_16.bound_preconds.is_empty() {
            slices_o1.push(smt_and(&[
                enter_16.clone(),
                smt_not(&smt_and(&steps_16.bound_preconds)),
            ]));
        }
        let cont_16 = conjoin_k_conts(&steps_16.step_conts);
        let enter_16_cont = smt_and(&[enter_16.clone(), cont_16.clone()]);
        let mut bad_16_cont = vec![smt_not(ht), has_ret_pro.clone()];
        push_o1_hdr_bad_preds(
            &mut b,
            &mut bad_16_cont,
            slices,
            enter_cond,
            pro_ir_slots,
            &steps_16.next_slots,
            &steps_16.next_mems,
            t_frame,
            t_st,
            "o1t16",
        );
        push_guarded_disjunction(&mut slices_o1, &enter_16_cont, bad_16_cont);

        let enter_16_exit = smt_and(&[enter_16, smt_not(&cont_16)]);
        let mut bad_16_exit = vec![ht.clone(), smt_not(&has_ret_pro)];
        let epi_16 = encode_ir_epilogue(
            &mut b,
            slices,
            base_inputs,
            &steps_16.next_slots,
            &steps_16.next_mems,
            "o1_pre16_epi",
        )?;
        push_ret_eq_bad_preds(
            &mut bad_16_exit,
            &ret_tys,
            &epi_16.returns,
            &ret_pro_x86,
            &epi_16.final_mems,
            &mem_pro_x86,
        );
        push_guarded_disjunction(&mut slices_o1, &enter_16_exit, bad_16_exit);
    } else {
        if enter_cond != "true" {
            push_guarded_disjunction(
                &mut slices_o1,
                enter_cond,
                vec![traps_pro.clone(), smt_not(&any_hdr), has_ret_pro.clone()],
            );
            let not_enter = smt_not(enter_cond);
            let mut bad_not_enter = vec![traps_pro, any_hdr, smt_not(&has_ret_pro)];
            if let Some(zt) = zt_out {
                push_ret_eq_bad_preds(
                    &mut bad_not_enter,
                    &ret_tys,
                    &zt.returns,
                    &ret_pro_x86,
                    &zt.final_mems,
                    &mem_pro_x86,
                );
            }
            push_guarded_disjunction(&mut slices_o1, &not_enter, bad_not_enter);
        } else {
            slices_o1.push(smt_or(&[traps_pro, smt_not(&any_hdr), has_ret_pro]));
        }

        let enter_main = smt_and(&[enter_cond.to_owned(), has_main]);
        let mut bad_main = Vec::new();
        push_o1_hdr_bad_preds(
            &mut b,
            &mut bad_main,
            slices,
            enter_cond,
            pro_ir_slots,
            pro_ir_slots,
            pro_ir_mems,
            frame_main,
            &pro_main_st,
            "o1",
        );
        push_guarded_disjunction(&mut slices_o1, &enter_main, bad_main);
        if let Some((ht, t_st, t_frame)) = tail_opt {
            let enter_tail = smt_and(&[enter_cond.to_owned(), ht]);
            let mut bad_tail = Vec::new();
            push_o1_hdr_bad_preds(
                &mut b,
                &mut bad_tail,
                slices,
                enter_cond,
                pro_ir_slots,
                pro_ir_slots,
                pro_ir_mems,
                t_frame,
                &t_st,
                "o1t",
            );
            push_guarded_disjunction(&mut slices_o1, &enter_tail, bad_tail);
        }
    }

    let nodes = count_smt_nodes(&b);
    let script = b.render_body(pool.timeout_ms());
    let verdict = pool.check_slices_push_pop(&script, &slices_o1, simd_bv)?;
    Ok((verdict, nodes))
}

fn check_main_o0_and_o2(
    pool: &Z3Pool,
    base_builder: &SmtBuilder,
    ir: &Function,
    equiv: &EquivWitness,
    code_bytes: &[u8],
    code_len: usize,
    base_inputs: &SharedBvInputs,
    slices: &IrLoopSlices,
    enter_cond: &str,
    enter_limit: Option<&str>,
    pro_ir_slots: &[String],
    pro_x86_main: &ExecState,
    pro_ir_mems: &[String],
    main_seg: &X86LoopSeg,
    tail_seg: &X86LoopSeg,
    pro_tail_arms: Option<&[(String, ExecState)]>,
    stride: usize,
    simd_bv: bool,
) -> Result<(TvVerdict, FrameMap, FrameMap, usize, usize), TvError> {
    let mut step_b = base_builder.clone();
    let sym_mems: Vec<String> = (0..ir.bufs.len())
        .map(|b_id| step_b.declare_array(&format!("cut_mem_{b_id}")))
        .collect();
    let sym_ir_slots: Vec<String> = (0..slices.plan.scalar_slots.len())
        .map(|pos| step_b.declare_bv(&format!("cut_ir_{pos}"), 64))
        .collect();
    assert_slot_domains(&mut step_b, slices, &sym_ir_slots);
    let (sym_x86, ptr_invs) =
        alloc_symbolic_exec_state(&mut step_b, ir, pro_x86_main, sym_mems.clone(), "cut_x");

    let pre_pro_script = base_builder.render_body(pool.timeout_ms());
    let mut ir_probe = step_b.clone();
    let k_out_p = encode_ir_k_steps(
        &mut ir_probe,
        slices,
        base_inputs,
        &sym_ir_slots,
        &sym_mems,
        stride,
        "st_ir",
    )?;
    let ir_step_script = ir_probe.render_body(pool.timeout_ms());

    let mut x_probe = step_b.clone();
    let x_out_p = step_x86_segment(
        &mut x_probe,
        ir,
        code_bytes,
        code_len,
        base_inputs,
        vec![("true".to_owned(), sym_x86.clone())],
        main_seg.header_pc,
        Some(main_seg.header_pc),
        &main_seg.exit_pcs,
        "st_x",
    )?;
    if x_out_p.backedge_arms.is_empty() {
        return Err(TvError::LoweringStructure(
            "x86 main loop body has no backedge arm".to_owned(),
        ));
    }
    let (_cont_p, next_x_p) = merge_arms(&mut x_probe, "o2_back", &x_out_p.backedge_arms)?;
    let x86_step_script = x_probe.render_body(pool.timeout_ms());

    let mut frame_main = synthesize_frame_map(
        ir,
        equiv,
        slices,
        &pre_pro_script,
        enter_cond,
        pro_ir_slots,
        pro_x86_main,
        pro_ir_mems,
        &ir_step_script,
        &sym_ir_slots,
        &sym_mems,
        &k_out_p.next_slots,
        &k_out_p.next_mems,
        &x86_step_script,
        &sym_x86,
        &sym_mems,
        &next_x_p,
        stride,
    )?;
    if frame_main.limit_slot_pos.is_none() {
        frame_main.limit_expr = enter_limit.map(str::to_owned);
    }
    recover_guarded_zip_ind_limit(slices, base_inputs, pro_ir_slots, &mut frame_main);
    frame_main.x86_pins = collect_x86_pins(pro_x86_main, &sym_x86, &next_x_p, None);
    let mut frame_tail = FrameMap {
        stride: 1,
        ..frame_main.clone()
    };

    let mut o0_b = step_b.clone();
    for p in build_p_inv(
        slices,
        &frame_main,
        enter_cond,
        pro_ir_slots,
        &sym_ir_slots,
        &ptr_invs,
    ) {
        step_b.assert(&p);
    }
    let sym_x86_step =
        seed_x86_step_state(&mut step_b, slices, &frame_main, &sym_ir_slots, &sym_x86);
    let k_out = encode_ir_k_steps(
        &mut step_b,
        slices,
        base_inputs,
        &sym_ir_slots,
        &sym_mems,
        stride,
        "st_ir",
    )?;
    let x_seg = step_x86_segment(
        &mut step_b,
        ir,
        code_bytes,
        code_len,
        base_inputs,
        vec![("true".to_owned(), sym_x86_step.clone())],
        main_seg.header_pc,
        Some(main_seg.header_pc),
        &main_seg.exit_pcs,
        "st_x",
    )?;
    let (cont_x86, next_x86) = merge_arms(&mut step_b, "o2_back", &x_seg.backedge_arms)?;
    if next_x86.rsp_off != pro_x86_main.rsp_off {
        return Err(TvError::LoweringStructure(
            "x86 main loop modifies rsp_off across iteration".to_owned(),
        ));
    }

    let mut bridge_tail_arms: Vec<(String, ExecState)> = Vec::new();
    let mut bridge_ret_arms = x_seg.ret_arms.clone();
    let mut bridge_traps = x_seg.trap_conds.clone();
    let mut bridge_insns = x_seg.decoded_insns;
    let tail_stop: BTreeSet<usize> = [tail_seg.header_pc].into_iter().collect();
    for (&exit_pc, arms) in &x_seg.stop_exits {
        if exit_pc == tail_seg.header_pc {
            bridge_tail_arms.extend(arms.iter().cloned());
        } else {
            let br = step_x86_segment(
                &mut step_b,
                ir,
                code_bytes,
                code_len,
                base_inputs,
                arms.clone(),
                exit_pc,
                None,
                &tail_stop,
                &format!("br_{exit_pc}"),
            )?;
            bridge_insns += br.decoded_insns;
            bridge_traps.extend(br.trap_conds);
            bridge_ret_arms.extend(br.ret_arms);
            if let Some(t_arms) = br.stop_exits.get(&tail_seg.header_pc) {
                bridge_tail_arms.extend(t_arms.iter().cloned());
            }
        }
    }

    for eq in build_frame_eqs(
        &mut o0_b,
        slices,
        &frame_main,
        &sym_ir_slots,
        &sym_x86,
        "inv_c",
    ) {
        o0_b.assert(&eq);
    }
    for eq in build_frame_eqs(
        &mut step_b,
        slices,
        &frame_main,
        &sym_ir_slots,
        &sym_x86,
        "inv_c",
    ) {
        step_b.assert(&eq);
    }
    for p in build_p_inv(
        slices,
        &frame_main,
        enter_cond,
        pro_ir_slots,
        &sym_ir_slots,
        &ptr_invs,
    ) {
        o0_b.assert(&p);
    }
    for eq in build_x86_pin_eqs(&frame_main.x86_pins, &sym_x86) {
        o0_b.assert(&eq);
        step_b.assert(&eq);
    }
    for bp in &k_out.bound_preconds {
        o0_b.assert(bp);
        step_b.assert(bp);
    }

    // (O0 Non-Vacuity)
    let o0_nodes = count_smt_nodes(&o0_b);
    let o0_script = o0_b.render_body(pool.timeout_ms());
    match pool.check_slices_push_pop(&o0_script, &["true".to_owned()], simd_bv)? {
        TvVerdict::Counterexample(_) => {}
        TvVerdict::ProvenEquivalent => {
            return Ok((
                TvVerdict::Unknown("vacuous_invariant".to_owned()),
                frame_main,
                frame_tail,
                o0_nodes,
                bridge_insns,
            ));
        }
        TvVerdict::Unknown(u) => {
            return Ok((
                TvVerdict::Unknown(u),
                frame_main,
                frame_tail,
                o0_nodes,
                bridge_insns,
            ));
        }
    }

    let cont_ir = conjoin_k_conts(&k_out.step_conts);
    let not_cont_x86 = smt_not(&cont_x86);
    let mut o2_slices = Vec::new();
    if !bridge_traps.is_empty() {
        o2_slices.push(smt_or(&bridge_traps));
    }
    o2_slices.push(smt_and(&[cont_x86.clone(), smt_not(&cont_ir)]));

    for p in build_p_inv(
        slices,
        &frame_main,
        enter_cond,
        pro_ir_slots,
        &k_out.next_slots,
        &[],
    ) {
        if p != "true" {
            o2_slices.push(smt_and(&[cont_x86.clone(), smt_not(&p)]));
        }
    }
    let pin_back_fails: Vec<String> = build_x86_pin_eqs(&frame_main.x86_pins, &next_x86)
        .into_iter()
        .map(|eq| step_b.normalize_term(&smt_and(&[cont_x86.clone(), smt_not(&eq)]), None))
        .filter(|s| s != "false")
        .collect();
    if !pin_back_fails.is_empty() {
        o2_slices.push(smt_or(&pin_back_fails));
    }
    let branches: Vec<String> = match first_body_gamma_split(slices, &step_b, "st_ir") {
        Some([b1, b0]) => vec![b1, b0],
        None => vec!["true".to_owned()],
    };
    let mut post_conds: Vec<(String, Vec<String>)> = Vec::new();
    let mut post_cond_idx: HashMap<String, usize> = HashMap::new();
    let inv_mc = build_frame_eqs(
        &mut step_b,
        slices,
        &frame_main,
        &k_out.next_slots,
        &next_x86,
        "inv_mc",
    );
    if branches.len() == 1 {
        for eq in &inv_mc {
            push_post_cond(
                &step_b,
                &mut post_conds,
                &mut post_cond_idx,
                &cont_x86,
                smt_not(eq),
            );
        }
        for (im, xm) in k_out.next_mems.iter().zip(next_x86.mems.iter()) {
            if im != xm {
                push_post_cond(
                    &step_b,
                    &mut post_conds,
                    &mut post_cond_idx,
                    &cont_x86,
                    bvne(im, xm),
                );
            }
        }
    } else {
        for b_pred in &branches {
            let g = smt_and(&[cont_x86.clone(), b_pred.clone()]);
            for eq in &inv_mc {
                o2_slices.push(smt_and(&[g.clone(), smt_not(eq)]));
            }
            for (im, xm) in k_out.next_mems.iter().zip(next_x86.mems.iter()) {
                if im != xm {
                    o2_slices.push(smt_and(&[g.clone(), bvne(im, xm)]));
                }
            }
        }
    }

    let (has_br_tail, br_tail_st) = if bridge_tail_arms.is_empty() {
        ("false".to_owned(), None)
    } else {
        let (ht, st) = merge_arms(&mut step_b, "br_tail", &bridge_tail_arms)?;
        (ht, Some(st))
    };
    let pro_tail_st = match pro_tail_arms {
        Some(arms) if !arms.is_empty() => Some(merge_arms(&mut step_b, "pro_tail_pin", arms)?.1),
        _ => None,
    };
    let (has_br_ret, br_ret_x86, br_mem_x86) = if bridge_ret_arms.is_empty() {
        ("false".to_owned(), Vec::new(), Vec::new())
    } else {
        merge_ret_arms(&mut step_b, ir, "br_ret", &bridge_ret_arms)
    };
    o2_slices.push(smt_and(&[
        not_cont_x86,
        smt_not(&smt_or(&[has_br_tail.clone(), has_br_ret.clone()])),
    ]));

    if br_tail_st.is_some() || pro_tail_st.is_some() {
        let mut kept_tail_pins = Vec::with_capacity(frame_tail.x86_pins.len());
        for (loc, pro_bv) in frame_tail.x86_pins.drain(..) {
            let ok_br = br_tail_st
                .as_ref()
                .is_none_or(|t_st| is_x86_loc_unmodified(&loc, &sym_x86_step, t_st, None));
            let ok_pro = pro_tail_st
                .as_ref()
                .is_none_or(|pt| x86_pin_matches_state(&loc, &pro_bv, pt));
            if ok_br && ok_pro {
                kept_tail_pins.push((loc, pro_bv));
            } else if let X86PinLoc::Ymm(r) = loc {
                if let Some(arms) = pro_tail_arms
                    && !arms.is_empty()
                {
                    let ri = usize::from(r);
                    let all_init = arms
                        .iter()
                        .all(|(_, st)| !st.ymms[ri].starts_with("byte_init_ymm"));
                    let same_ymm = arms.windows(2).all(|w| w[0].1.ymms[ri] == w[1].1.ymms[ri]);
                    if all_init && same_ymm {
                        kept_tail_pins
                            .push((X86PinLoc::XmmLo32(r), extract(31, 0, &arms[0].1.ymms[ri])));
                    }
                } else {
                    kept_tail_pins.push((X86PinLoc::XmmLo32(r), extract(31, 0, &pro_bv)));
                }
            }
        }
        frame_tail.x86_pins = kept_tail_pins;
    }

    if let Some(t_st) = br_tail_st {
        o2_slices.push(smt_and(&[has_br_tail.clone(), smt_not(&cont_ir)]));
        for p in build_p_inv(
            slices,
            &frame_tail,
            enter_cond,
            pro_ir_slots,
            &k_out.next_slots,
            &[],
        ) {
            if p != "true" {
                o2_slices.push(smt_and(&[has_br_tail.clone(), smt_not(&p)]));
            }
        }
        let pin_tail_fails: Vec<String> = build_x86_pin_eqs(&frame_tail.x86_pins, &t_st)
            .into_iter()
            .map(|eq| step_b.normalize_term(&smt_and(&[has_br_tail.clone(), smt_not(&eq)]), None))
            .filter(|s| s != "false")
            .collect();
        if !pin_tail_fails.is_empty() {
            o2_slices.push(smt_or(&pin_tail_fails));
        }
        for eq in build_frame_eqs(
            &mut step_b,
            slices,
            &frame_tail,
            &k_out.next_slots,
            &t_st,
            "inv_mt",
        ) {
            push_post_cond(
                &step_b,
                &mut post_conds,
                &mut post_cond_idx,
                &has_br_tail,
                smt_not(&eq),
            );
        }
        for (im, xm) in k_out.next_mems.iter().zip(t_st.mems.iter()) {
            if im != xm {
                push_post_cond(
                    &step_b,
                    &mut post_conds,
                    &mut post_cond_idx,
                    &has_br_tail,
                    bvne(im, xm),
                );
            }
        }
    }
    if !bridge_ret_arms.is_empty() {
        let ir_epi = encode_ir_epilogue(
            &mut step_b,
            slices,
            base_inputs,
            &k_out.next_slots,
            &k_out.next_mems,
            "m_epi",
        )?;
        o2_slices.push(smt_and(&[has_br_ret.clone(), cont_ir]));
        let ret_tys: Vec<ElemTy> = ir
            .return_tys
            .iter()
            .copied()
            .filter(|t| !t.is_mem_token())
            .collect();
        for ((ir_r, x_r), &ty) in ir_epi
            .returns
            .iter()
            .zip(br_ret_x86.iter())
            .zip(ret_tys.iter())
        {
            push_post_cond(
                &step_b,
                &mut post_conds,
                &mut post_cond_idx,
                &has_br_ret,
                smt_not(&return_values_equal(ir_r, x_r, ty)),
            );
        }
        for (im, xm) in ir_epi.final_mems.iter().zip(br_mem_x86.iter()) {
            if im != xm {
                push_post_cond(
                    &step_b,
                    &mut post_conds,
                    &mut post_cond_idx,
                    &has_br_ret,
                    bvne(im, xm),
                );
            }
        }
    }
    for (cond, guards) in post_conds {
        o2_slices.push(smt_and(&[smt_or(&guards), cond]));
    }

    let o2_nodes = count_smt_nodes(&step_b);
    let verdict = run_o2_slices(pool, &step_b, o2_slices, simd_bv)?;
    Ok((verdict, frame_main, frame_tail, o2_nodes, bridge_insns))
}

pub(super) fn run_o2_slices(
    pool: &Z3Pool,
    step_b: &SmtBuilder,
    o2_slices: Vec<String>,
    simd_bv: bool,
) -> Result<TvVerdict, TvError> {
    let o2_script = step_b.render_body(pool.timeout_ms());
    let kept_slices: Vec<String> = o2_slices
        .into_iter()
        .map(|s| step_b.normalize_term(&s, None))
        .filter(|s| s != "false")
        .collect();
    let should_coi_prune = (o2_script.contains("(_ FloatingPoint")
        || (o2_script.contains("(Array ") && kept_slices.len() >= 2))
        && !kept_slices.is_empty()
        && kept_slices.iter().all(|s| !s.starts_with("(= "));
    let (eff_script, eff_slices) = if should_coi_prune {
        coi_prune_o2_slices(&o2_script, &kept_slices).unwrap_or((o2_script, kept_slices))
    } else {
        (o2_script, kept_slices)
    };
    let eff_slices: Vec<String> = eff_slices.into_iter().filter(|s| s != "false").collect();
    let use_parallel = simd_bv
        || eff_script.contains("(_ FloatingPoint")
        || (eff_slices.len() > 4 && eff_script.contains("(Array ") && eff_script.len() > 8_192);
    if use_parallel {
        pool.check_slices_parallel(&eff_script, &eff_slices, simd_bv)
    } else {
        pool.check_slices_push_pop(&eff_script, &eff_slices, simd_bv)
    }
}

fn coi_prune_o2_slices(base: &str, slices: &[String]) -> Option<(String, Vec<String>)> {
    let mut tagged = String::with_capacity(base.len() + slices.len() * 128);
    tagged.push_str(base);
    for sl in slices {
        tagged.push_str("(assert ");
        tagged.push_str(sl);
        tagged.push_str(")\n");
    }
    let pruned = crate::tv::smt2_prune::prune_and_ackermannize(&tagged);
    let mut lines: Vec<&str> = pruned.lines().collect();
    if lines.len() < slices.len() {
        return None;
    }
    let split_at = lines.len() - slices.len();
    let tail = lines.split_off(split_at);
    let mut out_slices = Vec::with_capacity(slices.len());
    for line in tail {
        let inner = line.strip_prefix("(assert ")?.strip_suffix(')')?;
        out_slices.push(inner.to_owned());
    }
    let mut out_base = lines.join("\n");
    out_base.push('\n');
    Some((out_base, out_slices))
}

fn push_post_cond(
    builder: &SmtBuilder,
    out: &mut Vec<(String, Vec<String>)>,
    idx_map: &mut HashMap<String, usize>,
    guard: &str,
    raw_cond: String,
) {
    let cond = builder.normalize_term(&raw_cond, None);
    if cond == "false" {
        return;
    }
    if let Some(&idx) = idx_map.get(&cond) {
        let guards = &mut out[idx].1;
        if !guards.iter().any(|g| g == guard) {
            guards.push(guard.to_owned());
        }
    } else {
        idx_map.insert(cond.clone(), out.len());
        out.push((cond, vec![guard.to_owned()]));
    }
}

pub(super) fn verify_main_and_tail(
    pool: &Z3Pool,
    t0: Instant,
    base_b: &SmtBuilder,
    ir: &Function,
    equiv: &EquivWitness,
    code_bytes: &[u8],
    code_len: usize,
    base_inputs: &SharedBvInputs,
    slices: &IrLoopSlices,
    enter_cond: &str,
    enter_limit: Option<&str>,
    pro_ir_slots: &[String],
    pro_ir_mems: &[String],
    zt_out: Option<&EncodedFunctionBv>,
    pro_x86_out: &X86SegmentOut,
    pro_x86_main: &ExecState,
    main: &X86LoopSeg,
    tail: &X86LoopSeg,
    stride: usize,
    simd_bv: bool,
) -> Result<InductiveTvReport, TvError> {
    let (m_verdict, frame_main, frame_tail, m_nodes, m_insns) = check_main_o0_and_o2(
        pool,
        base_b,
        ir,
        equiv,
        code_bytes,
        code_len,
        base_inputs,
        slices,
        enter_cond,
        enter_limit,
        pro_ir_slots,
        pro_x86_main,
        pro_ir_mems,
        main,
        tail,
        pro_x86_out
            .stop_exits
            .get(&tail.header_pc)
            .map(Vec::as_slice),
        stride,
        simd_bv,
    )?;
    if m_verdict != TvVerdict::ProvenEquivalent {
        return Ok(InductiveTvReport {
            verdict: m_verdict,
            proof_scope: Z3ProofScope::UniversalQFBV,
            smt_node_count: m_nodes,
            decoded_insns: pro_x86_out.decoded_insns + m_insns,
            z3_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
        });
    }

    let (o1_verdict, o1_nodes) = check_o1_base_with_pre_tail(
        pool,
        base_b,
        ir,
        slices,
        &frame_main,
        Some((tail.header_pc, &frame_tail)),
        enter_cond,
        pro_ir_slots,
        pro_ir_mems,
        zt_out,
        pro_x86_out,
        main.header_pc,
        Some((base_inputs, stride)),
        simd_bv,
    )?;
    if o1_verdict != TvVerdict::ProvenEquivalent {
        return Ok(InductiveTvReport {
            verdict: o1_verdict,
            proof_scope: Z3ProofScope::UniversalQFBV,
            smt_node_count: m_nodes + o1_nodes,
            decoded_insns: pro_x86_out.decoded_insns + m_insns,
            z3_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
        });
    }

    let (t_verdict, frame_tail_checked, t_nodes, t_insns) = check_loop_o0_and_o2(
        pool,
        base_b,
        ir,
        equiv,
        code_bytes,
        code_len,
        base_inputs,
        slices,
        enter_cond,
        enter_limit,
        pro_ir_slots,
        pro_x86_main,
        pro_ir_mems,
        tail,
        1,
        simd_bv,
        Some(frame_tail),
    )?;
    if t_verdict != TvVerdict::ProvenEquivalent {
        return Ok(InductiveTvReport {
            verdict: t_verdict,
            proof_scope: Z3ProofScope::UniversalQFBV,
            smt_node_count: m_nodes + o1_nodes + t_nodes,
            decoded_insns: pro_x86_out.decoded_insns + m_insns + t_insns,
            z3_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
        });
    }

    if tail.exit_pcs.len() > 1 {
        return Ok(InductiveTvReport {
            verdict: t_verdict,
            proof_scope: Z3ProofScope::UniversalQFBV,
            smt_node_count: m_nodes + o1_nodes + t_nodes,
            decoded_insns: pro_x86_out.decoded_insns + m_insns + t_insns,
            z3_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
        });
    }
    let exit_pc = *tail
        .exit_pcs
        .iter()
        .next()
        .ok_or_else(|| TvError::LoweringStructure("missing tail exit PC".to_owned()))?;
    let (o3_verdict, o3_nodes, epi_insns) = check_o3_exit(
        pool,
        base_b,
        ir,
        code_bytes,
        code_len,
        base_inputs,
        slices,
        &frame_tail_checked,
        enter_cond,
        pro_ir_slots,
        pro_x86_main,
        exit_pc,
        simd_bv,
    )?;

    Ok(InductiveTvReport {
        verdict: o3_verdict,
        proof_scope: Z3ProofScope::UniversalQFBV,
        smt_node_count: m_nodes + o1_nodes + t_nodes + o3_nodes,
        decoded_insns: pro_x86_out.decoded_insns + m_insns + t_insns + epi_insns,
        z3_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
    })
}
