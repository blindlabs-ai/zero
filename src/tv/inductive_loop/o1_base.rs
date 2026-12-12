//! `O(1)` inductive base and pre-tail verification helpers for `MainAndTail`.

use crate::ir::{ElemTy, Function};
use crate::tv::rvsdg_bv::{EncodedFunctionBv, SharedBvInputs, return_values_equal};
use crate::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, bv_u64, bvadd, bvne, bvsle, bvule, bvult, smt_and, smt_not,
    smt_or,
};
use crate::tv::x86_decode::ExecState;

use super::frame::{FrameMap, SlotLoc, build_frame_eqs, build_p_inv};
use super::frame_eval::build_x86_pin_eqs;
use super::step_ir::{IrLoopSlices, conjoin_k_conts, encode_ir_epilogue, encode_ir_k_steps};
use super::step_x86::{X86SegmentOut, merge_arms, merge_ret_arms};
use super::{Z3Pool, count_smt_nodes};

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

pub(super) fn check_o1_base_with_pre_tail(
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
