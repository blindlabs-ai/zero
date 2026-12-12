//! Dimension-free `O(1)` inductive `Op::Theta` lockstep translation validation.

pub mod frame;
pub mod frame_eval;
pub mod main_o0_o2;
pub mod main_tail;
pub mod o1_base;
pub mod pool;
pub mod step_ir;
pub mod step_ir_clone;
pub mod step_x86;

use std::collections::BTreeSet;
use std::time::Instant;

use crate::ir::{ArchProfile, ElemTy, EquivWitness, Function, Op};
use crate::tv::rvsdg_bv::{SharedBvInputs, allocate_shared_inputs, return_values_equal};
use crate::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, bv_u64, bvne, bvsle, concat, extract, smt_and, smt_not, smt_or,
};
use crate::tv::x86_decode::{ExecState, Z3ProofScope};

pub use pool::Z3Pool;

use frame::{FrameMap, SlotLoc, build_frame_eqs, build_p_inv, synthesize_frame_map};
use frame_eval::{X86PinLoc, build_x86_pin_eqs, collect_x86_pins, is_x86_loc_unmodified};
use step_ir::{
    IrLoopSlices, assert_slot_domains, build_ir_segments, conjoin_k_conts, encode_ir_epilogue,
    encode_ir_k_steps, encode_ir_prefix, encode_ir_zero_trip,
};
use step_x86::{
    X86LoopSeg, X86LoopsPlan, alloc_symbolic_exec_state, discover_x86_loops, merge_arms,
    merge_ret_arms, run_x86_prologue, step_x86_segment,
};

/// Result report produced by [`verify_theta_inductive_o1`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InductiveTvReport {
    pub verdict: TvVerdict,
    pub proof_scope: Z3ProofScope,
    pub smt_node_count: usize,
    pub decoded_insns: usize,
    pub z3_ms: u64,
}

pub(super) fn count_smt_nodes(builder: &SmtBuilder) -> usize {
    builder.declarations().len() + builder.assertions().len()
}

pub(super) fn seed_x86_step_state(
    builder: &mut SmtBuilder,
    slices: &IrLoopSlices,
    frame: &FrameMap,
    sym_ir_slots: &[String],
    sym_x86: &ExecState,
) -> ExecState {
    let mut seeded = sym_x86.clone();
    for (pos, (loc, &orig_slot)) in frame
        .slot_locs
        .iter()
        .zip(slices.plan.scalar_slots.iter())
        .enumerate()
    {
        let ty = slices.plan.slot_tys[orig_slot];
        match loc {
            SlotLoc::Gpr(r) if matches!(ty, ElemTy::U64 | ElemTy::I64) => {
                seeded.regs[usize::from(*r)].bv = sym_ir_slots[pos].clone();
            }
            SlotLoc::XmmLo32(r) if matches!(ty, ElemTy::U32 | ElemTy::F32) => {
                let hi = extract(255, 32, &sym_x86.ymms[usize::from(*r)]);
                let lo = extract(31, 0, &sym_ir_slots[pos]);
                seeded.ymms[usize::from(*r)] =
                    builder.define_bv(&format!("seed_xmm_{r}"), 256, &concat(&hi, &lo));
            }
            _ => {}
        }
    }
    for (loc, pro_bv) in &frame.x86_pins {
        match loc {
            X86PinLoc::Gpr(r) => seeded.regs[usize::from(*r)].bv = pro_bv.clone(),
            X86PinLoc::Ymm(r) => seeded.ymms[usize::from(*r)] = pro_bv.clone(),
            X86PinLoc::XmmLo32(r) => {
                let hi = extract(255, 32, &sym_x86.ymms[usize::from(*r)]);
                seeded.ymms[usize::from(*r)] =
                    builder.define_bv(&format!("seed_pin_xmm_{r}"), 256, &concat(&hi, pro_bv));
            }
            X86PinLoc::Stack64(off) => {
                if let Some(rv) = seeded.stack.get_mut(off) {
                    rv.bv = pro_bv.clone();
                }
            }
            X86PinLoc::VecStack256(off) => {
                seeded.vec_stack.insert(*off, pro_bv.clone());
            }
        }
    }
    seeded
}

pub(super) fn first_body_gamma_split(
    slices: &IrLoopSlices,
    builder: &SmtBuilder,
    tag: &str,
) -> Option<[String; 2]> {
    let breg = &slices.body_step_fn.regions[slices.body_step_fn.root_region];
    for &nid in &breg.nodes {
        if let Op::Gamma { pred, branches, .. } = &slices.body_step_fn.nodes[nid].op
            && branches.len() == 2
        {
            let prefix = format!("(declare-const {tag}_k0_n{pred}_");
            let pred_sym = builder.declarations().iter().find_map(|d| {
                let rest = d.strip_prefix(&prefix)?;
                let (digits, _) = rest.split_once(' ')?;
                (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
                    .then(|| format!("{tag}_k0_n{pred}_{digits}"))
            })?;
            let is_br0 = bvsle(&pred_sym, &bv_u64(0, 64));
            let is_br1 = smt_not(&is_br0);
            return Some([is_br1, is_br0]);
        }
    }
    None
}

pub(super) fn check_loop_o0_and_o2(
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
    pro_x86_state: &ExecState,
    pro_ir_mems: &[String],
    loop_seg: &X86LoopSeg,
    stride: usize,
    simd_bv: bool,
    preset_frame: Option<FrameMap>,
) -> Result<(TvVerdict, FrameMap, usize, usize), TvError> {
    let mut step_b = base_builder.clone();
    let sym_mems: Vec<String> = (0..ir.bufs.len())
        .map(|b_id| step_b.declare_array(&format!("cut_mem_{b_id}")))
        .collect();
    let sym_ir_slots: Vec<String> = (0..slices.plan.scalar_slots.len())
        .map(|pos| step_b.declare_bv(&format!("cut_ir_{pos}"), 64))
        .collect();
    assert_slot_domains(&mut step_b, slices, &sym_ir_slots);
    let (sym_x86, ptr_invs) =
        alloc_symbolic_exec_state(&mut step_b, ir, pro_x86_state, sym_mems.clone(), "cut_x");
    let fused_multi_exit = loop_seg.exit_pcs.len() > 1;

    let mut frame = if let Some(mut f) = preset_frame {
        if !f.x86_pins.is_empty() {
            let mut x_step_probe = step_b.clone();
            let x_out = step_x86_segment(
                &mut x_step_probe,
                ir,
                code_bytes,
                code_len,
                base_inputs,
                vec![("true".to_owned(), sym_x86.clone())],
                loop_seg.header_pc,
                Some(loop_seg.header_pc),
                &loop_seg.exit_pcs,
                "st_x",
            )?;
            if x_out.backedge_arms.is_empty() {
                return Err(TvError::LoweringStructure(
                    "x86 loop body has no backedge arm".to_owned(),
                ));
            }
            let (_cont_p, next_x_p) =
                merge_arms(&mut x_step_probe, "o2_back", &x_out.backedge_arms)?;
            let exit_x_p_opt = if fused_multi_exit {
                if x_out.stop_exits.is_empty() && x_out.ret_arms.is_empty() {
                    return Err(TvError::LoweringStructure(
                        "x86 loop body has no exit arm".to_owned(),
                    ));
                }
                None
            } else {
                let all_exit_arms_p: Vec<(String, ExecState)> = x_out
                    .stop_exits
                    .values()
                    .flat_map(|v| v.iter().cloned())
                    .collect();
                if all_exit_arms_p.is_empty() {
                    return Err(TvError::LoweringStructure(
                        "x86 loop body has no exit arm".to_owned(),
                    ));
                }
                Some(merge_arms(&mut x_step_probe, "o2_exit", &all_exit_arms_p)?.1)
            };
            f.x86_pins.retain(|(loc, _)| {
                is_x86_loc_unmodified(loc, &sym_x86, &next_x_p, exit_x_p_opt.as_ref())
            });
        }
        f
    } else {
        let pre_step_b = base_builder.clone();
        let pre_pro_script = pre_step_b.render_body(pool.timeout_ms());

        let mut ir_step_probe = step_b.clone();
        let k_out_1 = encode_ir_k_steps(
            &mut ir_step_probe,
            slices,
            base_inputs,
            &sym_ir_slots,
            &sym_mems,
            stride,
            "st_ir",
        )?;
        let ir_step_script = ir_step_probe.render_body(pool.timeout_ms());

        let mut x_step_probe = step_b.clone();
        let x_out = step_x86_segment(
            &mut x_step_probe,
            ir,
            code_bytes,
            code_len,
            base_inputs,
            vec![("true".to_owned(), sym_x86.clone())],
            loop_seg.header_pc,
            Some(loop_seg.header_pc),
            &loop_seg.exit_pcs,
            "st_x",
        )?;
        if x_out.backedge_arms.is_empty() {
            return Err(TvError::LoweringStructure(
                "x86 loop body has no backedge arm".to_owned(),
            ));
        }
        let (_cont_x86, next_x86) = merge_arms(&mut x_step_probe, "o2_back", &x_out.backedge_arms)?;
        let exit_x_p_opt = if fused_multi_exit {
            if x_out.stop_exits.is_empty() && x_out.ret_arms.is_empty() {
                return Err(TvError::LoweringStructure(
                    "x86 loop body has no exit arm".to_owned(),
                ));
            }
            None
        } else {
            let all_exit_arms_p: Vec<(String, ExecState)> = x_out
                .stop_exits
                .values()
                .flat_map(|v| v.iter().cloned())
                .collect();
            if all_exit_arms_p.is_empty() {
                return Err(TvError::LoweringStructure(
                    "x86 loop body has no exit arm".to_owned(),
                ));
            }
            Some(merge_arms(&mut x_step_probe, "o2_exit", &all_exit_arms_p)?.1)
        };
        let x86_step_script = x_step_probe.render_body(pool.timeout_ms());

        let mut fm = synthesize_frame_map(
            ir,
            equiv,
            slices,
            &pre_pro_script,
            enter_cond,
            pro_ir_slots,
            pro_x86_state,
            pro_ir_mems,
            &ir_step_script,
            &sym_ir_slots,
            &sym_mems,
            &k_out_1.next_slots,
            &k_out_1.next_mems,
            &x86_step_script,
            &sym_x86,
            &sym_mems,
            &next_x86,
            stride,
        )?;
        if fm.limit_slot_pos.is_none() {
            fm.limit_expr = enter_limit.map(str::to_owned);
        }
        fm.x86_pins = collect_x86_pins(pro_x86_state, &sym_x86, &next_x86, exit_x_p_opt.as_ref());
        fm
    };

    let mut o0_b = step_b.clone();
    let sym_x86_step = seed_x86_step_state(&mut step_b, slices, &frame, &sym_ir_slots, &sym_x86);
    // Rebuild combined step_b with both IR step and x86 step in one consistent builder.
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
        loop_seg.header_pc,
        Some(loop_seg.header_pc),
        &loop_seg.exit_pcs,
        "st_x",
    )?;
    let (cont_x86, next_x86) = merge_arms(&mut step_b, "o2_back", &x_seg.backedge_arms)?;
    if next_x86.rsp_off != pro_x86_state.rsp_off {
        return Err(TvError::LoweringStructure(
            "x86 loop modifies rsp_off across iteration".to_owned(),
        ));
    }
    enum ExitCheck {
        Cutpoint {
            exit_x86_cond: String,
            exit_x86_state: ExecState,
        },
        FusedRet {
            has_exit_ret: String,
            exit_ret_x86: Vec<String>,
            exit_mem_x86: Vec<String>,
        },
    }
    let mut step_insns = x_seg.decoded_insns;
    let mut step_traps = x_seg.trap_conds.clone();
    let exit_check = if fused_multi_exit {
        let mut exit_ret_arms = x_seg.ret_arms.clone();
        let empty_stops = BTreeSet::new();
        for (&exit_pc, arms) in &x_seg.stop_exits {
            let epi = step_x86_segment(
                &mut step_b,
                ir,
                code_bytes,
                code_len,
                base_inputs,
                arms.clone(),
                exit_pc,
                None,
                &empty_stops,
                &format!("epi_{exit_pc}"),
            )?;
            step_insns += epi.decoded_insns;
            step_traps.extend(epi.trap_conds);
            if !epi.stop_exits.is_empty() || !epi.backedge_arms.is_empty() {
                return Err(TvError::LoweringStructure(format!(
                    "multi-exit epilogue from {exit_pc:#x} did not reach ret"
                )));
            }
            exit_ret_arms.extend(epi.ret_arms);
        }
        if exit_ret_arms.is_empty() {
            return Err(TvError::LoweringStructure(
                "x86 multi-exit loop has no ret arm".to_owned(),
            ));
        }
        frame
            .x86_pins
            .retain(|(loc, _)| is_x86_loc_unmodified(loc, &sym_x86_step, &next_x86, None));
        let (has_exit_ret, exit_ret_x86, exit_mem_x86) =
            merge_ret_arms(&mut step_b, ir, "o2_ex_ret", &exit_ret_arms);
        ExitCheck::FusedRet {
            has_exit_ret,
            exit_ret_x86,
            exit_mem_x86,
        }
    } else {
        let all_exit_arms: Vec<(String, ExecState)> = x_seg
            .stop_exits
            .values()
            .flat_map(|v| v.iter().cloned())
            .collect();
        if all_exit_arms.is_empty() {
            return Err(TvError::LoweringStructure(
                "x86 loop body has no exit arm".to_owned(),
            ));
        }
        let (exit_x86_cond, exit_x86_state) = merge_arms(&mut step_b, "o2_exit", &all_exit_arms)?;
        if exit_x86_state.rsp_off != pro_x86_state.rsp_off {
            return Err(TvError::LoweringStructure(
                "x86 loop modifies rsp_off across iteration/exit".to_owned(),
            ));
        }
        frame.x86_pins.retain(|(loc, _)| {
            is_x86_loc_unmodified(loc, &sym_x86_step, &next_x86, Some(&exit_x86_state))
        });
        ExitCheck::Cutpoint {
            exit_x86_cond,
            exit_x86_state,
        }
    };

    let inv_cur_o0 = build_frame_eqs(&mut o0_b, slices, &frame, &sym_ir_slots, &sym_x86, "inv_c");
    let inv_cur = build_frame_eqs(
        &mut step_b,
        slices,
        &frame,
        &sym_ir_slots,
        &sym_x86,
        "inv_c",
    );
    let p_inv_cur = build_p_inv(
        slices,
        &frame,
        enter_cond,
        pro_ir_slots,
        &sym_ir_slots,
        &ptr_invs,
    );
    for eq in &inv_cur_o0 {
        o0_b.assert(eq);
    }
    for eq in &inv_cur {
        step_b.assert(eq);
    }
    for p in &p_inv_cur {
        o0_b.assert(p);
        step_b.assert(p);
    }
    for eq in build_x86_pin_eqs(&frame.x86_pins, &sym_x86) {
        o0_b.assert(&eq);
        step_b.assert(&eq);
    }
    for bp in &k_out.bound_preconds {
        o0_b.assert(bp);
        step_b.assert(bp);
    }

    // (O0 Non-Vacuity): Inv /\ P_inv MUST be SAT (checked without loop-body FP/array clutter)!
    let o0_nodes = count_smt_nodes(&o0_b);
    let o0_script = o0_b.render_body(pool.timeout_ms());
    match pool.check_slices_push_pop(&o0_script, &["true".to_owned()], simd_bv)? {
        TvVerdict::Counterexample(_) => {}
        TvVerdict::ProvenEquivalent => {
            return Ok((
                TvVerdict::Unknown("vacuous_invariant".to_owned()),
                frame,
                o0_nodes,
                step_insns,
            ));
        }
        TvVerdict::Unknown(u) => {
            return Ok((TvVerdict::Unknown(u), frame, o0_nodes, step_insns));
        }
    }

    // (O2 Step): per-branch & per-slot / per-mem slices!
    let cont_ir = conjoin_k_conts(&k_out.step_conts);
    let traps_step = if step_traps.is_empty() {
        "false".to_owned()
    } else {
        smt_or(&step_traps)
    };
    let mut o2_slices = Vec::new();
    o2_slices.push(traps_step);
    o2_slices.push(bvne(&cont_ir, &cont_x86));

    let p_inv_next = build_p_inv(
        slices,
        &frame,
        enter_cond,
        pro_ir_slots,
        &k_out.next_slots,
        &[],
    );
    for p in p_inv_next {
        if p != "true" {
            o2_slices.push(smt_and(&[cont_ir.clone(), smt_not(&p)]));
        }
    }
    let pin_back_fails: Vec<String> = build_x86_pin_eqs(&frame.x86_pins, &next_x86)
        .into_iter()
        .map(|eq| smt_and(&[cont_ir.clone(), smt_not(&eq)]))
        .collect();
    if !pin_back_fails.is_empty() {
        o2_slices.push(smt_or(&pin_back_fails));
    }

    let inv_next_cont = build_frame_eqs(
        &mut step_b,
        slices,
        &frame,
        &k_out.next_slots,
        &next_x86,
        "inv_nc",
    );
    let branch_splits = first_body_gamma_split(slices, &step_b, "st_ir");
    let branches: Vec<String> = match branch_splits {
        Some([b1, b0]) => vec![b1, b0],
        None => vec!["true".to_owned()],
    };
    for b_pred in &branches {
        let gc = if b_pred == "true" {
            cont_ir.clone()
        } else {
            smt_and(&[cont_ir.clone(), b_pred.clone()])
        };
        for eq in &inv_next_cont {
            o2_slices.push(smt_and(&[gc.clone(), smt_not(eq)]));
        }
        for (im, xm) in k_out.next_mems.iter().zip(next_x86.mems.iter()) {
            if im != xm {
                o2_slices.push(smt_and(&[gc.clone(), bvne(im, xm)]));
            }
        }
    }

    let not_cont_ir = smt_not(&cont_ir);
    match &exit_check {
        ExitCheck::Cutpoint {
            exit_x86_cond,
            exit_x86_state,
        } => {
            o2_slices.push(bvne(&not_cont_ir, exit_x86_cond));
            let pin_exit_fails: Vec<String> = build_x86_pin_eqs(&frame.x86_pins, exit_x86_state)
                .into_iter()
                .map(|eq| smt_and(&[not_cont_ir.clone(), smt_not(&eq)]))
                .collect();
            if !pin_exit_fails.is_empty() {
                o2_slices.push(smt_or(&pin_exit_fails));
            }
            let inv_next_exit = build_frame_eqs(
                &mut step_b,
                slices,
                &frame,
                &k_out.next_slots,
                exit_x86_state,
                "inv_ne",
            );
            for b_pred in &branches {
                let ge = if b_pred == "true" {
                    not_cont_ir.clone()
                } else {
                    smt_and(&[not_cont_ir.clone(), b_pred.clone()])
                };
                for eq in &inv_next_exit {
                    o2_slices.push(smt_and(&[ge.clone(), smt_not(eq)]));
                }
                for (im, xm) in k_out.next_mems.iter().zip(exit_x86_state.mems.iter()) {
                    if im != xm {
                        o2_slices.push(smt_and(&[ge.clone(), bvne(im, xm)]));
                    }
                }
            }
        }
        ExitCheck::FusedRet {
            has_exit_ret,
            exit_ret_x86,
            exit_mem_x86,
        } => {
            o2_slices.push(bvne(&not_cont_ir, has_exit_ret));
            let ir_epi = encode_ir_epilogue(
                &mut step_b,
                slices,
                base_inputs,
                &k_out.next_slots,
                &k_out.next_mems,
                "ex_epi",
            )?;
            let ret_tys: Vec<ElemTy> = ir
                .return_tys
                .iter()
                .copied()
                .filter(|t| !t.is_mem_token())
                .collect();
            for ((ir_r, x_r), &ty) in ir_epi
                .returns
                .iter()
                .zip(exit_ret_x86.iter())
                .zip(ret_tys.iter())
            {
                let neq = smt_not(&return_values_equal(ir_r, x_r, ty));
                for b_pred in &branches {
                    let ge = if b_pred == "true" {
                        has_exit_ret.clone()
                    } else {
                        smt_and(&[has_exit_ret.clone(), b_pred.clone()])
                    };
                    o2_slices.push(smt_and(&[ge, neq.clone()]));
                }
            }
            for (im, xm) in ir_epi.final_mems.iter().zip(exit_mem_x86.iter()) {
                if im != xm {
                    let neq = bvne(im, xm);
                    for b_pred in &branches {
                        let ge = if b_pred == "true" {
                            has_exit_ret.clone()
                        } else {
                            smt_and(&[has_exit_ret.clone(), b_pred.clone()])
                        };
                        o2_slices.push(smt_and(&[ge, neq.clone()]));
                    }
                }
            }
        }
    }

    let _ = equiv;
    let o2_nodes = count_smt_nodes(&step_b);
    let verdict = main_tail::run_o2_slices(pool, &step_b, o2_slices, simd_bv)?;
    Ok((verdict, frame, o2_nodes, step_insns))
}

pub(super) fn check_o3_exit(
    pool: &Z3Pool,
    base_builder: &SmtBuilder,
    ir: &Function,
    code_bytes: &[u8],
    code_len: usize,
    base_inputs: &SharedBvInputs,
    slices: &IrLoopSlices,
    frame: &FrameMap,
    enter_cond: &str,
    pro_ir_slots: &[String],
    pro_x86_state: &ExecState,
    exit_pc: usize,
    simd_bv: bool,
) -> Result<(TvVerdict, usize, usize), TvError> {
    let mut epi_b = base_builder.clone();
    let exit_mems: Vec<String> = (0..ir.bufs.len())
        .map(|b_id| epi_b.declare_array(&format!("exit_mem_{b_id}")))
        .collect();
    let exit_ir_slots: Vec<String> = (0..slices.plan.scalar_slots.len())
        .map(|pos| epi_b.declare_bv(&format!("exit_ir_{pos}"), 64))
        .collect();
    assert_slot_domains(&mut epi_b, slices, &exit_ir_slots);

    let (exit_x86, ptr_invs) =
        alloc_symbolic_exec_state(&mut epi_b, ir, pro_x86_state, exit_mems.clone(), "exit_x");
    let inv_exit = build_frame_eqs(
        &mut epi_b,
        slices,
        frame,
        &exit_ir_slots,
        &exit_x86,
        "o3_inv",
    );
    let p_inv_exit = build_p_inv(
        slices,
        &FrameMap {
            ind_slot_pos: None,
            ..frame.clone()
        },
        enter_cond,
        pro_ir_slots,
        &exit_ir_slots,
        &ptr_invs,
    );
    for eq in &inv_exit {
        epi_b.assert(eq);
    }
    for p in &p_inv_exit {
        epi_b.assert(p);
    }
    for eq in build_x86_pin_eqs(&frame.x86_pins, &exit_x86) {
        epi_b.assert(&eq);
    }

    let ir_epi = encode_ir_epilogue(
        &mut epi_b,
        slices,
        base_inputs,
        &exit_ir_slots,
        &exit_mems,
        "ep_ir",
    )?;
    let x_epi = step_x86_segment(
        &mut epi_b,
        ir,
        code_bytes,
        code_len,
        base_inputs,
        vec![("true".to_owned(), exit_x86)],
        exit_pc,
        None,
        &BTreeSet::new(),
        "ep_x",
    )?;
    let (has_ret, ret_x86, mem_x86) = merge_ret_arms(&mut epi_b, ir, "o3_ret", &x_epi.ret_arms);
    let traps_exit = if x_epi.trap_conds.is_empty() {
        "false".to_owned()
    } else {
        smt_or(&x_epi.trap_conds)
    };
    let mut o3_slices = Vec::new();
    o3_slices.push(smt_or(&[traps_exit, smt_not(&has_ret)]));
    let ret_tys: Vec<ElemTy> = ir
        .return_tys
        .iter()
        .copied()
        .filter(|t| !t.is_mem_token())
        .collect();
    for ((ir_r, x_r), &ty) in ir_epi
        .returns
        .iter()
        .zip(ret_x86.iter())
        .zip(ret_tys.iter())
    {
        o3_slices.push(smt_not(&return_values_equal(ir_r, x_r, ty)));
    }
    for (im, xm) in ir_epi.final_mems.iter().zip(mem_x86.iter()) {
        if im != xm {
            o3_slices.push(bvne(im, xm));
        }
    }

    let nodes = count_smt_nodes(&epi_b);
    let script = epi_b.render_body(pool.timeout_ms());
    let verdict = pool.check_slices_push_pop(&script, &o3_slices, simd_bv)?;
    Ok((verdict, nodes, x_epi.decoded_insns))
}

/// Verifies an `Op::Theta` RVSDG function against emitted `x86_64` code bytes
/// in `O(1)` SMT size independent of runtime trip count `N`.
pub fn verify_theta_inductive_o1(
    ir: &Function,
    equiv: &EquivWitness,
    code_bytes: &[u8],
    pool: &Z3Pool,
) -> Result<InductiveTvReport, TvError> {
    let t0 = Instant::now();
    ir.validate()
        .map_err(|sig| TvError::InvalidIr(sig.to_string()))?;
    if !matches!(
        equiv.profile,
        ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512
    ) {
        return Err(TvError::UnsupportedIr(format!(
            "profile {:?} is not x86_64",
            equiv.profile
        )));
    }
    if code_bytes.is_empty() {
        return Err(TvError::LoweringStructure(
            "emitted kernel code_bytes slice is empty".to_owned(),
        ));
    }
    if pool.timeout_ms() <= 1 || pool.remaining_ms() <= 1 {
        return Ok(InductiveTvReport {
            verdict: TvVerdict::Unknown("timeout".to_owned()),
            proof_scope: Z3ProofScope::UniversalQFBV,
            smt_node_count: 0,
            decoded_insns: 0,
            z3_ms: 0,
        });
    }

    let code_len = if equiv.layout.code_len > 0 {
        equiv.layout.code_len
    } else {
        code_bytes.len()
    };
    let loops_plan = discover_x86_loops(code_bytes, code_len)?;
    let slices = build_ir_segments(ir)?;
    let simd_bv = ir.nodes.iter().any(|n| {
        matches!(
            n.op,
            Op::Broadcast { .. } | Op::Shuffle { .. } | Op::NarrowPack { .. }
        )
    });

    let mut base_b = SmtBuilder::new();
    let base_inputs = allocate_shared_inputs(&mut base_b, ir)?;
    let (enter_cond, pro_ir_slots, pro_ir_mems, pro_ir_bounds, enter_limit) =
        encode_ir_prefix(&mut base_b, &slices, &base_inputs, "irp")?;
    for bp in pro_ir_bounds {
        base_b.assert(&bp);
    }
    let zt_out = encode_ir_zero_trip(&mut base_b, &slices, &base_inputs, "irzt")?;

    let stop_hdrs: Vec<usize> = match &loops_plan {
        X86LoopsPlan::Single(seg) => vec![seg.header_pc],
        X86LoopsPlan::MainAndTail { main, tail } => vec![main.header_pc, tail.header_pc],
    };
    let main_seg = match &loops_plan {
        X86LoopsPlan::Single(seg) => seg,
        X86LoopsPlan::MainAndTail { main, .. } => main,
    };
    let pro_x86_out = run_x86_prologue(
        &mut base_b,
        ir,
        equiv,
        code_bytes,
        code_len,
        &base_inputs,
        &stop_hdrs,
    )?;
    let hdr_arms = pro_x86_out
        .stop_exits
        .get(&main_seg.header_pc)
        .ok_or_else(|| {
            TvError::LoweringStructure("x86 prologue never enters loop header".to_owned())
        })?;
    let (_has_enter, pro_x86_state) = merge_arms(&mut base_b, "hdr_probe", hdr_arms)?;

    if let X86LoopsPlan::MainAndTail { main, tail } = &loops_plan {
        let stride = step_x86::detect_main_loop_stride(code_bytes, code_len, main)?;
        return main_tail::verify_main_and_tail(
            pool,
            t0,
            &base_b,
            ir,
            equiv,
            code_bytes,
            code_len,
            &base_inputs,
            &slices,
            &enter_cond,
            enter_limit.as_deref(),
            &pro_ir_slots,
            &pro_ir_mems,
            zt_out.as_ref(),
            &pro_x86_out,
            &pro_x86_state,
            main,
            tail,
            stride,
            simd_bv,
        );
    }

    let (o2_verdict, frame, o2_nodes, step_insns) = check_loop_o0_and_o2(
        pool,
        &base_b,
        ir,
        equiv,
        code_bytes,
        code_len,
        &base_inputs,
        &slices,
        &enter_cond,
        enter_limit.as_deref(),
        &pro_ir_slots,
        &pro_x86_state,
        &pro_ir_mems,
        main_seg,
        1,
        simd_bv,
        None,
    )?;
    if o2_verdict != TvVerdict::ProvenEquivalent {
        return Ok(InductiveTvReport {
            verdict: o2_verdict,
            proof_scope: Z3ProofScope::UniversalQFBV,
            smt_node_count: o2_nodes,
            decoded_insns: pro_x86_out.decoded_insns + step_insns,
            z3_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
        });
    }

    let (o1_verdict, o1_nodes) = main_tail::check_o1_base(
        pool,
        &base_b,
        ir,
        &slices,
        &frame,
        None,
        &enter_cond,
        &pro_ir_slots,
        &pro_ir_mems,
        zt_out.as_ref(),
        &pro_x86_out,
        main_seg.header_pc,
        simd_bv,
    )?;
    if o1_verdict != TvVerdict::ProvenEquivalent {
        return Ok(InductiveTvReport {
            verdict: o1_verdict,
            proof_scope: Z3ProofScope::UniversalQFBV,
            smt_node_count: o1_nodes + o2_nodes,
            decoded_insns: pro_x86_out.decoded_insns + step_insns,
            z3_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
        });
    }

    let exit_seg = match &loops_plan {
        X86LoopsPlan::Single(seg) => seg,
        X86LoopsPlan::MainAndTail { tail, .. } => tail,
    };
    if exit_seg.exit_pcs.len() > 1 {
        return Ok(InductiveTvReport {
            verdict: o2_verdict,
            proof_scope: Z3ProofScope::UniversalQFBV,
            smt_node_count: o1_nodes + o2_nodes,
            decoded_insns: pro_x86_out.decoded_insns + step_insns,
            z3_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
        });
    }
    let exit_pc = *exit_seg
        .exit_pcs
        .iter()
        .next()
        .ok_or_else(|| TvError::LoweringStructure("missing loop exit PC".to_owned()))?;
    let (o3_verdict, o3_nodes, epi_insns) = check_o3_exit(
        pool,
        &base_b,
        ir,
        code_bytes,
        code_len,
        &base_inputs,
        &slices,
        &frame,
        &enter_cond,
        &pro_ir_slots,
        &pro_x86_state,
        exit_pc,
        simd_bv,
    )?;

    Ok(InductiveTvReport {
        verdict: o3_verdict,
        proof_scope: Z3ProofScope::UniversalQFBV,
        smt_node_count: o1_nodes + o2_nodes + o3_nodes,
        decoded_insns: pro_x86_out.decoded_insns + step_insns + epi_insns,
        z3_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
    })
}
