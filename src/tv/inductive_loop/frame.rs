//! Frame bijection synthesis (`FrameMap`) via 2-step SplitMix64 concrete trace
//! disambiguation and inductive loop invariant (`P_inv`) extraction.

use crate::ir::{CmpKind, ElemTy, EquivWitness, Function, Op, RegClass};
use crate::tv::fuzz_rvsdg::SplitMix64;
use crate::tv::sexpr::is_zero_bv_lit;
use crate::tv::smt2::{
    SmtBuilder, TvError, bv_u64, bvadd, bvand, bveq, bvmul, bvsle, bvslt, bvule, bvult, bvurem,
    extract, zero_extend,
};
use crate::tv::x86_decode::ExecState;
use crate::tv::x86_decode::cutpoint::eval::{EvalVal, ScriptData, parse_script_data};

use super::frame_eval::{
    X86PinLoc, equalize_dyn_buf_lens, equalize_same_ty_buf_prefixes, eval_all_defs, eval_sym,
    eval_sym_val, mask_u64_for_ty, seed_init_env,
};
use super::step_ir::{IrLoopSlices, extract_u64_add_const};
use super::step_x86::mask_for_elem_ty;

/// Machine storage location mapped to an IR `Theta` scalar slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SlotLoc {
    Gpr(u8),
    XmmLo32(u8),
    Stack64(i64),
    Const64(u64),
}

/// Inductive frame invariant connecting IR `Theta` slots to x86-64 state.
#[derive(Clone, Debug)]
pub(crate) struct FrameMap {
    /// One `SlotLoc` per `slices.plan.scalar_slots` entry.
    pub slot_locs: Vec<SlotLoc>,
    /// Vector/scalar loop stride (`1` for scalar, `k > 1` for vector main loop).
    pub stride: usize,
    /// Optional index into `slices.plan.scalar_slots` for the induction counter.
    pub ind_slot_pos: Option<usize>,
    /// Optional index into `slices.plan.scalar_slots` for the upper loop bound.
    pub limit_slot_pos: Option<usize>,
    /// Optional loop-invariant limit SMT expression hoisted from prefix when not a Theta slot.
    pub limit_expr: Option<String>,
    /// `true` if the loop bound comparison is signed (`<s`), `false` if unsigned (`<u`).
    pub limit_signed: bool,
    /// Affine shadow IVs `(shadow_slot_pos, factor)` where `shadow == factor * ind_slot`.
    pub shadow_ivs: Vec<(usize, u64)>,
    /// Loop-unmodified x86 GPR/YMM/stack locations pinned to their prologue values.
    pub x86_pins: Vec<(X86PinLoc, String)>,
}

impl SlotLoc {
    /// Reads the 64-bit SMT expression for this location from an `ExecState`.
    pub(crate) fn read_bv(&self, builder: &mut SmtBuilder, state: &ExecState, tag: &str) -> String {
        match self {
            Self::Gpr(r) => state.regs[usize::from(*r)].bv.clone(),
            Self::XmmLo32(r) => {
                let lo = extract(31, 0, &state.ymms[usize::from(*r)]);
                builder.define_bv(&format!("{tag}_x{r}"), 64, &zero_extend(32, &lo))
            }
            Self::Stack64(off) => state
                .stack
                .get(off)
                .map_or_else(|| bv_u64(0, 64), |rv| rv.bv.clone()),
            Self::Const64(c) => bv_u64(*c, 64),
        }
    }
}

/// Builds `Inv(S_IR, S_x86)` equality predicates across all scalar `Theta` slots.
pub(crate) fn build_frame_eqs(
    builder: &mut SmtBuilder,
    slices: &IrLoopSlices,
    frame: &FrameMap,
    ir_slots: &[String],
    x86_state: &ExecState,
    tag: &str,
) -> Vec<String> {
    let mut eqs = Vec::with_capacity(frame.slot_locs.len());
    for (pos, (loc, &orig_slot)) in frame
        .slot_locs
        .iter()
        .zip(slices.plan.scalar_slots.iter())
        .enumerate()
    {
        let ty = slices.plan.slot_tys[orig_slot];
        if let SlotLoc::XmmLo32(r) = loc
            && matches!(ty, ElemTy::U32 | ElemTy::F32)
        {
            let lhs = mask_for_elem_ty(&ir_slots[pos], ty);
            let rhs = extract(31, 0, &x86_state.ymms[usize::from(*r)]);
            eqs.push(bveq(&lhs, &rhs));
            continue;
        }
        let x86_bv = loc.read_bv(builder, x86_state, &format!("{tag}_s{pos}"));
        let lhs = mask_for_elem_ty(&ir_slots[pos], ty);
        let rhs = mask_for_elem_ty(&x86_bv, ty);
        eqs.push(bveq(&lhs, &rhs));
    }
    eqs
}

/// Synthesizes `P_inv` (inductive bound + invariant-slot pinning + enter guard).
pub(crate) fn build_p_inv(
    slices: &IrLoopSlices,
    frame: &FrameMap,
    enter_cond: &str,
    pro_ir_slots: &[String],
    sym_ir_slots: &[String],
    ptr_invs: &[String],
) -> Vec<String> {
    let mut preds = Vec::new();
    preds.extend(ptr_invs.iter().cloned());
    if enter_cond != "true" {
        preds.push(enter_cond.to_owned());
    }
    for (pos, &orig_slot) in slices.plan.scalar_slots.iter().enumerate() {
        if slices.plan.invariant_slots[orig_slot] {
            preds.push(bveq(&sym_ir_slots[pos], &pro_ir_slots[pos]));
        }
    }
    let lim_bv_opt = frame
        .limit_slot_pos
        .map(|lim_pos| &sym_ir_slots[lim_pos])
        .or(frame.limit_expr.as_ref());
    if let (Some(ind_pos), Some(lim_bv)) = (frame.ind_slot_pos, lim_bv_opt) {
        let i_bv = &sym_ir_slots[ind_pos];
        if frame.stride <= 1 {
            let cmp = if frame.limit_signed {
                bvslt(i_bv, lim_bv)
            } else {
                bvult(i_bv, lim_bv)
            };
            preds.push(cmp);
        } else {
            let step_end = bvadd(i_bv, &bv_u64(frame.stride as u64, 64));
            preds.push(bvult(i_bv, &step_end));
            let cmp = if frame.limit_signed {
                bvsle(&step_end, lim_bv)
            } else {
                bvule(&step_end, lim_bv)
            };
            preds.push(cmp);
            if is_zero_bv_lit(&pro_ir_slots[ind_pos]) {
                let stride64 = frame.stride as u64;
                if stride64.is_power_of_two() {
                    preds.push(bveq(
                        &bvand(i_bv, &bv_u64(stride64 - 1, 64)),
                        &bv_u64(0, 64),
                    ));
                } else {
                    preds.push(bveq(&bvurem(i_bv, &bv_u64(stride64, 64)), &bv_u64(0, 64)));
                }
            }
        }
        for &(shadow_pos, factor) in &frame.shadow_ivs {
            preds.push(bveq(
                &sym_ir_slots[shadow_pos],
                &bvmul(&bv_u64(factor, 64), i_bv),
            ));
        }
    }
    preds
}

/// Identifies `(ind_slot_pos, limit_slot_pos, limit_signed)` structurally from `Theta.body`.
pub(crate) fn detect_ind_and_limit(slices: &IrLoopSlices) -> (Option<usize>, Option<usize>, bool) {
    let Op::Theta { body, .. } = &slices.plan.theta_nid_op(&slices.body_step_fn) else {
        unreachable!();
    };
    let _ = body;
    let breg = &slices.body_step_fn.regions[slices.body_step_fn.root_region];
    let nodes = &slices.body_step_fn.nodes;

    let mut ind_orig_slot: Option<usize> = None;
    let mut ind_arg_nid = None;
    let mut ind_next_nid = None;
    let mut ind_step_nid = None;
    for (pos, &orig_slot) in slices.plan.scalar_slots.iter().enumerate() {
        let arg_id = breg.arguments[orig_slot];
        let res_id = breg.results[orig_slot + 1];
        if extract_u64_add_const(nodes, res_id, arg_id) == Some(1) {
            ind_orig_slot = Some(pos);
            ind_arg_nid = Some(arg_id);
            ind_next_nid = Some(res_id);
            break;
        }
        if let Op::Select { t_val, f_val, .. } = nodes[res_id].op {
            let step_nid = if t_val == arg_id
                && extract_u64_add_const(nodes, f_val, arg_id) == Some(1)
            {
                Some(f_val)
            } else if f_val == arg_id && extract_u64_add_const(nodes, t_val, arg_id) == Some(1) {
                Some(t_val)
            } else {
                None
            };
            if let Some(step) = step_nid {
                ind_orig_slot = Some(pos);
                ind_arg_nid = Some(arg_id);
                ind_next_nid = Some(res_id);
                ind_step_nid = Some(step);
                break;
            }
        }
    }

    let cont_nid = breg.results[0];
    let mut lim_pos: Option<usize> = None;
    let mut lim_signed = false;
    if let Some(ind_next) = ind_next_nid
        && let Some((kind, lim_nid)) =
            super::step_ir_clone::unwrap_cmp_limit(nodes, cont_nid, ind_next, 0)
                .or_else(|| {
                    ind_step_nid
                        .and_then(|s| super::step_ir_clone::unwrap_cmp_limit(nodes, cont_nid, s, 0))
                })
                .or_else(|| {
                    ind_arg_nid
                        .and_then(|a| super::step_ir_clone::unwrap_cmp_limit(nodes, cont_nid, a, 0))
                })
    {
        lim_signed = matches!(kind, CmpKind::Lt | CmpKind::Le);
        for (pos, &orig_slot) in slices.plan.scalar_slots.iter().enumerate() {
            if breg.arguments[orig_slot] == lim_nid {
                lim_pos = Some(pos);
                break;
            }
        }
    }
    (ind_orig_slot, lim_pos, lim_signed)
}

fn detect_shadow_ivs(
    slices: &IrLoopSlices,
    ind_slot_pos: Option<usize>,
    pro_ir_slots: &[String],
) -> Vec<(usize, u64)> {
    let Some(ind_pos) = ind_slot_pos else {
        return Vec::new();
    };
    if !is_zero_bv_lit(&pro_ir_slots[ind_pos]) {
        return Vec::new();
    }
    let breg = &slices.body_step_fn.regions[slices.body_step_fn.root_region];
    let nodes = &slices.body_step_fn.nodes;
    let mut out = Vec::new();
    for (pos, &orig_slot) in slices.plan.scalar_slots.iter().enumerate() {
        if pos == ind_pos || !is_zero_bv_lit(&pro_ir_slots[pos]) {
            continue;
        }
        let arg_id = breg.arguments[orig_slot];
        let res_id = breg.results[orig_slot + 1];
        if let Op::Add(lhs, rhs) = nodes[res_id].op {
            let factor = if lhs == arg_id
                && let Op::ConstInt(s) = nodes[rhs].op
                && s > 0
            {
                Some(s as u64)
            } else if rhs == arg_id
                && let Op::ConstInt(s) = nodes[lhs].op
                && s > 0
            {
                Some(s as u64)
            } else {
                None
            };
            if let Some(f) = factor {
                out.push((pos, f));
            }
        }
    }
    out
}

trait ThetaLookupExt {
    fn theta_nid_op(&self, body_fn: &Function) -> Op;
}

impl ThetaLookupExt for super::step_ir::IrThetaPlan {
    fn theta_nid_op(&self, body_fn: &Function) -> Op {
        Op::Theta {
            inputs: Vec::new(),
            body: body_fn.root_region,
            output_tys: Vec::new(),
        }
    }
}

fn is_header_const_under_cont(
    ir: &Function,
    body: crate::ir::RegionId,
    orig_slot: usize,
    t0_a: u64,
) -> bool {
    let breg = &ir.regions[body];
    let Some(&cont_nid) = breg.results.first() else {
        return false;
    };
    let Op::BitAnd(a, b) = ir.nodes[cont_nid].op else {
        return false;
    };
    let (Some(&arg_id), Some(&res_id)) = (
        breg.arguments.get(orig_slot),
        breg.results.get(orig_slot + 1),
    ) else {
        return false;
    };
    [a, b].into_iter().any(|pred| {
        (res_id == pred && t0_a == 1)
            || (t0_a == 0 && matches!(ir.nodes[res_id].op, Op::BitNot(inner) if inner == pred))
            || matches!(
                ir.nodes[res_id].op,
                Op::Select { cond, t_val, .. } if cond == pred && t_val == arg_id
            )
    })
}

/// Synthesizes `FrameMap` using structural analysis and 2-step SplitMix64
/// concrete trace disambiguation over `(pro, step_ir, step_x86)`.
pub(crate) fn synthesize_frame_map(
    ir: &Function,
    equiv: &EquivWitness,
    slices: &IrLoopSlices,
    pro_script: &str,
    enter_cond: &str,
    pro_ir_slots: &[String],
    pro_x86: &ExecState,
    pro_mems: &[String],
    step_ir_script: &str,
    sym_ir_slots: &[String],
    ir_step_mems: &[String],
    next_ir_slots: &[String],
    next_ir_mems: &[String],
    step_x86_script: &str,
    sym_x86: &ExecState,
    x86_step_mems: &[String],
    next_x86: &ExecState,
    stride: usize,
) -> Result<FrameMap, TvError> {
    let pro_sd = parse_script_data(pro_script, false)
        .ok_or_else(|| TvError::Z3Protocol("failed parsing prologue SMT script".to_owned()))?;
    let step_ir_sd = parse_script_data(step_ir_script, false)
        .ok_or_else(|| TvError::Z3Protocol("failed parsing IR step SMT script".to_owned()))?;
    let step_x86_sd = parse_script_data(step_x86_script, false)
        .ok_or_else(|| TvError::Z3Protocol("failed parsing x86 step SMT script".to_owned()))?;

    let mut x86_cands: Vec<SlotLoc> = Vec::with_capacity(32 + sym_x86.stack.len());
    for r in 0u8..16 {
        x86_cands.push(SlotLoc::Gpr(r));
    }
    for r in 0u8..16 {
        x86_cands.push(SlotLoc::XmmLo32(r));
    }
    for &off in sym_x86.stack.keys() {
        x86_cands.push(SlotLoc::Stack64(off));
    }

    let n_slots = slices.plan.scalar_slots.len();
    let run_traces = |equalize_prefixes: bool| -> Result<(Vec<[u64; 6]>, Vec<[u64; 6]>), TvError> {
        let mut ir_sigs: Vec<[u64; 6]> = vec![[0; 6]; n_slots];
        let mut x86_sigs: Vec<[u64; 6]> = vec![[0; 6]; x86_cands.len()];

        for trace_idx in 0..2usize {
            let mut rng =
                SplitMix64::new(0x5EED_0412_0001u64.wrapping_add((trace_idx as u64) * 0x9E37));
            let mut pro_env_opt = None;
            for attempt in 0..12 {
                let mut init = seed_init_env(&pro_sd, ir, &mut rng, trace_idx == 1);
                if equalize_prefixes {
                    equalize_same_ty_buf_prefixes(&pro_sd, ir, &mut init, &mut rng);
                }
                if attempt >= 8 {
                    equalize_dyn_buf_lens(
                        &pro_sd,
                        ir,
                        &mut init,
                        if trace_idx == 1 { 128 } else { 64 },
                    );
                }
                let evaluated = eval_all_defs(&pro_sd, &init);
                if enter_cond == "true" || eval_sym(&pro_sd, &evaluated, enter_cond) != 0 {
                    pro_env_opt = Some(evaluated);
                    break;
                }
            }
            let pro_env = pro_env_opt.ok_or_else(|| {
                TvError::LoweringStructure("SplitMix64 failed to satisfy enter_cond".to_owned())
            })?;

            let mut cur_ir_vals: Vec<u64> = pro_ir_slots
                .iter()
                .map(|s| eval_sym(&pro_sd, &pro_env, s))
                .collect();
            let mut cur_ir_mems: Vec<EvalVal> = pro_mems
                .iter()
                .map(|m| eval_sym_val(&pro_sd, &pro_env, m))
                .collect();

            let mut cur_x86_vals: Vec<u64> = x86_cands
                .iter()
                .map(|loc| match loc {
                    SlotLoc::Gpr(r) => {
                        eval_sym(&pro_sd, &pro_env, &pro_x86.regs[usize::from(*r)].bv)
                    }
                    SlotLoc::XmmLo32(r) => {
                        match eval_sym_val(&pro_sd, &pro_env, &pro_x86.ymms[usize::from(*r)]) {
                            EvalVal::Bv(v, _) => (v as u64) & 0xFFFF_FFFF,
                            EvalVal::BvWide(l, _) => (l[0] as u64) & 0xFFFF_FFFF,
                            _ => 0,
                        }
                    }
                    SlotLoc::Stack64(off) => pro_x86
                        .stack
                        .get(off)
                        .map_or(0, |rv| eval_sym(&pro_sd, &pro_env, &rv.bv)),
                    SlotLoc::Const64(c) => *c,
                })
                .collect();
            let mut cur_x86_mems: Vec<EvalVal> = pro_x86
                .mems
                .iter()
                .map(|m| eval_sym_val(&pro_sd, &pro_env, m))
                .collect();

            let base_col = trace_idx * 3;
            for (s, &v) in cur_ir_vals.iter().enumerate() {
                ir_sigs[s][base_col] = v;
            }
            for (c, &v) in cur_x86_vals.iter().enumerate() {
                x86_sigs[c][base_col] = v;
            }

            // Copy shared prologue constants (in_arg_*, buf_len_*, byte_buf_ptr_*) into step envs.
            let copy_shared = |sd: &ScriptData, dst: &mut [EvalVal]| {
                for (idx, decl) in sd.decls.iter().enumerate() {
                    if sd.defs[idx].is_none()
                        && let Some(&p_idx) = pro_sd.decl_map.get(&decl.name)
                    {
                        dst[idx] = pro_env[p_idx].clone();
                    }
                }
            };

            for step in 1..=2usize {
                let mut ir_in = vec![EvalVal::Other; step_ir_sd.decls.len()];
                copy_shared(&step_ir_sd, &mut ir_in);
                for (s, sym) in sym_ir_slots.iter().enumerate() {
                    if let Some(&idx) = step_ir_sd.decl_map.get(sym) {
                        ir_in[idx] = EvalVal::Bv(u128::from(cur_ir_vals[s]), 64);
                    }
                }
                for (m, mem_sym) in ir_step_mems.iter().enumerate() {
                    if let Some(&idx) = step_ir_sd.decl_map.get(mem_sym) {
                        ir_in[idx] = cur_ir_mems[m].clone();
                    }
                }
                let ir_out = eval_all_defs(&step_ir_sd, &ir_in);
                cur_ir_vals = next_ir_slots
                    .iter()
                    .map(|s| eval_sym(&step_ir_sd, &ir_out, s))
                    .collect();
                cur_ir_mems = next_ir_mems
                    .iter()
                    .map(|m| eval_sym_val(&step_ir_sd, &ir_out, m))
                    .collect();
                for (s, &v) in cur_ir_vals.iter().enumerate() {
                    ir_sigs[s][base_col + step] = v;
                }

                let mut x_in = vec![EvalVal::Other; step_x86_sd.decls.len()];
                copy_shared(&step_x86_sd, &mut x_in);
                for (c, loc) in x86_cands.iter().enumerate() {
                    let v = cur_x86_vals[c];
                    match loc {
                        SlotLoc::Gpr(r) => {
                            if let Some(&idx) =
                                step_x86_sd.decl_map.get(&sym_x86.regs[usize::from(*r)].bv)
                            {
                                x_in[idx] = EvalVal::Bv(u128::from(v), 64);
                            }
                        }
                        SlotLoc::XmmLo32(r) => {
                            if let Some(&idx) =
                                step_x86_sd.decl_map.get(&sym_x86.ymms[usize::from(*r)])
                            {
                                x_in[idx] = EvalVal::BvWide([u128::from(v), 0, 0, 0], 256);
                            }
                        }
                        SlotLoc::Stack64(off) => {
                            if let Some(rv) = sym_x86.stack.get(off)
                                && let Some(&idx) = step_x86_sd.decl_map.get(&rv.bv)
                            {
                                x_in[idx] = EvalVal::Bv(u128::from(v), 64);
                            }
                        }
                        SlotLoc::Const64(_) => {}
                    }
                }
                for (m, mem_sym) in x86_step_mems.iter().enumerate() {
                    if let Some(&idx) = step_x86_sd.decl_map.get(mem_sym) {
                        x_in[idx] = cur_x86_mems[m].clone();
                    }
                }
                let x_out = eval_all_defs(&step_x86_sd, &x_in);
                cur_x86_vals = x86_cands
                    .iter()
                    .map(|loc| match loc {
                        SlotLoc::Gpr(r) => {
                            eval_sym(&step_x86_sd, &x_out, &next_x86.regs[usize::from(*r)].bv)
                        }
                        SlotLoc::XmmLo32(r) => {
                            match eval_sym_val(
                                &step_x86_sd,
                                &x_out,
                                &next_x86.ymms[usize::from(*r)],
                            ) {
                                EvalVal::Bv(v, _) => (v as u64) & 0xFFFF_FFFF,
                                EvalVal::BvWide(l, _) => (l[0] as u64) & 0xFFFF_FFFF,
                                _ => 0,
                            }
                        }
                        SlotLoc::Stack64(off) => next_x86
                            .stack
                            .get(off)
                            .map_or(0, |rv| eval_sym(&step_x86_sd, &x_out, &rv.bv)),
                        SlotLoc::Const64(c) => *c,
                    })
                    .collect();
                cur_x86_mems = next_x86
                    .mems
                    .iter()
                    .map(|m| eval_sym_val(&step_x86_sd, &x_out, m))
                    .collect();
                for (c, &v) in cur_x86_vals.iter().enumerate() {
                    x86_sigs[c][base_col + step] = v;
                }
            }
        }
        Ok((ir_sigs, x86_sigs))
    };

    let (ind_slot_pos, limit_slot_pos, limit_signed) = detect_ind_and_limit(slices);
    let (mut ir_sigs, mut x86_sigs) = run_traces(false)?;
    let trace_stalled = |trace_fp: &[u64; 6]| {
        (trace_fp[1] == trace_fp[0] && trace_fp[2] == trace_fp[0])
            || (trace_fp[4] == trace_fp[3] && trace_fp[5] == trace_fp[3])
    };
    let x86_advances = x86_sigs.iter().any(|trace_fp| {
        trace_fp[1] != trace_fp[0]
            || trace_fp[2] != trace_fp[0]
            || trace_fp[4] != trace_fp[3]
            || trace_fp[5] != trace_fp[3]
    });
    let ir_stalled = ir.bufs.len() >= 2
        && !ir_sigs.is_empty()
        && x86_advances
        && (ind_slot_pos.is_some_and(|p| trace_stalled(&ir_sigs[p]))
            || ir_sigs.iter().all(trace_stalled));
    if ir_stalled {
        (ir_sigs, x86_sigs) = run_traces(true)?;
    }

    let Op::Theta { body, .. } = &ir.nodes[slices.plan.theta_nid].op else {
        unreachable!();
    };
    let breg_args = &ir.regions[*body].arguments;
    let reg_hint_loc = |orig_slot: usize| -> Option<SlotLoc> {
        let arg_id = breg_args.get(orig_slot)?;
        let pr = equiv.reg_map.assignments.get(arg_id)?;
        Some(match pr.class {
            RegClass::Gpr => SlotLoc::Gpr(pr.index),
            RegClass::Vec => SlotLoc::XmmLo32(pr.index),
        })
    };

    let mut used_locs = vec![false; x86_cands.len()];
    let mut slot_locs: Vec<Option<SlotLoc>> = vec![None; n_slots];
    // Pass 1: exact 6-tuple (t=0,1,2 across 2 SplitMix64 traces) match.
    for (pos, &orig_slot) in slices.plan.scalar_slots.iter().enumerate() {
        let ty = slices.plan.slot_tys[orig_slot];
        let target: [u64; 6] = std::array::from_fn(|k| mask_u64_for_ty(ir_sigs[pos][k], ty));
        let hint = reg_hint_loc(orig_slot);
        let mut best: Option<(usize, u8)> = None;
        for (c_idx, loc) in x86_cands.iter().enumerate() {
            let cand: [u64; 6] = std::array::from_fn(|k| mask_u64_for_ty(x86_sigs[c_idx][k], ty));
            if cand != target {
                continue;
            }
            let type_pref = match (ty == ElemTy::F32, loc) {
                (true, SlotLoc::XmmLo32(_)) | (false, SlotLoc::Gpr(_)) => 0u8,
                (_, SlotLoc::Stack64(_)) => 2u8,
                _ => 1u8,
            };
            let hint_pen = if hint.as_ref() == Some(loc) { 0u8 } else { 2u8 };
            let used_pen = u8::from(used_locs[c_idx]) * 8;
            let score = used_pen + hint_pen + type_pref;
            if best.is_none_or(|(_, bs)| score < bs) {
                best = Some((c_idx, score));
            }
        }
        if let Some((c_idx, _)) = best {
            used_locs[c_idx] = true;
            slot_locs[pos] = Some(x86_cands[c_idx].clone());
        }
    }
    // Pass 2: fallback for mutated loop bodies (t=0 agreement + reg_map hint / free slot).
    for (pos, &orig_slot) in slices.plan.scalar_slots.iter().enumerate() {
        if slot_locs[pos].is_some() {
            continue;
        }
        let ty = slices.plan.slot_tys[orig_slot];
        let t0_a = mask_u64_for_ty(ir_sigs[pos][0], ty);
        let t0_b = mask_u64_for_ty(ir_sigs[pos][3], ty);
        if t0_a == t0_b && is_header_const_under_cont(ir, *body, orig_slot, t0_a) {
            slot_locs[pos] = Some(SlotLoc::Const64(t0_a));
            continue;
        }
        let hint = reg_hint_loc(orig_slot);
        let ir_mutates = ir_sigs[pos].iter().any(|&v| mask_u64_for_ty(v, ty) != t0_a);
        let s = stride as u64;
        let expected_ind: [u64; 6] = [
            t0_a,
            mask_u64_for_ty(t0_a.wrapping_add(s), ty),
            mask_u64_for_ty(t0_a.wrapping_add(2 * s), ty),
            t0_b,
            mask_u64_for_ty(t0_b.wrapping_add(s), ty),
            mask_u64_for_ty(t0_b.wrapping_add(2 * s), ty),
        ];
        let mut best: Option<(usize, u8)> = None;
        for (c_idx, loc) in x86_cands.iter().enumerate() {
            if used_locs[c_idx] {
                continue;
            }
            let c0_a = mask_u64_for_ty(x86_sigs[c_idx][0], ty);
            let c0_b = mask_u64_for_ty(x86_sigs[c_idx][3], ty);
            if (c0_a, c0_b) != (t0_a, t0_b) {
                continue;
            }
            let cand_6: [u64; 6] = std::array::from_fn(|k| mask_u64_for_ty(x86_sigs[c_idx][k], ty));
            let x86_mutates = cand_6.iter().any(|&v| v != c0_a);
            let ind_pen = if Some(pos) == ind_slot_pos && cand_6 != expected_ind {
                16u8
            } else {
                0u8
            };
            let static_pen = if ir_mutates && !x86_mutates {
                16u8
            } else {
                0u8
            };
            let type_pref = match (ty == ElemTy::F32, loc) {
                (true, SlotLoc::XmmLo32(_)) | (false, SlotLoc::Gpr(_)) => 0u8,
                (_, SlotLoc::Stack64(_)) => 2u8,
                _ => 1u8,
            };
            let hint_pen = if hint.as_ref() == Some(loc) { 0u8 } else { 4u8 };
            let score = ind_pen + static_pen + hint_pen + type_pref;
            if best.is_none_or(|(_, bs)| score < bs) {
                best = Some((c_idx, score));
            }
        }
        if let Some((c_idx, _)) = best {
            used_locs[c_idx] = true;
            slot_locs[pos] = Some(x86_cands[c_idx].clone());
        } else if ir_sigs[pos].iter().all(|&v| mask_u64_for_ty(v, ty) == t0_a) {
            slot_locs[pos] = Some(SlotLoc::Const64(t0_a));
        } else {
            return Err(TvError::LoweringStructure(format!(
                "no x86 location matched IR Theta slot {pos} (ty={ty:?})"
            )));
        }
    }
    let slot_locs: Vec<SlotLoc> = slot_locs.into_iter().map(Option::unwrap).collect();
    let shadow_ivs = detect_shadow_ivs(slices, ind_slot_pos, pro_ir_slots);
    Ok(FrameMap {
        slot_locs,
        stride,
        ind_slot_pos,
        limit_slot_pos,
        limit_expr: None,
        limit_signed,
        shadow_ivs,
        x86_pins: Vec::new(),
    })
}
