//! Symbolic x86-64 machine-code segmentation for `O(1)` inductive `Theta` TV.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::ir::{ElemTy, EquivWitness, Function};
use crate::tv::rvsdg_bv::{SharedBvInputs, StoreSlots};
use crate::tv::smt2::{
    SmtBuilder, TvError, bv_u64, bveq, extract, smt_and, smt_ite, smt_not, smt_or, zero_extend,
};
use crate::tv::x86_decode::{
    ExecState, FlagsState, RAX, RDX, RegVal, RmOperand, StepCtx, X86AluOp, X86Op, decode_one_insn,
    init_exec_state, merge_exec_states, step_non_cf_op,
};

const MAX_SEG_STEPS: usize = 8192;

/// Static loop region discovered in decoded x86-64 machine code.
#[derive(Clone, Debug)]
pub(crate) struct X86LoopSeg {
    pub header_pc: usize,
    pub max_back_pc: usize,
    pub exit_pcs: BTreeSet<usize>,
}

/// Supported loop layout in emitted x86-64 bytes (scalar or stride-k main + tail).
#[derive(Clone, Debug)]
pub(crate) enum X86LoopsPlan {
    Single(X86LoopSeg),
    MainAndTail { main: X86LoopSeg, tail: X86LoopSeg },
}

/// Result of symbolically executing an acyclic x86-64 code segment.
pub(crate) struct X86SegmentOut {
    pub stop_exits: BTreeMap<usize, Vec<(String, ExecState)>>,
    pub backedge_arms: Vec<(String, ExecState)>,
    pub ret_arms: Vec<(String, Vec<String>, Vec<String>)>,
    pub trap_conds: Vec<String>,
    pub decoded_insns: usize,
}

fn collect_reachable_insns(
    code_bytes: &[u8],
    code_len: usize,
) -> Result<BTreeMap<usize, crate::tv::x86_decode::DecodedInsn>, TvError> {
    let mut insns = BTreeMap::new();
    let mut work = vec![0usize];
    while let Some(pc) = work.pop() {
        if pc >= code_len || insns.contains_key(&pc) {
            continue;
        }
        let insn = decode_one_insn(code_bytes, pc)?;
        let next = insn.next_pc;
        match insn.op {
            X86Op::Ret => {}
            X86Op::Jmp { target } => work.push(target),
            X86Op::Jcc { target, .. } => {
                work.push(next);
                work.push(target);
            }
            _ => work.push(next),
        }
        insns.insert(pc, insn);
        if insns.len() > MAX_SEG_STEPS {
            return Err(TvError::UnsupportedIr(
                "x86 static CFG exceeded MAX_SEG_STEPS".to_owned(),
            ));
        }
    }
    Ok(insns)
}

/// Returns `true` when decoded machine bytes decompose into a `MainAndTail` loop pair.
pub fn is_main_and_tail_plan(code_bytes: &[u8], code_len: usize) -> Result<bool, TvError> {
    Ok(matches!(
        discover_x86_loops(code_bytes, code_len)?,
        X86LoopsPlan::MainAndTail { .. }
    ))
}

/// Infers the main vector loop element stride (`4`, `8`, `16`, `32`, or `64`) from decoded instructions.
pub(crate) fn detect_main_loop_stride(
    code_bytes: &[u8],
    code_len: usize,
    main: &X86LoopSeg,
) -> Result<usize, TvError> {
    let insns = collect_reachable_insns(code_bytes, code_len)?;
    let mut cmp_regs = BTreeSet::new();
    let mut ymm_stores = 0usize;
    let mut xmm_stores = 0usize;
    for (_, insn) in insns.range(main.header_pc..=main.max_back_pc) {
        match insn.op {
            X86Op::AluRegRm {
                op: X86AluOp::Cmp,
                reg,
                rm: RmOperand::Reg(rm_reg),
                width: 64,
            }
            | X86Op::AluRmReg {
                op: X86AluOp::Cmp,
                rm: RmOperand::Reg(rm_reg),
                reg,
                width: 64,
            } => {
                cmp_regs.insert(reg);
                cmp_regs.insert(rm_reg);
            }
            X86Op::VexStore {
                rm: RmOperand::Mem(_),
                bytes: 32,
                ..
            }
            | X86Op::VexFp(crate::tv::smt2_fp_mem::VexFpOp::MovVecStore {
                rm: RmOperand::Mem(_),
                l: 1,
                ..
            }) => ymm_stores += 1,
            X86Op::VexStore {
                rm: RmOperand::Mem(_),
                bytes: 16,
                ..
            }
            | X86Op::VexFp(crate::tv::smt2_fp_mem::VexFpOp::MovVecStore {
                rm: RmOperand::Mem(_),
                l: 0,
                ..
            }) => xmm_stores += 1,
            _ => {}
        }
    }
    for (_, insn) in insns.range(main.header_pc..=main.max_back_pc).rev() {
        if let X86Op::AluRmImm {
            op: X86AluOp::Add | X86AluOp::Sub,
            rm: RmOperand::Reg(r),
            imm,
            width: 64,
        } = insn.op
            && cmp_regs.contains(&r)
            && matches!(imm, 4 | 8 | 16 | 32 | 64)
        {
            return Ok(imm as usize);
        }
    }
    if ymm_stores > 0 {
        return Ok(ymm_stores * 8);
    }
    if xmm_stores > 0 {
        return Ok(xmm_stores * 4);
    }
    Ok(8)
}

/// Discovers 1 scalar loop or 2 sequential loops (vector main + scalar tail).
pub(crate) fn discover_x86_loops(
    code_bytes: &[u8],
    code_len: usize,
) -> Result<X86LoopsPlan, TvError> {
    let insns = collect_reachable_insns(code_bytes, code_len)?;
    let mut headers: BTreeMap<usize, usize> = BTreeMap::new();
    for (&pc, insn) in &insns {
        let target = match insn.op {
            X86Op::Jmp { target } | X86Op::Jcc { target, .. } if target <= pc => Some(target),
            _ => None,
        };
        if let Some(hdr) = target {
            let entry = headers.entry(hdr).or_insert(pc);
            if pc > *entry {
                *entry = pc;
            }
        }
    }
    if headers.is_empty() {
        return Err(TvError::UnsupportedIr("no x86 loop back-edge".to_owned()));
    }
    if headers.len() > 2 {
        return Err(TvError::UnsupportedIr(format!(
            "found {} x86 loop headers (max 2 supported)",
            headers.len()
        )));
    }
    let segs: Vec<X86LoopSeg> = headers
        .into_iter()
        .map(|(header_pc, max_back_pc)| {
            let mut exit_pcs = BTreeSet::new();
            for (&pc, insn) in insns.range(header_pc..=max_back_pc) {
                match insn.op {
                    X86Op::Jmp { target } => {
                        if target < header_pc || target > max_back_pc {
                            exit_pcs.insert(target);
                        }
                    }
                    X86Op::Jcc { target, .. } => {
                        if target < header_pc || target > max_back_pc {
                            exit_pcs.insert(target);
                        }
                        if insn.next_pc < header_pc || insn.next_pc > max_back_pc {
                            exit_pcs.insert(insn.next_pc);
                        }
                    }
                    _ => {
                        let _ = pc;
                    }
                }
            }
            X86LoopSeg {
                header_pc,
                max_back_pc,
                exit_pcs,
            }
        })
        .collect();

    if segs.len() == 1 {
        Ok(X86LoopsPlan::Single(segs.into_iter().next().unwrap()))
    } else {
        let mut it = segs.into_iter();
        let main = it.next().unwrap();
        let tail = it.next().unwrap();
        if main.max_back_pc >= tail.header_pc {
            return Err(TvError::UnsupportedIr(
                "nested or overlapping x86 loops unsupported".to_owned(),
            ));
        }
        Ok(X86LoopsPlan::MainAndTail { main, tail })
    }
}

fn extract_ret_slots(
    builder: &mut SmtBuilder,
    state: &ExecState,
    ret_tys: &[ElemTy],
    tag: &str,
) -> Vec<String> {
    let mut rets = Vec::with_capacity(ret_tys.len());
    if ret_tys.len() >= 2 && ret_tys[0] == ElemTy::F32 && ret_tys[1] == ElemTy::F32 {
        let xmm0 = &state.ymms[0];
        rets.push(builder.define_bv(
            &format!("{tag}_r0"),
            64,
            &zero_extend(32, &extract(31, 0, xmm0)),
        ));
        rets.push(builder.define_bv(
            &format!("{tag}_r1"),
            64,
            &zero_extend(32, &extract(63, 32, xmm0)),
        ));
        return rets;
    }
    for (slot, &rty) in ret_tys.iter().take(2).enumerate() {
        if rty == ElemTy::F32 {
            rets.push(builder.define_bv(
                &format!("{tag}_r{slot}"),
                64,
                &zero_extend(32, &extract(31, 0, &state.ymms[0])),
            ));
        } else {
            let gpr = if slot == 0 || ret_tys[0] == ElemTy::F32 {
                RAX
            } else {
                RDX
            };
            rets.push(state.regs[usize::from(gpr)].bv.clone());
        }
    }
    rets
}

/// Symbolically steps an acyclic segment from `start_pc`, stopping at `Ret`,
/// back-edges to `loop_header_pc`, or any PC in `stop_pcs`.
pub(crate) fn step_x86_segment(
    builder: &mut SmtBuilder,
    ir: &Function,
    code_bytes: &[u8],
    code_len: usize,
    inputs: &SharedBvInputs,
    init_arms: Vec<(String, ExecState)>,
    start_pc: usize,
    loop_header_pc: Option<usize>,
    stop_pcs: &BTreeSet<usize>,
    tag_prefix: &str,
) -> Result<X86SegmentOut, TvError> {
    let mut worklist: BTreeMap<usize, Vec<(String, ExecState)>> = BTreeMap::new();
    worklist.insert(start_pc, init_arms);
    let mut stop_exits: BTreeMap<usize, Vec<(String, ExecState)>> = BTreeMap::new();
    let mut backedge_arms: Vec<(String, ExecState)> = Vec::new();
    let mut ret_arms: Vec<(String, Vec<String>, Vec<String>)> = Vec::new();
    let mut trap_conds: Vec<String> = Vec::new();
    let mut bool_conjuncts: HashMap<String, Vec<String>> = HashMap::new();
    let mut decoded_insns = 0usize;
    let ret_tys: Vec<ElemTy> = ir
        .return_tys
        .iter()
        .copied()
        .filter(|t| !t.is_mem_token())
        .collect();

    let mut route_target = |target: usize,
                            src_pc: usize,
                            cond: String,
                            st: ExecState,
                            worklist: &mut BTreeMap<usize, Vec<(String, ExecState)>>|
     -> Result<(), TvError> {
        if cond == "false" {
            return Ok(());
        }
        if Some(target) == loop_header_pc && target <= src_pc {
            backedge_arms.push((cond, st));
            return Ok(());
        }
        if stop_pcs.contains(&target) {
            stop_exits.entry(target).or_default().push((cond, st));
            return Ok(());
        }
        if target <= src_pc {
            return Err(TvError::UnsupportedIr(format!(
                "unexpected back-edge {src_pc}->{target} inside segment {tag_prefix}"
            )));
        }
        worklist.entry(target).or_default().push((cond, st));
        Ok(())
    };

    while let Some((pc, arms)) = worklist.pop_first() {
        let (path_cond, merge_arms_slice): (String, Vec<(String, ExecState)>) = if arms.len() == 1 {
            (arms[0].0.clone(), arms)
        } else {
            let arm_conjs: Vec<Vec<String>> = arms
                .iter()
                .map(|(c, _)| {
                    bool_conjuncts.get(c).cloned().unwrap_or_else(|| {
                        if c == "true" {
                            Vec::new()
                        } else {
                            vec![c.clone()]
                        }
                    })
                })
                .collect();
            let mut prefix_len = 0usize;
            let min_len = arm_conjs.iter().map(Vec::len).min().unwrap_or(0);
            while prefix_len < min_len
                && arm_conjs
                    .iter()
                    .all(|v| v[prefix_len] == arm_conjs[0][prefix_len])
            {
                prefix_len += 1;
            }
            let common = &arm_conjs[0][..prefix_len];
            let local_arms: Vec<(String, ExecState)> = arms
                .iter()
                .zip(arm_conjs.iter())
                .map(|((_, st), conjs)| {
                    let rem = &conjs[prefix_len..];
                    let lc = if rem.is_empty() {
                        "true".to_owned()
                    } else if rem.len() == 1 {
                        rem[0].clone()
                    } else {
                        smt_and(rem)
                    };
                    (lc, st.clone())
                })
                .collect();
            let is_comp_pair = local_arms.len() == 2
                && (local_arms[1].0 == format!("(not {})", local_arms[0].0)
                    || local_arms[0].0 == format!("(not {})", local_arms[1].0));
            let joined_cond = if is_comp_pair && !common.is_empty() {
                let pc_sym = if common.len() == 1 {
                    common[0].clone()
                } else {
                    let s = builder.define_bool(
                        &format!("{tag_prefix}_p{pc}_{decoded_insns}_pc"),
                        &smt_and(common),
                    );
                    bool_conjuncts.insert(s.clone(), common.to_vec());
                    s
                };
                pc_sym
            } else {
                let cs: Vec<String> = arms.iter().map(|(c, _)| c.clone()).collect();
                builder.define_bool(
                    &format!("{tag_prefix}_p{pc}_{decoded_insns}_pc"),
                    &smt_or(&cs),
                )
            };
            (joined_cond, local_arms)
        };
        let state = merge_exec_states(
            builder,
            &format!("{tag_prefix}_p{pc}_{decoded_insns}"),
            &merge_arms_slice,
        )?;
        let insn = decode_one_insn(code_bytes, pc)?;
        decoded_insns += 1;
        if decoded_insns > MAX_SEG_STEPS {
            return Err(TvError::UnsupportedIr(format!(
                "x86 segment {tag_prefix} exceeded {MAX_SEG_STEPS} steps"
            )));
        }
        let tag = format!("{tag_prefix}_{decoded_insns}_p{pc}");
        match insn.op {
            X86Op::Nop => {
                route_target(insn.next_pc, pc, path_cond, state, &mut worklist)?;
            }
            X86Op::Ret => {
                if state.rsp_off != 0 {
                    return Err(TvError::LoweringStructure(format!(
                        "unbalanced stack pointer at ret (rsp_off={})",
                        state.rsp_off
                    )));
                }
                let rets = extract_ret_slots(builder, &state, &ret_tys, &tag);
                ret_arms.push((path_cond, rets, state.mems));
            }
            X86Op::Jmp { target } => {
                route_target(target, pc, path_cond, state, &mut worklist)?;
            }
            X86Op::Jcc { cc, target } => {
                let (cond_sym, cond_conc) = state.flags.eval_cc(cc);
                match cond_conc {
                    Some(true) => {
                        route_target(target, pc, path_cond, state, &mut worklist)?;
                    }
                    Some(false) => {
                        route_target(insn.next_pc, pc, path_cond, state, &mut worklist)?;
                    }
                    None => {
                        let base_conjs =
                            bool_conjuncts.get(&path_cond).cloned().unwrap_or_else(|| {
                                if path_cond == "true" {
                                    Vec::new()
                                } else {
                                    vec![path_cond.clone()]
                                }
                            });
                        let raw_tk = if path_cond == "true" {
                            cond_sym.clone()
                        } else {
                            smt_and(&[path_cond.clone(), cond_sym.clone()])
                        };
                        let taken_cond = if raw_tk == "true" || raw_tk == "false" {
                            raw_tk
                        } else {
                            let s = builder.define_bool(&format!("{tag}_tk"), &raw_tk);
                            let mut c = base_conjs.clone();
                            c.push(cond_sym.clone());
                            bool_conjuncts.insert(s.clone(), c);
                            s
                        };
                        let not_cond = smt_not(&cond_sym);
                        let raw_fl = if path_cond == "true" {
                            not_cond.clone()
                        } else {
                            smt_and(&[path_cond, not_cond.clone()])
                        };
                        let fall_cond = if raw_fl == "true" || raw_fl == "false" {
                            raw_fl
                        } else {
                            let s = builder.define_bool(&format!("{tag}_fl"), &raw_fl);
                            let mut c = base_conjs;
                            c.push(not_cond);
                            bool_conjuncts.insert(s.clone(), c);
                            s
                        };
                        route_target(insn.next_pc, pc, fall_cond, state.clone(), &mut worklist)?;
                        route_target(target, pc, taken_cond, state, &mut worklist)?;
                    }
                }
            }
            op => {
                let mut inner_work: BTreeMap<usize, Vec<(String, ExecState)>> = BTreeMap::new();
                let mut ctx = StepCtx {
                    builder,
                    ir,
                    inputs,
                    worklist: &mut inner_work,
                    trap_conds: &mut trap_conds,
                    path_cond,
                    next_pc: insn.next_pc,
                    code_bytes,
                    code_len,
                    tag,
                };
                step_non_cf_op(&mut ctx, state, op)?;
                for (next_t, next_arms) in inner_work {
                    for (nc, ns) in next_arms {
                        route_target(next_t, pc, nc, ns, &mut worklist)?;
                    }
                }
            }
        }
    }

    Ok(X86SegmentOut {
        stop_exits,
        backedge_arms,
        ret_arms,
        trap_conds,
        decoded_insns,
    })
}

/// Allocates a fresh symbolic `ExecState` at a loop header or exit cutpoint,
/// sharing `sym_mems` with the IR cutpoint state and preserving pointer provenance.
pub(crate) fn alloc_symbolic_exec_state(
    builder: &mut SmtBuilder,
    ir: &Function,
    sample: &ExecState,
    sym_mems: Vec<String>,
    prefix: &str,
) -> (ExecState, Vec<String>) {
    let mut ptr_invs = Vec::new();
    let regs: [RegVal; 16] = std::array::from_fn(|r| {
        let sym = builder.declare_bv(&format!("{prefix}_r{r}"), 64);
        if let Some((b_id, off)) = sample.regs[r].ptr {
            ptr_invs.push(bveq(&sym, &sample.regs[r].bv));
            RegVal::ptr_val(sym, b_id, off, None)
        } else {
            RegVal::sym(sym)
        }
    });
    let ymms: [String; 16] =
        std::array::from_fn(|r| builder.declare_bv(&format!("{prefix}_ymm{r}"), 256));
    let mut stack = BTreeMap::new();
    for (&off, sv) in &sample.stack {
        let tag_off = if off < 0 {
            format!("n{}", -off)
        } else {
            format!("p{off}")
        };
        let sym = builder.declare_bv(&format!("{prefix}_stk_{tag_off}"), 64);
        if let Some((b_id, boff)) = sv.ptr {
            ptr_invs.push(bveq(&sym, &sv.bv));
            stack.insert(off, RegVal::ptr_val(sym, b_id, boff, None));
        } else {
            stack.insert(off, RegVal::sym(sym));
        }
    }
    let mut vec_stack = BTreeMap::new();
    for &off in sample.vec_stack.keys() {
        let tag_off = if off < 0 {
            format!("n{}", -off)
        } else {
            format!("p{off}")
        };
        vec_stack.insert(
            off,
            builder.declare_bv(&format!("{prefix}_vstk_{tag_off}"), 256),
        );
    }
    let state = ExecState {
        regs,
        ymms,
        zmms: BTreeMap::new(),
        flags: FlagsState::initial(),
        rsp_off: sample.rsp_off,
        stack,
        vec_stack,
        mems: sym_mems,
        store_slots: StoreSlots::new(ir.bufs.len()),
        back_edge_counts: BTreeMap::new(),
    };
    (state, ptr_invs)
}

/// Merges `(cond, ExecState)` arms into a single state and disjunctive path condition.
pub(crate) fn merge_arms(
    builder: &mut SmtBuilder,
    tag: &str,
    arms: &[(String, ExecState)],
) -> Result<(String, ExecState), TvError> {
    if arms.is_empty() {
        return Err(TvError::LoweringStructure(format!(
            "empty x86 branch arms at {tag}"
        )));
    }
    let cond = if arms.len() == 1 {
        arms[0].0.clone()
    } else {
        let cs: Vec<String> = arms.iter().map(|(c, _)| c.clone()).collect();
        builder.define_bool(&format!("{tag}_cond"), &smt_or(&cs))
    };
    let st = merge_exec_states(builder, tag, arms)?;
    Ok((cond, st))
}

/// Merges `ret_arms` into `(has_ret, return_bvs, final_mems)`.
pub(crate) fn merge_ret_arms(
    builder: &mut SmtBuilder,
    ir: &Function,
    tag: &str,
    arms: &[(String, Vec<String>, Vec<String>)],
) -> (String, Vec<String>, Vec<String>) {
    let non_mem_rets = ir.return_tys.iter().filter(|t| !t.is_mem_token()).count();
    let has_ret = if arms.is_empty() {
        "false".to_owned()
    } else if arms.len() == 1 {
        arms[0].0.clone()
    } else {
        let cs: Vec<String> = arms.iter().map(|(c, _, _)| c.clone()).collect();
        builder.define_bool(&format!("{tag}_hasret"), &smt_or(&cs))
    };
    if arms.is_empty() {
        return (has_ret, vec![bv_u64(0, 64); non_mem_rets], Vec::new());
    }
    let returns = if non_mem_rets == 0 {
        Vec::new()
    } else if arms.len() == 1 {
        arms[0].1.clone()
    } else {
        let mut merged = Vec::with_capacity(non_mem_rets);
        for slot in 0..non_mem_rets {
            let mut expr = arms.last().unwrap().1[slot].clone();
            for (cond, vals, _) in arms[..arms.len() - 1].iter().rev() {
                expr = smt_ite(cond, &vals[slot], &expr);
            }
            merged.push(builder.define_bv(&format!("{tag}_ret{slot}"), 64, &expr));
        }
        merged
    };
    let mem_len = arms[0].2.len();
    let mut mems = Vec::with_capacity(mem_len);
    for m_idx in 0..mem_len {
        if arms.iter().all(|(_, _, ms)| ms[m_idx] == arms[0].2[m_idx]) {
            mems.push(arms[0].2[m_idx].clone());
        } else {
            let mut expr = arms.last().unwrap().2[m_idx].clone();
            for (cond, _, ms) in arms[..arms.len() - 1].iter().rev() {
                expr = smt_ite(cond, &ms[m_idx], &expr);
            }
            mems.push(builder.define_array(&format!("{tag}_mem{m_idx}"), &expr));
        }
    }
    (has_ret, returns, mems)
}

/// Executes the prologue from PC `0` to any loop header in `stop_headers` (plus zero-trip `Ret`).
pub(crate) fn run_x86_prologue(
    builder: &mut SmtBuilder,
    ir: &Function,
    equiv: &EquivWitness,
    code_bytes: &[u8],
    code_len: usize,
    inputs: &SharedBvInputs,
    stop_headers: &[usize],
) -> Result<X86SegmentOut, TvError> {
    let init = init_exec_state(builder, ir, equiv, inputs)?;
    let stop_pcs: BTreeSet<usize> = stop_headers.iter().copied().collect();
    step_x86_segment(
        builder,
        ir,
        code_bytes,
        code_len,
        inputs,
        vec![("true".to_owned(), init)],
        0,
        None,
        &stop_pcs,
        "xpro",
    )
}

/// Extracts the `ElemTy`-width slice (`8`/`16`/`32` bits, or full `64` bits) of `bv`.
pub(crate) fn mask_for_elem_ty(bv: &str, ty: ElemTy) -> String {
    match ty {
        ElemTy::Bool | ElemTy::U8 => extract(7, 0, bv),
        ElemTy::U16 => extract(15, 0, bv),
        ElemTy::U32 | ElemTy::F32 => extract(31, 0, bv),
        _ => bv.to_owned(),
    }
}
