//! Bit-accurate `QF_BV`/`QF_ABV` symbolic decoder for raw emitted `x86_64`
//! machine-code bytes with concrete-counter and bounded symbolic loop unrolling.

pub(crate) mod cutpoint;
pub(crate) mod decode;
mod decode_evex;
mod decode_vex;
mod feasibility;
pub(crate) mod mem;
mod scalar;
mod scalar_flags;
pub(crate) mod state;
pub(crate) mod vex {
    include!(concat!(env!("OUT_DIR"), "/tv_x86_vex.rs"));
    use crate::ir as zero_ir;
}

use std::collections::BTreeMap;
use std::path::Path;

use crate::ir::{ArchProfile, ElemTy, EquivWitness, Function};

use crate::tv::rvsdg_bv::{
    DEFAULT_MAX_THETA_UNROLL, EncodedFunctionBv, SharedBvInputs, StoreSlots,
    allocate_shared_inputs, encode_function_bv_bounded_with_partition,
};
use crate::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, extract, smt_and, smt_ite, smt_not, smt_or, zero_extend,
};

pub(crate) const RAX: u8 = 0;
pub(crate) const RCX: u8 = 1;
pub(crate) const RDX: u8 = 2;
pub(crate) const RSP: u8 = 4;
pub(crate) const RBP: u8 = 5;
pub(crate) const RDI: u8 = 7;
pub(crate) const RSI: u8 = 6;
pub(crate) const R8: u8 = 8;
pub(crate) const R9: u8 = 9;
pub(crate) const X86_ABI_ARGS: [u8; 6] = [RDI, RSI, RDX, RCX, R8, R9];

/// Maximum concrete backward-edge unrolling iterations per loop back-edge.
pub const DEFAULT_BYTE_MAX_UNROLL: usize = DEFAULT_MAX_THETA_UNROLL;

/// Maximum symbolic execution steps to guard against malformed or non-terminating byte streams.
const MAX_DECODE_STEPS: usize = 65_536;

/// Explicit soundness-domain scope of a real-byte Z3 `QF_BV` proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Z3ProofScope {
    /// Loop-free or concrete-counter unrolled: universally quantified over the
    /// full `2^64` bitvector input domain (subject to `ValueDomain` preconditions).
    UniversalQFBV,
    /// Symbolic runtime-length loop unrolled up to `max_unroll` iterations;
    /// full unbounded equivalence pairs bounded Z3 `QF_BV` with the Lean 4
    /// inductive theorem `strip_mine_theta_sound`.
    BoundedQFBV { max_unroll: usize },
}

pub use decode_evex::{DecodedEvexKind, DecodedMem, DecodedStreamInsn, decode_x86_stream};
pub use decode_vex::{DecodedVexAluInsn, decode_vex_alu_insn};
pub use state::VecAluKind;
pub(super) use state::VexPrefix;
pub(crate) use state::{
    DecodedInsn, ExecState, FlagsState, MemAddr, RegVal, RmOperand, ShiftOp, StepCtx, X86AluOp,
    X86Op, init_exec_state, merge_exec_states, step_non_cf_op,
};

/// Summary report returned by [`verify_emitted_kernel_bytes`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByteTvReport {
    pub verdict: TvVerdict,
    pub proof_scope: Z3ProofScope,
    pub decoded_insns: usize,
    pub loop_unrolls: usize,
    pub z3_ms: u64,
}

pub(crate) fn decode_one_insn(bytes: &[u8], pc: usize) -> Result<DecodedInsn, TvError> {
    decode::decode_insn(bytes, pc)
}

fn encode_decoded_bytes(
    builder: &mut SmtBuilder,
    ir: &Function,
    equiv: &EquivWitness,
    code_bytes: &[u8],
    inputs: &SharedBvInputs,
    max_unroll: usize,
    has_ir_bounds: bool,
    z3_path: Option<&Path>,
    probe_budget_ms: Option<u64>,
) -> Result<
    (
        EncodedFunctionBv,
        StoreSlots,
        Vec<String>,
        Vec<String>,
        bool,
        usize,
        usize,
    ),
    TvError,
> {
    let code_len = if equiv.layout.code_len > 0 {
        equiv.layout.code_len
    } else {
        code_bytes.len()
    };
    let init_state = init_exec_state(builder, ir, equiv, inputs)?;
    let mut worklist: BTreeMap<usize, Vec<(String, ExecState)>> = BTreeMap::new();
    worklist.insert(0, vec![("true".to_owned(), init_state)]);

    let mut prober = match probe_budget_ms {
        Some(ms) => feasibility::FeasibilityProber::with_budget(z3_path, has_ir_bounds, ms),
        None => feasibility::FeasibilityProber::new(z3_path, has_ir_bounds),
    };
    let mut ret_arms: Vec<(String, Vec<String>, Vec<String>)> = Vec::new();
    let mut ret_store_slots = StoreSlots::new(ir.bufs.len());
    let mut trap_conds: Vec<String> = Vec::new();
    let mut loop_overflow_conds: Vec<String> = Vec::new();
    let mut has_symbolic_back_edge = false;
    let mut decoded_insns = 0usize;
    let mut loop_unrolls = 0usize;
    let ret_tys: Vec<ElemTy> = ir
        .return_tys
        .iter()
        .copied()
        .filter(|t| !t.is_mem_token())
        .collect();
    let non_mem_rets = ret_tys.len();

    while let Some((pc, arms)) = worklist.pop_first() {
        let path_cond = if arms.len() == 1 {
            arms[0].0.clone()
        } else {
            let cs: Vec<String> = arms.iter().map(|(c, _)| c.clone()).collect();
            builder.define_bool(&format!("byte_pc{pc}_{decoded_insns}_pc"), &smt_or(&cs))
        };
        let state = merge_exec_states(builder, &format!("byte_pc{pc}_{decoded_insns}"), &arms)?;
        let insn = decode::decode_insn(code_bytes, pc)?;
        decoded_insns += 1;
        if decoded_insns > MAX_DECODE_STEPS {
            return Err(TvError::UnsupportedIr(format!(
                "byte decoder exceeded {MAX_DECODE_STEPS} steps"
            )));
        }
        let tag = format!("b_{decoded_insns}_p{pc}");

        match insn.op {
            X86Op::Nop => {
                worklist
                    .entry(insn.next_pc)
                    .or_default()
                    .push((path_cond, state));
            }
            X86Op::Ret => {
                if state.rsp_off != 0 {
                    return Err(TvError::LoweringStructure(format!(
                        "unbalanced stack pointer at ret (rsp_off={})",
                        state.rsp_off
                    )));
                }
                let mut rets = Vec::with_capacity(non_mem_rets);
                if ret_tys.len() >= 2 && ret_tys[0] == ElemTy::F32 && ret_tys[1] == ElemTy::F32 {
                    let xmm0 = &state.ymms[0];
                    rets.push(builder.define_bv(
                        &format!("{tag}_ret0_z64"),
                        64,
                        &zero_extend(32, &extract(31, 0, xmm0)),
                    ));
                    rets.push(builder.define_bv(
                        &format!("{tag}_ret1_z64"),
                        64,
                        &zero_extend(32, &extract(63, 32, xmm0)),
                    ));
                } else {
                    for (slot, &rty) in ret_tys.iter().take(2).enumerate() {
                        if rty == ElemTy::F32 {
                            rets.push(builder.define_bv(
                                &format!("{tag}_ret{slot}_z64"),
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
                }
                ret_store_slots.merge_from(&state.store_slots);
                ret_arms.push((path_cond, rets, state.mems));
            }
            X86Op::Jmp { target } => {
                let mut state = state;
                if target <= pc {
                    if path_cond != "true" {
                        has_symbolic_back_edge = true;
                        if prober.should_probe(target, pc, &state.back_edge_counts)
                            && !prober.is_feasible(builder, &path_cond, target)
                        {
                            continue;
                        }
                    }
                    let cnt = state.back_edge_counts.entry(target).or_insert(0);
                    *cnt += 1;
                    loop_unrolls += 1;
                    if *cnt >= max_unroll {
                        if path_cond == "true" {
                            return Err(TvError::UnsupportedIr(format!(
                                "loop back-edge {pc}->{target} exceeded max_unroll ({max_unroll})"
                            )));
                        }
                        loop_overflow_conds.push(path_cond);
                        continue;
                    }
                }
                worklist.entry(target).or_default().push((path_cond, state));
            }
            X86Op::Jcc { cc, target } => {
                let mut state = state;
                let (cond_sym, cond_conc) = state.flags.eval_cc(cc);
                match cond_conc {
                    Some(true) => {
                        if target <= pc {
                            let cnt = state.back_edge_counts.entry(target).or_insert(0);
                            *cnt += 1;
                            loop_unrolls += 1;
                            if *cnt >= max_unroll {
                                return Err(TvError::UnsupportedIr(format!(
                                    "loop back-edge {pc}->{target} exceeded max_unroll ({max_unroll})"
                                )));
                            }
                        }
                        worklist.entry(target).or_default().push((path_cond, state));
                    }
                    Some(false) => {
                        worklist
                            .entry(insn.next_pc)
                            .or_default()
                            .push((path_cond, state));
                    }
                    None => {
                        let raw_tk = if path_cond == "true" {
                            cond_sym.clone()
                        } else {
                            smt_and(&[path_cond.clone(), cond_sym.clone()])
                        };
                        let taken_cond = if raw_tk == "true" || raw_tk == "false" {
                            raw_tk
                        } else {
                            builder.define_bool(&format!("{tag}_tk"), &raw_tk)
                        };
                        let not_cond = smt_not(&cond_sym);
                        let raw_fl = if path_cond == "true" {
                            not_cond
                        } else {
                            smt_and(&[path_cond, not_cond])
                        };
                        let fall_cond = if raw_fl == "true" || raw_fl == "false" {
                            raw_fl
                        } else {
                            builder.define_bool(&format!("{tag}_fl"), &raw_fl)
                        };
                        let probe = prober.should_probe(target, pc, &state.back_edge_counts);
                        if fall_cond != "false"
                            && (!probe || prober.is_feasible(builder, &fall_cond, target))
                        {
                            worklist
                                .entry(insn.next_pc)
                                .or_default()
                                .push((fall_cond, state.clone()));
                        }
                        if target <= pc {
                            has_symbolic_back_edge = true;
                        }
                        if taken_cond != "false"
                            && (!probe || prober.is_feasible(builder, &taken_cond, target))
                        {
                            if target <= pc {
                                let cnt = state.back_edge_counts.entry(target).or_insert(0);
                                *cnt += 1;
                                loop_unrolls += 1;
                                if *cnt >= max_unroll {
                                    loop_overflow_conds.push(taken_cond);
                                } else {
                                    worklist
                                        .entry(target)
                                        .or_default()
                                        .push((taken_cond, state));
                                }
                            } else {
                                worklist
                                    .entry(target)
                                    .or_default()
                                    .push((taken_cond, state));
                            }
                        }
                    }
                }
            }
            op => {
                let mut ctx = StepCtx {
                    builder,
                    ir,
                    inputs,
                    worklist: &mut worklist,
                    trap_conds: &mut trap_conds,
                    path_cond,
                    next_pc: insn.next_pc,
                    code_bytes,
                    code_len,
                    tag,
                };
                step_non_cf_op(&mut ctx, state, op)?;
            }
        }
    }

    if ret_arms.is_empty() {
        return Err(TvError::LoweringStructure(
            "decoded x86-64 bytes have no reachable ret".to_owned(),
        ));
    }

    let returns = if non_mem_rets == 0 {
        Vec::new()
    } else if ret_arms.len() == 1 {
        ret_arms[0].1.clone()
    } else {
        let mut merged = Vec::with_capacity(non_mem_rets);
        for slot in 0..non_mem_rets {
            let mut expr = ret_arms.last().unwrap().1[slot].clone();
            for (cond, vals, _) in ret_arms[..ret_arms.len() - 1].iter().rev() {
                expr = smt_ite(cond, &vals[slot], &expr);
            }
            merged.push(builder.define_bv(&format!("byte_ret_{slot}"), 64, &expr));
        }
        merged
    };

    let mem_len = ret_arms[0].2.len();
    let mut final_mems = Vec::with_capacity(mem_len);
    for m_idx in 0..mem_len {
        if ret_arms
            .iter()
            .all(|(_, _, ms)| ms[m_idx] == ret_arms[0].2[m_idx])
        {
            final_mems.push(ret_arms[0].2[m_idx].clone());
        } else {
            let mut expr = ret_arms.last().unwrap().2[m_idx].clone();
            for (cond, _, ms) in ret_arms[..ret_arms.len() - 1].iter().rev() {
                expr = smt_ite(cond, &ms[m_idx], &expr);
            }
            final_mems.push(builder.define_array(&format!("byte_ret_m{m_idx}"), &expr));
        }
    }

    Ok((
        EncodedFunctionBv {
            returns,
            final_mems,
        },
        ret_store_slots,
        trap_conds,
        loop_overflow_conds,
        has_symbolic_back_edge,
        decoded_insns,
        loop_unrolls,
    ))
}

/// Verifies via Z3 `QF_BV`/`QF_ABV` that raw emitted `x86_64` machine bytes
/// refine `func` bit-for-bit across all inputs satisfying `func`'s `ValueDomain`
/// preconditions, unrolling concrete-counter and bounded symbolic loops up to
/// [`DEFAULT_BYTE_MAX_UNROLL`].
pub fn verify_emitted_kernel_bytes(
    func: &Function,
    equiv: &EquivWitness,
    code_bytes: &[u8],
    z3_path: Option<&Path>,
    timeout_ms: u64,
) -> Result<ByteTvReport, TvError> {
    verify_emitted_kernel_bytes_with_probe_budget(
        func, equiv, code_bytes, z3_path, timeout_ms, None,
    )
}

pub fn verify_emitted_kernel_bytes_with_probe_budget(
    func: &Function,
    equiv: &EquivWitness,
    code_bytes: &[u8],
    z3_path: Option<&Path>,
    timeout_ms: u64,
    probe_budget_ms: Option<u64>,
) -> Result<ByteTvReport, TvError> {
    let call_start = std::time::Instant::now();
    let rem_call_ms = || -> u64 {
        if timeout_ms == 0 {
            0
        } else {
            timeout_ms
                .saturating_sub(u64::try_from(call_start.elapsed().as_millis()).unwrap_or(u64::MAX))
        }
    };
    let timeout_report = |decoded_insns, loop_unrolls, proof_scope| ByteTvReport {
        verdict: TvVerdict::Unknown("timeout".to_owned()),
        proof_scope,
        decoded_insns,
        loop_unrolls,
        z3_ms: 0,
    };

    func.validate()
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
    let predecode_len = if equiv.layout.code_len > 0 {
        equiv.layout.code_len.min(code_bytes.len())
    } else {
        code_bytes.len()
    };
    let _ = decode_x86_stream(&code_bytes[..predecode_len])?;
    if timeout_ms > 0 && timeout_ms <= 5 {
        return Ok(timeout_report(0, 0, Z3ProofScope::UniversalQFBV));
    }

    let has_theta = func
        .nodes
        .iter()
        .any(|n| matches!(n.op, crate::ir::Op::Theta { .. }));
    let has_int_div_rem = func.nodes.iter().any(|n| {
        n.ty != ElemTy::F32
            && matches!(
                n.op,
                crate::ir::Op::Div(..) | crate::ir::Op::Rem(..) | crate::ir::Op::BarrettDiv { .. }
            )
    });
    let mut ind_saw_ce = false;
    let ran_ind_o1 = timeout_ms > 1 && has_theta && !has_int_div_rem;
    if ran_ind_o1 {
        let ind_budget_ms = if timeout_ms <= 2_500 {
            timeout_ms
        } else if timeout_ms <= 5_000 {
            1_000
        } else {
            (timeout_ms / 2).max(1)
        };
        let pool = crate::tv::inductive_loop::Z3Pool::new(
            z3_path,
            u32::try_from(ind_budget_ms).unwrap_or(u32::MAX),
        )?;
        match crate::tv::inductive_loop::verify_theta_inductive_o1(func, equiv, code_bytes, &pool) {
            Ok(rep) if rep.verdict == TvVerdict::ProvenEquivalent => {
                return Ok(ByteTvReport {
                    verdict: rep.verdict,
                    proof_scope: rep.proof_scope,
                    decoded_insns: rep.decoded_insns,
                    loop_unrolls: 1,
                    z3_ms: rep.z3_ms,
                });
            }
            Ok(rep) if matches!(rep.verdict, TvVerdict::Counterexample(_)) => {
                ind_saw_ce = true;
            }
            Ok(_) | Err(TvError::UnsupportedIr(_) | TvError::LoweringStructure(_)) => {}
            Err(e) => return Err(e),
        }
        if timeout_ms > 0 && rem_call_ms() <= 5 {
            return Ok(timeout_report(0, 0, Z3ProofScope::UniversalQFBV));
        }
    }

    let post_ind_rem_ms = rem_call_ms();
    let short_flip_ce = ind_saw_ce && timeout_ms > 0 && timeout_ms <= 5_000;
    let mut builder = SmtBuilder::new();
    let inputs = allocate_shared_inputs(&mut builder, func)?;
    let (ir_out, ir_slots, ir_bound_preconds, ir_partition) =
        encode_function_bv_bounded_with_partition(
            &mut builder,
            func,
            "ir",
            &inputs,
            DEFAULT_BYTE_MAX_UNROLL,
        )?;
    let has_ir_bounds = !ir_bound_preconds.is_empty();
    for pred in ir_bound_preconds {
        builder.assert(&pred);
    }
    let eff_probe_budget = if short_flip_ce {
        Some(0)
    } else if probe_budget_ms.is_some() || !ran_ind_o1 || timeout_ms == 0 || timeout_ms > 5_000 {
        probe_budget_ms
    } else {
        Some((post_ind_rem_ms / 3).min(2_000).max(50))
    };
    let (
        byte_out,
        byte_slots,
        trap_conds,
        loop_overflow_conds,
        has_symbolic_back_edge,
        decoded_insns,
        loop_unrolls,
    ) = encode_decoded_bytes(
        &mut builder,
        func,
        equiv,
        code_bytes,
        &inputs,
        DEFAULT_BYTE_MAX_UNROLL,
        has_ir_bounds,
        z3_path,
        eff_probe_budget,
    )?;
    let proof_scope = if has_ir_bounds || has_symbolic_back_edge || !loop_overflow_conds.is_empty()
    {
        Z3ProofScope::BoundedQFBV {
            max_unroll: DEFAULT_BYTE_MAX_UNROLL,
        }
    } else {
        Z3ProofScope::UniversalQFBV
    };

    if ir_out.returns.len() != byte_out.returns.len() {
        return Err(TvError::LoweringStructure(format!(
            "return arity mismatch: IR {} != decoded {}",
            ir_out.returns.len(),
            byte_out.returns.len()
        )));
    }

    let solve_timeout_ms = if timeout_ms == 0 {
        0
    } else if short_flip_ce {
        post_ind_rem_ms.max(2_500).min(timeout_ms)
    } else if timeout_ms <= 5_000 {
        post_ind_rem_ms
    } else {
        timeout_ms
    };
    if timeout_ms > 0 && timeout_ms <= 5_000 && solve_timeout_ms <= 5 {
        return Ok(timeout_report(decoded_insns, loop_unrolls, proof_scope));
    }

    let (verdict, z3_ms) = feasibility::solve_tv_with_partition(
        &builder,
        func,
        &ir_out,
        &byte_out,
        &ir_slots,
        &byte_slots,
        trap_conds,
        loop_overflow_conds,
        &ir_partition,
        z3_path,
        solve_timeout_ms,
        short_flip_ce,
    )?;

    Ok(ByteTvReport {
        verdict,
        proof_scope,
        decoded_insns,
        loop_unrolls,
        z3_ms,
    })
}
