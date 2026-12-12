//! Stride-`k` `MainAndTail` inductive lockstep verification (`Invariant I2`).

use std::time::Instant;

use crate::ir::{EquivWitness, Function};
use crate::tv::rvsdg_bv::{EncodedFunctionBv, SharedBvInputs};
use crate::tv::smt2::{SmtBuilder, TvError, TvVerdict};
use crate::tv::x86_decode::{ExecState, Z3ProofScope};

use super::main_o0_o2::check_main_o0_and_o2;
pub(super) use super::main_o0_o2::run_o2_slices;
pub(super) use super::o1_base::check_o1_base;
use super::o1_base::check_o1_base_with_pre_tail;
use super::step_ir::IrLoopSlices;
use super::step_x86::{X86LoopSeg, X86SegmentOut};
use super::{InductiveTvReport, Z3Pool, check_loop_o0_and_o2, check_o3_exit};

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
