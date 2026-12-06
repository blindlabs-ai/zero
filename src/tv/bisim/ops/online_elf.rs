//! Online `ET_REL` `.text` live `QF_BV` 1-to-W bisimulation verifier for
//! compiled `monoid_avx2` artifacts.

use std::path::Path;
use std::time::Instant;

use crate::asm::CompiledX86;
use crate::asm::isle::monoid_avx2::classify_monoid_avx2_summary;
use crate::ir::{BlockLoweringWitness, EquivWitness, Function};
use crate::opt::monoid_vec::{
    MonoidFoldOp, MonoidLoopPlan, MonoidVecKind, classify_vec_algebra, monoid_kind_tag,
};

use crate::tv::bisim::types::{AccInMode, BisimTarget, ScalarFoldOp, ScalarStepSpec};
use crate::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, bv_u64, bvor, bvxor, extract, smt_ite, zero_extend,
};
use crate::tv::x86_decode::mem::concat_le_lanes;
use crate::tv::x86_decode::{MemAddr, RmOperand, ShiftOp, X86AluOp, X86Op};

use super::mem_buf::{BisimState, PtrRegion, set_concrete_gpr};
use super::online_algebra::verify_extended_vec_algebra_online;
use super::online_bridge::{
    verify_bitxor_u8_bit_slice, verify_popcnt_u64_two_query, verify_u16_sum32_to_u64_two_query,
};
use super::online_mutate::{
    DecodedSpan, decode_block_spans, find_matching_block_slice, find_vec_block,
    locate_rel_text_span, phys_to_hw_gpr, slice_setup_bytes, validate_witness_blocks,
};
use super::step_smt::exec_step_bytes;
use super::verify::build_mismatch_pred;

/// Result returned by [`verify_compiled_monoid_online_elf`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnlineElfBisimReport {
    pub verdict: TvVerdict,
    pub decoded_insns: usize,
    pub chunk_elems: usize,
    pub elem_bits: u8,
    pub z3_ms: u64,
    pub smt2_bytes: usize,
    pub elf_text_bytes: usize,
    pub kind_tag: String,
}

fn slice_leading_merge_bytes(text: &[u8], blk: &BlockLoweringWitness) -> Result<Vec<u8>, TvError> {
    let spans = decode_block_spans(text, blk)?;
    let mut bytes = Vec::new();
    for s in spans {
        if matches!(s.op, X86Op::VexVecAlu { .. }) {
            bytes.extend_from_slice(&text[s.off..s.off + s.len]);
        } else {
            break;
        }
    }
    Ok(bytes)
}

fn is_hred_or_fold_spans(spans: &[DecodedSpan]) -> bool {
    let has_load = spans.iter().any(|s| {
        matches!(
            s.op,
            X86Op::VexLoad {
                rm: RmOperand::Mem(_),
                ..
            } | X86Op::VexVecAlu {
                rm: RmOperand::Mem(_),
                ..
            }
        )
    });
    let has_reduce = spans.iter().any(|s| {
        matches!(
            s.op,
            X86Op::VexPmovmskb { .. } | X86Op::VexMovXmmToGpr { .. }
        )
    });
    !has_load && has_reduce
}

fn find_hred_or_fold_block(
    text: &[u8],
    blocks: &[BlockLoweringWitness],
    start_after: usize,
) -> Result<(usize, Vec<DecodedSpan>, Vec<u8>), TvError> {
    find_matching_block_slice(
        text,
        blocks,
        start_after,
        is_hred_or_fold_spans,
        "no horizontal-reduce / fold block found in witness",
    )
}

pub(super) fn mem_load_bytes_and_addr(op: X86Op) -> Option<(MemAddr, usize)> {
    match op {
        X86Op::VexLoad {
            rm: RmOperand::Mem(addr),
            bytes,
            ..
        } => Some((addr, usize::from(bytes))),
        X86Op::VexVecAlu {
            rm: RmOperand::Mem(addr),
            l,
            ..
        } => {
            let bytes = if l != 0 { 32 } else { 16 };
            Some((addr, bytes))
        }
        X86Op::VexExtend {
            rm: RmOperand::Mem(addr),
            src_bits,
            dst_bits,
            l,
            ..
        } => {
            let total_bits = if l != 0 { 256usize } else { 128usize };
            let lanes = total_bits / usize::from(dst_bits);
            Some((addr, lanes * usize::from(src_bits / 8)))
        }
        _ => None,
    }
}

fn discover_acc_gpr(spans: &[DecodedSpan]) -> Result<u8, TvError> {
    for s in spans.iter().rev() {
        match s.op {
            X86Op::AluRmReg {
                op,
                rm: RmOperand::Reg(dst),
                ..
            } if !matches!(op, X86AluOp::Cmp) => return Ok(dst),
            X86Op::AluRegRm { op, reg, .. } if !matches!(op, X86AluOp::Cmp) => return Ok(reg),
            _ => {}
        }
    }
    Err(TvError::LoweringStructure(
        "cannot discover scalar accumulator GPR from reduce block".to_owned(),
    ))
}

fn has_shl7_high_bit(spans: &[DecodedSpan]) -> bool {
    spans.iter().any(|s| {
        matches!(
            s.op,
            X86Op::ShiftImm {
                op: ShiftOp::Shl,
                imm: 7,
                ..
            }
        )
    })
}

fn custom_fold_high_bit_7(
    builder: &mut SmtBuilder,
    acc: &str,
    elem: &str,
    idx: usize,
    _extra: Option<&str>,
) -> String {
    let msb = extract(7, 7, elem);
    let bit7 = smt_ite(&format!("(= {msb} #b1)"), &bv_u64(0x80, 64), &bv_u64(0, 64));
    builder.define_bv(&format!("hb7_{idx}"), 64, &bvor(acc, &bit7))
}

fn verify_masked_ring_online(
    text: &[u8],
    witness: &EquivWitness,
    plan: &MonoidLoopPlan,
    z3_path: Option<&Path>,
    timeout_ms: u32,
) -> Result<OnlineElfBisimReport, TvError> {
    if plan.slice_args.len() != 2 {
        return Err(TvError::LoweringStructure(
            "MaskedRingStride expects 2 slice arguments".to_owned(),
        ));
    }
    let ar_phys = *witness
        .reg_map
        .buf_regs
        .get(&plan.slice_args[0].buf)
        .ok_or_else(|| TvError::LoweringStructure("missing ar_buf reg".to_owned()))?;
    let df_phys = *witness
        .reg_map
        .buf_regs
        .get(&plan.slice_args[1].buf)
        .ok_or_else(|| TvError::LoweringStructure("missing df_buf reg".to_owned()))?;
    let ar_hw = phys_to_hw_gpr(ar_phys)
        .ok_or_else(|| TvError::LoweringStructure("ar_buf not in GPR".to_owned()))?;
    let df_hw = phys_to_hw_gpr(df_phys)
        .ok_or_else(|| TvError::LoweringStructure("df_buf not in GPR".to_owned()))?;

    let (setup_idx, _setup_spans, setup_bytes) = slice_setup_bytes(text, &witness.blocks)?;
    let (vec_idx, vec_spans, vec_bytes) = find_vec_block(text, &witness.blocks, setup_idx + 1)?;
    let (_hred_idx, hred_spans, hred_bytes) =
        find_hred_or_fold_block(text, &witness.blocks, vec_idx + 1)?;
    let r_acc_hw = discover_acc_gpr(&hred_spans)?;

    let mut ar_loaded_bytes = 0usize;
    let mut r_slot_hw = None;
    for s in &vec_spans {
        if let Some((addr, b)) = mem_load_bytes_and_addr(s.op) {
            if addr.base == Some(ar_hw) {
                ar_loaded_bytes += b;
            }
            if let Some((idx_r, _)) = addr.index {
                r_slot_hw = Some(idx_r);
            }
        }
    }
    let r_slot_hw = r_slot_hw.ok_or_else(|| {
        TvError::LoweringStructure("missing SIB index in fast_vec_blk".to_owned())
    })?;
    let chunk_elems = ar_loaded_bytes / 2;
    if chunk_elems == 0 {
        return Err(TvError::LoweringStructure(
            "zero vector chunk elements in MaskedRingStride".to_owned(),
        ));
    }

    let mut step_bytes = setup_bytes;
    step_bytes.extend_from_slice(&vec_bytes);
    step_bytes.extend_from_slice(&hred_bytes);

    let mut builder = SmtBuilder::new();
    builder.enable_simd_bv_tactic();
    let acc_0 = builder.declare_bv("acc_0", 64);
    let total_bytes = chunk_elems * 2;
    let ar_bytes: Vec<String> = (0..total_bytes)
        .map(|i| builder.declare_bv(&format!("ar_{i}"), 8))
        .collect();
    let df_bytes: Vec<String> = (0..total_bytes)
        .map(|i| builder.declare_bv(&format!("df_{i}"), 8))
        .collect();

    let mut state = BisimState::new(&mut builder, ar_bytes.clone(), 0, Vec::new());
    state.extra_in_bytes = vec![df_bytes.clone()];
    state.ptrs[usize::from(ar_hw)] = Some(PtrRegion::InBuf(0));
    state.ptrs[usize::from(df_hw)] = Some(PtrRegion::ExtraInBuf(0, 0));
    set_concrete_gpr(&mut builder, &mut state, r_slot_hw, 0, "init_slot");
    state.regs[usize::from(r_acc_hw)] = acc_0.clone();

    let decoded_insns = exec_step_bytes(&mut builder, &mut state, &step_bytes)?;

    let terms16: Vec<String> = (0..chunk_elems)
        .map(|k| {
            let ar_k = concat_le_lanes(&ar_bytes[2 * k..2 * k + 2]);
            let df_k = concat_le_lanes(&df_bytes[2 * k..2 * k + 2]);
            let slot_k = bv_u64(k as u64, 16);
            bvxor(&bvxor(&ar_k, &df_k), &slot_k)
        })
        .collect();
    let got_acc64 = state.regs[usize::from(r_acc_hw)].clone();
    let (verdict, smt2_bytes, z3_ms) = verify_u16_sum32_to_u64_two_query(
        &mut builder,
        &got_acc64,
        &acc_0,
        &terms16,
        z3_path,
        timeout_ms,
    )?;

    Ok(OnlineElfBisimReport {
        verdict,
        decoded_insns,
        chunk_elems,
        elem_bits: 16,
        z3_ms,
        smt2_bytes,
        elf_text_bytes: text.len(),
        kind_tag: monoid_kind_tag(plan.kind),
    })
}

/// Parses `.text` straight from `compiled.elf_bytes` (`ET_REL`), verifies bit
/// parity with `compiled.code_bytes`, slices live `BlockLoweringWitness` spans,
/// and proves 1-to-W `QF_BV` equivalence in live Z3 across `VecAlgebraKind`
/// (`LegacyMonoid`, `FusedMapFold`, `PopcountBitmap`, `ArgMax`, `PrefixScan`,
/// `TwoAccFold`).
pub fn verify_compiled_monoid_online_elf(
    func: &Function,
    compiled: &CompiledX86,
    z3_path: Option<&Path>,
    timeout_ms: u32,
) -> Result<OnlineElfBisimReport, TvError> {
    let (text_off, text_sz) = locate_rel_text_span(&compiled.elf_bytes)?;
    let text = &compiled.elf_bytes[text_off..text_off + text_sz];
    if text != compiled.code_bytes.as_slice() {
        return Err(TvError::LoweringStructure(
            "ELF .text bytes differ from compiled.code_bytes".to_owned(),
        ));
    }
    validate_witness_blocks(text, &compiled.witness)?;

    let alg_plan = classify_vec_algebra(func).map_err(|why| {
        TvError::UnsupportedIr(format!("function is not a VecAlgebra loop: {why:?}"))
    })?;
    let _ = classify_monoid_avx2_summary(func);

    let Some(plan) = alg_plan.legacy_plan else {
        return verify_extended_vec_algebra_online(
            func,
            &alg_plan,
            text,
            &compiled.witness,
            z3_path,
            timeout_ms,
        );
    };

    if matches!(plan.kind, MonoidVecKind::MaskedRingStride { .. }) {
        return verify_masked_ring_online(text, &compiled.witness, &plan, z3_path, timeout_ms);
    }

    let (setup_idx, setup_spans, setup_bytes) = slice_setup_bytes(text, &compiled.witness.blocks)?;
    let (vec_idx, vec_spans, vec_bytes) =
        find_vec_block(text, &compiled.witness.blocks, setup_idx + 1)?;

    let in_buf_idx = plan
        .slice_args
        .first()
        .ok_or_else(|| TvError::LoweringStructure("missing input slice arg".to_owned()))?
        .buf;
    let in_phys = *compiled
        .witness
        .reg_map
        .buf_regs
        .get(&in_buf_idx)
        .ok_or_else(|| TvError::LoweringStructure("missing in_buf reg in reg_map".to_owned()))?;
    let in_hw = phys_to_hw_gpr(in_phys)
        .ok_or_else(|| TvError::LoweringStructure("in_buf not mapped to GPR".to_owned()))?;

    let mut total_in_bytes = 0usize;
    let mut r_i_hw = None;
    for s in &vec_spans {
        if let Some((addr, b)) = mem_load_bytes_and_addr(s.op)
            && addr.base == Some(in_hw)
        {
            total_in_bytes += b;
            if let Some((idx_r, _)) = addr.index {
                r_i_hw = Some(idx_r);
            }
        }
    }
    let r_i_hw = r_i_hw
        .ok_or_else(|| TvError::LoweringStructure("missing SIB index in vec_blk".to_owned()))?;

    let mut step_bytes = setup_bytes;
    step_bytes.extend_from_slice(&vec_bytes);

    let (elem_bits, spec, target, acc_in_mode, extra_sym, out_hw, out_bytes_len) = match plan.kind {
        MonoidVecKind::AssocFold {
            op,
            elem_bits,
            acc_bits,
            high_bit_only,
        } => {
            let (hred_idx, hred_spans, hred_bytes) =
                find_hred_or_fold_block(text, &compiled.witness.blocks, vec_idx + 1)?;
            if hred_idx > vec_idx + 1 {
                if let Some(merge_blk) = compiled.witness.blocks.get(vec_idx + 1) {
                    step_bytes.extend_from_slice(&slice_leading_merge_bytes(text, merge_blk)?);
                }
            }
            step_bytes.extend_from_slice(&hred_bytes);
            let r_acc_hw = discover_acc_gpr(&hred_spans)?;
            let fold_spec = match op {
                MonoidFoldOp::BitOr if high_bit_only && has_shl7_high_bit(&hred_spans) => {
                    ScalarStepSpec::CustomFold(custom_fold_high_bit_7)
                }
                MonoidFoldOp::BitOr if high_bit_only => {
                    ScalarStepSpec::Fold(ScalarFoldOp::HighBitOr)
                }
                MonoidFoldOp::BitOr => ScalarStepSpec::Fold(ScalarFoldOp::BitOr),
                MonoidFoldOp::BitAnd => ScalarStepSpec::Fold(ScalarFoldOp::BitAnd),
                MonoidFoldOp::BitXor => ScalarStepSpec::Fold(ScalarFoldOp::BitXor),
                MonoidFoldOp::Add if acc_bits <= 32 => ScalarStepSpec::Fold(ScalarFoldOp::AddU32),
                MonoidFoldOp::Add => ScalarStepSpec::Fold(ScalarFoldOp::AddU64),
                MonoidFoldOp::Popcnt => ScalarStepSpec::Fold(ScalarFoldOp::PopcntAddU64),
            };
            let (mode, tgt) = if acc_bits <= 32 && op == MonoidFoldOp::Add {
                (AccInMode::Gpr32(r_acc_hw), BisimTarget::Gpr32(r_acc_hw))
            } else {
                (AccInMode::Gpr64(r_acc_hw), BisimTarget::Gpr64(r_acc_hw))
            };
            (elem_bits, fold_spec, tgt, mode, None, None, 0usize)
        }
        MonoidVecKind::BytePredScan { elem_bits } => {
            let needle_hw = setup_spans
                .iter()
                .find_map(|s| match s.op {
                    X86Op::VexMovGprToXmm {
                        rm: RmOperand::Reg(r),
                        ..
                    } => Some(r),
                    _ => None,
                })
                .ok_or_else(|| {
                    TvError::LoweringStructure("missing needle GPR in BytePredScan".to_owned())
                })?;
            let mask_hw = vec_spans
                .iter()
                .find_map(|s| match s.op {
                    X86Op::VexPmovmskb { dst, .. } => Some(dst),
                    _ => None,
                })
                .ok_or_else(|| {
                    TvError::LoweringStructure("missing vpmovmskb dst in BytePredScan".to_owned())
                })?;
            (
                elem_bits,
                ScalarStepSpec::EqBitmask,
                BisimTarget::Gpr32(mask_hw),
                AccInMode::Zero,
                Some((needle_hw, 8u16)),
                None,
                0usize,
            )
        }
        MonoidVecKind::Lut16Map { in_elem_bits, .. } => {
            let out_arg = plan
                .slice_args
                .get(1)
                .ok_or_else(|| TvError::LoweringStructure("missing Lut16Map out_buf".to_owned()))?;
            let out_phys = *compiled
                .witness
                .reg_map
                .buf_regs
                .get(&out_arg.buf)
                .ok_or_else(|| TvError::LoweringStructure("missing out_buf reg".to_owned()))?;
            let out_hw_gpr = phys_to_hw_gpr(out_phys)
                .ok_or_else(|| TvError::LoweringStructure("out_buf not in GPR".to_owned()))?;
            (
                in_elem_bits,
                ScalarStepSpec::HexEncode,
                BisimTarget::OutBufBytes,
                AccInMode::Zero,
                None,
                Some(out_hw_gpr),
                total_in_bytes * 2,
            )
        }
        MonoidVecKind::MaskedRingStride { .. } => unreachable!(),
    };

    let elem_bytes = usize::from(elem_bits / 8).max(1);
    let chunk_elems = total_in_bytes / elem_bytes;
    if chunk_elems == 0 {
        return Err(TvError::LoweringStructure(
            "zero chunk elements decoded in vec_blk".to_owned(),
        ));
    }

    let mut builder = SmtBuilder::new();
    builder.enable_simd_bv_tactic();
    let acc_0 = builder.declare_bv("acc_0", 64);
    let in_bytes: Vec<String> = (0..total_in_bytes)
        .map(|i| builder.declare_bv(&format!("b_{i}"), 8))
        .collect();
    let extra_bv = extra_sym.map(|(reg, bits)| (reg, bits, builder.declare_bv("extra_sym", bits)));

    let mut state = BisimState::new(&mut builder, in_bytes.clone(), out_bytes_len, Vec::new());
    state.ptrs[usize::from(in_hw)] = Some(PtrRegion::InBuf(0));
    if let Some(ohw) = out_hw {
        state.ptrs[usize::from(ohw)] = Some(PtrRegion::OutBuf(0));
    }
    set_concrete_gpr(&mut builder, &mut state, r_i_hw, 0, "init_ri");
    match acc_in_mode {
        AccInMode::Zero => {}
        AccInMode::Gpr64(r) => {
            state.regs[usize::from(r)] = acc_0.clone();
            state.ptrs[usize::from(r)] = None;
        }
        AccInMode::Gpr32(r) => {
            let lo32 = zero_extend(32, &extract(31, 0, &acc_0));
            state.regs[usize::from(r)] = builder.define_bv("acc_in32", 64, &lo32);
            state.ptrs[usize::from(r)] = None;
        }
        _ => {}
    }
    if let Some((reg, bits, ref sym)) = extra_bv {
        let ext = if bits < 64 {
            zero_extend(64 - bits, sym)
        } else {
            sym.clone()
        };
        state.regs[usize::from(reg)] = builder.define_bv("extra_r", 64, &ext);
        state.ptrs[usize::from(reg)] = None;
    }

    let decoded_insns = exec_step_bytes(&mut builder, &mut state, &step_bytes)?;
    let elems: Vec<String> = (0..chunk_elems)
        .map(|k| {
            let st = k * elem_bytes;
            let raw = concat_le_lanes(&in_bytes[st..st + elem_bytes]);
            builder.define_bv(&format!("elem_{k}"), u16::from(elem_bits), &raw)
        })
        .collect();
    let (verdict, smt2_bytes, z3_ms) = match (plan.kind, &target) {
        (
            MonoidVecKind::AssocFold {
                op: MonoidFoldOp::Add,
                elem_bits: 16,
                acc_bits,
                ..
            },
            BisimTarget::Gpr64(r_acc),
        ) if acc_bits > 32 => {
            let got_acc64 = state.regs[usize::from(*r_acc)].clone();
            verify_u16_sum32_to_u64_two_query(
                &mut builder,
                &got_acc64,
                &acc_0,
                &elems,
                z3_path,
                timeout_ms,
            )?
        }
        (
            MonoidVecKind::AssocFold {
                op: MonoidFoldOp::Popcnt,
                ..
            },
            BisimTarget::Gpr64(r_acc),
        ) => {
            let got_acc64 = state.regs[usize::from(*r_acc)].clone();
            verify_popcnt_u64_two_query(
                &mut builder,
                &got_acc64,
                &acc_0,
                &in_bytes,
                z3_path,
                timeout_ms,
            )?
        }
        (
            MonoidVecKind::AssocFold {
                op: MonoidFoldOp::BitXor,
                elem_bits: 8,
                ..
            },
            BisimTarget::Gpr64(r_acc),
        ) => {
            let got_acc64 = state.regs[usize::from(*r_acc)].clone();
            verify_bitxor_u8_bit_slice(
                &mut builder,
                &got_acc64,
                &acc_0,
                &in_bytes,
                z3_path,
                timeout_ms,
            )?
        }
        _ => {
            let extra_ref = extra_bv.as_ref().map(|(_, _, s)| s.as_str());
            let mismatch = build_mismatch_pred(
                &mut builder,
                &state,
                &acc_0,
                &elems,
                elem_bits,
                &spec,
                &target,
                extra_ref,
            )?;
            builder.assert(&mismatch);
            let smt2_bytes = builder.render_body(timeout_ms).len();
            let t0 = Instant::now();
            let verdict = builder.check_sat_with_z3(z3_path, timeout_ms)?;
            let z3_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
            (verdict, smt2_bytes, z3_ms)
        }
    };

    Ok(OnlineElfBisimReport {
        verdict,
        decoded_insns,
        chunk_elems,
        elem_bits,
        z3_ms,
        smt2_bytes,
        elf_text_bytes: text.len(),
        kind_tag: monoid_kind_tag(plan.kind),
    })
}
