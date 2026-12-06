//! Z3 `QF_BV` equivalence query builder for 1-vector-step == W-scalar-steps.

use std::path::Path;
use std::time::Instant;

use crate::tv::smt2::{
    SmtBuilder, TvError, bv_popcnt64, bv_u64, bvadd, bvand, bveq, bvne, bvor, bvxor, extract,
    smt_ite, smt_or, zero_extend,
};
use crate::tv::x86_decode::mem::concat_le_lanes;

use super::super::consts::MAX_CHUNK_BYTES;
use super::super::types::{
    AccInMode, BisimReport, BisimTarget, ScalarFoldOp, ScalarStepSpec, StepInputLayout,
};
use super::mem_buf::{BisimState, PtrRegion};
use super::step_smt::exec_step_bytes;

/// Verifies in live Z3 (`QF_BV`) that executing real `code_bytes` over `W`
/// symbolic input elements produces the exact bit-identical post-state as `W`
/// sequential scalar steps, with zero array theory and zero loop unrolling.
pub fn verify_step_bisim(
    code_bytes: &[u8],
    layout: &StepInputLayout,
    spec: &ScalarStepSpec,
    target: &BisimTarget,
    z3_path: Option<&Path>,
    timeout_ms: u32,
) -> Result<BisimReport, TvError> {
    if !matches!(layout.elem_bits, 8 | 16 | 32 | 64) {
        return Err(TvError::InvalidIr(format!(
            "unsupported element width {} bits (expected 8, 16, 32, or 64)",
            layout.elem_bits
        )));
    }
    let elem_bytes = usize::from(layout.elem_bits / 8);
    let total_in_bytes = layout.elem_count.saturating_mul(elem_bytes);
    if layout.elem_count == 0 || total_in_bytes > MAX_CHUNK_BYTES {
        return Err(TvError::InvalidIr(format!(
            "invalid chunk size: {} elements * {} bytes = {total_in_bytes} bytes",
            layout.elem_count, elem_bytes
        )));
    }
    if matches!(spec, ScalarStepSpec::HexEncode)
        && (layout.elem_bits != 8 || layout.out_bytes_len != layout.elem_count * 2)
    {
        return Err(TvError::InvalidIr(
            "HexEncode spec requires elem_bits=8 and out_bytes_len = 2 * elem_count".to_owned(),
        ));
    }
    if matches!(spec, ScalarStepSpec::PopcntByteMap)
        && (layout.elem_bits != 8 || layout.out_bytes_len != layout.elem_count)
    {
        return Err(TvError::InvalidIr(
            "PopcntByteMap spec requires elem_bits=8 and out_bytes_len = elem_count".to_owned(),
        ));
    }

    let mut builder = SmtBuilder::new();
    let acc_0 = builder.declare_bv("acc_0", 64);
    let in_bytes: Vec<String> = (0..total_in_bytes)
        .map(|i| builder.declare_bv(&format!("b_{i}"), 8))
        .collect();
    let extra_sym = layout
        .extra_sym
        .map(|(reg, bits)| (reg, bits, builder.declare_bv("extra_sym", bits)));

    let const_bufs: Vec<Vec<u8>> = layout.const_bufs.iter().map(|(_, b)| b.clone()).collect();
    let mut state = BisimState::new(
        &mut builder,
        in_bytes.clone(),
        layout.out_bytes_len,
        const_bufs,
    );
    state.ptrs[usize::from(layout.in_ptr_reg)] = Some(PtrRegion::InBuf(0));
    if let Some(out_r) = layout.out_ptr_reg {
        state.ptrs[usize::from(out_r)] = Some(PtrRegion::OutBuf(0));
    }
    for (idx, (gpr, _)) in layout.const_bufs.iter().enumerate() {
        state.ptrs[usize::from(*gpr)] = Some(PtrRegion::ConstBuf(idx, 0));
    }
    for (ymm_idx, bytes32) in &layout.preload_ymms {
        let lanes: Vec<String> = bytes32.iter().map(|&b| bv_u64(u64::from(b), 8)).collect();
        state.ymms[usize::from(*ymm_idx)] =
            builder.define_bv(&format!("pre_ymm{ymm_idx}"), 256, &concat_le_lanes(&lanes));
    }

    seed_acc_in(&mut builder, &mut state, layout.acc_in_mode, &acc_0);
    if let Some((reg, bits, ref sym)) = extra_sym {
        let ext = if bits < 64 {
            zero_extend(64 - bits, sym)
        } else {
            sym.clone()
        };
        state.regs[usize::from(reg)] = builder.define_bv("extra_r", 64, &ext);
    }

    let decoded_insns = exec_step_bytes(&mut builder, &mut state, code_bytes)?;

    let elems: Vec<String> = (0..layout.elem_count)
        .map(|k| {
            let start = k * elem_bytes;
            let raw = concat_le_lanes(&in_bytes[start..start + elem_bytes]);
            builder.define_bv(&format!("elem_{k}"), u16::from(layout.elem_bits), &raw)
        })
        .collect();

    let extra_ref = extra_sym.as_ref().map(|(_, _, s)| s.as_str());
    let mismatch_pred = build_mismatch_pred(
        &mut builder,
        &state,
        &acc_0,
        &elems,
        layout.elem_bits,
        spec,
        target,
        extra_ref,
    )?;
    builder.assert(&mismatch_pred);

    let smt2_bytes = builder.render_body(timeout_ms).len();
    let t0 = Instant::now();
    let verdict = builder.check_sat_with_z3(z3_path, timeout_ms)?;
    let z3_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);

    Ok(BisimReport {
        verdict,
        decoded_insns,
        chunk_elems: layout.elem_count,
        elem_bits: layout.elem_bits,
        z3_ms,
        smt2_bytes,
    })
}

fn seed_acc_in(builder: &mut SmtBuilder, state: &mut BisimState, mode: AccInMode, acc_0: &str) {
    match mode {
        AccInMode::Zero => {}
        AccInMode::Gpr64(r) => {
            state.regs[usize::from(r)] = acc_0.to_owned();
            state.ptrs[usize::from(r)] = None;
        }
        AccInMode::Gpr32(r) => {
            let lo32 = zero_extend(32, &extract(31, 0, acc_0));
            state.regs[usize::from(r)] = builder.define_bv("acc_in32", 64, &lo32);
            state.ptrs[usize::from(r)] = None;
        }
        AccInMode::YmmLane0U32(r) => {
            let ymm = zero_extend(224, &extract(31, 0, acc_0));
            state.ymms[usize::from(r)] = builder.define_bv("acc_ymm32", 256, &ymm);
        }
        AccInMode::YmmLane0U64(r) => {
            let ymm = zero_extend(192, acc_0);
            state.ymms[usize::from(r)] = builder.define_bv("acc_ymm64", 256, &ymm);
        }
    }
}

pub(crate) fn build_mismatch_pred(
    builder: &mut SmtBuilder,
    state: &BisimState,
    acc_0: &str,
    elems: &[String],
    elem_bits: u8,
    spec: &ScalarStepSpec,
    target: &BisimTarget,
    extra: Option<&str>,
) -> Result<String, TvError> {
    match (spec, target) {
        (ScalarStepSpec::HexEncode, BisimTarget::OutBufBytes) => {
            let mut diffs = Vec::with_capacity(elems.len() * 2);
            for (i, elem) in elems.iter().enumerate() {
                let hi_nib = extract(7, 4, elem);
                let lo_nib = extract(3, 0, elem);
                let exp_hi = encode_nibble_to_ascii_hex(builder, &hi_nib, i * 2);
                let exp_lo = encode_nibble_to_ascii_hex(builder, &lo_nib, i * 2 + 1);
                let got_hi = state
                    .out_bytes
                    .get(i * 2)
                    .and_then(|o| o.as_ref())
                    .ok_or_else(|| {
                        TvError::LoweringStructure(format!(
                            "missing vector write to out_byte[{}]",
                            i * 2
                        ))
                    })?;
                let got_lo = state
                    .out_bytes
                    .get(i * 2 + 1)
                    .and_then(|o| o.as_ref())
                    .ok_or_else(|| {
                        TvError::LoweringStructure(format!(
                            "missing vector write to out_byte[{}]",
                            i * 2 + 1
                        ))
                    })?;
                diffs.push(bvne(got_hi, &exp_hi));
                diffs.push(bvne(got_lo, &exp_lo));
            }
            Ok(smt_or(&diffs))
        }
        (ScalarStepSpec::PopcntByteMap, BisimTarget::OutBufBytes) => {
            let mut diffs = Vec::with_capacity(elems.len());
            for (i, elem) in elems.iter().enumerate() {
                let exp = encode_popcnt8(builder, elem, i);
                let got = state
                    .out_bytes
                    .get(i)
                    .and_then(|o| o.as_ref())
                    .ok_or_else(|| {
                        TvError::LoweringStructure(format!("missing vector write to out_byte[{i}]"))
                    })?;
                diffs.push(bvne(got, &exp));
            }
            Ok(smt_or(&diffs))
        }
        (ScalarStepSpec::EqBitmask, BisimTarget::Gpr64(reg) | BisimTarget::Gpr32(reg)) => {
            let needle = extra.ok_or_else(|| {
                TvError::InvalidIr("EqBitmask spec requires extra_sym target".to_owned())
            })?;
            let eb = u16::from(elem_bits);
            let mut mask = bv_u64(0, 64);
            for (i, elem) in elems.iter().enumerate() {
                let eq = bveq(elem, &extract(eb - 1, 0, needle));
                let bit = bv_u64(1u64 << i, 64);
                mask = builder.define_bv(
                    &format!("sc_mask_{i}"),
                    64,
                    &smt_ite(&eq, &bvor(&mask, &bit), &mask),
                );
            }
            let got = observe_gpr(
                builder,
                state,
                *reg,
                matches!(target, BisimTarget::Gpr32(_)),
            );
            Ok(bvne(&got, &mask))
        }
        (ScalarStepSpec::Fold(op), BisimTarget::Gpr64(reg) | BisimTarget::Gpr32(reg)) => {
            let mut acc = acc_0.to_owned();
            for (i, elem) in elems.iter().enumerate() {
                acc = eval_scalar_fold_step(builder, *op, &acc, elem, elem_bits, i);
            }
            let got = observe_gpr(
                builder,
                state,
                *reg,
                matches!(target, BisimTarget::Gpr32(_)),
            );
            let exp = if matches!(target, BisimTarget::Gpr32(_)) {
                builder.define_bv("exp_lo32", 64, &zero_extend(32, &extract(31, 0, &acc)))
            } else {
                acc
            };
            Ok(bvne(&got, &exp))
        }
        (ScalarStepSpec::CustomFold(f), BisimTarget::Gpr64(reg) | BisimTarget::Gpr32(reg)) => {
            let mut acc = acc_0.to_owned();
            for (i, elem) in elems.iter().enumerate() {
                acc = f(builder, &acc, elem, i, extra);
            }
            let got = observe_gpr(
                builder,
                state,
                *reg,
                matches!(target, BisimTarget::Gpr32(_)),
            );
            Ok(bvne(&got, &acc))
        }
        _ => Err(TvError::InvalidIr(
            "incompatible ScalarStepSpec and BisimTarget combination".to_owned(),
        )),
    }
}

fn observe_gpr(builder: &mut SmtBuilder, state: &BisimState, reg: u8, mask32: bool) -> String {
    let raw = &state.regs[usize::from(reg)];
    if mask32 {
        builder.define_bv("got_lo32", 64, &zero_extend(32, &extract(31, 0, raw)))
    } else {
        raw.clone()
    }
}

fn eval_scalar_fold_step(
    builder: &mut SmtBuilder,
    op: ScalarFoldOp,
    acc: &str,
    elem: &str,
    elem_bits: u8,
    step_idx: usize,
) -> String {
    let eb = u16::from(elem_bits);
    let elem64 = if eb < 64 {
        zero_extend(64 - eb, elem)
    } else {
        elem.to_owned()
    };
    let next_expr = match op {
        ScalarFoldOp::BitOr => bvor(acc, &elem64),
        ScalarFoldOp::BitAnd => bvand(acc, &elem64),
        ScalarFoldOp::BitXor => bvxor(acc, &elem64),
        ScalarFoldOp::AddU32 => {
            let sum32 = bvadd(&extract(31, 0, acc), &extract(31, 0, &elem64));
            zero_extend(32, &sum32)
        }
        ScalarFoldOp::AddU64 => bvadd(acc, &elem64),
        ScalarFoldOp::PopcntAddU64 => {
            let pc = bv_popcnt64(builder, &elem64);
            bvadd(acc, &pc)
        }
        ScalarFoldOp::HighBitOr => {
            let msb = extract(eb - 1, eb - 1, elem);
            let flag64 = zero_extend(63, &msb);
            bvor(acc, &flag64)
        }
    };
    builder.define_bv(&format!("sc_acc_{step_idx}"), 64, &next_expr)
}

pub(crate) fn encode_popcnt8(builder: &mut SmtBuilder, byte_bv: &str, idx: usize) -> String {
    let bits: Vec<String> = (0u16..8)
        .map(|b| zero_extend(7, &extract(b, b, byte_bv)))
        .collect();
    let s01 = bvadd(&bits[0], &bits[1]);
    let s23 = bvadd(&bits[2], &bits[3]);
    let s45 = bvadd(&bits[4], &bits[5]);
    let s67 = bvadd(&bits[6], &bits[7]);
    let sum = bvadd(&bvadd(&s01, &s23), &bvadd(&s45, &s67));
    builder.define_bv(&format!("sc_pop8_{idx}"), 8, &sum)
}

fn encode_nibble_to_ascii_hex(builder: &mut SmtBuilder, nib4: &str, idx: usize) -> String {
    let n8 = zero_extend(4, nib4);
    let is_digit = format!("(bvult {n8} #x0a)");
    let digit = bvadd(&n8, &bv_u64(u64::from(b'0'), 8));
    let alpha = bvadd(&n8, &bv_u64(u64::from(b'a' - 10), 8));
    builder.define_bv(
        &format!("sc_hex_{idx}"),
        8,
        &smt_ite(&is_digit, &digit, &alpha),
    )
}
