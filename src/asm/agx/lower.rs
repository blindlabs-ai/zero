// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Lowering bridge from `ZMTL0001 + ZICF0001` and `zero::ir::Function` RVSDG
//! into verified Apple Silicon M2 Max G14X AGX machine code + `MTLBinaryArchive`.

use crate::cli::icf_cli::verify_icf_bytes;
use crate::ir::{ElemTy, Function};
use crate::tv::is_compiled_from::{
    IcfTarget, IsCompiledFromCert, VerifiedZ3Witness, append_zmtl_icf_trailer,
    strip_zmtl_icf_trailer,
};
use crate::tv::metal_machine::{MetalGpuMachine, MetalOp, decode_zmtl_container};
use crate::tv::universal_compiler::{
    compile_rvsdg_to_metal_zmtl, eval_rvsdg_scalar_i64, is_metal_exact_ring_homomorphic,
    verify_metal_ring_quotient_z3,
};

use super::binarch::{build_agx_binarch, locate_agx_code};
use super::eval::eval_agx_g14x;
use super::isa::{
    AGX_SR_LANE_ID, AGX_SR_TG_ID_X, BITOP_LUT_AND, BITOP_LUT_OR, BITOP_LUT_XOR,
    SHIFT_MODE_REG_LEFT, SHIFT_MODE_REG_LSHR, UNIFORM_MODE_CONST_I32,
    UNIFORM_MODE_PRED_EQ_ZERO, UNIFORM_MODE_RESET_MASK, encode_agx_bitop, encode_agx_device_load,
    encode_agx_device_store, encode_agx_get_sr, encode_agx_iadd, encode_agx_imul, encode_agx_ishl,
    encode_agx_isub, encode_agx_st_uniform, encode_agx_stop, encode_agx_wait,
};

/// Complete compiled Apple M2 Max G14X AGX artifact produced from RVSDG / `.rs` / `.rt` / `.agda`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledAgxArtifact {
    pub fn_name: String,
    pub arity: usize,
    pub agx_code: Vec<u8>,
    pub binarch_bytes: Vec<u8>,
    pub zmtl_bytes: Vec<u8>,
    pub zmtl_bundled: Vec<u8>,
    pub msl: String,
    pub z3_certified: bool,
    pub agx_insn_count: usize,
}

/// Lower decoded `MetalOp` instructions directly into raw Apple G14X AGX machine-code bytes.
pub fn lower_metal_ops_to_agx_g14x(ops: &[MetalOp]) -> Result<(Vec<u8>, usize), String> {
    let mut code = Vec::with_capacity(ops.len() * 8 + 2);
    let mut n_insns = 0usize;
    let mut saw_ret = false;

    for (idx, &op) in ops.iter().enumerate() {
        let slot = (idx & 0x7f) as u8;
        match op {
            MetalOp::ConstI32 { rd, imm } => {
                code.extend_from_slice(&encode_agx_st_uniform(
                    rd,
                    slot,
                    UNIFORM_MODE_CONST_I32,
                    imm as u32,
                )?);
            }
            MetalOp::LaneId { rd } => {
                code.extend_from_slice(&encode_agx_get_sr(rd, AGX_SR_LANE_ID)?);
            }
            MetalOp::TgId { rd } => {
                code.extend_from_slice(&encode_agx_get_sr(rd, AGX_SR_TG_ID_X)?);
            }
            MetalOp::AddI32 { rd, ra, rb } => {
                code.extend_from_slice(&encode_agx_iadd(rd, ra, rb)?);
            }
            MetalOp::SubI32 { rd, ra, rb } => {
                code.extend_from_slice(&encode_agx_isub(rd, ra, rb)?);
            }
            MetalOp::MulI32 { rd, ra, rb } => {
                code.extend_from_slice(&encode_agx_imul(rd, ra, rb)?);
            }
            MetalOp::AndI32 { rd, ra, rb } => {
                code.extend_from_slice(&encode_agx_bitop(rd, ra, rb, BITOP_LUT_AND)?);
            }
            MetalOp::OrI32 { rd, ra, rb } => {
                code.extend_from_slice(&encode_agx_bitop(rd, ra, rb, BITOP_LUT_OR)?);
            }
            MetalOp::XorI32 { rd, ra, rb } => {
                code.extend_from_slice(&encode_agx_bitop(rd, ra, rb, BITOP_LUT_XOR)?);
            }
            MetalOp::ShlI32 { rd, ra, rb } => {
                code.extend_from_slice(&encode_agx_ishl(rd, ra, rb, SHIFT_MODE_REG_LEFT, 0)?);
            }
            MetalOp::LshrI32 { rd, ra, rb } => {
                code.extend_from_slice(&encode_agx_ishl(rd, ra, rb, SHIFT_MODE_REG_LSHR, 0)?);
            }
            MetalOp::LdDeviceI32 { rd, buf, idx_reg } => {
                code.extend_from_slice(&encode_agx_device_load(rd, buf, 0, idx_reg)?);
            }
            MetalOp::StDeviceI32 { rs, buf, idx_reg } => {
                code.extend_from_slice(&encode_agx_device_store(rs, buf, 0, idx_reg)?);
            }
            MetalOp::TgBarrier => {
                code.extend_from_slice(&encode_agx_wait(0));
            }
            MetalOp::PredMaskEqZero { rs } => {
                code.extend_from_slice(&encode_agx_st_uniform(
                    rs,
                    0,
                    UNIFORM_MODE_PRED_EQ_ZERO,
                    0,
                )?);
            }
            MetalOp::ResetMask => {
                code.extend_from_slice(&encode_agx_st_uniform(
                    0,
                    0,
                    UNIFORM_MODE_RESET_MASK,
                    0,
                )?);
            }
            MetalOp::Ret => {
                code.extend_from_slice(&encode_agx_stop());
                n_insns += 1;
                saw_ret = true;
                break;
            }
            other => {
                return Err(format!("unsupported ZMTL0001 op for G14X scalar lowering: {other:?}"));
            }
        }
        n_insns += 1;
    }

    if !saw_ret {
        return Err("ZMTL0001 program missing trailing Ret for G14X lowering".into());
    }
    Ok((code, n_insns))
}

/// Fail-closed lowering of a `ZICF0001`-certified `ZMTL0001` container into raw
/// Apple G14X AGX machine code and a wrapped `MTLBinaryArchive` (`0xcbfebabe`).
pub fn lower_zmtl_to_agx_g14x(zmtl_bundled: &[u8]) -> Result<(Vec<u8>, Vec<u8>, usize), String> {
    if zmtl_bundled.len() < 16 || zmtl_bundled[..8] != *b"ZMTL0001" {
        return Err("invalid ZMTL0001 magic/header".into());
    }
    verify_icf_bytes(zmtl_bundled, None)
        .map_err(|e| format!("fail-closed ZICF0001 check failed: {e}"))?;
    let stripped = strip_zmtl_icf_trailer(zmtl_bundled)?;
    let (_, ops) = decode_zmtl_container(&stripped)?;
    let (agx_code, n_insns) = lower_metal_ops_to_agx_g14x(&ops)?;
    let binarch = build_agx_binarch(&agx_code);
    locate_agx_code(&binarch)?;
    Ok((agx_code, binarch, n_insns))
}

/// Canonicalize pure 64-bit integer (`I64` / `U64`) scalar RVSDGs onto the shared
/// `BV64` carrier (`ElemTy::I64`) used by `universal_compiler` and live Z3 `QF_BV` TV.
/// Rejects non-64-bit or buffer-backed signatures fail-closed.
fn normalize_scalar_bv64(func: &Function) -> Result<Function, String> {
    if !func.bufs.is_empty() || func.regions.len() != 1 {
        return Err("AGX scalar compiler requires a single-region pure scalar RVSDG".into());
    }
    if func.return_tys.len() != 1
        || !matches!(func.return_tys[0], ElemTy::I64 | ElemTy::U64)
    {
        return Err(format!(
            "AGX scalar compiler requires 1 i64/u64 result, got {:?}",
            func.return_tys
        ));
    }
    for p in &func.params {
        if p.buf.is_some() || !matches!(p.ty, ElemTy::I64 | ElemTy::U64) {
            return Err(format!(
                "AGX scalar compiler requires pure i64/u64 params, got {}:{:?}",
                p.name, p.ty
            ));
        }
    }
    let needs_norm = func.return_tys[0] == ElemTy::U64
        || func.params.iter().any(|p| p.ty == ElemTy::U64)
        || func.nodes.iter().any(|n| n.ty == ElemTy::U64);
    if !needs_norm {
        return Ok(func.clone());
    }
    let mut out = func.clone();
    out.return_tys[0] = ElemTy::I64;
    for p in &mut out.params {
        if p.ty == ElemTy::U64 {
            p.ty = ElemTy::I64;
        }
    }
    for n in &mut out.nodes {
        if n.ty == ElemTy::U64 {
            n.ty = ElemTy::I64;
        }
    }
    Ok(out)
}

/// Compile a pure scalar RVSDG `Function` (`i64` or `u64`) into `ZMTL0001` (+ optional live
/// Z3 `QF_BV` `ZICF0001` certificate), raw G14X AGX bytes, and a round-trippable `MTLBinaryArchive`.
pub fn compile_rvsdg_to_agx_g14x(
    func: &Function,
    source_bytes: &[u8],
    certify_z3: bool,
) -> Result<CompiledAgxArtifact, String> {
    let bv64 = normalize_scalar_bv64(func)?;
    let func = &bv64;
    let (zmtl_bytes, msl, _) = compile_rvsdg_to_metal_zmtl(func)?;
    let (zmtl_bundled, z3_certified) = if certify_z3 {
        let assume_u32 = !is_metal_exact_ring_homomorphic(func);
        let (unsat, smt) = verify_metal_ring_quotient_z3(func, &zmtl_bytes, assume_u32)?;
        if !unsat {
            return Err("Metal 4 ring-quotient Z3 TV returned sat/unknown".into());
        }
        let wit = VerifiedZ3Witness::from_live_verdict(smt.as_bytes(), true)?;
        let cert = IsCompiledFromCert::seal_with_witness(
            IcfTarget::MetalAir,
            source_bytes,
            &zmtl_bytes,
            &wit,
        )?;
        let bundled = append_zmtl_icf_trailer(&zmtl_bytes, &cert)?;
        verify_icf_bytes(&bundled, Some(source_bytes))?;
        (bundled, true)
    } else {
        (zmtl_bytes.clone(), false)
    };
    let (_, ops) = decode_zmtl_container(&zmtl_bytes)?;
    let (agx_code, agx_insn_count) = lower_metal_ops_to_agx_g14x(&ops)?;
    let binarch_bytes = build_agx_binarch(&agx_code);
    let span = locate_agx_code(&binarch_bytes)?;
    if binarch_bytes.get(span.file_off + span.main_rel..span.file_off + span.size)
        != Some(agx_code.as_slice())
    {
        return Err("AGX MTLBinaryArchive round-trip mismatch".into());
    }
    Ok(CompiledAgxArtifact {
        fn_name: func.name.clone(),
        arity: func.params.len(),
        agx_code,
        binarch_bytes,
        zmtl_bytes,
        zmtl_bundled,
        msl,
        z3_certified,
        agx_insn_count,
    })
}

/// Evaluate a `ZMTL0001` scalar kernel on `MetalGpuMachine` lane 0 over `args`.
pub fn eval_zmtl_scalar(zmtl_bytes: &[u8], args: &[u32]) -> Result<u32, String> {
    let (tg_sram, ops) = decode_zmtl_container(zmtl_bytes)?;
    let mut m = MetalGpuMachine::new(0, tg_sram as usize)?;
    m.exec_mask = 1u32;
    for (i, &val) in args.iter().enumerate() {
        if i >= 32 {
            return Err("ZMTL scalar supports <= 32 args".into());
        }
        m.r_i32[0][i] = val as i32;
    }
    m.run(&ops, 10_000)?;
    Ok(m.r_i32[0][0] as u32)
}

/// Verify the Single Axiom Law across `samples`:
/// `eval_agx_g14x(agx_code, x) == eval_zmtl_scalar(zmtl_bytes, x) == (eval_rvsdg_scalar_i64(func, x) as u32)`.
pub fn verify_agx_single_axiom_parity(
    func: &Function,
    agx_code: &[u8],
    zmtl_bytes: &[u8],
    samples: &[Vec<u32>],
) -> Result<(), String> {
    let bv64 = normalize_scalar_bv64(func)?;
    let func = &bv64;
    for (idx, x) in samples.iter().enumerate() {
        let args64: Vec<u64> = x.iter().map(|&v| u64::from(v)).collect();
        let ev_rvsdg = eval_rvsdg_scalar_i64(func, &args64)? as u32;
        let ev_metal = eval_zmtl_scalar(zmtl_bytes, x)?;
        let ev_agx = eval_agx_g14x(agx_code, x)?;
        if ev_agx != ev_metal || ev_agx != ev_rvsdg {
            return Err(format!(
                "Single Axiom Law mismatch on {} sample[{idx}]={x:?}: agx={ev_agx} metal={ev_metal} rvsdg={ev_rvsdg}",
                func.name
            ));
        }
    }
    Ok(())
}

/// Deterministic SplitMix64 helper for parity sweeps and counterfactual checks.
pub fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
