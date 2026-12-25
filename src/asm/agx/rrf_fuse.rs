// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Pure-integer Tri-Modal RRF score fusion kernel for Apple M2 Max G14X AGX.
//!
//! Computes the exact zero-float integer tri-modal RRF formula:
//!   `S_RRF(d) = sum_{m in 0..3} floor((w_m * 2^20) / (k0 + r_m(d)))`
//! with canonical weights `w = (3334, 3333, 3333)` bps (`w_m * 2^20 <= 3.496e9 < 2^32`)
//! and `k0 = 60` (`r_m == 0` -> stratum miss -> contributes `0`).
//!
//! Zero floats, zero div-by-zero (branchless `select`), zero `u32` overflow, zero panics,
//! zero `unsafe`. Pipes directly into `e0_topk` (`scores_i64`) with bit-exact parity
//! against `blindcore_client_kernel.wasm` (`bc_e0_sort_topk_i64`, `ea3237e2...`).

use super::binarch::build_agx_driver_binarch;
use super::device::{AgxDevice, AgxDispatchConfig, AgxDispatchStats};
use super::device_mem::AgxBuffer;
use super::isa::{
    AGX_FMT_U32, AGX_SR_GID_X, ICMP_LTU, ICMP_NE, IDIV_MODE_UDIV, UNIFORM_MODE_CONST_I32,
    UNIFORM_MODE_LOAD_SLOT, disassemble_agx_code, encode_agx_device_load, encode_agx_device_store,
    encode_agx_get_sr, encode_agx_iadd, encode_agx_icmp, encode_agx_idiv, encode_agx_jmp_if_zero,
    encode_agx_select, encode_agx_st_uniform, encode_agx_stop,
};

pub const AGX_RRF_FUSE_FN: &str = "rrf_fuse_trimodal_u32";
pub const RRF_W0_Q20: u32 = 3334u32 << 20;
pub const RRF_W1_Q20: u32 = 3333u32 << 20;
pub const RRF_W2_Q20: u32 = 3333u32 << 20;
pub const RRF_DEFAULT_K0: u32 = 60;

/// Pure-integer Tri-Modal RRF Metal Shading Language kernel (`32`-lane SIMDgroups).
pub const AGX_RRF_FUSE_MSL: &str = r#"#include <metal_stdlib>
using namespace metal;
kernel void rrf_fuse_trimodal_u32(
    device const uint* r_fts5 [[buffer(0)]],
    device const uint* r_v67 [[buffer(1)]],
    device const uint* r_ripwire [[buffer(2)]],
    device uint* out_scores [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint n = params[0];
    uint k0 = params[1];
    if (gid >= n) return;
    uint r0 = r_fts5[gid];
    uint r1 = r_v67[gid];
    uint r2 = r_ripwire[gid];
    uint t0 = (r0 != 0u) ? ((3334u << 20) / (k0 + r0)) : 0u;
    uint t1 = (r1 != 0u) ? ((3333u << 20) / (k0 + r1)) : 0u;
    uint t2 = (r2 != 0u) ? ((3333u << 20) / (k0 + r2)) : 0u;
    out_scores[gid] = t0 + t1 + t2;
}
"#;

/// Compiled G14X AGX tri-modal integer RRF fusion artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgxRrfFuseArtifact {
    pub fn_name: String,
    pub agx_code: Vec<u8>,
    pub binarch_bytes: Vec<u8>,
    pub insn_count: usize,
    pub msl: String,
}

/// Scalar reference tri-modal integer RRF score (`u32`, `0` floats).
#[inline(always)]
pub const fn reference_rrf_score_u32(r_fts5: u32, r_v67: u32, r_ripwire: u32, k0: u32) -> u32 {
    let t0 = if r_fts5 != 0 { RRF_W0_Q20 / (k0.wrapping_add(r_fts5)) } else { 0 };
    let t1 = if r_v67 != 0 { RRF_W1_Q20 / (k0.wrapping_add(r_v67)) } else { 0 };
    let t2 = if r_ripwire != 0 { RRF_W2_Q20 / (k0.wrapping_add(r_ripwire)) } else { 0 };
    t0.wrapping_add(t1).wrapping_add(t2)
}

fn patch_jmp_delta(code: &mut [u8], jmp_off: usize, target_off: usize) -> Result<(), String> {
    let delta_isize = (target_off as isize)
        .checked_sub(jmp_off as isize)
        .ok_or_else(|| "AGX jump offset underflow".to_string())?;
    let delta = i32::try_from(delta_isize)
        .map_err(|_| "AGX jump delta exceeds i32 range".to_string())?;
    let dst = code
        .get_mut(jmp_off + 2..jmp_off + 6)
        .ok_or_else(|| "AGX jump patch out of bounds".to_string())?;
    dst.copy_from_slice(&delta.to_le_bytes());
    Ok(())
}

/// Emit pure-integer branchless G14X AGX bytecode + `MTLBinaryArchive` (`0xcbfebabe`)
/// for `rrf_fuse_trimodal_u32` (`buf0=r_fts5`, `buf1=r_v67`, `buf2=r_ripwire`,
/// `buf3=out_scores`, `u[0]=n`, `u[1]=k0`).
pub fn build_agx_rrf_fuse_kernel() -> Result<AgxRrfFuseArtifact, String> {
    const R_GID: u8 = 0;
    const R_N: u8 = 1;
    const R_K0: u8 = 2;
    const R_ZERO: u8 = 3;
    const R_ONE: u8 = 4;
    const R_W0: u8 = 5;
    const R_W1: u8 = 6;
    const R_RANK: u8 = 7;
    const R_COND: u8 = 8;
    const R_DENOM: u8 = 9;
    const R_TERM: u8 = 10;
    const R_ACC: u8 = 11;

    let mut code = Vec::with_capacity(256);
    code.extend_from_slice(&encode_agx_get_sr(R_GID, AGX_SR_GID_X)?);
    code.extend_from_slice(&encode_agx_st_uniform(R_N, 0, UNIFORM_MODE_LOAD_SLOT, 0)?);
    code.extend_from_slice(&encode_agx_icmp(R_COND, R_GID, R_N, ICMP_LTU)?);
    let jmp_done = code.len();
    code.extend_from_slice(&encode_agx_jmp_if_zero(R_COND, 0)?);

    code.extend_from_slice(&encode_agx_st_uniform(R_K0, 1, UNIFORM_MODE_LOAD_SLOT, 0)?);
    code.extend_from_slice(&encode_agx_st_uniform(R_ZERO, 0, UNIFORM_MODE_CONST_I32, 0)?);
    code.extend_from_slice(&encode_agx_st_uniform(R_ONE, 0, UNIFORM_MODE_CONST_I32, 1)?);
    code.extend_from_slice(&encode_agx_st_uniform(R_W0, 0, UNIFORM_MODE_CONST_I32, RRF_W0_Q20)?);
    code.extend_from_slice(&encode_agx_st_uniform(R_W1, 0, UNIFORM_MODE_CONST_I32, RRF_W1_Q20)?);

    // Stratum 0 (fts5, weight 3334 << 20)
    code.extend_from_slice(&encode_agx_device_load(R_RANK, 0, AGX_FMT_U32, R_GID)?);
    code.extend_from_slice(&encode_agx_icmp(R_COND, R_RANK, R_ZERO, ICMP_NE)?);
    code.extend_from_slice(&encode_agx_iadd(R_DENOM, R_K0, R_RANK)?);
    code.extend_from_slice(&encode_agx_select(R_DENOM, R_COND, R_DENOM, R_ONE)?);
    code.extend_from_slice(&encode_agx_idiv(R_TERM, R_W0, R_DENOM, IDIV_MODE_UDIV)?);
    code.extend_from_slice(&encode_agx_select(R_ACC, R_COND, R_TERM, R_ZERO)?);

    // Stratum 1 (v67_q14_live, weight 3333 << 20)
    code.extend_from_slice(&encode_agx_device_load(R_RANK, 1, AGX_FMT_U32, R_GID)?);
    code.extend_from_slice(&encode_agx_icmp(R_COND, R_RANK, R_ZERO, ICMP_NE)?);
    code.extend_from_slice(&encode_agx_iadd(R_DENOM, R_K0, R_RANK)?);
    code.extend_from_slice(&encode_agx_select(R_DENOM, R_COND, R_DENOM, R_ONE)?);
    code.extend_from_slice(&encode_agx_idiv(R_TERM, R_W1, R_DENOM, IDIV_MODE_UDIV)?);
    code.extend_from_slice(&encode_agx_select(R_TERM, R_COND, R_TERM, R_ZERO)?);
    code.extend_from_slice(&encode_agx_iadd(R_ACC, R_ACC, R_TERM)?);

    // Stratum 2 (ripwire_ast_ppr, weight 3333 << 20 == R_W1)
    code.extend_from_slice(&encode_agx_device_load(R_RANK, 2, AGX_FMT_U32, R_GID)?);
    code.extend_from_slice(&encode_agx_icmp(R_COND, R_RANK, R_ZERO, ICMP_NE)?);
    code.extend_from_slice(&encode_agx_iadd(R_DENOM, R_K0, R_RANK)?);
    code.extend_from_slice(&encode_agx_select(R_DENOM, R_COND, R_DENOM, R_ONE)?);
    code.extend_from_slice(&encode_agx_idiv(R_TERM, R_W1, R_DENOM, IDIV_MODE_UDIV)?);
    code.extend_from_slice(&encode_agx_select(R_TERM, R_COND, R_TERM, R_ZERO)?);
    code.extend_from_slice(&encode_agx_iadd(R_ACC, R_ACC, R_TERM)?);

    code.extend_from_slice(&encode_agx_device_store(R_ACC, 3, AGX_FMT_U32, R_GID)?);

    let done_off = code.len();
    code.extend_from_slice(&encode_agx_stop());
    patch_jmp_delta(&mut code, jmp_done, done_off)?;

    let insn_count = disassemble_agx_code(&code).len();
    let binarch_bytes = build_agx_driver_binarch(&code, AGX_RRF_FUSE_FN, 4, AGX_RRF_FUSE_MSL);
    Ok(AgxRrfFuseArtifact {
        fn_name: AGX_RRF_FUSE_FN.to_string(),
        agx_code: code,
        binarch_bytes,
        insn_count,
        msl: AGX_RRF_FUSE_MSL.to_string(),
    })
}

/// Dispatch tri-modal integer RRF fusion on `AgxDevice` across 32-lane SIMDgroups.
pub fn eval_agx_rrf_fuse_trimodal(
    r_fts5: &[u32],
    r_v67: &[u32],
    r_ripwire: &[u32],
    k0: u32,
) -> Result<(Vec<u32>, AgxDispatchStats, AgxRrfFuseArtifact), String> {
    let n = r_fts5.len();
    if n == 0 || r_v67.len() != n || r_ripwire.len() != n {
        return Err("rrf_fuse_trimodal_u32: non-empty equal-length rank slices required".to_string());
    }
    if k0 == 0 {
        return Err("rrf_fuse_trimodal_u32: k0 must be >= 1".to_string());
    }
    let n_u32 = u32::try_from(n).map_err(|_| "n exceeds u32".to_string())?;
    let out_bytes = n
        .checked_mul(4)
        .ok_or_else(|| "out_bytes overflow".to_string())?;
    let art = build_agx_rrf_fuse_kernel()?;

    let mut dev = AgxDevice::new();
    dev.bind_buffer(0, AgxBuffer::from_u32(r_fts5));
    dev.bind_buffer(1, AgxBuffer::from_u32(r_v67));
    dev.bind_buffer(2, AgxBuffer::from_u32(r_ripwire));
    dev.bind_buffer(3, AgxBuffer::zeroed(out_bytes));
    dev.set_uniforms(&[n_u32, k0])?;

    let cfg = AgxDispatchConfig::threads([n_u32, 1, 1], [32, 1, 1], 0);
    let stats = dev.dispatch_binarch(&art.binarch_bytes, cfg)?;
    let out = dev
        .buffer(3)
        .ok_or_else(|| "AGX output buffer 3 missing".to_string())?
        .to_u32_vec();
    Ok((out, stats, art))
}
