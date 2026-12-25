// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! 16-lane SWAR `(Z/4Z)^M` `i2` weight-delta group kernel for Apple M2 Max G14X AGX.
//!
//! Algebraic identity on `u32` packing 16 independent 2-bit lanes in `Z/4Z`:
//! - `compose_mod4_u32(a, b) = (a ^ b) ^ (((a & b) & 0x5555_5555) << 1)`
//! - `invert_mod4_u32(a)     = a ^ ((a & 0x5555_5555) << 1)`
//! - `diff_mod4_u32(t, b)    = compose_mod4_u32(t, invert_mod4_u32(b))`
//!
//! Zero carries across 2-bit lanes, zero branches, zero floats, zero panics, zero `unsafe`.
//! Bit-exact with `blindcore_client_kernel.wasm` (`bc_i2_compose_mod4`, `ea3237e2...`).

use super::binarch::build_agx_driver_binarch;
use super::device::{AgxDevice, AgxDispatchConfig, AgxDispatchStats};
use super::device_mem::AgxBuffer;
use super::isa::{
    AGX_FMT_U32, AGX_SR_GID_X, BITOP_LUT_AND, BITOP_LUT_XOR, ICMP_LTU, SHIFT_MODE_IMM_LEFT,
    UNIFORM_MODE_CONST_I32, UNIFORM_MODE_LOAD_SLOT, disassemble_agx_code, encode_agx_bitop,
    encode_agx_device_load, encode_agx_device_store, encode_agx_get_sr, encode_agx_icmp,
    encode_agx_ishl, encode_agx_jmp_if_zero, encode_agx_st_uniform, encode_agx_stop,
};

pub const AGX_I2_COMPOSE_SWAR_FN: &str = "i2_compose_mod4_swar";

/// Pure-integer 16-lane SWAR Metal Shading Language kernel (`512` `i2` weights per
/// 32-lane Apple M2 Max SIMDgroup) bit-exact with `bc_i2_compose_mod4`.
pub const AGX_I2_COMPOSE_SWAR_MSL: &str = r#"#include <metal_stdlib>
using namespace metal;
kernel void i2_compose_mod4_swar(
    device const uint* a [[buffer(0)]],
    device const uint* b [[buffer(1)]],
    device uint* out [[buffer(2)]],
    constant uint* params [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint n_words = params[0];
    if (gid >= n_words) return;
    uint va = a[gid];
    uint vb = b[gid];
    uint carry = ((va & vb) & 0x55555555u) << 1;
    out[gid] = (va ^ vb) ^ carry;
}
"#;

/// Compiled G14X AGX 16-lane SWAR `i2` mod-4 composition artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgxI2SwarArtifact {
    pub fn_name: String,
    pub agx_code: Vec<u8>,
    pub binarch_bytes: Vec<u8>,
    pub insn_count: usize,
    pub msl: String,
}

/// Scalar 16-lane SWAR `(a + b) mod 4` over packed `u32`.
#[inline(always)]
pub const fn swar_compose_i2_mod4_u32(a: u32, b: u32) -> u32 {
    let carry = ((a & b) & 0x5555_5555u32) << 1;
    (a ^ b) ^ carry
}

/// Scalar 16-lane SWAR `(-a) mod 4` over packed `u32`.
#[inline(always)]
pub const fn swar_invert_i2_mod4_u32(a: u32) -> u32 {
    a ^ ((a & 0x5555_5555u32) << 1)
}

/// Scalar 16-lane SWAR `(target - base) mod 4` over packed `u32`.
#[inline(always)]
pub const fn swar_diff_i2_mod4_u32(target: u32, base: u32) -> u32 {
    swar_compose_i2_mod4_u32(target, swar_invert_i2_mod4_u32(base))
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

/// Emit raw G14X AGX bytecode and driver-envelope `MTLBinaryArchive` (`0xcbfebabe`)
/// for 16-lane SWAR `i2_compose_mod4_swar` (`buf0=a`, `buf1=b`, `buf2=out`, `u[0]=n_words`).
pub fn build_agx_i2_compose_swar_kernel() -> Result<AgxI2SwarArtifact, String> {
    const R_GID: u8 = 0;
    const R_N: u8 = 1;
    const R_MASK55: u8 = 2;
    const R_A: u8 = 3;
    const R_B: u8 = 4;
    const R_T0: u8 = 5;
    const R_T1: u8 = 6;
    const R_COND: u8 = 7;

    let mut code = Vec::with_capacity(128);
    code.extend_from_slice(&encode_agx_get_sr(R_GID, AGX_SR_GID_X)?);
    code.extend_from_slice(&encode_agx_st_uniform(R_N, 0, UNIFORM_MODE_LOAD_SLOT, 0)?);
    code.extend_from_slice(&encode_agx_icmp(R_COND, R_GID, R_N, ICMP_LTU)?);
    let jmp_done = code.len();
    code.extend_from_slice(&encode_agx_jmp_if_zero(R_COND, 0)?);

    code.extend_from_slice(&encode_agx_st_uniform(
        R_MASK55,
        0,
        UNIFORM_MODE_CONST_I32,
        0x5555_5555u32,
    )?);
    code.extend_from_slice(&encode_agx_device_load(R_A, 0, AGX_FMT_U32, R_GID)?);
    code.extend_from_slice(&encode_agx_device_load(R_B, 1, AGX_FMT_U32, R_GID)?);
    // carry = ((a & b) & 0x55555555) << 1
    code.extend_from_slice(&encode_agx_bitop(R_T0, R_A, R_B, BITOP_LUT_AND)?);
    code.extend_from_slice(&encode_agx_bitop(R_T0, R_T0, R_MASK55, BITOP_LUT_AND)?);
    code.extend_from_slice(&encode_agx_ishl(R_T0, R_T0, R_T0, SHIFT_MODE_IMM_LEFT, 1)?);
    // out = (a ^ b) ^ carry
    code.extend_from_slice(&encode_agx_bitop(R_T1, R_A, R_B, BITOP_LUT_XOR)?);
    code.extend_from_slice(&encode_agx_bitop(R_T1, R_T1, R_T0, BITOP_LUT_XOR)?);
    code.extend_from_slice(&encode_agx_device_store(R_T1, 2, AGX_FMT_U32, R_GID)?);

    let done_off = code.len();
    code.extend_from_slice(&encode_agx_stop());
    patch_jmp_delta(&mut code, jmp_done, done_off)?;

    let insn_count = disassemble_agx_code(&code).len();
    let binarch_bytes =
        build_agx_driver_binarch(&code, AGX_I2_COMPOSE_SWAR_FN, 3, AGX_I2_COMPOSE_SWAR_MSL);
    Ok(AgxI2SwarArtifact {
        fn_name: AGX_I2_COMPOSE_SWAR_FN.to_string(),
        agx_code: code,
        binarch_bytes,
        insn_count,
        msl: AGX_I2_COMPOSE_SWAR_MSL.to_string(),
    })
}

/// Dispatch 16-lane SWAR `(a + b) mod 4` on `AgxDevice` across full 32-lane SIMDgroups.
/// `a_bytes` and `b_bytes` must have equal lengths that are non-zero multiples of 4 bytes.
pub fn eval_agx_i2_compose_mod4_bytes(
    a_bytes: &[u8],
    b_bytes: &[u8],
) -> Result<(Vec<u8>, AgxDispatchStats, AgxI2SwarArtifact), String> {
    if a_bytes.len() != b_bytes.len() || a_bytes.is_empty() || !a_bytes.len().is_multiple_of(4) {
        return Err("i2_compose_mod4_swar: byte slices must be equal non-empty multiples of 4".to_string());
    }
    let n_words = a_bytes.len() / 4;
    let n_u32 = u32::try_from(n_words).map_err(|_| "n_words exceeds u32".to_string())?;
    let art = build_agx_i2_compose_swar_kernel()?;

    let mut dev = AgxDevice::new();
    dev.bind_buffer(0, AgxBuffer::from_u8(a_bytes));
    dev.bind_buffer(1, AgxBuffer::from_u8(b_bytes));
    dev.bind_buffer(2, AgxBuffer::zeroed(a_bytes.len()));
    dev.set_uniforms(&[n_u32])?;

    let cfg = AgxDispatchConfig::threads([n_u32, 1, 1], [32, 1, 1], 0);
    let stats = dev.dispatch_binarch(&art.binarch_bytes, cfg)?;
    let out = dev
        .buffer(2)
        .ok_or_else(|| "AGX output buffer 2 missing".to_string())?
        .bytes
        .clone();
    Ok((out, stats, art))
}
