// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Pure-integer Apple Silicon M2 Max G14X AGX `E0_SORT_TOPK` (`i64`) kernel emitter,
//! `MTLBinaryArchive` (`0xcbfebabe`) driver-envelope packager, and `AgxDevice` runner.
//!
//! Conservation law:
//! Every signed 64-bit pair `(score, id)` in `Z_{[-2^63, 2^63-1]}^2` is encoded as
//! exact little-endian 32-bit limbs `(lo: u32, hi: i32)` inside `AGX_FMT_U32` buffers,
//! ordered bit-for-bit identically to `blindcore_client_kernel.wasm` (`bc_e0_sort_topk_i64`,
//! pinned SHA-256 `ea3237e2cc6ad2e613e68b0785fb76c80b2e1c8e48cb85bcf79fdc71e8ebf7de`):
//!   `is_better((s1, id1), (s2, id2)) <=> (s1 > s2) || (s1 == s2 && id1 < id2)`.
//! Zero floating-point instructions, zero panics, zero `unsafe`.

use super::binarch::build_agx_driver_binarch;
use super::device::{AgxDevice, AgxDispatchConfig, AgxDispatchStats};
use super::device_mem::AgxBuffer;
use super::isa::{
    AGX_FMT_U32, AGX_SR_TG_ID_X, BITOP_LUT_AND, BITOP_LUT_OR, ICMP_EQ, ICMP_GTS, ICMP_GTU,
    ICMP_LEU, ICMP_LTS, ICMP_LTU, UNIFORM_MODE_CONST_I32, UNIFORM_MODE_LOAD_SLOT,
    disassemble_agx_code, encode_agx_bitop, encode_agx_device_load, encode_agx_device_store,
    encode_agx_get_sr, encode_agx_iadd, encode_agx_icmp, encode_agx_imul, encode_agx_isub,
    encode_agx_jmp_if_zero, encode_agx_jmp_rel, encode_agx_mov, encode_agx_st_uniform,
    encode_agx_stop,
};

/// Reconciled single-truth SHA-256 pin of zero-import `blindcore_client_kernel.wasm`.
pub const BLINDCORE_CLIENT_KERNEL_WASM_SHA256: &str =
    "ea3237e2cc6ad2e613e68b0785fb76c80b2e1c8e48cb85bcf79fdc71e8ebf7de";

/// Compute function name stored in the Apple M2 Max G14X `MTLBinaryArchive` envelope.
pub const AGX_E0_SORT_TOPK_FN: &str = "e0_sort_topk_i64";

/// Pure-integer Metal Shading Language compute kernel matching the G14X ISA emission
/// (dispatchable directly on an Apple M2 Max macOS ARM64 host via `zero_agx_dispatch.m`).
/// Stages `k <= 32` in thread-private `long` registers with a single coalesced flush at exit
/// to avoid global DRAM thrashing during inner bubble-up swaps.
pub const AGX_E0_SORT_TOPK_MSL: &str = r#"#include <metal_stdlib>
using namespace metal;
inline bool e0_is_better_long(long s1, long id1, long s2, long id2) {
    return (s1 > s2) || ((s1 == s2) && (id1 < id2));
}
inline bool e0_is_better_i64(uint s1_lo, int s1_hi, uint id1_lo, int id1_hi,
                             uint s2_lo, int s2_hi, uint id2_lo, int id2_hi) {
    bool gt_s = (s1_hi > s2_hi) || ((s1_hi == s2_hi) && (s1_lo > s2_lo));
    bool eq_s = (s1_hi == s2_hi) && (s1_lo == s2_lo);
    bool lt_id = (id1_hi < id2_hi) || ((id1_hi == id2_hi) && (id1_lo < id2_lo));
    return gt_s || (eq_s && lt_id);
}
kernel void e0_sort_topk_i64(
    device const uint* scores_u32 [[buffer(0)]],
    device const uint* ids_u32 [[buffer(1)]],
    device uint* out_scores_u32 [[buffer(2)]],
    device uint* out_ids_u32 [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    uint q_id [[thread_position_in_grid]]) {
    uint n = params[0];
    uint k = params[1];
    if (k == 0 || k > n) return;
    uint in_base = q_id * (2u * n);
    uint out_base = q_id * (2u * k);
    if (k <= 32u) {
        long top_s[32];
        long top_i[32];
        uint cnt = 0u;
        for (uint i = 0u; i < n; ++i) {
            ulong su = (ulong)scores_u32[in_base + 2u * i] | ((ulong)scores_u32[in_base + 2u * i + 1u] << 32);
            ulong iu = (ulong)ids_u32[in_base + 2u * i] | ((ulong)ids_u32[in_base + 2u * i + 1u] << 32);
            long cs = as_type<long>(su);
            long ci = as_type<long>(iu);
            uint j = 0u;
            if (cnt < k) {
                j = cnt;
                cnt += 1u;
            } else {
                uint last = k - 1u;
                if (!e0_is_better_long(cs, ci, top_s[last], top_i[last])) continue;
                j = last;
            }
            while (j > 0u) {
                uint jm1 = j - 1u;
                if (!e0_is_better_long(cs, ci, top_s[jm1], top_i[jm1])) break;
                top_s[j] = top_s[jm1];
                top_i[j] = top_i[jm1];
                j = jm1;
            }
            top_s[j] = cs;
            top_i[j] = ci;
        }
        for (uint j = 0u; j < k; ++j) {
            ulong su = as_type<ulong>(top_s[j]);
            ulong iu = as_type<ulong>(top_i[j]);
            out_scores_u32[out_base + 2u * j] = (uint)(su & 0xfffffffful);
            out_scores_u32[out_base + 2u * j + 1u] = (uint)(su >> 32);
            out_ids_u32[out_base + 2u * j] = (uint)(iu & 0xfffffffful);
            out_ids_u32[out_base + 2u * j + 1u] = (uint)(iu >> 32);
        }
        return;
    }
    uint cnt = 0;
    for (uint i = 0; i < n; ++i) {
        uint cs_lo = scores_u32[in_base + 2u * i];
        int cs_hi = as_type<int>(scores_u32[in_base + 2u * i + 1u]);
        uint ci_lo = ids_u32[in_base + 2u * i];
        int ci_hi = as_type<int>(ids_u32[in_base + 2u * i + 1u]);
        uint j = 0;
        if (cnt < k) {
            j = cnt;
            cnt += 1u;
        } else {
            uint last = k - 1u;
            uint ws_lo = out_scores_u32[out_base + 2u * last];
            int ws_hi = as_type<int>(out_scores_u32[out_base + 2u * last + 1u]);
            uint wi_lo = out_ids_u32[out_base + 2u * last];
            int wi_hi = as_type<int>(out_ids_u32[out_base + 2u * last + 1u]);
            if (!e0_is_better_i64(cs_lo, cs_hi, ci_lo, ci_hi, ws_lo, ws_hi, wi_lo, wi_hi)) continue;
            j = last;
        }
        while (j > 0u) {
            uint jm1 = j - 1u;
            uint ps_lo = out_scores_u32[out_base + 2u * jm1];
            int ps_hi = as_type<int>(out_scores_u32[out_base + 2u * jm1 + 1u]);
            uint pi_lo = out_ids_u32[out_base + 2u * jm1];
            int pi_hi = as_type<int>(out_ids_u32[out_base + 2u * jm1 + 1u]);
            if (!e0_is_better_i64(cs_lo, cs_hi, ci_lo, ci_hi, ps_lo, ps_hi, pi_lo, pi_hi)) break;
            out_scores_u32[out_base + 2u * j] = ps_lo;
            out_scores_u32[out_base + 2u * j + 1u] = as_type<uint>(ps_hi);
            out_ids_u32[out_base + 2u * j] = pi_lo;
            out_ids_u32[out_base + 2u * j + 1u] = as_type<uint>(pi_hi);
            j = jm1;
        }
        out_scores_u32[out_base + 2u * j] = cs_lo;
        out_scores_u32[out_base + 2u * j + 1u] = as_type<uint>(cs_hi);
        out_ids_u32[out_base + 2u * j] = ci_lo;
        out_ids_u32[out_base + 2u * j + 1u] = as_type<uint>(ci_hi);
    }
}
"#;

/// Compiled G14X AGX `E0_SORT_TOPK` kernel artifact and `MTLBinaryArchive` envelope.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgxE0TopkArtifact {
    pub fn_name: String,
    pub agx_code: Vec<u8>,
    pub binarch_bytes: Vec<u8>,
    pub insn_count: usize,
    pub msl: String,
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

/// Emit pure 32-bit G14X AGX instructions computing exact signed 64-bit
/// `r_out = ((s1 > s2) || (s1 == s2 && id1 < id2)) ? 1 : 0` using two-limb `(lo, hi)`.
fn emit_is_better_i64(
    code: &mut Vec<u8>,
    s1_lo: u8,
    s1_hi: u8,
    id1_lo: u8,
    id1_hi: u8,
    s2_lo: u8,
    s2_hi: u8,
    id2_lo: u8,
    id2_hi: u8,
    t0: u8,
    t1: u8,
    t2: u8,
    t3: u8,
    t4: u8,
    r_out: u8,
) -> Result<(), String> {
    // t0 = (s1_hi >_s s2_hi)
    code.extend_from_slice(&encode_agx_icmp(t0, s1_hi, s2_hi, ICMP_GTS)?);
    // t1 = (s1_hi == s2_hi)
    code.extend_from_slice(&encode_agx_icmp(t1, s1_hi, s2_hi, ICMP_EQ)?);
    // t2 = (s1_lo >_u s2_lo)
    code.extend_from_slice(&encode_agx_icmp(t2, s1_lo, s2_lo, ICMP_GTU)?);
    // t3 = t1 & t2
    code.extend_from_slice(&encode_agx_bitop(t3, t1, t2, BITOP_LUT_AND)?);
    // t0 = gt_s = (s1_hi >_s s2_hi) | ((s1_hi == s2_hi) & (s1_lo >_u s2_lo))
    code.extend_from_slice(&encode_agx_bitop(t0, t0, t3, BITOP_LUT_OR)?);

    // t2 = (s1_lo == s2_lo); t1 = eq_s = (s1_hi == s2_hi) & (s1_lo == s2_lo)
    code.extend_from_slice(&encode_agx_icmp(t2, s1_lo, s2_lo, ICMP_EQ)?);
    code.extend_from_slice(&encode_agx_bitop(t1, t1, t2, BITOP_LUT_AND)?);

    // t2 = (id1_hi <_s id2_hi)
    code.extend_from_slice(&encode_agx_icmp(t2, id1_hi, id2_hi, ICMP_LTS)?);
    // t3 = (id1_hi == id2_hi)
    code.extend_from_slice(&encode_agx_icmp(t3, id1_hi, id2_hi, ICMP_EQ)?);
    // t4 = (id1_lo <_u id2_lo)
    code.extend_from_slice(&encode_agx_icmp(t4, id1_lo, id2_lo, ICMP_LTU)?);
    // t3 = t3 & t4
    code.extend_from_slice(&encode_agx_bitop(t3, t3, t4, BITOP_LUT_AND)?);
    // t2 = lt_id = (id1_hi <_s id2_hi) | ((id1_hi == id2_hi) & (id1_lo <_u id2_lo))
    code.extend_from_slice(&encode_agx_bitop(t2, t2, t3, BITOP_LUT_OR)?);

    // r_out = gt_s | (eq_s & lt_id)
    code.extend_from_slice(&encode_agx_bitop(t3, t1, t2, BITOP_LUT_AND)?);
    code.extend_from_slice(&encode_agx_bitop(r_out, t0, t3, BITOP_LUT_OR)?);
    Ok(())
}

/// Emit the raw Apple M2 Max G14X AGX bytecode and driver-envelope `MTLBinaryArchive`
/// (`0xcbfebabe`) for batched pure-integer `E0_SORT_TOPK` (`i64`).
///
/// Buffer contract (`AGX_FMT_U32`, little-endian `[lo, hi]` per `i64`):
/// - `buf0`: input scores (`batch * n * 2` u32 words)
/// - `buf1`: input ids (`batch * n * 2` u32 words)
/// - `buf2`: output top-k scores (`batch * k * 2` u32 words)
/// - `buf3`: output top-k ids (`batch * k * 2` u32 words)
/// - `uniform[0] = n`, `uniform[1] = k` (`1 <= k <= n`).
pub fn build_agx_e0_sort_topk_i64_kernel() -> Result<AgxE0TopkArtifact, String> {
    const R_ZERO: u8 = 0;
    const R_ONE: u8 = 1;
    const R_N: u8 = 2;
    const R_K: u8 = 3;
    const R_IN_BASE: u8 = 4;
    const R_OUT_BASE: u8 = 5;
    const R_I: u8 = 6;
    const R_CNT: u8 = 7;
    const R_J: u8 = 8;
    const R_JM1: u8 = 9;
    const R_CS_LO: u8 = 10;
    const R_CS_HI: u8 = 11;
    const R_CI_LO: u8 = 12;
    const R_CI_HI: u8 = 13;
    const R_PS_LO: u8 = 14;
    const R_PS_HI: u8 = 15;
    const R_PI_LO: u8 = 16;
    const R_PI_HI: u8 = 17;
    const R_ADDR0: u8 = 18;
    const R_ADDR1: u8 = 19;
    const R_T0: u8 = 20;
    const R_T1: u8 = 21;
    const R_T2: u8 = 22;
    const R_T3: u8 = 23;
    const R_T4: u8 = 24;
    const R_COND: u8 = 25;
    const R_TG: u8 = 26;

    let mut code = Vec::with_capacity(768);
    // Prologue: load constants, uniforms (n, k), and per-threadgroup batch bases.
    code.extend_from_slice(&encode_agx_st_uniform(R_ZERO, 0, UNIFORM_MODE_CONST_I32, 0)?);
    code.extend_from_slice(&encode_agx_st_uniform(R_ONE, 0, UNIFORM_MODE_CONST_I32, 1)?);
    code.extend_from_slice(&encode_agx_st_uniform(R_N, 0, UNIFORM_MODE_LOAD_SLOT, 0)?);
    code.extend_from_slice(&encode_agx_st_uniform(R_K, 1, UNIFORM_MODE_LOAD_SLOT, 0)?);
    code.extend_from_slice(&encode_agx_get_sr(R_TG, AGX_SR_TG_ID_X)?);
    // in_base = tg_id_x * (2 * n); out_base = tg_id_x * (2 * k)
    code.extend_from_slice(&encode_agx_iadd(R_T0, R_N, R_N)?);
    code.extend_from_slice(&encode_agx_imul(R_IN_BASE, R_TG, R_T0)?);
    code.extend_from_slice(&encode_agx_iadd(R_T0, R_K, R_K)?);
    code.extend_from_slice(&encode_agx_imul(R_OUT_BASE, R_TG, R_T0)?);
    // Guard: if k == 0 or k > n, stop immediately.
    code.extend_from_slice(&encode_agx_icmp(R_COND, R_K, R_ZERO, ICMP_GTU)?);
    let jmp_done_k0 = code.len();
    code.extend_from_slice(&encode_agx_jmp_if_zero(R_COND, 0)?);
    code.extend_from_slice(&encode_agx_icmp(R_COND, R_K, R_N, ICMP_LEU)?);
    let jmp_done_kgt = code.len();
    code.extend_from_slice(&encode_agx_jmp_if_zero(R_COND, 0)?);

    // i = 0; cnt = 0
    code.extend_from_slice(&encode_agx_mov(R_I, R_ZERO)?);
    code.extend_from_slice(&encode_agx_mov(R_CNT, R_ZERO)?);

    // Outer loop: while i < n
    let loop_i_off = code.len();
    code.extend_from_slice(&encode_agx_icmp(R_COND, R_I, R_N, ICMP_LTU)?);
    let jmp_done_loop = code.len();
    code.extend_from_slice(&encode_agx_jmp_if_zero(R_COND, 0)?);

    // Load candidate (cs_lo, cs_hi, ci_lo, ci_hi) at in_base + 2*i
    code.extend_from_slice(&encode_agx_iadd(R_ADDR0, R_I, R_I)?);
    code.extend_from_slice(&encode_agx_iadd(R_ADDR0, R_IN_BASE, R_ADDR0)?);
    code.extend_from_slice(&encode_agx_iadd(R_ADDR1, R_ADDR0, R_ONE)?);
    code.extend_from_slice(&encode_agx_device_load(R_CS_LO, 0, AGX_FMT_U32, R_ADDR0)?);
    code.extend_from_slice(&encode_agx_device_load(R_CS_HI, 0, AGX_FMT_U32, R_ADDR1)?);
    code.extend_from_slice(&encode_agx_device_load(R_CI_LO, 1, AGX_FMT_U32, R_ADDR0)?);
    code.extend_from_slice(&encode_agx_device_load(R_CI_HI, 1, AGX_FMT_U32, R_ADDR1)?);

    // If cnt < k -> j = cnt; cnt += 1; jump to bubble_loop
    code.extend_from_slice(&encode_agx_icmp(R_COND, R_CNT, R_K, ICMP_LTU)?);
    let jmp_full_case = code.len();
    code.extend_from_slice(&encode_agx_jmp_if_zero(R_COND, 0)?);
    code.extend_from_slice(&encode_agx_mov(R_J, R_CNT)?);
    code.extend_from_slice(&encode_agx_iadd(R_CNT, R_CNT, R_ONE)?);
    let jmp_to_bubble = code.len();
    code.extend_from_slice(&encode_agx_jmp_rel(0));

    // Full case (cnt == k): compare candidate against worst out[k - 1]
    let full_case_off = code.len();
    code.extend_from_slice(&encode_agx_isub(R_J, R_K, R_ONE)?);
    code.extend_from_slice(&encode_agx_iadd(R_ADDR0, R_J, R_J)?);
    code.extend_from_slice(&encode_agx_iadd(R_ADDR0, R_OUT_BASE, R_ADDR0)?);
    code.extend_from_slice(&encode_agx_iadd(R_ADDR1, R_ADDR0, R_ONE)?);
    code.extend_from_slice(&encode_agx_device_load(R_PS_LO, 2, AGX_FMT_U32, R_ADDR0)?);
    code.extend_from_slice(&encode_agx_device_load(R_PS_HI, 2, AGX_FMT_U32, R_ADDR1)?);
    code.extend_from_slice(&encode_agx_device_load(R_PI_LO, 3, AGX_FMT_U32, R_ADDR0)?);
    code.extend_from_slice(&encode_agx_device_load(R_PI_HI, 3, AGX_FMT_U32, R_ADDR1)?);
    emit_is_better_i64(
        &mut code, R_CS_LO, R_CS_HI, R_CI_LO, R_CI_HI, R_PS_LO, R_PS_HI, R_PI_LO, R_PI_HI,
        R_T0, R_T1, R_T2, R_T3, R_T4, R_COND,
    )?;
    let jmp_skip_cand = code.len();
    code.extend_from_slice(&encode_agx_jmp_if_zero(R_COND, 0)?);

    // Bubble-up loop: while j > 0
    let bubble_loop_off = code.len();
    code.extend_from_slice(&encode_agx_icmp(R_COND, R_J, R_ZERO, ICMP_GTU)?);
    let jmp_store_j_zero = code.len();
    code.extend_from_slice(&encode_agx_jmp_if_zero(R_COND, 0)?);

    // Load prev = out[j - 1]
    code.extend_from_slice(&encode_agx_isub(R_JM1, R_J, R_ONE)?);
    code.extend_from_slice(&encode_agx_iadd(R_ADDR0, R_JM1, R_JM1)?);
    code.extend_from_slice(&encode_agx_iadd(R_ADDR0, R_OUT_BASE, R_ADDR0)?);
    code.extend_from_slice(&encode_agx_iadd(R_ADDR1, R_ADDR0, R_ONE)?);
    code.extend_from_slice(&encode_agx_device_load(R_PS_LO, 2, AGX_FMT_U32, R_ADDR0)?);
    code.extend_from_slice(&encode_agx_device_load(R_PS_HI, 2, AGX_FMT_U32, R_ADDR1)?);
    code.extend_from_slice(&encode_agx_device_load(R_PI_LO, 3, AGX_FMT_U32, R_ADDR0)?);
    code.extend_from_slice(&encode_agx_device_load(R_PI_HI, 3, AGX_FMT_U32, R_ADDR1)?);

    emit_is_better_i64(
        &mut code, R_CS_LO, R_CS_HI, R_CI_LO, R_CI_HI, R_PS_LO, R_PS_HI, R_PI_LO, R_PI_HI,
        R_T0, R_T1, R_T2, R_T3, R_T4, R_COND,
    )?;
    let jmp_store_j_done = code.len();
    code.extend_from_slice(&encode_agx_jmp_if_zero(R_COND, 0)?);

    // Shift prev into out[j]
    code.extend_from_slice(&encode_agx_iadd(R_ADDR0, R_J, R_J)?);
    code.extend_from_slice(&encode_agx_iadd(R_ADDR0, R_OUT_BASE, R_ADDR0)?);
    code.extend_from_slice(&encode_agx_iadd(R_ADDR1, R_ADDR0, R_ONE)?);
    code.extend_from_slice(&encode_agx_device_store(R_PS_LO, 2, AGX_FMT_U32, R_ADDR0)?);
    code.extend_from_slice(&encode_agx_device_store(R_PS_HI, 2, AGX_FMT_U32, R_ADDR1)?);
    code.extend_from_slice(&encode_agx_device_store(R_PI_LO, 3, AGX_FMT_U32, R_ADDR0)?);
    code.extend_from_slice(&encode_agx_device_store(R_PI_HI, 3, AGX_FMT_U32, R_ADDR1)?);
    code.extend_from_slice(&encode_agx_mov(R_J, R_JM1)?);
    let jmp_back_bubble = code.len();
    code.extend_from_slice(&encode_agx_jmp_rel(0));

    // Store candidate into out[j]
    let store_cand_off = code.len();
    code.extend_from_slice(&encode_agx_iadd(R_ADDR0, R_J, R_J)?);
    code.extend_from_slice(&encode_agx_iadd(R_ADDR0, R_OUT_BASE, R_ADDR0)?);
    code.extend_from_slice(&encode_agx_iadd(R_ADDR1, R_ADDR0, R_ONE)?);
    code.extend_from_slice(&encode_agx_device_store(R_CS_LO, 2, AGX_FMT_U32, R_ADDR0)?);
    code.extend_from_slice(&encode_agx_device_store(R_CS_HI, 2, AGX_FMT_U32, R_ADDR1)?);
    code.extend_from_slice(&encode_agx_device_store(R_CI_LO, 3, AGX_FMT_U32, R_ADDR0)?);
    code.extend_from_slice(&encode_agx_device_store(R_CI_HI, 3, AGX_FMT_U32, R_ADDR1)?);

    // next_i: i += 1; jump loop_i
    let next_i_off = code.len();
    code.extend_from_slice(&encode_agx_iadd(R_I, R_I, R_ONE)?);
    let jmp_back_i = code.len();
    code.extend_from_slice(&encode_agx_jmp_rel(0));

    let done_off = code.len();
    code.extend_from_slice(&encode_agx_stop());

    patch_jmp_delta(&mut code, jmp_done_k0, done_off)?;
    patch_jmp_delta(&mut code, jmp_done_kgt, done_off)?;
    patch_jmp_delta(&mut code, jmp_done_loop, done_off)?;
    patch_jmp_delta(&mut code, jmp_full_case, full_case_off)?;
    patch_jmp_delta(&mut code, jmp_to_bubble, bubble_loop_off)?;
    patch_jmp_delta(&mut code, jmp_skip_cand, next_i_off)?;
    patch_jmp_delta(&mut code, jmp_store_j_zero, store_cand_off)?;
    patch_jmp_delta(&mut code, jmp_store_j_done, store_cand_off)?;
    patch_jmp_delta(&mut code, jmp_back_bubble, bubble_loop_off)?;
    patch_jmp_delta(&mut code, jmp_back_i, loop_i_off)?;

    let insn_count = disassemble_agx_code(&code).len();
    let binarch_bytes =
        build_agx_driver_binarch(&code, AGX_E0_SORT_TOPK_FN, 4, AGX_E0_SORT_TOPK_MSL);
    Ok(AgxE0TopkArtifact {
        fn_name: AGX_E0_SORT_TOPK_FN.to_string(),
        agx_code: code,
        binarch_bytes,
        insn_count,
        msl: AGX_E0_SORT_TOPK_MSL.to_string(),
    })
}

fn pack_i64_to_u32_limbs(vals: &[i64]) -> Vec<u32> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(2));
    for &v in vals {
        let bits = v as u64;
        out.push(bits as u32);
        out.push((bits >> 32) as u32);
    }
    out
}

fn unpack_u32_limbs_to_i64(words: &[u32]) -> Result<Vec<i64>, String> {
    if !words.len().is_multiple_of(2) {
        return Err("AGX i64 limb buffer length must be even".to_string());
    }
    let mut out = Vec::with_capacity(words.len() / 2);
    let mut i = 0usize;
    while i < words.len() {
        let lo = u64::from(words[i]);
        let hi = u64::from(words[i + 1]);
        out.push(((hi << 32) | lo) as i64);
        i += 2;
    }
    Ok(out)
}

/// Exact signed 64-bit `(score desc, id asc)` reference specification matching
/// `blindcore_client_kernel::e0_ai::e0_sort_topk_i64`.
pub fn reference_e0_sort_topk_i64(
    scores: &[i64],
    ids: &[i64],
    k: usize,
) -> Result<(Vec<i64>, Vec<i64>), String> {
    if scores.len() != ids.len() {
        return Err("E0_SORT_TOPK: scores.len() != ids.len()".to_string());
    }
    if k == 0 || k > scores.len() {
        return Err("E0_SORT_TOPK: k out of 1..=n range".to_string());
    }
    let mut pairs: Vec<(i64, i64)> = scores.iter().copied().zip(ids.iter().copied()).collect();
    pairs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    pairs.truncate(k);
    let out_s = pairs.iter().map(|p| p.0).collect();
    let out_i = pairs.iter().map(|p| p.1).collect();
    Ok((out_s, out_i))
}

/// Execute batched pure-integer `E0_SORT_TOPK` (`i64`) inside `AgxDevice` via its
/// compiled `MTLBinaryArchive` (`0xcbfebabe`) driver envelope.
pub fn eval_agx_e0_sort_topk_i64_batch(
    scores: &[i64],
    ids: &[i64],
    n: usize,
    k: usize,
    batch: usize,
) -> Result<(Vec<i64>, Vec<i64>, AgxDispatchStats, AgxE0TopkArtifact), String> {
    if batch == 0 {
        return Err("E0_SORT_TOPK: batch must be >= 1".to_string());
    }
    let expected = n
        .checked_mul(batch)
        .ok_or_else(|| "E0_SORT_TOPK: batch * n overflow".to_string())?;
    if scores.len() != expected || ids.len() != expected {
        return Err("E0_SORT_TOPK: input length != batch * n".to_string());
    }
    if k == 0 || k > n {
        return Err("E0_SORT_TOPK: k out of 1..=n range".to_string());
    }
    let n_u32 = u32::try_from(n).map_err(|_| "E0_SORT_TOPK: n exceeds u32".to_string())?;
    let k_u32 = u32::try_from(k).map_err(|_| "E0_SORT_TOPK: k exceeds u32".to_string())?;
    let b_u32 = u32::try_from(batch).map_err(|_| "E0_SORT_TOPK: batch exceeds u32".to_string())?;
    let out_words = batch
        .checked_mul(k)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| "E0_SORT_TOPK: output buffer overflow".to_string())?;
    let out_bytes = out_words
        .checked_mul(4)
        .ok_or_else(|| "E0_SORT_TOPK: output byte length overflow".to_string())?;

    let art = build_agx_e0_sort_topk_i64_kernel()?;
    let mut dev = AgxDevice::new();
    dev.bind_buffer(0, AgxBuffer::from_u32(&pack_i64_to_u32_limbs(scores)));
    dev.bind_buffer(1, AgxBuffer::from_u32(&pack_i64_to_u32_limbs(ids)));
    dev.bind_buffer(2, AgxBuffer::zeroed(out_bytes));
    dev.bind_buffer(3, AgxBuffer::zeroed(out_bytes));
    dev.set_uniforms(&[n_u32, k_u32])?;

    let mut cfg = AgxDispatchConfig::threadgroups([b_u32, 1, 1], [1, 1, 1], 0);
    cfg.fuel_per_simdgroup = n.saturating_mul(k).saturating_mul(96).max(50_000);
    let stats = dev.dispatch_binarch(&art.binarch_bytes, cfg)?;

    let out_s_buf = dev
        .buffer(2)
        .ok_or_else(|| "AGX output buffer 2 missing".to_string())?;
    let out_i_buf = dev
        .buffer(3)
        .ok_or_else(|| "AGX output buffer 3 missing".to_string())?;
    let out_scores = unpack_u32_limbs_to_i64(&out_s_buf.to_u32_vec())?;
    let out_ids = unpack_u32_limbs_to_i64(&out_i_buf.to_u32_vec())?;
    Ok((out_scores, out_ids, stats, art))
}

/// Execute single-query pure-integer `E0_SORT_TOPK` (`i64`) via G14X `MTLBinaryArchive`.
pub fn eval_agx_e0_sort_topk_i64(
    scores: &[i64],
    ids: &[i64],
    k: usize,
) -> Result<(Vec<i64>, Vec<i64>, AgxDispatchStats, AgxE0TopkArtifact), String> {
    if scores.len() != ids.len() {
        return Err("E0_SORT_TOPK: scores.len() != ids.len()".to_string());
    }
    eval_agx_e0_sort_topk_i64_batch(scores, ids, scores.len(), k, 1)
}
