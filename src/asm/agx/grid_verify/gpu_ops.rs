// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Shared Apple M2 Max G14X AGX full-GPU operation tables, SMT2 transition helpers
//! (`QF_ABV` / `QF_AUFBV`), and bit-exact `AgxDevice` reference evaluators for:
//! - all 18 GPU special registers (`AGX_SR_GID_X` .. `AGX_SR_SIMD_ID`),
//! - all 5 float transcendentals (`rsqrt`, `exp`, `log`, `sin`, `cos`),
//! - all 8 `simd_*` warp collectives,
//! - threadgroup shared SRAM (`tg_load`, `tg_store`, `tg_barrier`),
//! - device & threadgroup `atomic_*` read-modify-write operations.

use crate::ir::host_effect::{
    GPU_TAG_ATOMIC_ADD_F32, GPU_TAG_ATOMIC_ADD_U32, GPU_TAG_ATOMIC_MAX_U32,
    GPU_TAG_ATOMIC_MIN_U32, GPU_TAG_ATOMIC_SUB_U32, GPU_TAG_ATOMIC_XCHG_U32, GPU_TAG_FCOS32,
    GPU_TAG_FEXP32, GPU_TAG_FFLOOR32, GPU_TAG_FLDEXP32, GPU_TAG_FLOG32, GPU_TAG_FRSQRT32,
    GPU_TAG_FSIN32, GPU_TAG_SIMD_BALLOT, GPU_TAG_SIMD_BROADCAST, GPU_TAG_SIMD_MAX_F32,
    GPU_TAG_SIMD_MIN_F32, GPU_TAG_SIMD_PREFIX_SUM_U32, GPU_TAG_SIMD_SHUFFLE_DYN,
    GPU_TAG_SIMD_SHUFFLE_XOR, GPU_TAG_SIMD_SUM_F32, GPU_TAG_SIMD_SUM_U32,
    GPU_TAG_TG_ATOMIC_ADD_F32, GPU_TAG_TG_ATOMIC_ADD_U32, GPU_TAG_TG_ATOMIC_MAX_U32,
    GPU_TAG_TG_ATOMIC_MIN_U32, GPU_TAG_TG_BARRIER, GPU_TAG_TG_LOAD_F32, GPU_TAG_TG_LOAD_U32,
    GPU_TAG_TG_STORE_F32, GPU_TAG_TG_STORE_U32,
};
use crate::ir::{Function, NodeId, Op};

use super::super::device_mem::atomic_rmw_u32;
use super::super::eval::AGX_SIMD_LANES;
use super::super::isa::{
    AGX_FMT_F32, AGX_FMT_U32, AGX_SR_GID_X, AGX_SR_GID_Y, AGX_SR_GID_Z, AGX_SR_GRID_SIZE_X,
    AGX_SR_GRID_SIZE_Y, AGX_SR_GRID_SIZE_Z, AGX_SR_LANE_ID, AGX_SR_LID_X, AGX_SR_LID_Y,
    AGX_SR_LID_Z, AGX_SR_SIMD_ID, AGX_SR_TG_ID_X, AGX_SR_TG_ID_Y, AGX_SR_TG_ID_Z,
    AGX_SR_TG_SIZE_X, AGX_SR_TG_SIZE_Y, AGX_SR_TG_SIZE_Z, AGX_SR_THREAD_IN_TG, ATOMIC_ADD_F32,
    ATOMIC_ADD_U32, ATOMIC_MAX_U32, ATOMIC_MIN_U32, ATOMIC_SUB_U32, ATOMIC_XCHG_U32,
    FCVT_F32_TO_I32, FCVT_FCOS32, FCVT_FEXP32, FCVT_FFLOOR32, FCVT_FLOG32,
    FCVT_FRSQRT32, FCVT_FSIN32, FCVT_FSQRT32, FCVT_I32_TO_F32, FCVT_U32_TO_F32,
    SIMD_OP_BALLOT, SIMD_OP_BROADCAST, SIMD_OP_MAX_F32, SIMD_OP_MIN_F32, SIMD_OP_PREFIX_SUM_U32,
    SIMD_OP_SHUFFLE_DYN, SIMD_OP_SHUFFLE_XOR, SIMD_OP_SUM_F32, SIMD_OP_SUM_U32,
    eval_agx_fcvt_mode, ldexp_f32_exact,
};
use super::smt_rvsdg::SmtBuilder;

/// Threadgroup shared SRAM capacity used in parity verification (2048 x 32-bit words).
pub(super) const AGX_GRID_TG_SRAM_WORDS: usize = 2048;
/// Threadgroup shared SRAM capacity in bytes (8192 B).
pub(super) const AGX_GRID_TG_SRAM_BYTES: usize = AGX_GRID_TG_SRAM_WORDS * 4;

/// Canonical list of all 18 Apple M2 Max G14X AGX special registers.
pub(super) const ALL_AGX_SRS: [u8; 18] = [
    AGX_SR_GID_X,
    AGX_SR_LANE_ID,
    AGX_SR_TG_ID_X,
    AGX_SR_GID_Y,
    AGX_SR_GID_Z,
    AGX_SR_TG_ID_Y,
    AGX_SR_THREAD_IN_TG,
    AGX_SR_TG_ID_Z,
    AGX_SR_LID_X,
    AGX_SR_LID_Y,
    AGX_SR_LID_Z,
    AGX_SR_TG_SIZE_X,
    AGX_SR_TG_SIZE_Y,
    AGX_SR_TG_SIZE_Z,
    AGX_SR_GRID_SIZE_X,
    AGX_SR_GRID_SIZE_Y,
    AGX_SR_GRID_SIZE_Z,
    AGX_SR_SIMD_ID,
];

/// Map a canonical kernel parameter name to its G14X AGX special register ID (`80..=97`).
pub(crate) fn gpu_sr_for_param_name(name: &str) -> Option<u8> {
    match name {
        "gid" | "gid_x" | "gx" | "global_id" => Some(AGX_SR_GID_X),
        "gid_y" | "gy" => Some(AGX_SR_GID_Y),
        "gid_z" | "gz" => Some(AGX_SR_GID_Z),
        "tid" | "tid_x" | "lid_x" | "local_id_x" => Some(AGX_SR_LID_X),
        "tid_y" | "lid_y" | "local_id_y" => Some(AGX_SR_LID_Y),
        "tid_z" | "lid_z" | "local_id_z" => Some(AGX_SR_LID_Z),
        "tgid" | "tgid_x" | "tg_id_x" => Some(AGX_SR_TG_ID_X),
        "tgid_y" | "tg_id_y" => Some(AGX_SR_TG_ID_Y),
        "tgid_z" | "tg_id_z" => Some(AGX_SR_TG_ID_Z),
        "lane_id" | "simd_lane_id" => Some(AGX_SR_LANE_ID),
        "simd_id" | "simdgroup_id" => Some(AGX_SR_SIMD_ID),
        "thread_in_tg" | "tidx" => Some(AGX_SR_THREAD_IN_TG),
        "tg_size_x" | "ntid_x" => Some(AGX_SR_TG_SIZE_X),
        "tg_size_y" | "ntid_y" => Some(AGX_SR_TG_SIZE_Y),
        "tg_size_z" | "ntid_z" => Some(AGX_SR_TG_SIZE_Z),
        "grid_size_x" => Some(AGX_SR_GRID_SIZE_X),
        "grid_size_y" => Some(AGX_SR_GRID_SIZE_Y),
        "grid_size_z" => Some(AGX_SR_GRID_SIZE_Z),
        _ => None,
    }
}

/// Returns `true` iff `sr` is one of the 18 supported G14X special registers.
pub(super) fn is_valid_agx_sr(sr: u8) -> bool {
    matches!(sr, 80..=97)
}

/// Canonical SMT2 symbol name for special register `sr`.
pub(super) fn sr_smt_name(sr: u8) -> String {
    format!("sym_sr_{sr}")
}

/// Map `GPU_TAG_F*` transcendental intrinsic tag to `AgxInsn::FCvt` mode.
pub(super) fn gpu_tag_to_fcvt_mode(op_tag: u16) -> Option<u8> {
    match op_tag {
        GPU_TAG_FRSQRT32 => Some(FCVT_FRSQRT32),
        GPU_TAG_FEXP32 => Some(FCVT_FEXP32),
        GPU_TAG_FLOG32 => Some(FCVT_FLOG32),
        GPU_TAG_FSIN32 => Some(FCVT_FSIN32),
        GPU_TAG_FCOS32 => Some(FCVT_FCOS32),
        GPU_TAG_FFLOOR32 => Some(FCVT_FFLOOR32),
        _ => None,
    }
}

/// Map `GPU_TAG_SIMD_*` collective intrinsic tag to `AgxInsn::SimdOp` opcode.
pub(super) fn gpu_tag_to_simd_op(op_tag: u16) -> Option<u8> {
    match op_tag {
        GPU_TAG_SIMD_SUM_U32 => Some(SIMD_OP_SUM_U32),
        GPU_TAG_SIMD_SUM_F32 => Some(SIMD_OP_SUM_F32),
        GPU_TAG_SIMD_MAX_F32 => Some(SIMD_OP_MAX_F32),
        GPU_TAG_SIMD_MIN_F32 => Some(SIMD_OP_MIN_F32),
        GPU_TAG_SIMD_BROADCAST => Some(SIMD_OP_BROADCAST),
        GPU_TAG_SIMD_SHUFFLE_XOR => Some(SIMD_OP_SHUFFLE_XOR),
        GPU_TAG_SIMD_SHUFFLE_DYN => Some(SIMD_OP_SHUFFLE_DYN),
        GPU_TAG_SIMD_PREFIX_SUM_U32 => Some(SIMD_OP_PREFIX_SUM_U32),
        GPU_TAG_SIMD_BALLOT => Some(SIMD_OP_BALLOT),
        _ => None,
    }
}

/// Map `GPU_TAG_ATOMIC_*` / `GPU_TAG_TG_ATOMIC_*` to `(atomic_op, is_tg)`.
pub(super) fn gpu_tag_to_atomic_op(op_tag: u16) -> Option<(u8, bool)> {
    match op_tag {
        GPU_TAG_ATOMIC_ADD_U32 => Some((ATOMIC_ADD_U32, false)),
        GPU_TAG_ATOMIC_SUB_U32 => Some((ATOMIC_SUB_U32, false)),
        GPU_TAG_ATOMIC_MAX_U32 => Some((ATOMIC_MAX_U32, false)),
        GPU_TAG_ATOMIC_MIN_U32 => Some((ATOMIC_MIN_U32, false)),
        GPU_TAG_ATOMIC_XCHG_U32 => Some((ATOMIC_XCHG_U32, false)),
        GPU_TAG_ATOMIC_ADD_F32 => Some((ATOMIC_ADD_F32, false)),
        GPU_TAG_TG_ATOMIC_ADD_U32 => Some((ATOMIC_ADD_U32, true)),
        GPU_TAG_TG_ATOMIC_MAX_U32 => Some((ATOMIC_MAX_U32, true)),
        GPU_TAG_TG_ATOMIC_MIN_U32 => Some((ATOMIC_MIN_U32, true)),
        GPU_TAG_TG_ATOMIC_ADD_F32 => Some((ATOMIC_ADD_F32, true)),
        _ => None,
    }
}

/// Distinct typed `BV32 -> BV32` SMT2 UF name for non-bitwise `FCvt` modes.
pub(super) fn fcvt_uf_name(mode: u8) -> Option<&'static str> {
    match mode {
        FCVT_I32_TO_F32 => Some("z_fcvt_i32_f32"),
        FCVT_U32_TO_F32 => Some("z_fcvt_u32_f32"),
        FCVT_F32_TO_I32 => Some("z_fcvt_f32_i32"),
        FCVT_FRSQRT32 => Some("uf_frsqrt32"),
        FCVT_FSQRT32 => Some("z_f32_sqrt"),
        FCVT_FEXP32 => Some("uf_fexp32"),
        FCVT_FLOG32 => Some("uf_flog32"),
        FCVT_FSIN32 => Some("uf_fsin32"),
        FCVT_FCOS32 => Some("uf_fcos32"),
        FCVT_FFLOOR32 => Some("uf_fcvt_floor32"),
        _ => None,
    }
}

/// Distinct typed `(active, val, aux) -> val` SMT2 UF name for all 8 `SimdOp`s.
pub(super) fn simd_op_uf_name(op: u8) -> Result<&'static str, String> {
    match op {
        SIMD_OP_SUM_U32 => Ok("uf_simd_sum_u32"),
        SIMD_OP_SUM_F32 => Ok("uf_simd_sum_f32"),
        SIMD_OP_MAX_F32 => Ok("uf_simd_max_f32"),
        SIMD_OP_MIN_F32 => Ok("uf_simd_min_f32"),
        SIMD_OP_BROADCAST => Ok("uf_simd_broadcast"),
        SIMD_OP_SHUFFLE_XOR => Ok("uf_simd_shuffle_xor"),
        SIMD_OP_PREFIX_SUM_U32 => Ok("uf_simd_prefix_sum_u32"),
        SIMD_OP_BALLOT => Ok("uf_simd_ballot"),
        other => Err(format!("unsupported SMT2 simd_op {other}")),
    }
}

/// Returns `true` iff `simd_op` takes a lane/mask immediate argument (`args[1]`).
pub(super) fn simd_op_has_aux(op: u8) -> bool {
    matches!(op, SIMD_OP_BROADCAST | SIMD_OP_SHUFFLE_XOR)
}

/// Returns `true` iff `func` uses any threadgroup/SIMD/atomic intrinsic requiring lockstep waves.
pub(super) fn func_needs_lockstep_gpu(func: &Function) -> bool {
    func.nodes.iter().any(|n| match n.op {
        Op::HostEffect { op_tag, .. } => matches!(
            op_tag,
            GPU_TAG_SIMD_SUM_U32
                | GPU_TAG_SIMD_SUM_F32
                | GPU_TAG_SIMD_MAX_F32
                | GPU_TAG_SIMD_MIN_F32
                | GPU_TAG_SIMD_BROADCAST
                | GPU_TAG_SIMD_SHUFFLE_XOR
                | GPU_TAG_SIMD_SHUFFLE_DYN
                | GPU_TAG_SIMD_PREFIX_SUM_U32
                | GPU_TAG_SIMD_BALLOT
                | GPU_TAG_TG_BARRIER
                | GPU_TAG_TG_LOAD_U32
                | GPU_TAG_TG_LOAD_F32
                | GPU_TAG_TG_STORE_U32
                | GPU_TAG_TG_STORE_F32
                | GPU_TAG_ATOMIC_ADD_U32
                | GPU_TAG_ATOMIC_SUB_U32
                | GPU_TAG_ATOMIC_MAX_U32
                | GPU_TAG_ATOMIC_MIN_U32
                | GPU_TAG_ATOMIC_XCHG_U32
                | GPU_TAG_ATOMIC_ADD_F32
                | GPU_TAG_TG_ATOMIC_ADD_U32
                | GPU_TAG_TG_ATOMIC_MAX_U32
                | GPU_TAG_TG_ATOMIC_MIN_U32
                | GPU_TAG_TG_ATOMIC_ADD_F32
        ),
        _ => false,
    })
}

/// Returns `true` iff `func` declares any non-`gid_x`/`gid_y` GPU special register parameter.
pub(super) fn func_uses_extended_sr(func: &Function) -> bool {
    func.params.iter().any(|p| match gpu_sr_for_param_name(&p.name) {
        Some(AGX_SR_GID_X | AGX_SR_GID_Y) | None => false,
        Some(_) => true,
    })
}

/// Returns `true` iff `func` declares any Z-axis special register (`gid_z`, `lid_z`, `tg_id_z`).
pub(super) fn func_uses_sr_y(func: &Function) -> bool {
    func.params.iter().any(|p| {
        matches!(
            gpu_sr_for_param_name(&p.name),
            Some(AGX_SR_GID_Y | AGX_SR_LID_Y | AGX_SR_TG_ID_Y | AGX_SR_TG_SIZE_Y | AGX_SR_GRID_SIZE_Y)
        )
    })
}

/// Bit-exact `FCvt` reference evaluator delegating to `isa::eval_agx_fcvt_mode`.
pub(super) fn eval_ref_fcvt(mode: u8, v: u32) -> Result<u32, String> {
    eval_agx_fcvt_mode(v, mode)
}

/// Bit-exact `FLdexp32` reference evaluator delegating to `isa::ldexp_f32_exact`.
pub(super) fn eval_ref_fldexp32(x_bits: u32, exp_bits: u32) -> u32 {
    ldexp_f32_exact(f32::from_bits(x_bits), exp_bits as i32).to_bits()
}

/// Bit-exact 32-lane dynamic `simd_shuffle(val, lane)` evaluator.
pub(super) fn eval_ref_simd_shuffle_dyn(
    exec_mask: u32,
    src_vals: &[u32; AGX_SIMD_LANES],
    lane_vals: &[u32; AGX_SIMD_LANES],
) -> [Option<u32>; AGX_SIMD_LANES] {
    let snap = *src_vals;
    let mut out = [None; AGX_SIMD_LANES];
    for (l, slot) in out.iter_mut().enumerate() {
        if ((exec_mask >> l) & 1) == 1 {
            let src = (lane_vals[l] & 31) as usize;
            *slot = Some(snap[src]);
        }
    }
    out
}

/// Bit-exact 32-lane `SimdOp` reference evaluator matching `AgxDevice::step_simdgroup`.
/// Returns `Some(val)` for active lanes and `None` for inactive lanes.
pub(super) fn eval_ref_simd_op(
    op: u8,
    exec_mask: u32,
    src_vals: &[u32; AGX_SIMD_LANES],
    lane_or_mask: u8,
) -> Result<[Option<u32>; AGX_SIMD_LANES], String> {
    let mut out = [None; AGX_SIMD_LANES];
    match op {
        SIMD_OP_SUM_U32 => {
            let mut acc = 0u32;
            for (l, &sv) in src_vals.iter().enumerate() {
                if ((exec_mask >> l) & 1) == 1 {
                    acc = acc.wrapping_add(sv);
                }
            }
            for (l, slot) in out.iter_mut().enumerate() {
                if ((exec_mask >> l) & 1) == 1 {
                    *slot = Some(acc);
                }
            }
        }
        SIMD_OP_SUM_F32 => {
            let mut acc = 0.0f32;
            for (l, &sv) in src_vals.iter().enumerate() {
                if ((exec_mask >> l) & 1) == 1 {
                    acc += f32::from_bits(sv);
                }
            }
            let bits = acc.to_bits();
            for (l, slot) in out.iter_mut().enumerate() {
                if ((exec_mask >> l) & 1) == 1 {
                    *slot = Some(bits);
                }
            }
        }
        SIMD_OP_MAX_F32 => {
            let mut acc = f32::NEG_INFINITY;
            for (l, &sv) in src_vals.iter().enumerate() {
                if ((exec_mask >> l) & 1) == 1 {
                    let v = f32::from_bits(sv);
                    if v > acc {
                        acc = v;
                    }
                }
            }
            let bits = acc.to_bits();
            for (l, slot) in out.iter_mut().enumerate() {
                if ((exec_mask >> l) & 1) == 1 {
                    *slot = Some(bits);
                }
            }
        }
        SIMD_OP_MIN_F32 => {
            let mut acc = f32::INFINITY;
            for (l, &sv) in src_vals.iter().enumerate() {
                if ((exec_mask >> l) & 1) == 1 {
                    let v = f32::from_bits(sv);
                    if v < acc {
                        acc = v;
                    }
                }
            }
            let bits = acc.to_bits();
            for (l, slot) in out.iter_mut().enumerate() {
                if ((exec_mask >> l) & 1) == 1 {
                    *slot = Some(bits);
                }
            }
        }
        SIMD_OP_BROADCAST => {
            let v = src_vals[usize::from(lane_or_mask & 31)];
            for (l, slot) in out.iter_mut().enumerate() {
                if ((exec_mask >> l) & 1) == 1 {
                    *slot = Some(v);
                }
            }
        }
        SIMD_OP_SHUFFLE_XOR => {
            let mask = usize::from(lane_or_mask & 31);
            for (l, slot) in out.iter_mut().enumerate() {
                if ((exec_mask >> l) & 1) == 1 {
                    *slot = Some(src_vals[l ^ mask]);
                }
            }
        }
        SIMD_OP_PREFIX_SUM_U32 => {
            let mut acc = 0u32;
            for (l, slot) in out.iter_mut().enumerate() {
                if ((exec_mask >> l) & 1) == 1 {
                    *slot = Some(acc);
                    acc = acc.wrapping_add(src_vals[l]);
                }
            }
        }
        SIMD_OP_BALLOT => {
            let mut mask = 0u32;
            for (l, &sv) in src_vals.iter().enumerate() {
                if ((exec_mask >> l) & 1) == 1 && sv != 0 {
                    mask |= 1u32 << l;
                }
            }
            for (l, slot) in out.iter_mut().enumerate() {
                if ((exec_mask >> l) & 1) == 1 {
                    *slot = Some(mask);
                }
            }
        }
        other => return Err(format!("unsupported AGX ref simd_op {other}")),
    }
    Ok(out)
}

/// Bit-exact atomic RMW reference evaluator delegating directly to `device_mem::atomic_rmw_u32`.
pub(super) fn eval_ref_atomic_rmw(mem: &mut [u8], idx: usize, val: u32, op: u8) -> Result<u32, String> {
    atomic_rmw_u32(mem, idx, val, op)
}

/// Convert a symbolic SMT2 Bool active guard into a BV32 flag (`#x00000001` or `#x00000000`).
pub(super) fn active_bool_to_bv32(smt: &mut SmtBuilder, active: &str) -> String {
    match active {
        "true" => "#x00000001".to_owned(),
        "false" => "#x00000000".to_owned(),
        _ => smt.fresh_bv(&format!("(ite {active} #x00000001 #x00000000)")),
    }
}

/// Emit deterministic 2-arg `uf_simd_shuffle_dyn(val, bvand(lane, 31))` (`uses_gpu_uf = true`).
pub(super) fn smt_simd_shuffle_dyn(smt: &mut SmtBuilder, val: &str, lane_bv: &str) -> String {
    let masked = smt.fresh_bv(&format!("(bvand {lane_bv} #x0000001f)"));
    smt.uf_call_gpu("uf_simd_shuffle_dyn", &[val, &masked])
}

/// Emit a deterministic uninterpreted `SimdOp` call `uf_simd_*(active_bv, val, aux, sym_lane_id)`.
/// Float SIMD reductions (`SUM_F32`, `MAX_F32`, `MIN_F32`) set `uses_float_uf`;
/// integer/shuffle/ballot/broadcast SIMD ops set `uses_gpu_uf`.
pub(super) fn smt_simd_op(
    smt: &mut SmtBuilder,
    active: &str,
    val: &str,
    aux: &str,
    op: u8,
) -> Result<String, String> {
    let name = simd_op_uf_name(op)?;
    let abv = active_bool_to_bv32(smt, active);
    let lane_sym = sr_smt_name(AGX_SR_LANE_ID);
    let is_fp = matches!(op, SIMD_OP_SUM_F32 | SIMD_OP_MAX_F32 | SIMD_OP_MIN_F32);
    if is_fp {
        Ok(smt.uf_call(name, &[&abv, val, aux, &lane_sym]))
    } else {
        Ok(smt.uf_call_gpu(name, &[&abv, val, aux, &lane_sym]))
    }
}

/// Emit an exact read-modify-write atomic transition on array `arr`, gated by `active`.
/// Pure integer atomics stay in `QF_ABV`; `ATOMIC_ADD_F32` calls `z_f32_add` (`QF_AUFBV`).
/// Returns `(old_val_bv, next_arr)`.
pub(super) fn smt_atomic_rmw(
    smt: &mut SmtBuilder,
    arr: &str,
    idx: &str,
    val: &str,
    active: &str,
    op: u8,
) -> Result<(String, String), String> {
    let old_val = smt.load_fmt(arr, idx, AGX_FMT_U32)?;
    let new_val = match op {
        ATOMIC_ADD_U32 => smt.fresh_bv(&format!("(bvadd {old_val} {val})")),
        ATOMIC_SUB_U32 => smt.fresh_bv(&format!("(bvsub {old_val} {val})")),
        ATOMIC_MAX_U32 => {
            let gt = smt.fresh_bool(&format!("(bvugt {old_val} {val})"));
            smt.ite_bv(&gt, &old_val, val)
        }
        ATOMIC_MIN_U32 => {
            let lt = smt.fresh_bool(&format!("(bvult {old_val} {val})"));
            smt.ite_bv(&lt, &old_val, val)
        }
        ATOMIC_XCHG_U32 => val.to_owned(),
        ATOMIC_ADD_F32 => smt.uf_call("z_f32_add", &[&old_val, val]),
        other => return Err(format!("unsupported SMT2 atomic op {other}")),
    };
    let stored = smt.store_fmt(arr, idx, &new_val, AGX_FMT_U32)?;
    let merged = smt.ite_arr(active, &stored, arr);
    Ok((old_val, merged))
}

/// Extract a constant `u32` from an RVSDG node (for `buf_id` in device atomics or SIMD lane/mask).
pub(super) fn extract_const_u32(func: &Function, nid: NodeId) -> Result<u32, String> {
    match func.nodes.get(nid as usize).map(|n| &n.op) {
        Some(Op::ConstInt(v)) => Ok(*v as u32),
        other => Err(format!("expected ConstInt for GPU intrinsic arg node {nid}, got {other:?}")),
    }
}

/// Thread/lane special-register values matching `AgxDevice` dispatch geometry.
pub(super) struct SrContext {
    pub(super) gid: [u32; 3],
    pub(super) lid: [u32; 3],
    pub(super) tg_id: [u32; 3],
    pub(super) tg_size: [u32; 3],
    pub(super) grid_size: [u32; 3],
    pub(super) flat_tid: u32,
    pub(super) lane_id: u32,
    pub(super) simd_id: u32,
}

/// Shared mutable symbolic state for GPU `HostEffect` lowering in `RvsdgSymExec`.
pub(super) struct GpuSmtState<'a> {
    pub(super) smt: &'a mut SmtBuilder,
    pub(super) active: &'a str,
    pub(super) mem: &'a mut std::collections::BTreeMap<u8, String>,
    pub(super) tg_mem: &'a mut String,
    pub(super) barrier_epoch: &'a mut u32,
    pub(super) barrier_divergent: &'a mut String,
}

/// Symbolically execute one `Op::HostEffect { op_tag, args, .. }` in `RvsdgSymExec`.
/// Returns `Some(result_bv)` when the intrinsic produces a value, or `None` for side-effect-only.
pub(super) fn emit_gpu_host_effect_smt<F>(
    func: &Function,
    st: &mut GpuSmtState<'_>,
    op_tag: u16,
    args: &[NodeId],
    mut bv_of: F,
) -> Result<Option<String>, String>
where
    F: FnMut(NodeId) -> Result<String, String>,
{
    if let Some(mode) = gpu_tag_to_fcvt_mode(op_tag) {
        if args.len() != 1 {
            return Err(format!("GPU transcendental 0x{op_tag:04x} expects 1 arg, got {}", args.len()));
        }
        let va = bv_of(args[0])?;
        return Ok(Some(st.smt.fcvt_bv(&va, mode)?));
    }
    if op_tag == GPU_TAG_FLDEXP32 {
        if args.len() != 2 {
            return Err(format!("GPU fldexp32 expects 2 args, got {}", args.len()));
        }
        let vx = bv_of(args[0])?;
        let ve = bv_of(args[1])?;
        return Ok(Some(st.smt.uf_call("uf_fldexp32", &[&vx, &ve])));
    }
    if op_tag == GPU_TAG_SIMD_SHUFFLE_DYN {
        if args.len() != 2 {
            return Err(format!("GPU simd_shuffle expects 2 args, got {}", args.len()));
        }
        let val = bv_of(args[0])?;
        let lane = bv_of(args[1])?;
        return Ok(Some(smt_simd_shuffle_dyn(st.smt, &val, &lane)));
    }
    if let Some(sop) = gpu_tag_to_simd_op(op_tag) {
        let need_aux = simd_op_has_aux(sop);
        let expected = if need_aux { 2 } else { 1 };
        if args.len() != expected {
            return Err(format!(
                "GPU simd op 0x{op_tag:04x} expects {expected} arg(s), got {}",
                args.len()
            ));
        }
        let val = bv_of(args[0])?;
        let aux = if need_aux {
            let imm = extract_const_u32(func, args[1])?;
            format!("#x{imm:08x}")
        } else {
            "#x00000000".to_owned()
        };
        return Ok(Some(smt_simd_op(st.smt, st.active, &val, &aux, sop)?));
    }
    match op_tag {
        GPU_TAG_TG_BARRIER => {
            if !args.is_empty() {
                return Err(format!("tg_barrier expects 0 args, got {}", args.len()));
            }
            let not_act = st.smt.not_bool(st.active);
            *st.barrier_divergent = st.smt.or_bool(st.barrier_divergent, &not_act);
            *st.barrier_epoch = st.barrier_epoch.wrapping_add(1);
            *st.tg_mem = st.smt.tg_barrier_arr(st.tg_mem, *st.barrier_epoch);
            return Ok(None);
        }
        GPU_TAG_TG_LOAD_U32 | GPU_TAG_TG_LOAD_F32 => {
            if args.len() != 1 {
                return Err(format!("tg_load 0x{op_tag:04x} expects 1 arg, got {}", args.len()));
            }
            let fmt = if op_tag == GPU_TAG_TG_LOAD_F32 { AGX_FMT_F32 } else { AGX_FMT_U32 };
            let idx = bv_of(args[0])?;
            return Ok(Some(st.smt.load_fmt(st.tg_mem, &idx, fmt)?));
        }
        GPU_TAG_TG_STORE_U32 | GPU_TAG_TG_STORE_F32 => {
            if args.len() != 2 {
                return Err(format!("tg_store 0x{op_tag:04x} expects 2 args, got {}", args.len()));
            }
            let fmt = if op_tag == GPU_TAG_TG_STORE_F32 { AGX_FMT_F32 } else { AGX_FMT_U32 };
            let idx = bv_of(args[0])?;
            let val = bv_of(args[1])?;
            let updated = st.smt.store_fmt(st.tg_mem, &idx, &val, fmt)?;
            *st.tg_mem = st.smt.ite_arr(st.active, &updated, st.tg_mem);
            return Ok(None);
        }
        _ => {}
    }
    if let Some((aop, is_tg)) = gpu_tag_to_atomic_op(op_tag) {
        if is_tg {
            if args.len() != 2 {
                return Err(format!("tg_atomic 0x{op_tag:04x} expects 2 args, got {}", args.len()));
            }
            let idx = bv_of(args[0])?;
            let val = bv_of(args[1])?;
            let (old_v, next_arr) = smt_atomic_rmw(st.smt, st.tg_mem, &idx, &val, st.active, aop)?;
            *st.tg_mem = next_arr;
            return Ok(Some(old_v));
        }
        if args.len() != 3 {
            return Err(format!("atomic 0x{op_tag:04x} expects 3 args, got {}", args.len()));
        }
        let bid_u32 = extract_const_u32(func, args[0])?;
        let buf_id = u8::try_from(bid_u32)
            .map_err(|_| format!("atomic buf_id {bid_u32} exceeds u8"))?;
        let idx = bv_of(args[1])?;
        let val = bv_of(args[2])?;
        let old_arr = st
            .mem
            .get(&buf_id)
            .cloned()
            .ok_or_else(|| format!("RVSDG SMT2 atomic on unbound buffer {buf_id}"))?;
        let (old_v, next_arr) = smt_atomic_rmw(st.smt, &old_arr, &idx, &val, st.active, aop)?;
        st.mem.insert(buf_id, next_arr);
        return Ok(Some(old_v));
    }
    Err(format!("unsupported RVSDG GPU HostEffect tag 0x{op_tag:04x} in Z3 TV"))
}

/// Read the concrete value of special register `sr` for a thread/lane matching `AgxDevice`.
pub(super) fn read_sr_value(sr: u8, ctx: &SrContext) -> Option<u32> {
    match sr {
        AGX_SR_GID_X => Some(ctx.gid[0]),
        AGX_SR_GID_Y => Some(ctx.gid[1]),
        AGX_SR_GID_Z => Some(ctx.gid[2]),
        AGX_SR_LID_X => Some(ctx.lid[0]),
        AGX_SR_LID_Y => Some(ctx.lid[1]),
        AGX_SR_LID_Z => Some(ctx.lid[2]),
        AGX_SR_TG_ID_X => Some(ctx.tg_id[0]),
        AGX_SR_TG_ID_Y => Some(ctx.tg_id[1]),
        AGX_SR_TG_ID_Z => Some(ctx.tg_id[2]),
        AGX_SR_TG_SIZE_X => Some(ctx.tg_size[0]),
        AGX_SR_TG_SIZE_Y => Some(ctx.tg_size[1]),
        AGX_SR_TG_SIZE_Z => Some(ctx.tg_size[2]),
        AGX_SR_GRID_SIZE_X => Some(ctx.grid_size[0]),
        AGX_SR_GRID_SIZE_Y => Some(ctx.grid_size[1]),
        AGX_SR_GRID_SIZE_Z => Some(ctx.grid_size[2]),
        AGX_SR_THREAD_IN_TG => Some(ctx.flat_tid),
        AGX_SR_LANE_ID => Some(ctx.lane_id),
        AGX_SR_SIMD_ID => Some(ctx.simd_id),
        _ => None,
    }
}
