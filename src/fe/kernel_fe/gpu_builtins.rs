//! Shared Apple G14X GPU intrinsic SSOT table and RVSDG lowering for strict and
//! permissive Rattle frontends.

use crate::fe::FrontendError;
use crate::ir::host_effect::{
    GPU_TAG_ATOMIC_ADD_F32, GPU_TAG_ATOMIC_ADD_U32, GPU_TAG_ATOMIC_MAX_U32,
    GPU_TAG_ATOMIC_MIN_U32, GPU_TAG_ATOMIC_SUB_U32, GPU_TAG_ATOMIC_XCHG_U32, GPU_TAG_FCOS32,
    GPU_TAG_FEXP32, GPU_TAG_FFLOOR32, GPU_TAG_FLDEXP32, GPU_TAG_FLOG32, GPU_TAG_FRSQRT32,
    GPU_TAG_FSIN32, GPU_TAG_SIMD_BALLOT, GPU_TAG_SIMD_BROADCAST, GPU_TAG_SIMD_MAX_F32,
    GPU_TAG_SIMD_MIN_F32, GPU_TAG_SIMD_PREFIX_SUM_U32, GPU_TAG_SIMD_SHUFFLE_DYN,
    GPU_TAG_SIMD_SHUFFLE_XOR, GPU_TAG_SIMD_SUM_F32,
    GPU_TAG_SIMD_SUM_U32, GPU_TAG_TG_ATOMIC_ADD_F32, GPU_TAG_TG_ATOMIC_ADD_U32,
    GPU_TAG_TG_ATOMIC_MAX_U32, GPU_TAG_TG_ATOMIC_MIN_U32, GPU_TAG_TG_BARRIER,
    GPU_TAG_TG_LOAD_F32, GPU_TAG_TG_LOAD_U32, GPU_TAG_TG_STORE_F32, GPU_TAG_TG_STORE_U32,
};
use crate::ir::{BufAccess, ElemTy, Function, NodeId, ObligationKind, Op, RegionId};

use super::shared::{ExprVal, coerce_node, const_int_through_cast};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GpuIntrinsicKind {
    /// Native `Op::FSqrt` (`F32` free fn / preserves receiver float type as method).
    NativeSqrt,
    /// Native `Op::Abs` (`F32` free fn / preserves receiver float type as method).
    NativeAbs,
    /// Native `Op::Fma` (`F32` free fn / preserves receiver float type as method).
    NativeFma,
    /// Native `Op::Min` (`F32` free fn).
    NativeFmin,
    /// Native `Op::Max` (`F32` free fn).
    NativeFmax,
    /// Unary `f32 -> f32` `Op::HostEffect` (`0xA601..=0xA606`).
    UnaryF32Tag,
    /// Binary `(x: f32, exp: i32) -> f32` `Op::HostEffect` (`0xA607`).
    BinaryF32I32Tag,
    /// Unary `u32 -> u32` or `f32 -> f32` SIMD warp primitive.
    SimdUnary { val_ty: ElemTy },
    /// Binary `(val: T, imm_0_32: ConstInt) -> T` SIMD warp shuffle/broadcast.
    SimdImmLane,
    /// Binary `(val: U32|I32|F32, lane: u32) -> T` dynamic SIMD warp shuffle.
    SimdDynLane,
    /// Zero-arg threadgroup barrier (`ty = MemToken`, advances `*mem`).
    TgBarrier,
    /// Unary `(idx: u32) -> val_ty` threadgroup SRAM load.
    TgLoad { val_ty: ElemTy },
    /// Binary `(idx: u32, val: val_ty) -> MemToken` threadgroup SRAM store (advances `*mem`).
    TgStore { val_ty: ElemTy },
    /// Ternary `(buf: &mut [T], idx: u32, val: val_ty) -> val_ty` device buffer atomic.
    DevAtomic { val_ty: ElemTy },
    /// Binary `(idx: u32, val: val_ty) -> val_ty` threadgroup SRAM atomic.
    TgAtomic { val_ty: ElemTy },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GpuIntrinsicSpec {
    pub(super) kind: GpuIntrinsicKind,
    pub(super) op_tag: u16,
    pub(super) free_arity: usize,
    pub(super) method_arity: Option<usize>,
}

const fn spec(
    kind: GpuIntrinsicKind,
    op_tag: u16,
    free_arity: usize,
    method_arity: Option<usize>,
) -> GpuIntrinsicSpec {
    GpuIntrinsicSpec {
        kind,
        op_tag,
        free_arity,
        method_arity,
    }
}

/// SSOT lookup table mapping every canonical Apple G14X GPU intrinsic name to its spec.
pub(super) fn lookup_gpu_intrinsic(name: &str) -> Option<GpuIntrinsicSpec> {
    use GpuIntrinsicKind as K;
    Some(match name {
        "sqrt" => spec(K::NativeSqrt, 0, 1, Some(0)),
        "fabs" => spec(K::NativeAbs, 0, 1, None),
        "abs" => spec(K::NativeAbs, 0, usize::MAX, Some(0)),
        "fma" => spec(K::NativeFma, 0, 3, None),
        "mul_add" => spec(K::NativeFma, 0, usize::MAX, Some(2)),
        "fmin" => spec(K::NativeFmin, 0, 2, None),
        "fmax" => spec(K::NativeFmax, 0, 2, None),
        "rsqrt" => spec(K::UnaryF32Tag, GPU_TAG_FRSQRT32, 1, Some(0)),
        "exp" => spec(K::UnaryF32Tag, GPU_TAG_FEXP32, 1, Some(0)),
        "log" => spec(K::UnaryF32Tag, GPU_TAG_FLOG32, 1, None),
        "ln" => spec(K::UnaryF32Tag, GPU_TAG_FLOG32, 1, Some(0)),
        "sin" => spec(K::UnaryF32Tag, GPU_TAG_FSIN32, 1, Some(0)),
        "cos" => spec(K::UnaryF32Tag, GPU_TAG_FCOS32, 1, Some(0)),
        "floor_f32" => spec(K::UnaryF32Tag, GPU_TAG_FFLOOR32, 1, None),
        "floor" => spec(K::UnaryF32Tag, GPU_TAG_FFLOOR32, 1, Some(0)),
        "ldexp_f32" => spec(K::BinaryF32I32Tag, GPU_TAG_FLDEXP32, 2, None),
        "simd_sum_u32" => spec(K::SimdUnary { val_ty: ElemTy::U32 }, GPU_TAG_SIMD_SUM_U32, 1, None),
        "simd_sum_f32" => spec(K::SimdUnary { val_ty: ElemTy::F32 }, GPU_TAG_SIMD_SUM_F32, 1, None),
        "simd_max_f32" => spec(K::SimdUnary { val_ty: ElemTy::F32 }, GPU_TAG_SIMD_MAX_F32, 1, None),
        "simd_min_f32" => spec(K::SimdUnary { val_ty: ElemTy::F32 }, GPU_TAG_SIMD_MIN_F32, 1, None),
        "simd_prefix_sum_u32" => {
            spec(K::SimdUnary { val_ty: ElemTy::U32 }, GPU_TAG_SIMD_PREFIX_SUM_U32, 1, None)
        }
        "simd_ballot" => spec(K::SimdUnary { val_ty: ElemTy::U32 }, GPU_TAG_SIMD_BALLOT, 1, None),
        "simd_broadcast" => spec(K::SimdImmLane, GPU_TAG_SIMD_BROADCAST, 2, None),
        "simd_shuffle" => spec(K::SimdDynLane, GPU_TAG_SIMD_SHUFFLE_DYN, 2, None),
        "simd_shuffle_xor" => spec(K::SimdImmLane, GPU_TAG_SIMD_SHUFFLE_XOR, 2, None),
        "tg_barrier" | "threadgroup_barrier" => spec(K::TgBarrier, GPU_TAG_TG_BARRIER, 0, None),
        "tg_load_u32" => spec(K::TgLoad { val_ty: ElemTy::U32 }, GPU_TAG_TG_LOAD_U32, 1, None),
        "tg_load_f32" => spec(K::TgLoad { val_ty: ElemTy::F32 }, GPU_TAG_TG_LOAD_F32, 1, None),
        "tg_store_u32" => spec(K::TgStore { val_ty: ElemTy::U32 }, GPU_TAG_TG_STORE_U32, 2, None),
        "tg_store_f32" => spec(K::TgStore { val_ty: ElemTy::F32 }, GPU_TAG_TG_STORE_F32, 2, None),
        "atomic_add_u32" => {
            spec(K::DevAtomic { val_ty: ElemTy::U32 }, GPU_TAG_ATOMIC_ADD_U32, 3, None)
        }
        "atomic_sub_u32" => {
            spec(K::DevAtomic { val_ty: ElemTy::U32 }, GPU_TAG_ATOMIC_SUB_U32, 3, None)
        }
        "atomic_max_u32" => {
            spec(K::DevAtomic { val_ty: ElemTy::U32 }, GPU_TAG_ATOMIC_MAX_U32, 3, None)
        }
        "atomic_min_u32" => {
            spec(K::DevAtomic { val_ty: ElemTy::U32 }, GPU_TAG_ATOMIC_MIN_U32, 3, None)
        }
        "atomic_xchg_u32" => {
            spec(K::DevAtomic { val_ty: ElemTy::U32 }, GPU_TAG_ATOMIC_XCHG_U32, 3, None)
        }
        "atomic_add_f32" => {
            spec(K::DevAtomic { val_ty: ElemTy::F32 }, GPU_TAG_ATOMIC_ADD_F32, 3, None)
        }
        "tg_atomic_add_u32" => {
            spec(K::TgAtomic { val_ty: ElemTy::U32 }, GPU_TAG_TG_ATOMIC_ADD_U32, 2, None)
        }
        "tg_atomic_max_u32" => {
            spec(K::TgAtomic { val_ty: ElemTy::U32 }, GPU_TAG_TG_ATOMIC_MAX_U32, 2, None)
        }
        "tg_atomic_min_u32" => {
            spec(K::TgAtomic { val_ty: ElemTy::U32 }, GPU_TAG_TG_ATOMIC_MIN_U32, 2, None)
        }
        "tg_atomic_add_f32" => {
            spec(K::TgAtomic { val_ty: ElemTy::F32 }, GPU_TAG_TG_ATOMIC_ADD_F32, 2, None)
        }
        _ => return None,
    })
}

fn check_arity(name: &str, args: &[NodeId], expected: usize) -> Result<(), FrontendError> {
    if args.len() != expected {
        return Err(FrontendError::new(format!(
            "`{name}` expects {expected} arg(s), got {}",
            args.len()
        )));
    }
    Ok(())
}

fn advance_mem_barrier(func: &mut Function, reg: RegionId, mem: &mut NodeId) {
    // Advance the linear `MemToken` chain using a trivially-discharged `SafetyAssert`
    // because frozen `validate_node_op` requires `HostEffect.mem` to have `ElemTy::MemToken`
    // (a scalar `U32`/`F32` atomic result cannot be stored in `*mem`), while `AliasZoneMap`
    // and `tcb::check_rewrites::alias_slice` treat `SafetyAssert` as a non-commuting barrier
    // and `grid_lower` / `parity` / `smt_rvsdg` lower it to zero extra instructions.
    let c_true = func.push_node(reg, ElemTy::Bool, Op::ConstInt(1));
    let tok = func.push_node(
        reg,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem: *mem,
            cond: c_true,
            kind: ObligationKind::ExplicitAssert,
        },
    );
    *mem = tok;
}

fn emit_gpu_effect(
    func: &mut Function,
    reg: RegionId,
    mem: &mut NodeId,
    op_tag: u16,
    args: Vec<NodeId>,
    ty: ElemTy,
    updates_mem: bool,
) -> NodeId {
    let nid = func.push_node(
        reg,
        ty,
        Op::HostEffect {
            mem: *mem,
            op_tag,
            args,
        },
    );
    if updates_mem {
        *mem = nid;
    }
    nid
}

fn resolve_mut_buf_id(func: &Function, name: &str, node: NodeId) -> Result<u8, FrontendError> {
    let Op::BufPtr(buf_id) = func.nodes[node].op else {
        return Err(FrontendError::new(format!(
            "`{name}` first argument must be a buffer parameter"
        )));
    };
    let decl = func
        .bufs
        .get(usize::from(buf_id))
        .ok_or_else(|| FrontendError::new(format!("`{name}` unknown buffer id {buf_id}")))?;
    if decl.access != BufAccess::MutNoAlias {
        return Err(FrontendError::new(format!(
            "`{name}` requires a mutable buffer (`&mut [T]`), got {:?}",
            decl.access
        )));
    }
    if buf_id > 127 {
        return Err(FrontendError::new(format!(
            "`{name}` buf_id {buf_id} out of AGX range 0..=127"
        )));
    }
    Ok(buf_id)
}

fn resolve_simd_imm(func: &Function, name: &str, node: NodeId) -> Result<i64, FrontendError> {
    let imm = const_int_through_cast(func, node).ok_or_else(|| {
        FrontendError::new(format!(
            "`{name}` lane/mask argument must be a constant integer in 0..32"
        ))
    })?;
    if !(0..32).contains(&imm) {
        return Err(FrontendError::new(format!(
            "`{name}` lane/mask {imm} out of AGX range 0..32"
        )));
    }
    Ok(imm)
}

fn emit_spec(
    func: &mut Function,
    reg: RegionId,
    mem: &mut NodeId,
    name: &str,
    spec: GpuIntrinsicSpec,
    args: &[NodeId],
    native_ty: ElemTy,
) -> Result<ExprVal, FrontendError> {
    use GpuIntrinsicKind as K;
    Ok(match spec.kind {
        K::NativeSqrt => {
            let x = coerce_node(func, reg, args[0], native_ty);
            ExprVal::Scalar(func.push_node(reg, native_ty, Op::FSqrt(x)), native_ty)
        }
        K::NativeAbs => {
            let x = coerce_node(func, reg, args[0], native_ty);
            ExprVal::Scalar(func.push_node(reg, native_ty, Op::Abs(x)), native_ty)
        }
        K::NativeFma => {
            let a = coerce_node(func, reg, args[0], native_ty);
            let b = coerce_node(func, reg, args[1], native_ty);
            let c = coerce_node(func, reg, args[2], native_ty);
            ExprVal::Scalar(
                func.push_node(reg, native_ty, Op::Fma(a, b, c)),
                native_ty,
            )
        }
        K::NativeFmin => {
            let a = coerce_node(func, reg, args[0], ElemTy::F32);
            let b = coerce_node(func, reg, args[1], ElemTy::F32);
            ExprVal::Scalar(
                func.push_node(reg, ElemTy::F32, Op::Min(a, b)),
                ElemTy::F32,
            )
        }
        K::NativeFmax => {
            let a = coerce_node(func, reg, args[0], ElemTy::F32);
            let b = coerce_node(func, reg, args[1], ElemTy::F32);
            ExprVal::Scalar(
                func.push_node(reg, ElemTy::F32, Op::Max(a, b)),
                ElemTy::F32,
            )
        }
        K::UnaryF32Tag => {
            let x32 = coerce_node(func, reg, args[0], ElemTy::F32);
            let nid = emit_gpu_effect(func, reg, mem, spec.op_tag, vec![x32], ElemTy::F32, false);
            ExprVal::Scalar(nid, ElemTy::F32)
        }
        K::BinaryF32I32Tag => {
            let x32 = coerce_node(func, reg, args[0], ElemTy::F32);
            let exp32 = coerce_node(func, reg, args[1], ElemTy::I32);
            let nid = emit_gpu_effect(
                func,
                reg,
                mem,
                spec.op_tag,
                vec![x32, exp32],
                ElemTy::F32,
                false,
            );
            ExprVal::Scalar(nid, ElemTy::F32)
        }
        K::SimdUnary { val_ty } => {
            let v = coerce_node(func, reg, args[0], val_ty);
            let nid = emit_gpu_effect(func, reg, mem, spec.op_tag, vec![v], val_ty, false);
            ExprVal::Scalar(nid, val_ty)
        }
        K::SimdImmLane => {
            let imm = resolve_simd_imm(func, name, args[1])?;
            let v = args[0];
            let v_ty = func.nodes[v].ty;
            // Direct `Op::ConstInt` (never wrapped in `Op::Cast`) matches `grid_lower_gpu`.
            let lane_node = func.push_node(reg, ElemTy::U32, Op::ConstInt(imm));
            let nid = emit_gpu_effect(
                func,
                reg,
                mem,
                spec.op_tag,
                vec![v, lane_node],
                v_ty,
                false,
            );
            ExprVal::Scalar(nid, v_ty)
        }
        K::SimdDynLane => {
            let v = args[0];
            let v_ty = func.nodes[v].ty;
            if !matches!(v_ty, ElemTy::U32 | ElemTy::I32 | ElemTy::F32) {
                return Err(FrontendError::new(format!(
                    "`{name}` value must be u32, i32, or f32, got {v_ty:?}"
                )));
            }
            let lane_u32 = coerce_node(func, reg, args[1], ElemTy::U32);
            let nid = emit_gpu_effect(
                func,
                reg,
                mem,
                spec.op_tag,
                vec![v, lane_u32],
                v_ty,
                false,
            );
            ExprVal::Scalar(nid, v_ty)
        }
        K::TgBarrier => {
            let _ = emit_gpu_effect(
                func,
                reg,
                mem,
                spec.op_tag,
                Vec::new(),
                ElemTy::MemToken,
                true,
            );
            ExprVal::Unit
        }
        K::TgLoad { val_ty } => {
            let idx = coerce_node(func, reg, args[0], ElemTy::U32);
            let nid = emit_gpu_effect(func, reg, mem, spec.op_tag, vec![idx], val_ty, false);
            ExprVal::Scalar(nid, val_ty)
        }
        K::TgStore { val_ty } => {
            let idx = coerce_node(func, reg, args[0], ElemTy::U32);
            let v = coerce_node(func, reg, args[1], val_ty);
            let _ = emit_gpu_effect(
                func,
                reg,
                mem,
                spec.op_tag,
                vec![idx, v],
                ElemTy::MemToken,
                true,
            );
            ExprVal::Unit
        }
        K::DevAtomic { val_ty } => {
            let buf_id = resolve_mut_buf_id(func, name, args[0])?;
            // Direct `Op::ConstInt(buf_id)` matches `grid_lower_gpu`.
            let bid = func.push_node(reg, ElemTy::U32, Op::ConstInt(i64::from(buf_id)));
            let idx = coerce_node(func, reg, args[1], ElemTy::U32);
            let val = coerce_node(func, reg, args[2], val_ty);
            let nid = emit_gpu_effect(
                func,
                reg,
                mem,
                spec.op_tag,
                vec![bid, idx, val],
                val_ty,
                false,
            );
            advance_mem_barrier(func, reg, mem);
            ExprVal::Scalar(nid, val_ty)
        }
        K::TgAtomic { val_ty } => {
            let idx = coerce_node(func, reg, args[0], ElemTy::U32);
            let val = coerce_node(func, reg, args[1], val_ty);
            let nid = emit_gpu_effect(
                func,
                reg,
                mem,
                spec.op_tag,
                vec![idx, val],
                val_ty,
                false,
            );
            advance_mem_barrier(func, reg, mem);
            ExprVal::Scalar(nid, val_ty)
        }
    })
}

/// Lowers any canonical Apple G14X GPU free-function intrinsic call into RVSDG.
/// Returns `Ok(None)` when `name` is not a recognized free GPU intrinsic.
pub(super) fn try_lower_gpu_free_call(
    func: &mut Function,
    reg: RegionId,
    mem: &mut NodeId,
    name: &str,
    args: &[NodeId],
) -> Result<Option<ExprVal>, FrontendError> {
    let Some(spec) = lookup_gpu_intrinsic(name) else {
        return Ok(None);
    };
    if spec.free_arity == usize::MAX {
        return Ok(None);
    }
    check_arity(name, args, spec.free_arity)?;
    emit_spec(func, reg, mem, name, spec, args, ElemTy::F32).map(Some)
}

/// Lowers float receiver methods (`sqrt`, `abs`, `mul_add`, `rsqrt`, `exp`, `ln`, `sin`, `cos`).
/// Returns `Ok(None)` for non-float receivers or unrecognized method names.
pub(super) fn try_lower_gpu_method(
    func: &mut Function,
    reg: RegionId,
    mem: &mut NodeId,
    name: &str,
    rn: NodeId,
    rty: ElemTy,
    args: &[NodeId],
) -> Result<Option<ExprVal>, FrontendError> {
    if !rty.is_float() {
        return Ok(None);
    }
    let Some(spec) = lookup_gpu_intrinsic(name) else {
        return Ok(None);
    };
    let Some(expected) = spec.method_arity else {
        return Ok(None);
    };
    check_arity(name, args, expected)?;
    let mut full = Vec::with_capacity(args.len() + 1);
    full.push(rn);
    full.extend_from_slice(args);
    emit_spec(func, reg, mem, name, spec, &full, rty).map(Some)
}
