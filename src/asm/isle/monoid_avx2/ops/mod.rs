//! Dispatch hub for structural classification and branchless AVX2 lowering.

mod algebra_classify;
mod algebra_dag;
mod algebra_fold;
mod algebra_scan_argmax;
mod cold_chain;
pub(in crate::asm::isle) mod cold_host;
mod ctx;
mod epilogue_const;
mod expr;
mod fold;
mod guard_epilogue;
mod guard_epilogue_aux;
mod nibble_lut_scan;
mod packed_info;
mod popcnt;
mod prefix_gamma;
mod ring;
mod scan_lut;
mod tail;
mod twobuf_reduce;
mod twobuf_reduce_aux;
mod twobuf_reduce_fp;
mod twobuf_scan;
mod u8_lane_sum;
mod write_once_latch;
mod write_once_latch_expr;
mod xor_popcnt;

pub(super) fn lower_twobuf_reduce(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    spec: &crate::monoid::TwoBufReduceSpec,
) -> Option<LoweredFunction> {
    match spec.op {
        crate::monoid::TwoBufReduceOp::XorPopcntU8
        | crate::monoid::TwoBufReduceOp::XorPopcntU64 => {
            xor_popcnt::lower_xor_popcnt(func, map, profile, spec)
        }
        _ => twobuf_reduce::lower_twobuf_reduce(func, map, profile, spec),
    }
}

use crate::ir::{ArchProfile, Function, RegMap};

use super::types::{MonoidFoldOp, MonoidLoopPlan, MonoidVecKind, ZeroDLut8Plan};
use crate::asm::isle::LoweredFunction;

pub(super) fn lower_monoid_loop(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: &MonoidLoopPlan,
) -> Option<LoweredFunction> {
    match plan.kind {
        MonoidVecKind::AssocFold {
            op,
            elem_bits: 8,
            high_bit_only,
            ..
        } => fold::lower_assoc_fold_u8_bit(func, map, profile, plan, op, high_bit_only),
        MonoidVecKind::AssocFold {
            op: MonoidFoldOp::Add,
            elem_bits: 16,
            acc_bits,
            ..
        } => fold::lower_assoc_fold_u16_add(func, map, profile, plan, acc_bits),
        MonoidVecKind::AssocFold {
            op: MonoidFoldOp::Popcnt,
            elem_bits: 64,
            acc_bits: 64,
            ..
        } => popcnt::lower_assoc_fold_u64_popcnt(func, map, profile, plan),
        MonoidVecKind::AssocFold { .. } => None,
        MonoidVecKind::BytePredScan { elem_bits: 8 } => {
            scan_lut::lower_byte_pred_scan(func, map, profile, plan)
        }
        MonoidVecKind::BytePredScan { .. } => None,
        MonoidVecKind::Lut16Map {
            in_elem_bits: 8,
            out_elem_bits: 16,
        } => scan_lut::lower_lut16_map_1d(func, map, profile, plan),
        MonoidVecKind::Lut16Map { .. } => None,
        MonoidVecKind::MaskedRingStride {
            op: MonoidFoldOp::Add,
            elem_bits: 16,
            acc_bits: 64,
        } => ring::lower_masked_ring_stride(func, map, profile, plan),
        MonoidVecKind::MaskedRingStride { .. } => None,
    }
}

pub(super) fn lower_zero_d_lut8(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: ZeroDLut8Plan,
) -> Option<LoweredFunction> {
    scan_lut::lower_lut16_map_0d(func, map, profile, plan)
}

fn is_covered_legacy_monoid(plan: &MonoidLoopPlan) -> bool {
    matches!(
        plan.kind,
        MonoidVecKind::AssocFold {
            op: MonoidFoldOp::BitOr | MonoidFoldOp::BitAnd | MonoidFoldOp::BitXor,
            elem_bits: 8,
            ..
        } | MonoidVecKind::AssocFold {
            op: MonoidFoldOp::Add,
            elem_bits: 16,
            ..
        } | MonoidVecKind::AssocFold {
            op: MonoidFoldOp::Popcnt,
            elem_bits: 64,
            acc_bits: 64,
            ..
        } | MonoidVecKind::BytePredScan { elem_bits: 8 }
            | MonoidVecKind::Lut16Map {
                in_elem_bits: 8,
                out_elem_bits: 16,
            }
            | MonoidVecKind::MaskedRingStride {
                op: MonoidFoldOp::Add,
                elem_bits: 16,
                acc_bits: 64,
            }
    )
}

pub(super) fn lower_vec_algebra_avx2(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
) -> Option<LoweredFunction> {
    // Defer covered LegacyMonoid loops to MonoidAvx2 (matching online_elf.rs),
    // while keeping uncovered widths and cold post-exit gamma scans on VecAlgebraAvx2.
    if crate::monoid::classify_monoid_theta_raw(func, None)
        .as_ref()
        .is_some_and(is_covered_legacy_monoid)
    {
        return None;
    }
    if let Some(plan) = crate::opt::monoid_vec::classify_twobuf_byte_scan_raw(func, None) {
        return twobuf_scan::lower_twobuf_byte_scan(func, map, profile, &plan);
    }
    if let Some(plan) = crate::opt::monoid_vec::classify_write_once_latch_raw(func) {
        return write_once_latch::lower_write_once_latch(func, map, profile, &plan);
    }
    if let Some(spec) = crate::monoid::classify_twobuf_reduce_raw(func)
        && spec.is_directly_lowerable()
    {
        return lower_twobuf_reduce(func, map, profile, &spec);
    }
    let plan = algebra_classify::classify_vec_algebra_avx2(func)?;
    match plan.kind {
        algebra_classify::VecAlgebraKind::BytePredScan(ref mono) => {
            scan_lut::lower_byte_pred_scan(func, map, profile, mono)
        }
        algebra_classify::VecAlgebraKind::FusedMapFold {
            op,
            elem_ty,
            acc_ty,
            acc_slot,
            rhs,
            ..
        } => algebra_fold::lower_fused_map_fold(
            func, map, profile, &plan, op, elem_ty, acc_ty, acc_slot, rhs,
        ),
        algebra_classify::VecAlgebraKind::PopcountBitmap {
            elem_ty,
            acc_ty,
            acc_slot,
            inner,
            ..
        } => algebra_fold::lower_popcount_bitmap(
            func, map, profile, &plan, elem_ty, acc_ty, acc_slot, inner,
        ),
        algebra_classify::VecAlgebraKind::TwoAccFold {
            op1,
            op2,
            elem_ty,
            acc1_ty,
            acc2_ty,
            slot1,
            slot2,
            rhs1,
            rhs2,
            adler,
        } => algebra_fold::lower_two_acc_fold(
            func, map, profile, &plan, op1, op2, elem_ty, acc1_ty, acc2_ty, slot1, slot2, rhs1,
            rhs2, adler,
        ),
        algebra_classify::VecAlgebraKind::PrefixScan {
            op,
            elem_ty,
            acc_ty,
            acc_slot,
            out_buf,
            inclusive,
            rhs,
        } => algebra_scan_argmax::lower_prefix_scan(
            func, map, profile, &plan, op, elem_ty, acc_ty, acc_slot, out_buf, inclusive, rhs,
        ),
        algebra_classify::VecAlgebraKind::ArgMax {
            elem_ty,
            idx_ty,
            val_slot,
            idx_slot,
            is_min,
            signed,
            strict,
            cand_val,
        } => algebra_scan_argmax::lower_argmax(
            func, map, profile, &plan, elem_ty, idx_ty, val_slot, idx_slot, is_min, signed, strict,
            cand_val,
        ),
    }
}
