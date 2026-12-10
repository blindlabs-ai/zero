//! Honest `PackedSimdInfo` derivation for `monoid_avx2` lowerings with
//! zero `vec_vex_l` `L=0 -> L=1` flips (`x86_64/encode.rs`).

use crate::asm::isle::{LoweredBlock, LoweredInstr, LoweredOp, PackedSimdInfo, SelectedClass};
use crate::ir::{Function, MachineOperand, RegClass};

/// Returns `true` when `instr` hits a `vec_vex_l` encoder site with `!instr.class.is_vec()`,
/// which would flip VEX `L=0` (`%xmm`) to `L=1` (`%ymm`) if `packed_info` were `Some`.
fn instr_would_flip_vex_l(instr: &LoweredInstr) -> bool {
    if instr.class.is_vec() {
        return false;
    }
    match &instr.op {
        LoweredOp::Alu { dst, .. }
        | LoweredOp::Unary { dst, .. }
        | LoweredOp::Cmp { dst, .. }
        | LoweredOp::Select { dst, .. } => dst.class == RegClass::Vec,
        LoweredOp::Mov { dst, src } => {
            dst.class == RegClass::Gpr
                && matches!(src, MachineOperand::Reg(s) if s.class == RegClass::Vec)
                && !matches!(
                    instr.class,
                    SelectedClass::Scalar32 | SelectedClass::Scalar64
                )
        }
        LoweredOp::Shuffle { mask, .. } => mask[1] == 0x0E,
        LoweredOp::SimdMulI64Lo32 { .. } | LoweredOp::MersenneRem { .. } => true,
        _ => false,
    }
}

/// Returns `true` when `instr` genuinely executes a 256-bit AVX2 `%ymm` operation.
fn instr_is_256bit_ymm(instr: &LoweredInstr) -> bool {
    if !instr.class.is_vec() {
        return false;
    }
    match &instr.op {
        LoweredOp::Alu { dst, .. }
        | LoweredOp::Unary { dst, .. }
        | LoweredOp::Cmp { dst, .. }
        | LoweredOp::Select { dst, .. } => dst.class == RegClass::Vec,
        LoweredOp::Load {
            vec_lanes, elem_ty, ..
        }
        | LoweredOp::Store {
            vec_lanes, elem_ty, ..
        } => usize::from(*vec_lanes) * usize::from(elem_ty.bits()) > 128,
        LoweredOp::Broadcast { lanes, elem_ty, .. } => {
            usize::from(*lanes) * usize::from(elem_ty.bits()) > 128
        }
        LoweredOp::SimdHReduceSum { .. }
        | LoweredOp::SimdMulI64Lo32 { .. }
        | LoweredOp::MersenneRem { .. }
        | LoweredOp::Fma { .. }
        | LoweredOp::SimdConstMask { .. } => true,
        LoweredOp::Shuffle { mask, .. } => {
            ((mask[1] == 0xA0 || mask[1] == 0xB0) && (mask[2] & 1) == 1)
                || matches!(mask[1], 0xC0 | 0xD0 | 0xE0 | 0xF0 | 0xF1)
        }
        _ => false,
    }
}

/// Populates `PackedSimdInfo` strictly for genuine 256-bit AVX2 `%ymm` lowerings
/// with zero `vec_vex_l` `L=0 -> L=1` flips (never for `Scalar64` / `Scalar32`).
pub(super) fn infer_monoid_packed_info(
    blocks: &[LoweredBlock],
    func: &Function,
    class: SelectedClass,
    peak_v: usize,
    is_counted_loop: bool,
) -> Option<PackedSimdInfo> {
    if !class.is_vec()
        || peak_v == 0
        || usize::from(class.lanes()) * usize::from(class.lane_bits()) <= 128
    {
        return None;
    }
    let mut has_ymm = false;
    for blk in blocks {
        for instr in &blk.instrs {
            if instr_would_flip_vex_l(instr) {
                return None;
            }
            if instr_is_256bit_ymm(instr) {
                has_ymm = true;
            }
        }
    }
    if !has_ymm {
        return None;
    }
    Some(PackedSimdInfo {
        class,
        lanes: class.lanes(),
        block_bytes: func.bufs.first().map_or(0, |b| b.block_bytes()),
        is_counted_loop,
    })
}
