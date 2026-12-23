//! Dual-source Zen 2 energy telemetry (`rapl_hw` when accessible, else `zen2_uop_model`).
//!
//! Probes Linux powercap RAPL sysfs honestly without fabricating readings on `EACCES`.
//! When hardware RAPL delta is unavailable, computes a deterministic Zen 2 7nm uop/FU
//! energy estimate directly from lowered x86-64 instructions, code bytes, and hot spills.

#![forbid(unsafe_code)]

use std::fs;

use crate::asm::isle::{LoweredBlock, LoweredInstr, LoweredOp, SelectedClass};
use crate::ir::{AluKind, MachineOperand};

/// Linux powercap RAPL package energy counter path (microjoules).
pub const RAPL_ENERGY_UJ_PATH: &str = "/sys/class/powercap/intel-rapl:0/energy_uj";

/// Telemetry source label emitted ONLY when a real hardware RAPL delta succeeded.
pub const ENERGY_SOURCE_RAPL_HW: &str = "rapl_hw";

/// Telemetry source label emitted when using the deterministic Zen 2 uop/FU model.
pub const ENERGY_SOURCE_ZEN2_MODEL: &str = "zen2_uop_model";

const PJ_MUL: u64 = 28;
const PJ_DIV: u64 = 120;
const PJ_SIMD: u64 = 24;
const PJ_MEM: u64 = 18;
const PJ_CTRL: u64 = 14;
const PJ_ALU: u64 = 8;
const PJ_HOT_SPILL: u64 = 48;
const PJ_L1I_PER_BYTE: u64 = 1;
const PJ_PER_UJ: u64 = 1_000_000;

/// Dual-source Zen 2 energy and instruction-mix telemetry for a lowered function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnergyTelemetry {
    pub energy_pj: u64,
    pub energy_source: &'static str,
    pub mul_ops: usize,
    pub mem_ops: usize,
    pub alu_ops: usize,
    pub simd_ops: usize,
    pub l1i_fetch_pj: u64,
}

/// Probes `/sys/class/powercap/intel-rapl:0/energy_uj`, returning `None` on `EACCES`,
/// missing sysfs entries, or non-integer content. Never fabricates a value.
#[must_use]
pub fn probe_rapl_energy_uj() -> Option<u64> {
    read_rapl_energy_uj_from_path(RAPL_ENERGY_UJ_PATH)
}

/// Alias for [`probe_rapl_energy_uj`].
#[must_use]
pub fn read_rapl_energy_uj() -> Option<u64> {
    probe_rapl_energy_uj()
}

fn read_rapl_energy_uj_from_path(path: &str) -> Option<u64> {
    let raw = fs::read_to_string(path).ok()?;
    raw.trim().parse::<u64>().ok()
}

/// Computes a hardware RAPL delta in picojoules (`1 uJ = 1_000_000 pJ`).
/// Returns `None` if either sample is missing, wrapped, or did not advance.
#[must_use]
pub fn rapl_delta_pj(before_uj: Option<u64>, after_uj: Option<u64>) -> Option<u64> {
    let (before, after) = (before_uj?, after_uj?);
    let delta_uj = after.checked_sub(before)?;
    if delta_uj == 0 {
        return None;
    }
    delta_uj.checked_mul(PJ_PER_UJ)
}

#[derive(Clone, Copy)]
enum OpBucket {
    Mul,
    Mem,
    Alu,
    Simd,
    Ctrl,
}

const fn is_vec_class(class: SelectedClass) -> bool {
    !matches!(class, SelectedClass::Scalar32 | SelectedClass::Scalar64)
}

const fn is_mem_operand(op: MachineOperand) -> bool {
    matches!(op, MachineOperand::Mem { .. } | MachineOperand::StackSlot(_))
}

fn classify_lowered_instr(instr: &LoweredInstr) -> (u64, OpBucket, bool) {
    let vec = is_vec_class(instr.class);
    match &instr.op {
        LoweredOp::Alu { kind, rhs, .. } => {
            let mem_rhs = is_mem_operand(*rhs);
            let (base_pj, bucket) = match kind {
                AluKind::Mul | AluKind::FMul => (PJ_MUL, OpBucket::Mul),
                AluKind::Div | AluKind::Rem | AluKind::FDiv => (PJ_DIV, OpBucket::Alu),
                _ if vec => (PJ_SIMD, OpBucket::Simd),
                _ => (PJ_ALU, OpBucket::Alu),
            };
            let pj = if mem_rhs {
                base_pj.saturating_add(PJ_MEM)
            } else {
                base_pj
            };
            (pj, bucket, mem_rhs)
        }
        LoweredOp::BarrettDiv { .. }
        | LoweredOp::Fma { .. }
        | LoweredOp::SimdMulI64Lo32 { .. } => (PJ_MUL, OpBucket::Mul, false),
        LoweredOp::Load { .. }
        | LoweredOp::LoadExtend { .. }
        | LoweredOp::Store { .. }
        | LoweredOp::StorePack { .. }
        | LoweredOp::SpillStore { .. }
        | LoweredOp::SpillLoad { .. }
        | LoweredOp::Prefetch { .. } => (PJ_MEM, OpBucket::Mem, false),
        LoweredOp::Broadcast { .. }
        | LoweredOp::Shuffle { .. }
        | LoweredOp::SimdHReduceSum { .. }
        | LoweredOp::SimdConstMask { .. }
        | LoweredOp::VZeroUpper => (PJ_SIMD, OpBucket::Simd, false),
        LoweredOp::Cmp { rhs, .. } | LoweredOp::CmpBranch { rhs, .. } | LoweredOp::TrapIf { rhs, .. } => {
            let mem_rhs = is_mem_operand(*rhs);
            let base_pj = if vec { PJ_SIMD } else { PJ_CTRL };
            let bucket = if vec { OpBucket::Simd } else { OpBucket::Ctrl };
            let pj = if mem_rhs {
                base_pj.saturating_add(PJ_MEM)
            } else {
                base_pj
            };
            (pj, bucket, mem_rhs)
        }
        LoweredOp::Select { .. } => {
            if vec {
                (PJ_SIMD, OpBucket::Simd, false)
            } else {
                (PJ_CTRL, OpBucket::Ctrl, false)
            }
        }
        LoweredOp::BranchIf { .. }
        | LoweredOp::Jump { .. }
        | LoweredOp::Ret { .. }
        | LoweredOp::HostBarrier { .. } => (PJ_CTRL, OpBucket::Ctrl, false),
        LoweredOp::Mov { src, .. } => {
            if is_mem_operand(*src) {
                (PJ_MEM, OpBucket::Mem, false)
            } else if vec {
                (PJ_SIMD, OpBucket::Simd, false)
            } else {
                (PJ_ALU, OpBucket::Alu, false)
            }
        }
        LoweredOp::SliceLen { .. }
        | LoweredOp::Unary { .. }
        | LoweredOp::Cast { .. }
        | LoweredOp::MersenneRem { .. }
        | LoweredOp::BranchlessLsbXor { .. } => {
            if vec {
                (PJ_SIMD, OpBucket::Simd, false)
            } else {
                (PJ_ALU, OpBucket::Alu, false)
            }
        }
    }
}

/// Computes deterministic Zen 2 7nm uop/FU energy telemetry directly from lowered blocks.
///
/// Always stamps `energy_source = "zen2_uop_model"`. Use [`select_energy_telemetry`]
/// to attach a real measured hardware RAPL delta when available.
#[must_use]
pub fn compute_x86_energy_telemetry(
    blocks: &[LoweredBlock],
    code_bytes: usize,
    hot_spills: usize,
) -> EnergyTelemetry {
    let mut op_pj = 0u64;
    let mut mul_ops = 0usize;
    let mut mem_ops = 0usize;
    let mut alu_ops = 0usize;
    let mut simd_ops = 0usize;

    for blk in blocks {
        for instr in &blk.instrs {
            let (pj, bucket, mem_rhs) = classify_lowered_instr(instr);
            op_pj = op_pj.saturating_add(pj);
            if mem_rhs {
                mem_ops = mem_ops.saturating_add(1);
            }
            match bucket {
                OpBucket::Mul => mul_ops = mul_ops.saturating_add(1),
                OpBucket::Mem => mem_ops = mem_ops.saturating_add(1),
                OpBucket::Alu => alu_ops = alu_ops.saturating_add(1),
                OpBucket::Simd => simd_ops = simd_ops.saturating_add(1),
                OpBucket::Ctrl => {}
            }
        }
    }

    let l1i_fetch_pj = (code_bytes as u64).saturating_mul(PJ_L1I_PER_BYTE);
    let spill_pj = (hot_spills as u64).saturating_mul(PJ_HOT_SPILL);
    let energy_pj = op_pj.saturating_add(spill_pj).saturating_add(l1i_fetch_pj);

    EnergyTelemetry {
        energy_pj,
        energy_source: ENERGY_SOURCE_ZEN2_MODEL,
        mul_ops,
        mem_ops,
        alu_ops,
        simd_ops,
        l1i_fetch_pj,
    }
}

/// Fallback Zen 2 energy estimate when only aggregate instruction/code/spill counts exist.
#[must_use]
pub fn compute_energy_from_counts(
    insns: usize,
    code_bytes: usize,
    hot_spills: usize,
) -> EnergyTelemetry {
    let l1i_fetch_pj = (code_bytes as u64).saturating_mul(PJ_L1I_PER_BYTE);
    let spill_pj = (hot_spills as u64).saturating_mul(PJ_HOT_SPILL);
    let op_pj = (insns as u64).saturating_mul(PJ_ALU);
    EnergyTelemetry {
        energy_pj: op_pj.saturating_add(spill_pj).saturating_add(l1i_fetch_pj),
        energy_source: ENERGY_SOURCE_ZEN2_MODEL,
        mul_ops: 0,
        mem_ops: 0,
        alu_ops: insns,
        simd_ops: 0,
        l1i_fetch_pj,
    }
}

/// Combines modeled telemetry with an optional measured hardware RAPL delta.
/// Stamps `"rapl_hw"` ONLY when `hw_rapl_pj` is `Some(v)` with `v > 0`.
#[must_use]
pub fn select_energy_telemetry(
    hw_rapl_pj: Option<u64>,
    model: EnergyTelemetry,
) -> EnergyTelemetry {
    match hw_rapl_pj {
        Some(pj) if pj > 0 => EnergyTelemetry {
            energy_pj: pj,
            energy_source: ENERGY_SOURCE_RAPL_HW,
            ..model
        },
        _ => model,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::isle::{LoweredInstr, LoweredOp, SelectedClass};
    use crate::ir::ElemTy;
    use crate::ir::PhysReg;

    fn mk_alu(kind: AluKind) -> LoweredInstr {
        LoweredInstr::from_op(
            LoweredOp::Alu {
                kind,
                dst: PhysReg::gpr(0),
                lhs: PhysReg::gpr(1),
                rhs: MachineOperand::Reg(PhysReg::gpr(2)),
                elem_ty: ElemTy::I64,
            },
            SelectedClass::Scalar64,
            None,
        )
    }

    fn mk_block(instrs: Vec<LoweredInstr>) -> LoweredBlock {
        LoweredBlock {
            id: 0,
            region: 0,
            align16: false,
            is_loop_header: false,
            instrs,
        }
    }

    #[test]
    fn rapl_probe_never_fakes_hw_source_on_unreadable_sysfs() {
        let missing = read_rapl_energy_uj_from_path("/nonexistent/rapl/energy_uj");
        assert_eq!(missing, None);
        assert_eq!(rapl_delta_pj(missing, Some(100)), None);
        assert_eq!(rapl_delta_pj(Some(500), Some(500)), None);
        assert_eq!(rapl_delta_pj(Some(600), Some(500)), None);

        let hw_probe = probe_rapl_energy_uj();
        let blocks = [mk_block(vec![mk_alu(AluKind::Add)])];
        let model = compute_x86_energy_telemetry(&blocks, 16, 0);
        assert_eq!(model.energy_source, ENERGY_SOURCE_ZEN2_MODEL);

        if hw_probe.is_none() {
            let selected = select_energy_telemetry(rapl_delta_pj(hw_probe, hw_probe), model);
            assert_eq!(selected.energy_source, ENERGY_SOURCE_ZEN2_MODEL);
            assert_ne!(selected.energy_source, ENERGY_SOURCE_RAPL_HW);
        } else {
            let valid_hw = select_energy_telemetry(rapl_delta_pj(Some(10), Some(12)), model);
            assert_eq!(valid_hw.energy_source, ENERGY_SOURCE_RAPL_HW);
            assert_eq!(valid_hw.energy_pj, 2_000_000);
        }
    }

    #[test]
    fn zen2_energy_model_is_deterministic_across_repeated_calls() {
        let blocks = [mk_block(vec![
            mk_alu(AluKind::Mul),
            mk_alu(AluKind::Add),
            LoweredInstr::from_op(
                LoweredOp::Load {
                    dst: PhysReg::gpr(0),
                    buf: 0,
                    idx: None,
                    disp: 0,
                    elem_ty: ElemTy::I64,
                    vec_lanes: 1,
                },
                SelectedClass::Scalar64,
                None,
            ),
        ])];
        let e1 = compute_x86_energy_telemetry(&blocks, 32, 1);
        let e2 = compute_x86_energy_telemetry(&blocks, 32, 1);
        assert_eq!(e1, e2);
        assert_eq!(e1.mul_ops, 1);
        assert_eq!(e1.alu_ops, 1);
        assert_eq!(e1.mem_ops, 1);
        assert_eq!(e1.simd_ops, 0);
        assert_eq!(e1.l1i_fetch_pj, 32);
        assert_eq!(e1.energy_pj, 28 + 8 + 18 + 48 + 32);
    }

    #[test]
    fn counterfactual_distributive_factoring_lowers_energy() {
        // Unfactored: a*c + b*c (2 Mul + 1 Add)
        let unfactored = [mk_block(vec![
            mk_alu(AluKind::Mul),
            mk_alu(AluKind::Mul),
            mk_alu(AluKind::Add),
        ])];
        // Factored: (a+b)*c (1 Add + 1 Mul)
        let factored = [mk_block(vec![mk_alu(AluKind::Add), mk_alu(AluKind::Mul)])];

        let e_unfactored = compute_x86_energy_telemetry(&unfactored, 24, 0);
        let e_factored = compute_x86_energy_telemetry(&factored, 16, 0);

        assert_ne!(e_factored.energy_pj, e_unfactored.energy_pj);
        assert!(
            e_factored.energy_pj < e_unfactored.energy_pj,
            "factored {} pJ must be strictly lower than unfactored {} pJ",
            e_factored.energy_pj,
            e_unfactored.energy_pj
        );
        assert_eq!(e_unfactored.mul_ops, 2);
        assert_eq!(e_factored.mul_ops, 1);
    }

    #[test]
    fn fallback_counts_helper_is_honest_and_deterministic() {
        let e = compute_energy_from_counts(5, 20, 1);
        assert_eq!(e.energy_source, ENERGY_SOURCE_ZEN2_MODEL);
        assert_eq!(e.energy_pj, 5 * PJ_ALU + 20 * PJ_L1I_PER_BYTE + PJ_HOT_SPILL);
        assert_eq!(e.alu_ops, 5);
        assert_eq!(e.l1i_fetch_pj, 20);
    }
}
