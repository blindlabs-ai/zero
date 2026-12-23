// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Deterministic 4-ISA lowering descriptors and byte encodings for branchless
//! Nd kernels and width-polymorphic equality scans (`u16x16`, `u32x8`, `u64x4`).
//!
//! All lowered sequences enforce `rsp_mem == 0` (fail-closed) so `zero`'s
//! register-pressure guarantees hold uniformly across x86-64/AVX2, ARM64/NEON,
//! Wasm32/SIMD128, and Apple Metal 4.

use crate::ir::Function;
use crate::tv::is_compiled_from::IcfTarget;

use super::recognize::{EqScanWidth, NdKernelKind, lift_nd_kernels_and_eq_scan};
use super::width::{NdWidthPlan, select_nd_width_for_target};

/// Lowered instruction token for a width-polymorphic equality scan on any of the 4 ISAs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EqScanLoweredOp {
    /// AVX2 `vpcmpeq{w,d,q}` producing all-ones/all-zeros lane masks in a 256-bit YMM reg.
    Avx2Vpcmpeq { elem_bits: u32 },
    /// AVX2 `vmovmskps` extracting exact 8-bit mask from 8x32-bit lanes (~2 cyc on Zen 2, 0 pext).
    Avx2Vmovmskps,
    /// AVX2 `vmovmskpd` extracting exact 4-bit mask from 4x64-bit lanes (~2 cyc on Zen 2, 0 pext).
    Avx2Vmovmskpd,
    /// AVX2 `vpacksswb` saturating-packing 16x16-bit lane masks into duplicate 8-bit bytes.
    Avx2Vpacksswb,
    /// AVX2 `vpermq imm8` rearranging 64-bit qwords (`0xD8` packs `[q0, q2]` into low 128 bits).
    Avx2Vpermq { imm8: u8 },
    /// AVX2 `vpmovmskb` extracting MSB of all 32 bytes from YMM into a 32-bit GPR.
    Avx2Vpmovmskb,
    /// Mask upper duplicate bits (`r32 & mask`) after `vpacksswb+vpermq(0xD8)+vpmovmskb`.
    Avx2AndMask { mask: u32 },
    /// NEON `cmeq.{8h,4s,2d}` on one 128-bit chunk (`chunk in 0..2`).
    NeonCmeq { elem_bits: u32, chunk: u8 },
    /// NEON lane-weight mask `and` + `addv` horizontal reduction for `chunk`.
    NeonLaneWeightReduce { elem_bits: u32, chunk: u8 },
    /// Combine two 128-bit chunk bitmasks (`lo | (hi << half_lanes)`).
    CombineChunks { half_lanes: u32 },
    /// Wasm32 SIMD128 `{i16x8,i32x4,i64x2}.eq` on one 128-bit chunk.
    WasmSimdEq { elem_bits: u32, chunk: u8 },
    /// Wasm32 SIMD128 `{i16x8,i32x4,i64x2}.bitmask` on one 128-bit chunk.
    WasmSimdBitmask { elem_bits: u32, chunk: u8 },
    /// Metal 4 lane guard: predicate `(lane_id & !(lanes - 1)) == 0`.
    MetalGuardLanes { lanes: u32 },
    /// Metal 4 predicated equality contribution `(key[lid] == target) ? (1 << lid) : 0`.
    MetalPredBit { elem_bits: u32 },
    /// Metal 4 `SimdSumI32` horizontal reduction of disjoint lane bits.
    MetalSimdSumMask,
}

impl EqScanLoweredOp {
    /// Stable opcode byte encoding for mutation testing and counterfactual diffs.
    #[must_use]
    pub const fn encode_bytes(self) -> [u8; 6] {
        match self {
            Self::Avx2Vpcmpeq { elem_bits } => [0xE1, elem_bits as u8, 0, 0, 0, 0],
            Self::Avx2Vmovmskps => [0xE4, 0x50, 0, 0, 0, 0],
            Self::Avx2Vmovmskpd => [0xE5, 0x50, 0, 0, 0, 0],
            Self::Avx2Vpacksswb => [0xE6, 0x63, 0, 0, 0, 0],
            Self::Avx2Vpermq { imm8 } => [0xE7, imm8, 0, 0, 0, 0],
            Self::Avx2Vpmovmskb => [0xE2, 0xD7, 0, 0, 0, 0],
            Self::Avx2AndMask { mask } => {
                let b = mask.to_le_bytes();
                [0xE8, 0, b[0], b[1], b[2], b[3]]
            }
            Self::NeonCmeq { elem_bits, chunk } => [0xA1, elem_bits as u8, chunk, 0, 0, 0],
            Self::NeonLaneWeightReduce { elem_bits, chunk } => {
                [0xA2, elem_bits as u8, chunk, 0, 0, 0]
            }
            Self::CombineChunks { half_lanes } => [0xC0, half_lanes as u8, 0, 0, 0, 0],
            Self::WasmSimdEq { elem_bits, chunk } => [0xF1, elem_bits as u8, chunk, 0, 0, 0],
            Self::WasmSimdBitmask { elem_bits, chunk } => [0xF2, elem_bits as u8, chunk, 0, 0, 0],
            Self::MetalGuardLanes { lanes } => [0xD1, lanes as u8, 0, 0, 0, 0],
            Self::MetalPredBit { elem_bits } => [0xD2, elem_bits as u8, 0, 0, 0, 0],
            Self::MetalSimdSumMask => [0xD3, 0, 0, 0, 0, 0],
        }
    }
}

/// Emit the canonical spill-free (`rsp_mem == 0`) equality-scan op sequence for `target`.
/// On x86-64/AVX2 (Zen 2 optimized, zero BMI2 `pext` microcode stall):
/// - `U16x16`: `vpcmpeqw + vpacksswb + vpermq(0xD8) + vpmovmskb + and(0xFFFF)`
/// - `U32x8`:  `vpcmpeqd + vmovmskps`
/// - `U64x4`:  `vpcmpeqq + vmovmskpd`
#[must_use]
pub fn emit_eq_scan_lowered_ops(width: EqScanWidth, target: IcfTarget) -> Vec<EqScanLoweredOp> {
    let eb = width.elem_bits();
    let half = (width.lanes() / 2) as u32;
    match target {
        IcfTarget::X86_64Avx2 => match width {
            EqScanWidth::U16x16 => vec![
                EqScanLoweredOp::Avx2Vpcmpeq { elem_bits: 16 },
                EqScanLoweredOp::Avx2Vpacksswb,
                EqScanLoweredOp::Avx2Vpermq { imm8: 0xD8 },
                EqScanLoweredOp::Avx2Vpmovmskb,
                EqScanLoweredOp::Avx2AndMask { mask: 0x0000_FFFF },
            ],
            EqScanWidth::U32x8 => vec![
                EqScanLoweredOp::Avx2Vpcmpeq { elem_bits: 32 },
                EqScanLoweredOp::Avx2Vmovmskps,
            ],
            EqScanWidth::U64x4 => vec![
                EqScanLoweredOp::Avx2Vpcmpeq { elem_bits: 64 },
                EqScanLoweredOp::Avx2Vmovmskpd,
            ],
        },
        IcfTarget::Aarch64Neon | IcfTarget::MachoArm64 => vec![
            EqScanLoweredOp::NeonCmeq {
                elem_bits: eb,
                chunk: 0,
            },
            EqScanLoweredOp::NeonLaneWeightReduce {
                elem_bits: eb,
                chunk: 0,
            },
            EqScanLoweredOp::NeonCmeq {
                elem_bits: eb,
                chunk: 1,
            },
            EqScanLoweredOp::NeonLaneWeightReduce {
                elem_bits: eb,
                chunk: 1,
            },
            EqScanLoweredOp::CombineChunks { half_lanes: half },
        ],
        IcfTarget::Wasm32Simd128 => vec![
            EqScanLoweredOp::WasmSimdEq {
                elem_bits: eb,
                chunk: 0,
            },
            EqScanLoweredOp::WasmSimdBitmask {
                elem_bits: eb,
                chunk: 0,
            },
            EqScanLoweredOp::WasmSimdEq {
                elem_bits: eb,
                chunk: 1,
            },
            EqScanLoweredOp::WasmSimdBitmask {
                elem_bits: eb,
                chunk: 1,
            },
            EqScanLoweredOp::CombineChunks { half_lanes: half },
        ],
        IcfTarget::MetalAir | IcfTarget::SbpfV2 | IcfTarget::BareMetalNone => vec![
            EqScanLoweredOp::MetalGuardLanes {
                lanes: width.lanes() as u32,
            },
            EqScanLoweredOp::MetalPredBit { elem_bits: eb },
            EqScanLoweredOp::MetalSimdSumMask,
        ],
    }
}

/// Lowered descriptor for one Nd kernel or scalar fallback sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NdLoweredOp {
    /// Branchless scalar fallback when Nd lift is disabled.
    ScalarFallback { kernel_tag: u8 },
    /// Branchless `Select(cond != 0, t_val, f_val)` lowered as vector blend / `csel` / `select`.
    VectorSelect { width: u8 },
    /// Branchless `add_mod_q0`: `(a + b) - ((a + b >= q0) ? q0 : 0)`.
    VectorAddModQ0 { width: u8 },
    /// Branchless `ShoupMulMod(q0)`.
    VectorShoupMulMod { width: u8 },
    /// Branchless Cooley-Tukey negacyclic NTT butterfly.
    VectorNttCt { width: u8 },
    /// Branchless Gentleman-Sande negacyclic NTT butterfly.
    VectorNttGs { width: u8 },
    /// Branchless `DirectFlatGroup` filter-agg reduction.
    VectorDirectFlatGroup { width: u8 },
    /// Branchless `VacuumMode2Fractal` dyadic merge.
    VectorVacuumMode2Fractal { width: u8 },
    /// Width-polymorphic equality-scan op sequence (`u16x16`, `u32x8`, `u64x4`).
    EqScan(EqScanLoweredOp),
}

impl NdLoweredOp {
    #[must_use]
    pub fn encode_bytes(&self) -> [u8; 6] {
        match *self {
            Self::ScalarFallback { kernel_tag } => [0x01, kernel_tag, 0, 0, 0, 0],
            Self::VectorSelect { width } => [0x10, width, 0, 0, 0, 0],
            Self::VectorAddModQ0 { width } => [0x11, width, 0, 0, 0, 0],
            Self::VectorShoupMulMod { width } => [0x12, width, 0, 0, 0, 0],
            Self::VectorNttCt { width } => [0x13, width, 0, 0, 0, 0],
            Self::VectorNttGs { width } => [0x14, width, 0, 0, 0, 0],
            Self::VectorDirectFlatGroup { width } => [0x15, width, 0, 0, 0, 0],
            Self::VectorVacuumMode2Fractal { width } => [0x16, width, 0, 0, 0, 0],
            Self::EqScan(op) => op.encode_bytes(),
        }
    }
}

/// Complete lowered plan and encoded instruction stream for counterfactual checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NdLoweredPlan {
    pub target: IcfTarget,
    pub enable_nd_lift: bool,
    pub width: usize,
    pub gprs_used: usize,
    pub vecs_used: usize,
    pub rsp_mem: usize,
    pub ops: Vec<NdLoweredOp>,
    pub bytes: Vec<u8>,
}

const fn kernel_tag(kind: NdKernelKind) -> u8 {
    match kind {
        NdKernelKind::BranchlessSelect => 1,
        NdKernelKind::AddModQ0 => 2,
        NdKernelKind::ShoupMulMod => 3,
        NdKernelKind::NttButterflyCt => 4,
        NdKernelKind::NttButterflyGs => 5,
        NdKernelKind::DirectFlatGroup => 6,
        NdKernelKind::VacuumMode2Fractal => 7,
        NdKernelKind::EqScan(EqScanWidth::U16x16) => 8,
        NdKernelKind::EqScan(EqScanWidth::U32x8) => 9,
        NdKernelKind::EqScan(EqScanWidth::U64x4) => 10,
    }
}

/// Emit the lowered Nd op sequence and byte encoding for `func` under `width_plan`.
#[must_use]
pub fn emit_nd_lowered_ops(
    func: &Function,
    enable_nd_lift: bool,
    target: IcfTarget,
    width_plan: &NdWidthPlan,
) -> NdLoweredPlan {
    let mut ops = Vec::new();
    let detected = lift_nd_kernels_and_eq_scan(func, true, width_plan);
    if enable_nd_lift && width_plan.feasible && width_plan.rsp_mem == 0 {
        for km in &detected.kernels {
            let w = km.effective_width.min(u8::MAX as usize) as u8;
            match km.kind {
                NdKernelKind::BranchlessSelect => ops.push(NdLoweredOp::VectorSelect { width: w }),
                NdKernelKind::AddModQ0 => ops.push(NdLoweredOp::VectorAddModQ0 { width: w }),
                NdKernelKind::ShoupMulMod => ops.push(NdLoweredOp::VectorShoupMulMod { width: w }),
                NdKernelKind::NttButterflyCt => ops.push(NdLoweredOp::VectorNttCt { width: w }),
                NdKernelKind::NttButterflyGs => ops.push(NdLoweredOp::VectorNttGs { width: w }),
                NdKernelKind::DirectFlatGroup => {
                    ops.push(NdLoweredOp::VectorDirectFlatGroup { width: w });
                }
                NdKernelKind::VacuumMode2Fractal => {
                    ops.push(NdLoweredOp::VectorVacuumMode2Fractal { width: w });
                }
                NdKernelKind::EqScan(ew) => {
                    for eq_op in emit_eq_scan_lowered_ops(ew, target) {
                        ops.push(NdLoweredOp::EqScan(eq_op));
                    }
                }
            }
        }
    } else {
        for km in &detected.kernels {
            ops.push(NdLoweredOp::ScalarFallback {
                kernel_tag: kernel_tag(km.kind),
            });
        }
    }
    let mut bytes = Vec::with_capacity(ops.len() * 6 + 2);
    bytes.push(u8::from(enable_nd_lift));
    bytes.push(target.to_u8());
    for op in &ops {
        bytes.extend_from_slice(&op.encode_bytes());
    }
    NdLoweredPlan {
        target,
        enable_nd_lift,
        width: if enable_nd_lift && width_plan.feasible {
            width_plan.width
        } else {
            1
        },
        gprs_used: width_plan.est_gprs,
        vecs_used: width_plan.est_vecs,
        rsp_mem: width_plan.rsp_mem,
        ops,
        bytes,
    }
}

/// Convenience counterfactual emitter using `x86_64-avx2` default budgets.
#[must_use]
pub fn emit_with_nd_lift(func: &Function, enable_nd_lift: bool) -> Vec<u8> {
    let pressure = super::width::RegPressure::shoup_ntt_profile();
    let plan = select_nd_width_for_target(&pressure, IcfTarget::X86_64Avx2);
    emit_nd_lowered_ops(func, enable_nd_lift, IcfTarget::X86_64Avx2, &plan).bytes
}
