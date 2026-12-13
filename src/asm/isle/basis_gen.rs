// GENERATED DIRECTLY BY CUBICAL AGDA (--cubical --safe --guardedness)
// Source: agda/ZeroTcbBasis.agda -- DO NOT HAND-EDIT.

use super::basis::{VecBasisKind, VecBasisRule};
use super::patterns::{ArchGuard, DomainGuard, IslePattern, IsleRule, RuleAction};
use crate::ir::AluKind;

pub const ISLE_RULES: &[IsleRule] = &[
    IsleRule { name: "avx512_f32x16_fma", pattern: IslePattern::Fma, domain_guard: DomainGuard::Any, arch_guard: ArchGuard::Avx512, priority: 100, action: RuleAction::EmitVecF32x16 },
    IsleRule { name: "avx2_u8x32_load_extend_i16", pattern: IslePattern::LoadNarrowExtend, domain_guard: DomainGuard::FitsU8, arch_guard: ArchGuard::Avx2Plus, priority: 95, action: RuleAction::EmitVecI16x16 },
    IsleRule { name: "avx2_i16x16_pack_u8", pattern: IslePattern::StoreNarrowPack, domain_guard: DomainGuard::FitsU8, arch_guard: ArchGuard::Avx2Plus, priority: 95, action: RuleAction::EmitVecI16x16 },
    IsleRule { name: "avx2_u8x32_add", pattern: IslePattern::Alu(AluKind::Add), domain_guard: DomainGuard::FitsU8, arch_guard: ArchGuard::Avx2Plus, priority: 92, action: RuleAction::EmitVecU8x32 },
    IsleRule { name: "avx2_u8x32_sub", pattern: IslePattern::Alu(AluKind::Sub), domain_guard: DomainGuard::FitsU8, arch_guard: ArchGuard::Avx2Plus, priority: 92, action: RuleAction::EmitVecU8x32 },
    IsleRule { name: "avx2_i16x16_abs", pattern: IslePattern::Alu(AluKind::Abs), domain_guard: DomainGuard::FitsI16, arch_guard: ArchGuard::Avx2Plus, priority: 90, action: RuleAction::EmitVecI16x16 },
    IsleRule { name: "avx2_i16x16_sub", pattern: IslePattern::Alu(AluKind::Sub), domain_guard: DomainGuard::FitsI16, arch_guard: ArchGuard::Avx2Plus, priority: 90, action: RuleAction::EmitVecI16x16 },
    IsleRule { name: "avx2_i16x16_add", pattern: IslePattern::Alu(AluKind::Add), domain_guard: DomainGuard::FitsI16, arch_guard: ArchGuard::Avx2Plus, priority: 90, action: RuleAction::EmitVecI16x16 },
    IsleRule { name: "avx2_i16x16_shl", pattern: IslePattern::Alu(AluKind::Shl), domain_guard: DomainGuard::FitsI16, arch_guard: ArchGuard::Avx2Plus, priority: 90, action: RuleAction::EmitVecI16x16 },
    IsleRule { name: "avx2_i16x16_shr", pattern: IslePattern::Alu(AluKind::Shr), domain_guard: DomainGuard::FitsI16, arch_guard: ArchGuard::Avx2Plus, priority: 90, action: RuleAction::EmitVecI16x16 },
    IsleRule { name: "avx2_i16x16_cmp", pattern: IslePattern::Cmp, domain_guard: DomainGuard::FitsI16, arch_guard: ArchGuard::Avx2Plus, priority: 90, action: RuleAction::EmitVecI16x16 },
    IsleRule { name: "avx2_i16x16_select_blend", pattern: IslePattern::Select, domain_guard: DomainGuard::FitsI16, arch_guard: ArchGuard::Avx2Plus, priority: 90, action: RuleAction::EmitVecI16x16 },
    IsleRule { name: "avx2_i32x8_abs", pattern: IslePattern::Alu(AluKind::Abs), domain_guard: DomainGuard::FitsI32, arch_guard: ArchGuard::Avx2Plus, priority: 85, action: RuleAction::EmitVecI32x8 },
    IsleRule { name: "avx2_i32x8_blend", pattern: IslePattern::Select, domain_guard: DomainGuard::FitsI32, arch_guard: ArchGuard::Avx2Plus, priority: 85, action: RuleAction::EmitVecI32x8 },
    IsleRule { name: "avx2_i64x4_add", pattern: IslePattern::Alu(AluKind::Add), domain_guard: DomainGuard::Any, arch_guard: ArchGuard::Avx2Plus, priority: 80, action: RuleAction::EmitVecI64x4 },
    IsleRule { name: "barrett_mul_shift", pattern: IslePattern::BarrettDiv, domain_guard: DomainGuard::Any, arch_guard: ArchGuard::Any, priority: 95, action: RuleAction::EmitStrengthReduced },
    IsleRule { name: "mersenne_fold_rem", pattern: IslePattern::MersenneRem, domain_guard: DomainGuard::NonNeg, arch_guard: ArchGuard::Any, priority: 95, action: RuleAction::EmitStrengthReduced },
    IsleRule { name: "bounds_check_elide", pattern: IslePattern::BoundsCheckElide, domain_guard: DomainGuard::Discharged, arch_guard: ArchGuard::Any, priority: 98, action: RuleAction::ElideChecked },
    IsleRule { name: "bounds_check_trap", pattern: IslePattern::BoundsCheckTrap, domain_guard: DomainGuard::Any, arch_guard: ArchGuard::Any, priority: 50, action: RuleAction::EmitTrap },
    IsleRule { name: "safety_assert_elide", pattern: IslePattern::SafetyElide, domain_guard: DomainGuard::Discharged, arch_guard: ArchGuard::Any, priority: 98, action: RuleAction::ElideChecked },
    IsleRule { name: "theta_vectorized_map", pattern: IslePattern::ThetaVectorized, domain_guard: DomainGuard::Any, arch_guard: ArchGuard::Avx2Plus, priority: 92, action: RuleAction::EmitVecI16x16 },
    IsleRule { name: "theta_cyclic_loop", pattern: IslePattern::ThetaLoop, domain_guard: DomainGuard::Any, arch_guard: ArchGuard::Any, priority: 70, action: RuleAction::LowerStructured },
    IsleRule { name: "gamma_branchless_select", pattern: IslePattern::GammaBranchless, domain_guard: DomainGuard::Any, arch_guard: ArchGuard::Any, priority: 75, action: RuleAction::LowerStructured },
    IsleRule { name: "gamma_structured_cfg", pattern: IslePattern::GammaStructured, domain_guard: DomainGuard::Any, arch_guard: ArchGuard::Any, priority: 60, action: RuleAction::LowerStructured },
    IsleRule { name: "scalar_fallback", pattern: IslePattern::Const, domain_guard: DomainGuard::Any, arch_guard: ArchGuard::Any, priority: 10, action: RuleAction::EmitScalar },
];

pub const VEC_BASIS_RULES: &[VecBasisRule] = &[
    VecBasisRule { name: "vec_broadcast_arg", kind: VecBasisKind::BroadcastArg, cost_pattern: IslePattern::Broadcast, commutes: false },
    VecBasisRule { name: "vec_broadcast_const", kind: VecBasisKind::BroadcastConst, cost_pattern: IslePattern::Broadcast, commutes: false },
    VecBasisRule { name: "vec_broadcast_mem", kind: VecBasisKind::BroadcastMem, cost_pattern: IslePattern::Broadcast, commutes: false },
    VecBasisRule { name: "vec_load_contiguous", kind: VecBasisKind::LoadContiguous, cost_pattern: IslePattern::Load, commutes: false },
    VecBasisRule { name: "vec_load_extend", kind: VecBasisKind::LoadExtend, cost_pattern: IslePattern::LoadNarrowExtend, commutes: false },
    VecBasisRule { name: "vec_load_reverse_shuffle", kind: VecBasisKind::LoadReverseShuffle, cost_pattern: IslePattern::Shuffle, commutes: false },
    VecBasisRule { name: "vec_strip_and_255", kind: VecBasisKind::StripAnd255, cost_pattern: IslePattern::Alu(AluKind::And), commutes: true },
    VecBasisRule { name: "vec_fold_max_neg_abs", kind: VecBasisKind::FoldMaxNegAbs, cost_pattern: IslePattern::Alu(AluKind::Abs), commutes: true },
    VecBasisRule { name: "vec_fold_sub_sign_cmp", kind: VecBasisKind::FoldSubSignCmp, cost_pattern: IslePattern::Cmp, commutes: false },
    VecBasisRule { name: "vec_fold_xor_blend", kind: VecBasisKind::FoldXorBlend, cost_pattern: IslePattern::Select, commutes: true },
    VecBasisRule { name: "vec_alu_shift_imm", kind: VecBasisKind::AluShiftImm, cost_pattern: IslePattern::Alu(AluKind::Shl), commutes: false },
    VecBasisRule { name: "vec_alu_binary", kind: VecBasisKind::AluBinary, cost_pattern: IslePattern::Alu(AluKind::Add), commutes: true },
    VecBasisRule { name: "vec_unary_abs", kind: VecBasisKind::UnaryAbs, cost_pattern: IslePattern::Alu(AluKind::Abs), commutes: false },
    VecBasisRule { name: "vec_unary_neg", kind: VecBasisKind::UnaryNeg, cost_pattern: IslePattern::Alu(AluKind::Sub), commutes: false },
    VecBasisRule { name: "vec_cmp_xor_zero_eq", kind: VecBasisKind::CmpXorZeroEq, cost_pattern: IslePattern::Cmp, commutes: true },
    VecBasisRule { name: "vec_cmp_ult_one_eq", kind: VecBasisKind::CmpUltOneEq, cost_pattern: IslePattern::Cmp, commutes: false },
    VecBasisRule { name: "vec_cmp_mask", kind: VecBasisKind::CmpMask, cost_pattern: IslePattern::Cmp, commutes: false },
    VecBasisRule { name: "vec_cmp_bool", kind: VecBasisKind::CmpBool, cost_pattern: IslePattern::Cmp, commutes: false },
    VecBasisRule { name: "vec_select_mask", kind: VecBasisKind::SelectMask, cost_pattern: IslePattern::Select, commutes: false },
    VecBasisRule { name: "vec_cast_identity", kind: VecBasisKind::CastIdentity, cost_pattern: IslePattern::Cast, commutes: false },
    VecBasisRule { name: "vec_mersenne_rem", kind: VecBasisKind::MersenneRem, cost_pattern: IslePattern::MersenneRem, commutes: false },
    VecBasisRule { name: "vec_barrett_div", kind: VecBasisKind::BarrettDiv, cost_pattern: IslePattern::BarrettDiv, commutes: false },
];
