//! Declarative mini-ISLE typed instruction selector for `zero-asm`.

mod basis;
mod basis_gen;
mod batch_0d1d;
mod batch_0d1d_cfg;
mod batch_0d1d_cyclic;
mod batch_0d1d_kernels;
mod batch_0d1d_lcs;
mod batch_0d1d_scalar;
mod closed_loop;
mod cost;
mod gpr_plan;
mod lower;
mod lower_moves;
mod lower_regions;
mod lower_spill;
pub mod monoid_avx2;
pub mod overlap_lint;
mod patterns;
mod regalloc;
mod sgemm_avx2;
mod sgemm_avx512;
mod sgemm_common;
mod sgemm_detect;
mod simd;
mod simd_loop;
mod simd_loop_emit;
mod simd_loop_scalar;
mod simd_match;
mod simd_match_cmp;
mod simd_ntt;
mod u8_theta_map;
mod u8x32_batch;
pub mod vec_0d;

use crate::ir::{ArchProfile, DangerSignal, Function, RegMap, SafetyWitness};

pub use crate::ir::util::sequentialize_parallel_moves;
pub use basis::{VEC_BASIS_RULES, VecBasisKind, VecBasisRule, rule_basis_bytes};
pub use sgemm_detect::{build_sgemm_f32_const_ir, build_sgemm_f32_nt_const_ir};
pub use closed_loop::{
    DEFAULT_LOOP_SELECTOR_ORDER, VerifiedCompiledPath, check_ct_taint_non_interference,
    collect_packed_simd_candidates, count_uop_window_crossings, encode_and_verify_path,
    score_compiled_plan, select_iia_compiled_path, select_packed_simd_with_order,
    select_packed_simd_with_selector,
};
pub use cost::{
    CpuCostModel, CpuOpCost, LoopCandidate, Zen2Cost, score_loop_lowering,
    score_loop_lowering_for_profile, score_simd_candidate, select_best_loop_class,
    select_best_loop_class_for_profile, select_best_simd_class, select_rule_with_cost,
    zen2_op_cost,
};
pub use monoid_avx2::{MonoidAsmSummary, classify_monoid_avx2_summary, has_zero_d_lut8};
pub use overlap_lint::{OverlapViolation, check_isle_rules, check_isle_rules_all};
pub(crate) use patterns::push_lowered_block;
pub use patterns::{
    ArchGuard, DomainGuard, ISLE_RULES, IslePattern, IsleRule, LoweredBlock, LoweredFunction,
    LoweredInstr, LoweredOp, PackedSimdInfo, RuleAction, SelectedClass, UnaryKind, flip_cmp_kind,
    invert_cmp_kind, node_domain, select_rule,
};
pub use regalloc::{default_reg_map, packed_base_reg_map};
pub use vec_0d::{
    CountedBoundKind, DataFlow, EarlyExitPredKind, TripMode, VecPlan, VecRoute, classify_theta_0d,
};

use closed_loop::try_select_packed_simd_for_cpu;
use lower_regions::lower_general_rvsdg_with_stack_scratch;

fn check_reg_map(map: &RegMap) -> Result<(), DangerSignal> {
    if map.hot_spills > 0 || map.spills != map.stack_slots.len() {
        let b = map.profile.budget();
        return Err(DangerSignal::RegisterSpill {
            profile: map.profile,
            peak_gprs: map.peak_gprs,
            max_gprs: b.max_gprs,
            peak_vecs: map.peak_vecs,
            max_vecs: b.max_vecs,
        });
    }
    Ok(())
}

fn select_scalar_inner_with_scratch(
    func: &Function,
    safety: Option<&SafetyWitness>,
    reg_map: Option<&RegMap>,
    profile: ArchProfile,
    allow_stack_scratch: bool,
) -> Result<LoweredFunction, DangerSignal> {
    func.validate()?;
    if let Some(map) = reg_map {
        check_reg_map(map)?;
        return lower_general_rvsdg_with_stack_scratch(
            func,
            safety,
            map,
            profile,
            allow_stack_scratch,
        );
    }
    let owned_map = default_reg_map(func, profile)?;
    check_reg_map(&owned_map)?;
    lower_general_rvsdg_with_stack_scratch(func, safety, &owned_map, profile, allow_stack_scratch)
}

fn select_scalar_inner(
    func: &Function,
    safety: Option<&SafetyWitness>,
    reg_map: Option<&RegMap>,
    profile: ArchProfile,
) -> Result<LoweredFunction, DangerSignal> {
    select_scalar_inner_with_scratch(func, safety, reg_map, profile, true)
}

/// Scalar instruction selection with `StackScratch` explicitly disabled (for negative knockouts).
pub fn select_scalar_without_stack_scratch(
    func: &Function,
    safety: Option<&SafetyWitness>,
    reg_map: Option<&RegMap>,
    profile: ArchProfile,
) -> Result<LoweredFunction, DangerSignal> {
    select_scalar_inner_with_scratch(func, safety, reg_map, profile, false)
}

fn try_select_structured(
    func: &Function,
    safety: Option<&SafetyWitness>,
    target_cpu: crate::asm::target::TargetCpu,
    profile: ArchProfile,
    allow_evex: bool,
) -> Option<LoweredFunction> {
    let base_map = packed_base_reg_map(func, profile).ok()?;
    if !base_map.stack_slots.is_empty() {
        return None;
    }
    if allow_evex
        && target_cpu.spec().evex_512
        && let Some(evex) =
            sgemm_avx512::try_select_sgemm_avx512(func, safety, &base_map, target_cpu)
    {
        return Some(evex);
    }
    try_select_packed_simd_for_cpu(func, safety, &base_map, profile, target_cpu)
}

/// Returns `true` when structured vector/GEMM/monoid lowering accepts `func`
/// without entering the scalar fallback path.
#[must_use]
pub fn selects_structured_vec_or_gemm(
    func: &Function,
    safety: Option<&SafetyWitness>,
    profile: ArchProfile,
) -> bool {
    let target_cpu = match profile {
        ArchProfile::X86_64Avx512 => crate::asm::target::TargetCpu::XeonSkylake,
        _ => crate::asm::target::TargetCpu::Zen2,
    };
    let allow_evex = matches!(profile, ArchProfile::X86_64Avx512);
    if try_select_structured(func, safety, target_cpu, profile, allow_evex).is_some() {
        return true;
    }
    safety.is_none()
        && crate::opt::fixpoint::analyze_function(func)
            .ok()
            .is_some_and(|fix| {
                try_select_structured(func, Some(&fix.witness), target_cpu, profile, allow_evex)
                    .is_some()
            })
}

fn select_function_inner(
    func: &Function,
    safety: Option<&SafetyWitness>,
    reg_map: Option<&RegMap>,
    target_cpu: crate::asm::target::TargetCpu,
    profile: ArchProfile,
    allow_evex: bool,
) -> Result<LoweredFunction, DangerSignal> {
    func.validate()?;
    if let Some(map) = reg_map {
        check_reg_map(map)?;
    }
    if reg_map.is_none_or(|m| m.stack_slots.is_empty())
        && let Some(structured) =
            try_select_structured(func, safety, target_cpu, profile, allow_evex)
    {
        return Ok(structured);
    }
    select_scalar_inner(func, safety, reg_map, profile)
}

/// Runs declarative mini-ISLE instruction selection over an RVSDG `Function`.
pub fn select_function(
    func: &Function,
    safety: Option<&SafetyWitness>,
    reg_map: Option<&RegMap>,
    profile: ArchProfile,
) -> Result<LoweredFunction, DangerSignal> {
    select_function_inner(
        func,
        safety,
        reg_map,
        crate::asm::target::TargetCpu::Zen2,
        profile,
        false,
    )
}

/// Runs declarative mini-ISLE scalar instruction selection parameterized by `TargetCpu`
/// without attempting packed-SIMD / vector selector dispatch.
pub fn select_scalar_for_target_cpu(
    func: &Function,
    safety: Option<&SafetyWitness>,
    reg_map: Option<&RegMap>,
    target_cpu: crate::asm::target::TargetCpu,
) -> Result<LoweredFunction, DangerSignal> {
    select_scalar_inner(func, safety, reg_map, target_cpu.arch_profile())
}

/// Runs declarative mini-ISLE instruction selection parameterized by `TargetCpu`.
pub fn select_function_for_target_cpu(
    func: &Function,
    safety: Option<&SafetyWitness>,
    reg_map: Option<&RegMap>,
    target_cpu: crate::asm::target::TargetCpu,
) -> Result<LoweredFunction, DangerSignal> {
    select_function_inner(
        func,
        safety,
        reg_map,
        target_cpu,
        target_cpu.arch_profile(),
        true,
    )
}
