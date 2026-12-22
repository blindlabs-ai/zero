#![forbid(unsafe_code)]

//! Sovereign Trusted Computing Base (`zero-tcb`) for the `zero` compiler and verifier.
//!
//! `zero-tcb` performs polynomial-time, fail-closed witness verification with zero
//! fixpoint search and zero external dependencies beyond `zero-ir`:
//! - `check_safety`: Inductive `ReducedState` + `ShadowEpoch` + `PackedDbm` verification.
//! - `check_rewrites`: `RewriteTrace` verification against SHA-256-locked Lean 4 theorems.
//! - `check_lowering`: `EquivWitness` + `RegMap` + `W^X` ELF64 / WASM32 binary checks.

pub mod check_lowering;
pub mod check_rewrites;
pub mod check_safety;

pub use check_lowering::check_lowering;
pub use check_rewrites::{
    ZERO_AXIOMS_SHA256, axiom_lean_spec, check_rewrites, sha256_hex, verify_zero_axioms_digest,
};
pub use check_safety::check_safety;

use crate::ir::{
    AluKind, BufAccess, DangerSignal, EquivWitness, MachineOp, Op, ProofTier, RewriteTrace,
    RvsdgModule, SafetyWitness, TrustBoundary,
};

/// Exact SHA-256 hex digest of `lean/ZeroTcbSpec.lean`
/// verified by Lean 4.36.0 + `lean4checker`.
pub const ZERO_TCB_SPEC_SHA256: &str =
    "6f3b9784b5f8ed6abc660721ce924d1ad4b5a7e246da8af9f9769c15e9dd998b";

/// Summary produced after `verify_all` discharges all safety, rewrite, and lowering checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TcbVerifiedProof {
    pub obligations_checked: usize,
    pub rewrite_steps_checked: usize,
    pub blocks_checked: usize,
    pub code_bytes_checked: usize,
    pub axioms_sha256: &'static str,
    pub proof_tier: ProofTier,
    pub trust_boundary: TrustBoundary,
}

fn scan_module_effects_and_floats(module: &RvsdgModule) -> (usize, bool) {
    let mut host_effects = 0usize;
    let mut has_float = false;
    for f in &module.functions {
        if f.params.iter().any(|p| p.ty.is_float())
            || f.bufs.iter().any(|b| b.elem_ty.is_float())
            || f.return_tys.iter().any(|t| t.is_float())
        {
            has_float = true;
        }
        for n in &f.nodes {
            if matches!(n.op, Op::HostEffect { .. }) {
                host_effects += 1;
            }
            if n.ty.is_float()
                || matches!(
                    n.op,
                    Op::ConstF32(_) | Op::ConstF64(_) | Op::Fma(..) | Op::FSqrt(_)
                )
            {
                has_float = true;
            }
        }
    }
    (host_effects, has_float)
}

fn derive_proof_tier(
    input_ir: &RvsdgModule,
    opt_ir: &RvsdgModule,
    equiv: &EquivWitness,
) -> (ProofTier, usize, bool) {
    let (in_host, in_float) = scan_module_effects_and_floats(input_ir);
    let (opt_host, opt_float) = scan_module_effects_and_floats(opt_ir);
    let mut host_effect_count = in_host + opt_host;
    let mut float_ops_present = in_float || opt_float;
    for blk in &equiv.blocks {
        for instr in &blk.instrs {
            match &instr.op {
                MachineOp::HostBarrier { .. } => {
                    if host_effect_count == 0 {
                        host_effect_count = 1;
                    }
                }
                MachineOp::SimdFma { .. }
                | MachineOp::Alu {
                    kind: AluKind::FAdd | AluKind::FSub | AluKind::FMul | AluKind::FDiv,
                    ..
                } => {
                    float_ops_present = true;
                }
                MachineOp::Load { elem_ty, .. }
                | MachineOp::Store { elem_ty, .. }
                | MachineOp::SpillStore { elem_ty, .. }
                | MachineOp::SpillLoad { elem_ty, .. }
                    if elem_ty.is_float() =>
                {
                    float_ops_present = true;
                }
                MachineOp::SimdPack { src_ty, dst_ty, .. }
                    if src_ty.is_float() || dst_ty.is_float() =>
                {
                    float_ops_present = true;
                }
                _ => {}
            }
        }
    }
    let proof_tier = if host_effect_count > 0 {
        ProofTier::MirBarrierSafety
    } else if float_ops_present {
        ProofTier::FloatApproxSafety
    } else {
        ProofTier::BitExactQFBV
    };
    (proof_tier, host_effect_count, float_ops_present)
}

/// Fail-closed end-to-end verification across safety, rewrite, and lowering witnesses.
pub fn verify_all(
    input_ir: &RvsdgModule,
    opt_ir: &RvsdgModule,
    safety: &SafetyWitness,
    rewrites: &RewriteTrace,
    equiv: &EquivWitness,
) -> Result<TcbVerifiedProof, DangerSignal> {
    input_ir.validate()?;
    opt_ir.validate()?;

    let obligations_checked = check_safety(input_ir, safety)?;
    let rewrite_steps_checked = check_rewrites(input_ir, opt_ir, safety, rewrites)?;
    let (blocks_checked, code_bytes_checked) = check_lowering(opt_ir, equiv)?;

    let requires_caller_noalias = opt_ir.functions.get(opt_ir.entry).is_some_and(|f| {
        f.bufs.len() > 1 && f.bufs.iter().any(|b| b.access == BufAccess::MutNoAlias)
    });
    let (proof_tier, host_effect_count, float_ops_present) =
        derive_proof_tier(input_ir, opt_ir, equiv);
    let trust_boundary = TrustBoundary {
        tcb_def_init_checked: true,
        no_opcode_punning: true,
        packed_dbm_active: true,
        requires_caller_noalias,
        max_gprs_certified: equiv.profile.budget().max_gprs,
        byte_tv_domain: "tcb_opcode_class_plus_optional_z3_qf_bv_bytes".to_owned(),
        lean_refinement_mode: "spec_sha256_plus_differential_conformance".to_owned(),
        axioms_sha256: ZERO_AXIOMS_SHA256.to_owned(),
        tcb_spec_sha256: ZERO_TCB_SPEC_SHA256.to_owned(),
        proof_tier,
        vex_opcode_checked: true,
        host_effect_count,
        float_ops_present,
    };

    Ok(TcbVerifiedProof {
        obligations_checked,
        rewrite_steps_checked,
        blocks_checked,
        code_bytes_checked,
        axioms_sha256: ZERO_AXIOMS_SHA256,
        proof_tier,
        trust_boundary,
    })
}
