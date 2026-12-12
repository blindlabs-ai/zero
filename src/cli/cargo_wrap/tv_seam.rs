//! Witness-first translation-validation seam (`W13_B -> W13_C`, `+0` TCB).
//!
//! `verify_tv_bounded` fails closed by default (`ZERO_WRAP_TV` unset or `"strict"`):
//! it runs the untrusted-witness local bisimulation first, rejects `Counterexample`
//! immediately without fallback, only falls back to bounded whole-function byte TV on
//! `Unknown` / `UnsupportedIr` / `LoweringStructure`, and never splices an unproven
//! kernel. Only explicit `ZERO_WRAP_TV=0|off` disables TV (stamping `TV_DISABLED_DOMAIN`).

#![forbid(unsafe_code)]

use std::env;

use crate::cli::archive::{run_tv_bounded_wall, verify_x86_bundle_tv_bounded};
use crate::cli::{CertifiedArtifact, CertifiedFunctionBundle};
use crate::tv::smt2::{TvError, TvVerdict};
use crate::tv::witness_bisim::{WitnessBisimReceipt, emit_untrusted_witness, verify_with_witness};

/// Z3 per-query budget for witness bisimulation (leaves `20s+` for `fallback_bytes`).
pub const WITNESS_TV_TIMEOUT_MS: u64 = 2_500;
/// `byte_tv_domain` label reserved for proofs produced by `verify_with_witness`.
pub const WITNESS_TV_DOMAIN: &str = "z3_witness_bisim_unsat";
/// `byte_tv_domain` label stamped when TV is explicitly disabled via `ZERO_WRAP_TV=0|off`.
pub const TV_DISABLED_DOMAIN: &str = "tv_disabled_by_env";
/// `byte_tv_domain` label stamped when `ZERO_ALLOW_FP_ASSOC=1` opts a `FloatApproxSafety`
/// kernel into TCB-verified structural/bounds/ELF64 safety without bit-exact Z3 equivalence.
pub const FP_ASSOC_OPT_IN_DOMAIN: &str = "fp_assoc_opt_in_tcb_structural";

fn witness_first(bundle: &CertifiedFunctionBundle) -> Result<WitnessBisimReceipt, TvError> {
    let (CertifiedArtifact::X86Object(c) | CertifiedArtifact::X86Exec(c)) = &bundle.artifact else {
        return Err(TvError::UnsupportedIr("witness TV needs x86_64".to_owned()));
    };
    let ir = &bundle.opt.optimized.func;
    let witness = emit_untrusted_witness(ir, &bundle.lowered, &c.witness)?;
    verify_with_witness(ir, &c.elf_bytes, &witness, WITNESS_TV_TIMEOUT_MS)
}

fn witness_first_bounded(
    bundle: &CertifiedFunctionBundle,
) -> Result<Result<WitnessBisimReceipt, TvError>, String> {
    let probe = bundle.clone();
    run_tv_bounded_wall(move || Ok(witness_first(&probe)))
}

fn fallback_bytes(bundle: &mut CertifiedFunctionBundle) -> Result<(), String> {
    verify_x86_bundle_tv_bounded(bundle).map(|_| ())
}

/// Verifies `bundle` fail-closed (witness bisimulation first) using injected stages.
/// Returns `Some(total_z3_ms)` iff `witness_fn` returned `ProvenEquivalent`.
pub fn verify_tv_bounded_with(
    bundle: &mut CertifiedFunctionBundle,
    witness_fn: impl FnOnce(
        &CertifiedFunctionBundle,
    ) -> Result<Result<WitnessBisimReceipt, TvError>, String>,
    fallback_fn: impl FnOnce(&mut CertifiedFunctionBundle) -> Result<(), String>,
) -> Result<Option<u64>, String> {
    let tv_mode = env::var("ZERO_WRAP_TV").unwrap_or_default();
    if tv_mode == "0" || tv_mode == "off" {
        bundle.proof.trust_boundary.byte_tv_domain = TV_DISABLED_DOMAIN.to_owned();
        return Ok(None);
    }
    if bundle.proof.trust_boundary.proof_tier == crate::ir::ProofTier::FloatApproxSafety
        && super::args::allow_fp_assoc_enabled()
    {
        bundle.proof.trust_boundary.byte_tv_domain = FP_ASSOC_OPT_IN_DOMAIN.to_owned();
        return Ok(None);
    }
    let name = bundle.opt.optimized.func.name.clone();
    match witness_fn(bundle)? {
        Ok(r) => match r.verdict {
            TvVerdict::ProvenEquivalent => {
                bundle.proof.trust_boundary.byte_tv_domain = WITNESS_TV_DOMAIN.to_owned();
                return Ok(Some(r.total_z3_ms));
            }
            TvVerdict::Counterexample(m) => {
                return Err(format!("witness_bisim counterexample for {name}: {m}"));
            }
            TvVerdict::Unknown(_) => {}
        },
        Err(TvError::UnsupportedIr(_) | TvError::LoweringStructure(_)) => {}
        Err(e) => return Err(format!("witness_bisim failed for {name}: {e}")),
    }
    fallback_fn(bundle)?;
    Ok(None)
}

/// Verifies `bundle` fail-closed by default (witness bisimulation first, then bounded byte TV).
pub fn verify_tv_bounded(bundle: &mut CertifiedFunctionBundle) -> Result<Option<u64>, String> {
    verify_tv_bounded_with(bundle, witness_first_bounded, fallback_bytes)
}
