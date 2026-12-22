// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Unified `FormalTargetIsa` narrow-waist trait and generic proof-carrying
//! certification pipeline across x86-64/AVX2, ARM64/NEON, Apple Metal 4, and
//! Wasm32/SIMD128.
//!
//! Every target adapter composes directly on `zero`'s existing encoders,
//! executable machine models, live Z3 `QF_BV` translation validators, and
//! `ZICF0001` container sealers with zero duplicated instruction encoders.

pub mod adapters;
mod x86_eval;

pub use adapters::{AppleMetal4Isa, Arm64NeonIsa, Wasm32SimdIsa, X86_64Avx2Isa};

use crate::cli::icf_cli::{IcfVerifySummary, verify_icf_bytes};
use crate::ir::{EquivWitness, Function, Op};
use crate::tv::icf_pipeline::lower_rvsdg_to_canonical_spec;
use crate::tv::is_compiled_from::{IcfTarget, VerifiedZ3Witness};
use crate::tv::universal_compiler::{eval_rvsdg_scalar_i64, lower_rvsdg_scalar_with_select_smt64};

/// x86-64 lowered metadata retained for byte-decoded Z3 TV replay.
#[derive(Clone, Debug)]
pub struct X86CompiledPayload {
    pub opt_func: Function,
    pub witness: EquivWitness,
    pub code_len: usize,
    pub const_pool_len: usize,
}

/// Target-independent compiled artifact produced by [`FormalTargetIsa::compile_scalar`].
#[derive(Clone, Debug)]
pub struct CompiledIsaArtifact {
    pub isa_name: &'static str,
    pub target: IcfTarget,
    pub carrier_bits: u32,
    /// Raw executable machine bytes (`ARM64` words, `ZMTL0001`, Wasm ops, or `x86_64` code).
    pub code_bytes: Vec<u8>,
    /// Outer binary container bytes before ICF sealing (`ELF64`, `Mach-O`, `ZMTL0001`, `.wasm`).
    pub container_bytes: Vec<u8>,
    /// Optional human-readable shader projection (e.g. Metal 4 MSL source).
    pub aux_text: Option<String>,
    /// Scalar parameter count of the compiled RVSDG function.
    pub arity: usize,
    /// Optional x86-64 lowering metadata required for `verify_emitted_kernel_bytes`.
    pub x86_payload: Option<Box<X86CompiledPayload>>,
}

/// LCF-backed live Z3 `QF_BV` translation-validation proof for one artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IsaTvProof {
    pub smt2_bytes: Vec<u8>,
    pub verdict_unsat: bool,
    pub scope: &'static str,
    witness: VerifiedZ3Witness,
}

impl IsaTvProof {
    /// Construct a proof only after validating a non-empty SMT2 obligation
    /// containing `(assert` and `(check-sat)` paired with a live `unsat` verdict.
    pub fn from_live_unsat(smt2_bytes: Vec<u8>, scope: &'static str) -> Result<Self, String> {
        let witness = VerifiedZ3Witness::from_live_verdict(&smt2_bytes, true)?;
        Ok(Self {
            smt2_bytes,
            verdict_unsat: true,
            scope,
            witness,
        })
    }

    /// Borrow the underlying LCF-sealed [`VerifiedZ3Witness`].
    pub fn witness(&self) -> &VerifiedZ3Witness {
        &self.witness
    }
}

/// End-to-end receipt returned by [`certify_function_on_isa`].
#[derive(Clone, Debug)]
pub struct CertifiedIsaReceipt {
    pub isa_name: &'static str,
    pub target: IcfTarget,
    pub carrier_bits: u32,
    pub sealed_bytes: Vec<u8>,
    pub smt2_bytes_len: usize,
    pub probes_checked: usize,
    pub icf_summary: IcfVerifySummary,
    pub artifact: CompiledIsaArtifact,
}

/// Narrow-waist trait unifying compilation, concrete execution, live Z3 `QF_BV`
/// translation validation, and `ZICF0001` sealing across all target ISAs.
pub trait FormalTargetIsa {
    fn isa_name(&self) -> &'static str;
    fn icf_target(&self) -> IcfTarget;
    fn carrier_bits(&self) -> u32;
    fn compile_scalar(&self, func: &Function) -> Result<CompiledIsaArtifact, String>;
    fn eval_artifact(&self, art: &CompiledIsaArtifact, args: &[u64]) -> Result<u64, String>;
    fn verify_z3_tv(
        &self,
        func: &Function,
        art: &CompiledIsaArtifact,
    ) -> Result<IsaTvProof, String>;
    fn seal_icf(
        &self,
        func: &Function,
        art: &CompiledIsaArtifact,
        tv: &IsaTvProof,
        source_bytes: &[u8],
    ) -> Result<Vec<u8>, String>;
}

/// Canonical 64-bit `QF_BV` SMT-LIB2 specification expression over `p0..p{k-1}`.
pub fn canonical_scalar_smt64(func: &Function) -> Result<String, String> {
    let has_sel = func.regions[func.root_region]
        .nodes
        .iter()
        .any(|&nid| matches!(func.nodes[nid].op, Op::Cmp(..) | Op::Select { .. }));
    if has_sel {
        lower_rvsdg_scalar_with_select_smt64(func)
    } else {
        lower_rvsdg_to_canonical_spec(func)
    }
}

/// Exact bit-width projection for `Z/2^64` (`64`) or `Z/2^32` (`32`) carriers.
pub fn mask_for_carrier(val: u64, carrier_bits: u32) -> Result<u64, String> {
    match carrier_bits {
        64 => Ok(val),
        32 => Ok(val & 0xFFFF_FFFF),
        other => Err(format!("unsupported ISA carrier_bits: {other}")),
    }
}

/// Target-agnostic certification pipeline:
/// `compile_scalar -> live_eval_parity -> verify_z3_tv -> seal_icf -> verify_icf_bytes`.
pub fn certify_function_on_isa<T: FormalTargetIsa>(
    isa: &T,
    func: &Function,
    source_bytes: &[u8],
    probe_inputs: &[Vec<u64>],
) -> Result<CertifiedIsaReceipt, String> {
    let art = isa.compile_scalar(func)?;
    if art.target != isa.icf_target() {
        return Err(format!(
            "ISA `{}` target mismatch: artifact {:?} != trait {:?}",
            isa.isa_name(),
            art.target,
            isa.icf_target()
        ));
    }
    if art.carrier_bits != isa.carrier_bits() {
        return Err(format!(
            "ISA `{}` carrier_bits mismatch: artifact {} != trait {}",
            isa.isa_name(),
            art.carrier_bits,
            isa.carrier_bits()
        ));
    }

    for (idx, args) in probe_inputs.iter().enumerate() {
        let ref_u64 = eval_rvsdg_scalar_i64(func, args)?;
        let expected = mask_for_carrier(ref_u64, isa.carrier_bits())?;
        let actual = isa.eval_artifact(&art, args)?;
        if actual != expected {
            return Err(format!(
                "ISA `{}` live parity mismatch on probe {idx}: actual=0x{actual:016x} expected=0x{expected:016x}",
                isa.isa_name()
            ));
        }
    }

    let tv = isa.verify_z3_tv(func, &art)?;
    if !tv.verdict_unsat {
        return Err(format!(
            "ISA `{}` Z3 TV proof is not unsat",
            isa.isa_name()
        ));
    }

    let sealed_bytes = isa.seal_icf(func, &art, &tv, source_bytes)?;
    let icf_summary = verify_icf_bytes(&sealed_bytes, Some(source_bytes))?;
    if icf_summary.target != isa.icf_target() {
        return Err(format!(
            "ISA `{}` sealed ICF target mismatch: {:?} != {:?}",
            isa.isa_name(),
            icf_summary.target,
            isa.icf_target()
        ));
    }
    if !icf_summary.z3_unsat || !icf_summary.source_checked {
        return Err(format!(
            "ISA `{}` sealed ICF summary failed closed checks",
            isa.isa_name()
        ));
    }

    Ok(CertifiedIsaReceipt {
        isa_name: isa.isa_name(),
        target: isa.icf_target(),
        carrier_bits: isa.carrier_bits(),
        sealed_bytes,
        smt2_bytes_len: tv.smt2_bytes.len(),
        probes_checked: probe_inputs.len(),
        icf_summary,
        artifact: art,
    })
}
