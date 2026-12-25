// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Unified verification for Apple M2 Max G14X AGX parallel grid kernels:
//! 1. Real `AgxDevice::dispatch_binarch` execution parity (`>= 32` lanes) against an
//!    independent RVSDG reference evaluator over deterministic SplitMix64 inputs.
//! 2. Real Z3 raw-byte translation validation (`QF_ABV` for pure integer/bitwise/memory
//!    kernels, `QF_AUFBV` with exact `fneg`/`fabs` BV ops and IEEE-754 operator UFs when
//!    `f32` ops are present) by decoding `art.agx_code` with `decode_agx_insn` and checking
//!    equivalence against the RVSDG per-lane semantics (`UNSAT` required, fail-closed).
//! 3. Self-sealing `ZICF0001` (`IsCompiledFromCert`) certificate bound to `raw_src`,
//!    `art.binarch_bytes`, and the live SMT2 obligation checked by Z3.

mod parity;
mod smt_agx;
mod smt_rvsdg;

use std::fmt::Write as _;

use crate::ir::Function;
use crate::tv::is_compiled_from::{IsCompiledFromCert, sha256_bytes};

use super::binarch::locate_agx_code;
use super::grid_lower::CompiledAgxGridArtifact;

pub use parity::verify_agx_grid_execution_parity;
pub use smt_agx::verify_agx_grid_z3_tv;

/// Minimum SIMDgroup lane count enforced for AGX grid execution parity.
pub const AGX_GRID_MIN_PARITY_LANES: usize = 32;
/// Default 1D parity dispatch width (2 SIMDgroups x 32 lanes).
pub const AGX_GRID_DEFAULT_LANES_1D: usize = 64;
/// Default 2D parity edge length (8 x 8 = 64 lanes).
pub const AGX_GRID_DEFAULT_DIM_2D: usize = 8;
/// Default bounded loop unroll depth for single-level `Theta` Z3 TV.
pub const AGX_GRID_Z3_MAX_UNROLL: usize = 8;
/// Default bounded loop unroll depth for nested `Theta` Z3 TV.
pub const AGX_GRID_Z3_NESTED_UNROLL: usize = 4;
/// Fuel limit per lane in the independent RVSDG reference evaluator.
pub const AGX_GRID_REF_LOOP_FUEL: usize = 4096;
/// Canonical deterministic seed for CLI grid parity sweeps.
pub const AGX_GRID_DEFAULT_SEED: u64 = 0xA614_621D_0000_0001;

/// Receipt produced by `verify_agx_grid_full` (and `verify_agx_grid_z3_tv`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgxGridVerifyReceipt {
    pub fn_name: String,
    pub parity_lanes: usize,
    pub checked_elements: usize,
    pub z3_icf: bool,
    pub zicf_cert: Option<IsCompiledFromCert>,
    pub smt2_bytes: usize,
    pub loop_unroll_bound: Option<usize>,
    pub complete_for_all_inputs: bool,
    pub uses_float_uf: bool,
    pub agx_code_sha256: [u8; 32],
    pub binarch_sha256: [u8; 32],
}

impl AgxGridVerifyReceipt {
    /// Lowercase 64-char hex digest of the sealed `ZICF0001` cert, or `"none"`.
    pub fn zicf_sha256_hex(&self) -> String {
        match self.zicf_cert {
            Some(ref c) => agx_hex32(&c.cert_sha256),
            None => "none".to_owned(),
        }
    }

    /// Honest proof-tier label for CLI reporting (`none`, `qf_abv`, or `qf_aufbv_fp_uf`).
    pub fn proof_tier(&self) -> &'static str {
        if !self.z3_icf {
            "none"
        } else if self.uses_float_uf {
            "qf_aufbv_fp_uf"
        } else {
            "qf_abv"
        }
    }
}

/// Format a 32-byte SHA-256 digest as lowercase ASCII hex.
pub fn agx_hex32(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for &b in bytes {
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Fail-closed check that `art.binarch_bytes`'s `_agc.main` span equals `art.agx_code`.
pub(super) fn verify_binarch_matches_code(art: &CompiledAgxGridArtifact) -> Result<(), String> {
    let span = locate_agx_code(&art.binarch_bytes)?;
    let start = span
        .file_off
        .checked_add(span.main_rel)
        .ok_or("AGX binarch offset overflow")?;
    let end = span
        .file_off
        .checked_add(span.size)
        .ok_or("AGX binarch size overflow")?;
    let embedded = art
        .binarch_bytes
        .get(start..end)
        .ok_or("AGX binarch _agc.main span out of bounds")?;
    if embedded != art.agx_code.as_slice() {
        return Err(format!(
            "AGX binarch _agc.main bytes diverge from art.agx_code in {}",
            art.fn_name
        ));
    }
    Ok(())
}

/// Full verification entrypoint: runs `AgxDevice` 32+ lane execution parity AND (when `tv=true`)
/// live Z3 raw-byte translation validation + `ZICF0001` sealing.
pub fn verify_agx_grid_full(
    func: &Function,
    art: &CompiledAgxGridArtifact,
    raw_src: &[u8],
    seed: u64,
    tv: bool,
) -> Result<AgxGridVerifyReceipt, String> {
    let (parity_lanes, checked_elements) = verify_agx_grid_execution_parity(func, art, seed)?;
    let (z3_icf, zicf_cert, smt2_bytes, loop_unroll_bound, complete_for_all_inputs, uses_float_uf) =
        if tv {
            let (cert, sbytes, bound, complete, fuf) = verify_agx_grid_z3_tv(func, art, raw_src)?;
            (true, Some(cert), sbytes, bound, complete, fuf)
        } else {
            (false, None, 0, None, false, false)
        };
    Ok(AgxGridVerifyReceipt {
        fn_name: func.name.clone(),
        parity_lanes,
        checked_elements,
        z3_icf,
        zicf_cert,
        smt2_bytes,
        loop_unroll_bound,
        complete_for_all_inputs,
        uses_float_uf,
        agx_code_sha256: sha256_bytes(&art.agx_code),
        binarch_sha256: sha256_bytes(&art.binarch_bytes),
    })
}
