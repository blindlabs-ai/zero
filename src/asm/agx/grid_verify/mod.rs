// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Unified verification for Apple M2 Max G14X AGX parallel grid kernels:
//! 1. Real `AgxDevice::dispatch_binarch` execution parity (`>= 32` lanes, 2048-word `tg_sram`,
//!    lockstep 32-lane `TgBarrier` waves) against an independent RVSDG wave evaluator over
//!    deterministic SplitMix64 inputs.
//! 2. Real Z3 raw-byte translation validation (`QF_ABV` for pure integer/bitwise/memory/tg/atomic
//!    kernels, `QF_AUFBV` with exact `fneg`/`fabs` BV ops and typed UFs when float/transcendental/
//!    SIMD/barrier ops are present) by decoding `art.agx_code` with `decode_agx_insn` and checking
//!    equivalence against the RVSDG per-lane semantics (`UNSAT` required, fail-closed).
//! 3. Self-sealing `ZICF0001` (`IsCompiledFromCert`) certificate bound to `raw_src`,
//!    `art.binarch_bytes`, and the live SMT2 obligation checked by Z3.

mod gpu_ops;
mod parity;
mod smt_agx;
mod smt_rvsdg;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::ir::{BufAccess, ElemTy, Function, Op};
use crate::tv::is_compiled_from::{IsCompiledFromCert, sha256_bytes};

use super::binarch::locate_agx_code;
use super::device_mem::{AgxBuffer, write_mem_fmt};
use super::grid_lower::CompiledAgxGridArtifact;
use super::grid_util::elem_ty_to_agx_fmt;
use super::isa::{AGX_FMT_I8, AGX_FMT_I16, AGX_FMT_U8, AGX_FMT_U16};
use super::lower::splitmix64_next;

pub(crate) use gpu_ops::gpu_sr_for_param_name;
pub use parity::verify_agx_grid_execution_parity;
pub use smt_agx::verify_agx_grid_z3_tv;
use smt_agx::verify_agx_grid_z3_tv_with_tier;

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
    pub uses_gpu_uf: bool,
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

    /// Honest proof-tier label (`none`, `qf_abv`, `qf_aufbv_gpu_uf`, or `qf_aufbv_fp_uf`).
    pub fn proof_tier(&self) -> &'static str {
        if !self.z3_icf {
            "none"
        } else if self.uses_float_uf {
            "qf_aufbv_fp_uf"
        } else if self.uses_gpu_uf {
            "qf_aufbv_gpu_uf"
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
    let (
        z3_icf,
        zicf_cert,
        smt2_bytes,
        loop_unroll_bound,
        complete_for_all_inputs,
        uses_float_uf,
        uses_gpu_uf,
    ) = if tv {
        let (cert, sbytes, bound, complete, fuf, guf) =
            verify_agx_grid_z3_tv_with_tier(func, art, raw_src)?;
        (true, Some(cert), sbytes, bound, complete, fuf, guf)
    } else {
        (false, None, 0, None, false, false, false)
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
        uses_gpu_uf,
        agx_code_sha256: sha256_bytes(&art.agx_code),
        binarch_sha256: sha256_bytes(&art.binarch_bytes),
    })
}

pub(super) fn collect_divisor_guards(func: &Function) -> (BTreeSet<u8>, BTreeSet<String>, BTreeSet<u8>) {
    let mut div_bufs = BTreeSet::new();
    let mut div_params = BTreeSet::new();
    let mut idx_bufs = BTreeSet::new();
    let mut root_arg_name = BTreeMap::new();
    if let Some(root) = func.regions.first() {
        for (idx, p) in func.params.iter().enumerate() {
            if let Some(&arg_id) = root.arguments.get(idx) {
                root_arg_name.insert(arg_id, p.name.clone());
            }
        }
    }
    for n in &func.nodes {
        match n.op {
            Op::Load { idx, .. } | Op::Store { idx, .. } => {
                if let Some(rn) = func.nodes.get(idx as usize)
                    && let Op::Load { buf, .. } = rn.op
                {
                    idx_bufs.insert(buf);
                }
            }
            Op::Div(_, b) | Op::Rem(_, b) if !n.ty.is_float() => {
                if let Some(rn) = func.nodes.get(b as usize) {
                    match rn.op {
                        Op::Load { buf, .. } => {
                            div_bufs.insert(buf);
                        }
                        Op::RegionArg { .. } => {
                            if let Some(nm) = root_arg_name.get(&b) {
                                div_params.insert(nm.clone());
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    (div_bufs, div_params, idx_bufs)
}

pub(super) fn build_uniform_values(
    func: &Function,
    art: &CompiledAgxGridArtifact,
    nx: usize,
    ny: usize,
    buf_elems: usize,
    div_params: &BTreeSet<String>,
    rng: &mut u64,
) -> Vec<u32> {
    let mut vals = Vec::with_capacity(art.uniform_params.len());
    for uname in &art.uniform_params {
        if uname.starts_with("len_buf") {
            vals.push(buf_elems as u32);
            continue;
        }
        let param_ty = func
            .params
            .iter()
            .find(|p| &p.name == uname)
            .map(|p| p.ty)
            .unwrap_or(ElemTy::U32);
        let sm = splitmix64_next(rng);
        let v = if param_ty.is_float() {
            let mag = ((sm & 15) + 1) as f32 * 0.25;
            let signed = if (sm & 16) != 0 { -mag } else { mag };
            signed.to_bits()
        } else if matches!(
            uname.as_str(),
            "n" | "n_cols" | "cols" | "width" | "len" | "size" | "count" | "len_x" | "nx"
        ) {
            nx as u32
        } else if matches!(uname.as_str(), "m" | "n_rows" | "rows" | "height" | "len_y" | "ny") {
            ny as u32
        } else if matches!(uname.as_str(), "k" | "k_dim" | "inner" | "steps" | "iters" | "depth") {
            4u32
        } else {
            let mut raw = ((sm & 0x3f) as i32) - 31;
            if raw == 0 && div_params.contains(uname) {
                raw = 3;
            } else if raw == 0 {
                raw = 7;
            }
            if param_ty.is_unsigned() {
                ((sm & 31) + 1) as u32
            } else {
                raw as u32
            }
        };
        vals.push(v);
    }
    vals
}

pub(super) fn build_input_buffer(
    elem_ty: ElemTy,
    access: BufAccess,
    count: usize,
    avoid_zero: bool,
    allow_extremes: bool,
    rng: &mut u64,
) -> AgxBuffer {
    let fmt = elem_ty_to_agx_fmt(elem_ty);
    let elem_bytes = match fmt {
        AGX_FMT_U8 | AGX_FMT_I8 => 1usize,
        AGX_FMT_U16 | AGX_FMT_I16 => 2usize,
        _ => 4usize,
    };
    let mut buf = AgxBuffer::zeroed(count * elem_bytes);
    for i in 0..count {
        let sm = splitmix64_next(rng);
        let v: u32 = match access {
            BufAccess::MutNoAlias => (0x5a00_0000u32).wrapping_add(i as u32),
            BufAccess::ReadOnly | BufAccess::LookupTable(_) => match elem_ty {
                ElemTy::F32 | ElemTy::F64 => {
                    if allow_extremes && i < 4 {
                        match i {
                            0 => if avoid_zero { 1.0f32.to_bits() } else { 0.0f32.to_bits() },
                            1 => 1.0f32.to_bits(),
                            2 => (-1.0f32).to_bits(),
                            _ => 0.5f32.to_bits(),
                        }
                    } else {
                        let mut x = ((sm & 63) as i32) - 31;
                        if x == 0 && avoid_zero {
                            x = 1;
                        }
                        ((x as f32) * 0.25).to_bits()
                    }
                }
                ElemTy::Bool => (sm & 1) as u32,
                ElemTy::I8 => {
                    let x = ((sm & 0x7f) as i8) - 63;
                    (if x == 0 && avoid_zero { 3 } else { x } as i32) as u32
                }
                ElemTy::U8 => {
                    let x = (sm & 0x7f) as u32;
                    if x == 0 && avoid_zero { 3 } else { x }
                }
                ElemTy::I16 => {
                    let x = ((sm & 0x7ff) as i32) - 1024;
                    (if x == 0 && avoid_zero { 5 } else { x }) as u32
                }
                ElemTy::U16 => {
                    let x = (sm & 0xfff) as u32;
                    if x == 0 && avoid_zero { 5 } else { x }
                }
                ElemTy::I32 | ElemTy::I64 => {
                    if allow_extremes && i < 5 {
                        match i {
                            0 => if avoid_zero { 1u32 } else { 0u32 },
                            1 => 1u32,
                            2 => u32::MAX,
                            3 => i32::MIN as u32,
                            _ => i32::MAX as u32,
                        }
                    } else {
                        let x = ((sm & 0xff) as i32) - 128;
                        (if x == 0 && avoid_zero { 7 } else { x }) as u32
                    }
                }
                _ => {
                    if allow_extremes && i < 3 {
                        match i {
                            0 => if avoid_zero { 1u32 } else { 0u32 },
                            1 => 1u32,
                            _ => u32::MAX,
                        }
                    } else {
                        let x = (sm & 0xff) as u32;
                        if x == 0 && avoid_zero { 7 } else { x }
                    }
                }
            },
        };
        let _ = write_mem_fmt(&mut buf.bytes, i, fmt, v);
    }
    buf
}
