// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Unified RVSDG -> Multi-Target Formal Computer Compiler & Single-Axiom Certifier.
//!
//! Compiles ONE `zero::ir::Function` RVSDG directly into executable target computers:
//! - ARM64 Mach-O (`Arm64Machine`, `MH_MAGIC_64`, `CPU_TYPE_ARM64`)
//! - Apple Metal 4 GPU (`MetalGpuMachine`, `ZMTL0001` + MSL 4.0)
//! - WebAssembly 32 + SIMD128 (`Wasm32Machine`, W3C `.wasm` module)
//!
//! Submodules (all `< 40 KiB`):
//! - `mod.rs`: scalar `i64` + `Op::Cmp`/`Op::Select` + `Author != Judge` Metal 4 ring-quotient TV.
//! - `theta_loop.rs`: bounded counted `Op::Theta` (and `Gamma`-guarded `Theta`) loops.
//! - `simd_mac.rs`: 128-bit 8x `i16` SIMD vector MAC (`NEON MLA.8H == Metal MacI16+SimdSumI16 == Wasm i16x8`).
//! - `nd_tile_tv.rs`: 4-ISA `QF_BV` `ZICF0001` TV for equality-scan (`u16x16`, `u32x8`, `u64x4`) and Nd kernels.

pub mod nd_tile_tv;
pub mod simd_mac;
pub mod theta_loop;

pub use nd_tile_tv::{
    NdTileIcfReceipt, build_eq_scan_tv_smt2, build_nd_kernel_tv_smt2, certify_eq_scan_on_isa,
    certify_nd_kernel_on_isa, verify_eq_scan_z3_tv,
};
pub use simd_mac::{
    CertifiedSimdMac8HBundle, certify_simd_mac8h_all_targets, compile_simd_mac8h_arm64,
    compile_simd_mac8h_metal, compile_simd_mac8h_wasm32, eval_simd_mac8h_ref,
    verify_simd_mac8h_all_z3,
};
pub use theta_loop::{
    CertifiedLoopBundle, certify_theta_loop_targets, compile_theta_to_arm64_macho,
    compile_theta_to_wasm32_module, eval_rvsdg_theta_i64, verify_theta_step_arm64_z3,
    verify_theta_step_wasm32_z3,
};

use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Command, Stdio};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionKind};
use crate::tv::arm64_machine::{
    Arm64Op, build_minimal_macho_arm64, encode_arm64_op, verify_arm64_machine_z3,
};
use crate::tv::icf_pipeline::lower_rvsdg_to_canonical_spec;
use crate::tv::is_compiled_from::{
    IcfTarget, IsCompiledFromCert, VerifiedZ3Witness, append_macho_icf_trailer,
    append_wasm_icf_section, append_zmtl_icf_trailer,
};
use crate::tv::metal_machine::{
    MetalOp, build_zmtl_container, decode_zmtl_container, emit_metal4_msl,
};
use crate::tv::smt2::resolve_z3_executable;
use crate::tv::wasm32_machine::{
    WasmExecOp, build_wasm32_module, encode_wasm_op, verify_wasm32_machine_z3,
};

pub(crate) const ARM_REG_ONE: u8 = 27;
pub(crate) const ARM_REG_CMP_TMP: u8 = 28;
const MTL_REG_ONE: u8 = 29;
const MTL_REG_ZERO: u8 = 30;
const MTL_REG_RET_ZERO: u8 = 31;

/// Shared zero-dependency Z3 `QF_BV` subprocess oracle returning `true` iff `unsat`.
pub fn run_z3_smt2_unsat(smt: &str) -> Result<bool, String> {
    let z3_bin = resolve_z3_executable();
    let mut child = Command::new(z3_bin)
        .args(["-in", "-smt2", "-T:15"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn z3: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(smt.as_bytes())
            .map_err(|e| format!("write smt2: {e}"))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("wait z3: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    Ok(stdout.lines().next() == Some("unsat"))
}

pub(crate) fn eval_cmp_u64(kind: CmpKind, a: u64, b: u64) -> bool {
    match kind {
        CmpKind::Eq => a == b,
        CmpKind::Ne => a != b,
        CmpKind::Lt => (a as i64) < (b as i64),
        CmpKind::Le => (a as i64) <= (b as i64),
        CmpKind::Gt => (a as i64) > (b as i64),
        CmpKind::Ge => (a as i64) >= (b as i64),
        CmpKind::Ult => a < b,
        CmpKind::Ule => a <= b,
        CmpKind::Ugt => a > b,
        CmpKind::Uge => a >= b,
    }
}

pub(crate) fn smt_cmp_bv(kind: CmpKind, a: &str, b: &str) -> String {
    match kind {
        CmpKind::Eq => format!("(= {a} {b})"),
        CmpKind::Ne => format!("(distinct {a} {b})"),
        CmpKind::Lt => format!("(bvslt {a} {b})"),
        CmpKind::Le => format!("(bvsle {a} {b})"),
        CmpKind::Gt => format!("(bvsgt {a} {b})"),
        CmpKind::Ge => format!("(bvsge {a} {b})"),
        CmpKind::Ult => format!("(bvult {a} {b})"),
        CmpKind::Ule => format!("(bvule {a} {b})"),
        CmpKind::Ugt => format!("(bvugt {a} {b})"),
        CmpKind::Uge => format!("(bvuge {a} {b})"),
    }
}

fn check_pure_scalar_rvsdg(func: &Function) -> Result<usize, String> {
    func.validate()
        .map_err(|e| format!("invalid RVSDG function: {e:?}"))?;
    let root = func
        .regions
        .get(func.root_region)
        .ok_or_else(|| "missing root region in RVSDG function".to_string())?;
    if !func.bufs.is_empty() || func.regions.len() != 1 || root.kind != RegionKind::Root {
        return Err("universal compiler requires a single-region pure scalar RVSDG".into());
    }
    if func.params.len() > 8 || root.arguments.len() != func.params.len() {
        return Err(format!("universal compiler supports <= 8 params, got {}", func.params.len()));
    }
    if root.results.len() != 1 || func.return_tys.len() != 1 || func.return_tys[0] != ElemTy::I64 {
        return Err("universal compiler requires 1 i64 result".into());
    }
    for param in &func.params {
        if param.ty != ElemTy::I64 || param.buf.is_some() {
            return Err("universal compiler requires pure ElemTy::I64 parameters".into());
        }
    }
    Ok(func.params.len())
}

fn has_cmp_or_select(func: &Function) -> bool {
    func.regions[func.root_region]
        .nodes
        .iter()
        .any(|&nid| matches!(func.nodes[nid].op, Op::Cmp(..) | Op::Select { .. }))
}

/// Returns `true` iff every node in `func` lies in the unconditional `Z/2^64 -> Z/2^32`
/// ring-homomorphic subalgebra (`ConstInt`, `Add`, `Sub`, `Mul`, `BitAnd`, `BitOr`, `BitXor`).
pub fn is_metal_exact_ring_homomorphic(func: &Function) -> bool {
    func.regions[func.root_region].nodes.iter().all(|&nid| {
        matches!(
            func.nodes[nid].op,
            Op::RegionArg { .. }
                | Op::ConstInt(_)
                | Op::Add(..)
                | Op::Sub(..)
                | Op::Mul(..)
                | Op::BitAnd(..)
                | Op::BitOr(..)
                | Op::BitXor(..)
        )
    })
}

pub(crate) fn eval_region_nodes(
    func: &Function,
    region_id: usize,
    arg_vals: &[u64],
    vals: &mut BTreeMap<NodeId, u64>,
) -> Result<(), String> {
    let region = &func.regions[region_id];
    for (idx, &arg_id) in region.arguments.iter().enumerate() {
        vals.insert(arg_id, *arg_vals.get(idx).ok_or("region arg index OOB")?);
    }
    for &nid in &region.nodes {
        let v = match func.nodes[nid].op {
            Op::RegionArg { index, .. } => *arg_vals.get(index).ok_or("arg index OOB")?,
            Op::ConstInt(c) => c as u64,
            Op::Add(a, b) => vals[&a].wrapping_add(vals[&b]),
            Op::Sub(a, b) => vals[&a].wrapping_sub(vals[&b]),
            Op::Mul(a, b) => vals[&a].wrapping_mul(vals[&b]),
            Op::BitAnd(a, b) => vals[&a] & vals[&b],
            Op::BitOr(a, b) => vals[&a] | vals[&b],
            Op::BitXor(a, b) => vals[&a] ^ vals[&b],
            Op::Shl(a, b) => vals[&a].wrapping_shl((vals[&b] & 63) as u32),
            Op::Ushr(a, b) => vals[&a].wrapping_shr((vals[&b] & 63) as u32),
            Op::Cmp(kind, a, b) => u64::from(eval_cmp_u64(kind, vals[&a], vals[&b])),
            Op::Select { cond, t_val, f_val } => {
                if vals[&cond] != 0 { vals[&t_val] } else { vals[&f_val] }
            }
            ref other => return Err(format!("unsupported RVSDG op in universal compiler: {other:?}")),
        };
        vals.insert(nid, v);
    }
    Ok(())
}

/// Exact reference scalar evaluator for pure `i64` RVSDG functions (mod `2^64`),
/// including `Op::Cmp` and `Op::Select`.
pub fn eval_rvsdg_scalar_i64(func: &Function, args: &[u64]) -> Result<u64, String> {
    let arity = check_pure_scalar_rvsdg(func)?;
    if args.len() != arity {
        return Err(format!("expected {arity} args, got {}", args.len()));
    }
    let mut vals: BTreeMap<NodeId, u64> = BTreeMap::new();
    eval_region_nodes(func, func.root_region, args, &mut vals)?;
    vals.get(&func.regions[func.root_region].results[0])
        .copied()
        .ok_or_else(|| "missing RVSDG result binding".to_string())
}

pub(crate) fn emit_arm64_const_u64(rd: u8, val: u64, ops: &mut Vec<Arm64Op>) {
    ops.push(Arm64Op::Movz { rd, imm16: (val & 0xFFFF) as u16, hw: 0 });
    for hw in 1u8..4 {
        let chunk = ((val >> (u32::from(hw) * 16)) & 0xFFFF) as u16;
        if chunk != 0 {
            ops.push(Arm64Op::Movk { rd, imm16: chunk, hw });
        }
    }
}

pub(crate) fn emit_arm64_scalar_op(
    func: &Function,
    nid: NodeId,
    rd: u8,
    reg_map: &BTreeMap<NodeId, u8>,
    cmp_map: &mut BTreeMap<NodeId, (CmpKind, u8, u8)>,
    ops: &mut Vec<Arm64Op>,
) -> Result<(), String> {
    match func.nodes[nid].op {
        Op::ConstInt(c) => emit_arm64_const_u64(rd, c as u64, ops),
        Op::Add(a, b) => ops.push(Arm64Op::Add { rd, rn: reg_map[&a], rm: reg_map[&b], set_flags: false }),
        Op::Sub(a, b) => ops.push(Arm64Op::Sub { rd, rn: reg_map[&a], rm: reg_map[&b], set_flags: false }),
        Op::Mul(a, b) => ops.push(Arm64Op::Mul { rd, rn: reg_map[&a], rm: reg_map[&b] }),
        Op::BitAnd(a, b) => ops.push(Arm64Op::And { rd, rn: reg_map[&a], rm: reg_map[&b] }),
        Op::BitOr(a, b) => ops.push(Arm64Op::Orr { rd, rn: reg_map[&a], rm: reg_map[&b] }),
        Op::BitXor(a, b) => ops.push(Arm64Op::Eor { rd, rn: reg_map[&a], rm: reg_map[&b] }),
        Op::Shl(a, b) => ops.push(Arm64Op::Lslv { rd, rn: reg_map[&a], rm: reg_map[&b] }),
        Op::Ushr(a, b) => ops.push(Arm64Op::Lsrv { rd, rn: reg_map[&a], rm: reg_map[&b] }),
        Op::Cmp(kind, a, b) => {
            let cond = match kind {
                CmpKind::Eq => 0u8,
                CmpKind::Ne => 1u8,
                other => return Err(format!("ARM64 scalar TV Cmp supports Eq/Ne, got {other:?}")),
            };
            let (ra, rb) = (reg_map[&a], reg_map[&b]);
            ops.push(Arm64Op::Movz { rd: ARM_REG_ONE, imm16: 1, hw: 0 });
            ops.push(Arm64Op::Sub { rd: ARM_REG_CMP_TMP, rn: ra, rm: rb, set_flags: true });
            ops.push(Arm64Op::Csel { rd, rn: ARM_REG_ONE, rm: 31, cond });
            cmp_map.insert(nid, (kind, ra, rb));
        }
        Op::Select { cond, t_val, f_val } => {
            let (rt, rf) = (reg_map[&t_val], reg_map[&f_val]);
            let (ra, rb, cc) = match cmp_map.get(&cond).copied() {
                Some((CmpKind::Eq, ca, cb)) => (ca, cb, 0u8),
                Some((CmpKind::Ne, ca, cb)) => (ca, cb, 1u8),
                _ => (reg_map[&cond], 31u8, 1u8),
            };
            ops.push(Arm64Op::Sub { rd: ARM_REG_CMP_TMP, rn: ra, rm: rb, set_flags: true });
            ops.push(Arm64Op::Csel { rd, rn: rt, rm: rf, cond: cc });
        }
        ref other => return Err(format!("unsupported RVSDG op for ARM64: {other:?}")),
    }
    Ok(())
}

/// Compile a pure `i64` RVSDG function (incl. `Op::Cmp`/`Op::Select`) to ARM64 words + Mach-O image.
pub fn compile_rvsdg_to_arm64_macho(func: &Function) -> Result<(Vec<u8>, Vec<u8>), String> {
    let arity = check_pure_scalar_rvsdg(func)?;
    let root = &func.regions[func.root_region];
    let mut reg_map: BTreeMap<NodeId, u8> = BTreeMap::new();
    let mut cmp_map: BTreeMap<NodeId, (CmpKind, u8, u8)> = BTreeMap::new();
    for (i, &arg_id) in root.arguments.iter().enumerate() {
        reg_map.insert(arg_id, i as u8);
    }
    let mut next_reg: u8 = (arity as u8).max(8);
    let mut ops: Vec<Arm64Op> = Vec::new();
    for &nid in &root.nodes {
        if matches!(func.nodes[nid].op, Op::RegionArg { .. }) {
            continue;
        }
        if next_reg >= ARM_REG_ONE {
            return Err("RVSDG exceeds straight-line ARM64 scratch register budget (X8..X26)".into());
        }
        let rd = next_reg;
        next_reg += 1;
        emit_arm64_scalar_op(func, nid, rd, &reg_map, &mut cmp_map, &mut ops)?;
        reg_map.insert(nid, rd);
    }
    let res_reg = reg_map[&root.results[0]];
    if res_reg != 0 {
        ops.push(Arm64Op::Add { rd: 0, rn: res_reg, rm: 31, set_flags: false });
    }
    ops.push(Arm64Op::Ret);
    let mut code = Vec::with_capacity(ops.len() * 4);
    for op in ops {
        code.extend_from_slice(&encode_arm64_op(op)?);
    }
    Ok((code.clone(), build_minimal_macho_arm64(&code)))
}

/// Compile a pure scalar RVSDG function (32-bit lane projection, incl. predicated `Select`)
/// to Apple Metal 4 `ZMTL0001` + MSL 4.0 + `((_ extract 31 0) spec64)` projection description.
pub fn compile_rvsdg_to_metal_zmtl(func: &Function) -> Result<(Vec<u8>, String, String), String> {
    let arity = check_pure_scalar_rvsdg(func)?;
    let root = &func.regions[func.root_region];
    let use_pred = has_cmp_or_select(func);
    let mut reg_map: BTreeMap<NodeId, u8> = BTreeMap::new();
    let mut cmp_map: BTreeMap<NodeId, (CmpKind, u8, u8)> = BTreeMap::new();
    for (i, &arg_id) in root.arguments.iter().enumerate() {
        reg_map.insert(arg_id, i as u8);
    }
    let mut next_reg: u8 = (arity as u8).max(8);
    let reg_limit = if use_pred { MTL_REG_ONE } else { 32 };
    let mut ops: Vec<MetalOp> = Vec::new();
    if use_pred {
        ops.push(MetalOp::ConstI32 { rd: MTL_REG_ZERO, imm: 0 });
        ops.push(MetalOp::ConstI32 { rd: MTL_REG_ONE, imm: 1 });
    }
    for &nid in &root.nodes {
        if matches!(func.nodes[nid].op, Op::RegionArg { .. }) {
            continue;
        }
        if next_reg >= reg_limit {
            return Err("RVSDG exceeds Metal 4 register lane file".into());
        }
        let rd = next_reg;
        next_reg += 1;
        match func.nodes[nid].op {
            Op::ConstInt(c) => ops.push(MetalOp::ConstI32 { rd, imm: c as i32 }),
            Op::Add(a, b) => ops.push(MetalOp::AddI32 { rd, ra: reg_map[&a], rb: reg_map[&b] }),
            Op::Sub(a, b) => ops.push(MetalOp::SubI32 { rd, ra: reg_map[&a], rb: reg_map[&b] }),
            Op::Mul(a, b) => ops.push(MetalOp::MulI32 { rd, ra: reg_map[&a], rb: reg_map[&b] }),
            Op::BitAnd(a, b) => ops.push(MetalOp::AndI32 { rd, ra: reg_map[&a], rb: reg_map[&b] }),
            Op::BitOr(a, b) => ops.push(MetalOp::OrI32 { rd, ra: reg_map[&a], rb: reg_map[&b] }),
            Op::BitXor(a, b) => ops.push(MetalOp::XorI32 { rd, ra: reg_map[&a], rb: reg_map[&b] }),
            Op::Shl(a, b) => ops.push(MetalOp::ShlI32 { rd, ra: reg_map[&a], rb: reg_map[&b] }),
            Op::Ushr(a, b) => ops.push(MetalOp::LshrI32 { rd, ra: reg_map[&a], rb: reg_map[&b] }),
            Op::Cmp(kind, a, b) => {
                if !matches!(kind, CmpKind::Eq | CmpKind::Ne) {
                    return Err(format!("Metal 4 scalar Cmp supports Eq/Ne, got {kind:?}"));
                }
                if next_reg >= reg_limit {
                    return Err("Metal 4 cmp diff register overflow".into());
                }
                let diff = next_reg;
                next_reg += 1;
                let (ra, rb) = (reg_map[&a], reg_map[&b]);
                let (init_r, ovr_r) = if kind == CmpKind::Eq {
                    (MTL_REG_ZERO, MTL_REG_ONE)
                } else {
                    (MTL_REG_ONE, MTL_REG_ZERO)
                };
                ops.push(MetalOp::SubI32 { rd: diff, ra, rb });
                ops.push(MetalOp::AddI32 { rd, ra: init_r, rb: MTL_REG_ZERO });
                ops.push(MetalOp::PredMaskEqZero { rs: diff });
                ops.push(MetalOp::AddI32 { rd, ra: ovr_r, rb: MTL_REG_ZERO });
                ops.push(MetalOp::ResetMask);
                cmp_map.insert(nid, (kind, ra, rb));
            }
            Op::Select { cond, t_val, f_val } => {
                let (rt, rf) = (reg_map[&t_val], reg_map[&f_val]);
                let (init_r, ovr_r, pred_r) = match cmp_map.get(&cond).copied() {
                    Some((CmpKind::Eq, ca, cb)) => {
                        if next_reg >= reg_limit {
                            return Err("Metal 4 select diff register overflow".into());
                        }
                        let diff = next_reg;
                        next_reg += 1;
                        ops.push(MetalOp::SubI32 { rd: diff, ra: ca, rb: cb });
                        (rf, rt, diff)
                    }
                    Some((CmpKind::Ne, ca, cb)) => {
                        if next_reg >= reg_limit {
                            return Err("Metal 4 select diff register overflow".into());
                        }
                        let diff = next_reg;
                        next_reg += 1;
                        ops.push(MetalOp::SubI32 { rd: diff, ra: ca, rb: cb });
                        (rt, rf, diff)
                    }
                    _ => (rt, rf, reg_map[&cond]),
                };
                ops.push(MetalOp::AddI32 { rd, ra: init_r, rb: MTL_REG_ZERO });
                ops.push(MetalOp::PredMaskEqZero { rs: pred_r });
                ops.push(MetalOp::AddI32 { rd, ra: ovr_r, rb: MTL_REG_ZERO });
                ops.push(MetalOp::ResetMask);
            }
            ref other => return Err(format!("unsupported RVSDG op for Metal 4: {other:?}")),
        }
        reg_map.insert(nid, rd);
    }
    let res_reg = reg_map[&root.results[0]];
    if res_reg != 0 {
        ops.push(MetalOp::ConstI32 { rd: MTL_REG_RET_ZERO, imm: 0 });
        ops.push(MetalOp::AddI32 { rd: 0, ra: res_reg, rb: MTL_REG_RET_ZERO });
    }
    ops.push(MetalOp::Ret);
    let zmtl = build_zmtl_container(4096, &ops)?;
    let msl = emit_metal4_msl("zero_universal_kernel", &ops);
    let spec64 = if use_pred {
        lower_rvsdg_scalar_with_select_smt64(func)?
    } else {
        lower_rvsdg_to_canonical_spec(func)?
    };
    Ok((zmtl, msl, format!("((_ extract 31 0) {spec64})")))
}

/// Independent `Author != Judge` Z3 `QF_BV` verifier proving decoded `ZMTL0001` bytecode
/// equals `((_ extract 31 0) canonical_smt64)` directly over 64-bit parameters `p0..p{k-1}`.
/// When `assume_u32_inputs == false`, `p{i}` are unrestricted `(_ BitVec 64)` values.
/// When `assume_u32_inputs == true`, the upper 32 bits of each input `p{i}` are constrained to `0`.
pub fn verify_metal_ring_quotient_z3(
    func: &Function,
    zmtl_bytes: &[u8],
    assume_u32_inputs: bool,
) -> Result<(bool, String), String> {
    let arity = check_pure_scalar_rvsdg(func)?;
    let spec64 = if has_cmp_or_select(func) {
        lower_rvsdg_scalar_with_select_smt64(func)?
    } else {
        lower_rvsdg_to_canonical_spec(func)?
    };
    let (_, ops) = decode_zmtl_container(zmtl_bytes)?;
    let mut smt = String::with_capacity(2048);
    smt.push_str("(set-logic QF_BV)\n");
    for i in 0..arity {
        smt.push_str(&format!("(declare-const p{i} (_ BitVec 64))\n"));
        if assume_u32_inputs {
            smt.push_str(&format!("(assert (= ((_ extract 63 32) p{i}) #x00000000))\n"));
        }
    }
    let mut r32: Vec<String> = (0..32)
        .map(|i| if i < arity { format!("((_ extract 31 0) p{i})") } else { "#x00000000".into() })
        .collect();
    let mut guard: Option<String> = None;
    let mut step_id = 0usize;
    let mut saw_ret = false;
    for op in ops {
        let mut set_reg = |rd: u8, raw_expr: String, r32: &mut [String]| {
            let old = r32[usize::from(rd)].clone();
            let expr = match &guard {
                Some(g) => format!("(ite {g} {raw_expr} {old})"),
                None => raw_expr,
            };
            let nm = format!("mp{step_id}");
            step_id += 1;
            smt.push_str(&format!("(define-fun {nm} () (_ BitVec 32) {expr})\n"));
            r32[usize::from(rd)] = nm;
        };
        match op {
            MetalOp::ConstI32 { rd, imm } => set_reg(rd, format!("#x{:08x}", imm as u32), &mut r32),
            MetalOp::AddI32 { rd, ra, rb } | MetalOp::SubI32 { rd, ra, rb }
            | MetalOp::MulI32 { rd, ra, rb } | MetalOp::AndI32 { rd, ra, rb }
            | MetalOp::OrI32 { rd, ra, rb } | MetalOp::XorI32 { rd, ra, rb } => {
                let sym = match op {
                    MetalOp::AddI32 { .. } => "bvadd",
                    MetalOp::SubI32 { .. } => "bvsub",
                    MetalOp::MulI32 { .. } => "bvmul",
                    MetalOp::AndI32 { .. } => "bvand",
                    MetalOp::OrI32 { .. } => "bvor",
                    _ => "bvxor",
                };
                let rhs = format!("({sym} {} {})", r32[usize::from(ra)], r32[usize::from(rb)]);
                set_reg(rd, rhs, &mut r32);
            }
            MetalOp::ShlI32 { rd, ra, rb } => {
                let rhs = format!("(bvshl {} (bvand {} #x0000001f))", r32[usize::from(ra)], r32[usize::from(rb)]);
                set_reg(rd, rhs, &mut r32);
            }
            MetalOp::LshrI32 { rd, ra, rb } => {
                let rhs = format!("(bvlshr {} (bvand {} #x0000001f))", r32[usize::from(ra)], r32[usize::from(rb)]);
                set_reg(rd, rhs, &mut r32);
            }
            MetalOp::PredMaskEqZero { rs } => {
                let g = format!("(= {} #x00000000)", r32[usize::from(rs)]);
                guard = Some(match guard {
                    Some(prev) => format!("(and {prev} {g})"),
                    None => g,
                });
            }
            MetalOp::ResetMask => guard = None,
            MetalOp::Ret => { saw_ret = true; break; }
            other => return Err(format!("Metal quotient TV unsupported op: {other:?}")),
        }
    }
    if !saw_ret || guard.is_some() {
        return Err("ZMTL quotient TV requires trailing Ret and closed ResetMask".into());
    }
    smt.push_str(&format!("(assert (distinct {} ((_ extract 31 0) {spec64})))\n(check-sat)\n", r32[0]));
    Ok((run_z3_smt2_unsat(&smt)?, smt))
}

/// Compile a pure `i64` RVSDG function (incl. `Op::Cmp`/`Op::Select`) to W3C Wasm32 bytecode + `.wasm`.
pub fn compile_rvsdg_to_wasm32_module(func: &Function) -> Result<(Vec<u8>, Vec<u8>), String> {
    let arity = check_pure_scalar_rvsdg(func)?;
    let root = &func.regions[func.root_region];
    let mut local_map: BTreeMap<NodeId, u32> = BTreeMap::new();
    let mut cmp_map: BTreeMap<NodeId, (CmpKind, u32, u32)> = BTreeMap::new();
    for (i, &arg_id) in root.arguments.iter().enumerate() {
        local_map.insert(arg_id, i as u32);
    }
    let mut next_local = arity as u32;
    let mut ops: Vec<WasmExecOp> = Vec::new();
    for &nid in &root.nodes {
        if matches!(func.nodes[nid].op, Op::RegionArg { .. }) {
            continue;
        }
        match func.nodes[nid].op {
            Op::ConstInt(c) => ops.push(WasmExecOp::I64Const(c)),
            Op::Add(a, b) => { ops.push(WasmExecOp::LocalGet(local_map[&a])); ops.push(WasmExecOp::LocalGet(local_map[&b])); ops.push(WasmExecOp::I64Add); }
            Op::Sub(a, b) => { ops.push(WasmExecOp::LocalGet(local_map[&a])); ops.push(WasmExecOp::LocalGet(local_map[&b])); ops.push(WasmExecOp::I64Sub); }
            Op::Mul(a, b) => { ops.push(WasmExecOp::LocalGet(local_map[&a])); ops.push(WasmExecOp::LocalGet(local_map[&b])); ops.push(WasmExecOp::I64Mul); }
            Op::BitAnd(a, b) => { ops.push(WasmExecOp::LocalGet(local_map[&a])); ops.push(WasmExecOp::LocalGet(local_map[&b])); ops.push(WasmExecOp::I64And); }
            Op::BitOr(a, b) => { ops.push(WasmExecOp::LocalGet(local_map[&a])); ops.push(WasmExecOp::LocalGet(local_map[&b])); ops.push(WasmExecOp::I64Or); }
            Op::BitXor(a, b) => { ops.push(WasmExecOp::LocalGet(local_map[&a])); ops.push(WasmExecOp::LocalGet(local_map[&b])); ops.push(WasmExecOp::I64Xor); }
            Op::Shl(a, b) => { ops.push(WasmExecOp::LocalGet(local_map[&a])); ops.push(WasmExecOp::LocalGet(local_map[&b])); ops.push(WasmExecOp::I64Shl); }
            Op::Ushr(a, b) => { ops.push(WasmExecOp::LocalGet(local_map[&a])); ops.push(WasmExecOp::LocalGet(local_map[&b])); ops.push(WasmExecOp::I64ShrU); }
            Op::Cmp(kind, a, b) => {
                if !matches!(kind, CmpKind::Eq | CmpKind::Ne) {
                    return Err(format!("Wasm32 scalar TV Cmp supports Eq/Ne, got {kind:?}"));
                }
                let (la, lb) = (local_map[&a], local_map[&b]);
                let (v1, v2) = if kind == CmpKind::Eq { (1i64, 0i64) } else { (0i64, 1i64) };
                ops.push(WasmExecOp::I64Const(v1));
                ops.push(WasmExecOp::I64Const(v2));
                ops.push(WasmExecOp::LocalGet(la));
                ops.push(WasmExecOp::LocalGet(lb));
                ops.push(WasmExecOp::I64Eq);
                ops.push(WasmExecOp::Select);
                cmp_map.insert(nid, (kind, la, lb));
            }
            Op::Select { cond, t_val, f_val } => {
                let (lt, lf) = (local_map[&t_val], local_map[&f_val]);
                match cmp_map.get(&cond).copied() {
                    Some((CmpKind::Eq, la, lb)) => {
                        ops.push(WasmExecOp::LocalGet(lt));
                        ops.push(WasmExecOp::LocalGet(lf));
                        ops.push(WasmExecOp::LocalGet(la));
                        ops.push(WasmExecOp::LocalGet(lb));
                    }
                    Some((CmpKind::Ne, la, lb)) => {
                        ops.push(WasmExecOp::LocalGet(lf));
                        ops.push(WasmExecOp::LocalGet(lt));
                        ops.push(WasmExecOp::LocalGet(la));
                        ops.push(WasmExecOp::LocalGet(lb));
                    }
                    _ => {
                        ops.push(WasmExecOp::LocalGet(lf));
                        ops.push(WasmExecOp::LocalGet(lt));
                        ops.push(WasmExecOp::LocalGet(local_map[&cond]));
                        ops.push(WasmExecOp::I64Const(0));
                    }
                }
                ops.push(WasmExecOp::I64Eq);
                ops.push(WasmExecOp::Select);
            }
            ref other => return Err(format!("unsupported RVSDG op for Wasm32: {other:?}")),
        }
        let slot = next_local;
        next_local += 1;
        ops.push(WasmExecOp::LocalSet(slot));
        local_map.insert(nid, slot);
    }
    ops.push(WasmExecOp::LocalGet(local_map[&root.results[0]]));
    ops.push(WasmExecOp::End);
    let mut raw_ops = Vec::new();
    for &op in &ops {
        encode_wasm_op(op, &mut raw_ops);
    }
    let param_types = vec![0x7Eu8; arity];
    let extra_cnt = next_local - (arity as u32);
    let extra_locals = if extra_cnt > 0 { vec![(extra_cnt, 0x7Eu8)] } else { vec![] };
    Ok((raw_ops, build_wasm32_module(&param_types, &[0x7E], &extra_locals, &ops)))
}

pub(crate) fn lower_region_smt64(
    func: &Function,
    region_id: usize,
    env: &mut BTreeMap<NodeId, String>,
    prefix: &str,
    bindings: &mut Vec<(String, String)>,
) -> Result<(), String> {
    for (idx, &nid) in func.regions[region_id].nodes.iter().enumerate() {
        let rhs = match func.nodes[nid].op {
            Op::RegionArg { .. } => continue,
            Op::ConstInt(c) => format!("#x{:016x}", c as u64),
            Op::Add(a, b) => format!("(bvadd {} {})", env[&a], env[&b]),
            Op::Sub(a, b) => format!("(bvsub {} {})", env[&a], env[&b]),
            Op::Mul(a, b) => format!("(bvmul {} {})", env[&a], env[&b]),
            Op::BitAnd(a, b) => format!("(bvand {} {})", env[&a], env[&b]),
            Op::BitOr(a, b) => format!("(bvor {} {})", env[&a], env[&b]),
            Op::BitXor(a, b) => format!("(bvxor {} {})", env[&a], env[&b]),
            Op::Shl(a, b) => format!("(bvshl {} (bvand {} #x000000000000003f))", env[&a], env[&b]),
            Op::Ushr(a, b) => format!("(bvlshr {} (bvand {} #x000000000000003f))", env[&a], env[&b]),
            Op::Cmp(kind, a, b) => {
                let c_smt = smt_cmp_bv(kind, &env[&a], &env[&b]);
                format!("(ite {c_smt} #x0000000000000001 #x0000000000000000)")
            }
            Op::Select { cond, t_val, f_val } => {
                format!("(ite (distinct {} #x0000000000000000) {} {})", env[&cond], env[&t_val], env[&f_val])
            }
            ref other => return Err(format!("unsupported op in smt64 lowering: {other:?}")),
        };
        let sym = format!("{prefix}{idx}");
        env.insert(nid, sym.clone());
        bindings.push((sym, rhs));
    }
    Ok(())
}

pub(crate) fn lower_rvsdg_scalar_with_select_smt64(func: &Function) -> Result<String, String> {
    let root = &func.regions[func.root_region];
    let mut env: BTreeMap<NodeId, String> = BTreeMap::new();
    for (i, &arg_id) in root.arguments.iter().enumerate() {
        env.insert(arg_id, format!("p{i}"));
    }
    let mut bindings = Vec::new();
    lower_region_smt64(func, func.root_region, &mut env, "rv", &mut bindings)?;
    let mut out = String::new();
    for (sym, rhs) in &bindings {
        out.push_str(&format!("(let (({sym} {rhs})) "));
    }
    out.push_str(&env[&root.results[0]]);
    for _ in 0..bindings.len() {
        out.push(')');
    }
    Ok(out)
}

/// Certified proof-carrying bundle across ARM64 Mach-O, Apple Metal 4 `ZMTL0001`, and Wasm32 `.wasm`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UniversalCertifiedBundle {
    pub arm64_code: Vec<u8>,
    pub arm64_macho_bundled: Vec<u8>,
    pub metal_zmtl_bundled: Vec<u8>,
    pub metal_msl: String,
    pub wasm32_ops_raw: Vec<u8>,
    pub wasm32_bundled: Vec<u8>,
}

/// Compile ONE RVSDG function (incl. `Op::Cmp`/`Op::Select`) to ARM64 Mach-O,
/// Apple Metal 4 `ZMTL0001`, and Wasm32 `.wasm`, verify ALL THREE via live Z3 `QF_BV`
/// byte-decoded translation validation (`Author != Judge`: Metal 4 checked directly against
/// `((_ extract 31 0) canonical_smt64)`), and seal all three `ZICF0001` bundles.
pub fn certify_rvsdg_all_targets(
    func: &Function,
    source_bytes: &[u8],
) -> Result<UniversalCertifiedBundle, String> {
    let arity = check_pure_scalar_rvsdg(func)?;
    let has_sel = has_cmp_or_select(func);
    let canonical_smt64 = if has_sel {
        lower_rvsdg_scalar_with_select_smt64(func)?
    } else {
        lower_rvsdg_to_canonical_spec(func)?
    };
    let (arm_code, macho) = compile_rvsdg_to_arm64_macho(func)?;
    let (arm_unsat, arm_smt) = verify_arm64_machine_z3(&arm_code, &canonical_smt64)?;
    if !arm_unsat {
        return Err("ARM64 universal TV returned sat/unknown".into());
    }
    let arm_wit = VerifiedZ3Witness::from_live_verdict(arm_smt.as_bytes(), true)?;
    let arm_cert = IsCompiledFromCert::seal_with_witness(IcfTarget::MachoArm64, source_bytes, &macho, &arm_wit)?;
    let arm64_macho_bundled = append_macho_icf_trailer(&macho, &arm_cert)?;

    let (zmtl, metal_msl, _) = compile_rvsdg_to_metal_zmtl(func)?;
    let assume_u32 = !is_metal_exact_ring_homomorphic(func);
    let (mtl_unsat, mtl_smt) = verify_metal_ring_quotient_z3(func, &zmtl, assume_u32)?;
    if !mtl_unsat {
        return Err("Metal 4 ring-quotient TV against ((_ extract 31 0) spec64) returned sat/unknown".into());
    }
    let mtl_wit = VerifiedZ3Witness::from_live_verdict(mtl_smt.as_bytes(), true)?;
    let mtl_cert = IsCompiledFromCert::seal_with_witness(IcfTarget::MetalAir, source_bytes, &zmtl, &mtl_wit)?;
    let metal_zmtl_bundled = append_zmtl_icf_trailer(&zmtl, &mtl_cert)?;

    let (wasm_raw, wasm_mod) = compile_rvsdg_to_wasm32_module(func)?;
    let (w_unsat, w_smt) = verify_wasm32_machine_z3(&wasm_raw, arity, &canonical_smt64)?;
    if !w_unsat {
        return Err("Wasm32 universal TV returned sat/unknown".into());
    }
    let w_wit = VerifiedZ3Witness::from_live_verdict(w_smt.as_bytes(), true)?;
    let w_cert = IsCompiledFromCert::seal_with_witness(IcfTarget::Wasm32Simd128, source_bytes, &wasm_mod, &w_wit)?;
    let wasm32_bundled = append_wasm_icf_section(&wasm_mod, &w_cert)?;

    Ok(UniversalCertifiedBundle {
        arm64_code: arm_code,
        arm64_macho_bundled,
        metal_zmtl_bundled,
        metal_msl,
        wasm32_ops_raw: wasm_raw,
        wasm32_bundled,
    })
}
