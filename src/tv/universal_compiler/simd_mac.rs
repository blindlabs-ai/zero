// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! 128-bit `8x i16` SIMD vector MAC lowering across:
//! - ARM64 NEON (`MLA.8H`)
//! - Apple Metal 4 (`MacI16` + `SimdSumI16` explicitly masked to lanes `0..7` via `lid & !7`)
//! - WebAssembly 32 SIMD128 (`i16x8.mul` + `i16x8.add`)
//! with live Z3 `QF_BV` byte-decoded TV and `ZICF0001` sealing.

use crate::tv::arm64_machine::{Arm64Op, build_minimal_macho_arm64, decode_arm64_word, encode_arm64_op};
use crate::tv::is_compiled_from::{
    IcfTarget, IsCompiledFromCert, VerifiedZ3Witness, append_macho_icf_trailer,
    append_wasm_icf_section, append_zmtl_icf_trailer,
};
use crate::tv::metal_machine::{MetalOp, build_zmtl_container, decode_zmtl_container, emit_metal4_msl};
use crate::tv::universal_compiler::run_z3_smt2_unsat;
use crate::tv::wasm32_machine::{WasmExecOp, build_wasm32_module, decode_wasm_ops, encode_wasm_op};

/// Certified 128-bit 8x `i16` SIMD vector MAC bundle across ARM64 NEON, Metal 4, and Wasm32 SIMD128.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CertifiedSimdMac8HBundle {
    pub stages: usize,
    pub arm64_code: Vec<u8>,
    pub arm64_macho_bundled: Vec<u8>,
    pub metal_zmtl_bundled: Vec<u8>,
    pub metal_msl: String,
    pub wasm32_ops_raw: Vec<u8>,
    pub wasm32_bundled: Vec<u8>,
}

/// Exact wrapping `8x i16` MAC vector + horizontal `i16` sum reduction reference.
pub fn eval_simd_mac8h_ref(acc: [i16; 8], pairs: &[([i16; 8], [i16; 8])]) -> ([i16; 8], i16) {
    let mut out = acc;
    for &(a, b) in pairs {
        for i in 0..8 {
            out[i] = out[i].wrapping_add(a[i].wrapping_mul(b[i]));
        }
    }
    let hsum = out.iter().fold(0i16, |s, &v| s.wrapping_add(v));
    (out, hsum)
}

/// Compile `stages` chained 128-bit `NEON MLA.8H` vector MACs to ARM64 machine code + Mach-O.
pub fn compile_simd_mac8h_arm64(stages: usize) -> Result<(Vec<u8>, Vec<u8>), String> {
    if stages == 0 || stages > 16 {
        return Err(format!("SIMD MAC stages must be in 1..=16, got {stages}"));
    }
    let mut ops = vec![Arm64Op::LdrQ128 { rt: 0, rn: 0, imm12_scaled: 0 }];
    for s in 0..stages {
        ops.push(Arm64Op::LdrQ128 { rt: 1, rn: 0, imm12_scaled: (1 + 2 * s) as u16 });
        ops.push(Arm64Op::LdrQ128 { rt: 2, rn: 0, imm12_scaled: (2 + 2 * s) as u16 });
        ops.push(Arm64Op::NeonMla8H { vd: 0, vn: 1, vm: 2 });
    }
    ops.push(Arm64Op::StrQ128 { rt: 0, rn: 0, imm12_scaled: (1 + 2 * stages) as u16 });
    ops.push(Arm64Op::Ret);
    let mut code = Vec::with_capacity(ops.len() * 4);
    for op in ops { code.extend_from_slice(&encode_arm64_op(op)?); }
    Ok((code.clone(), build_minimal_macho_arm64(&code)))
}

/// Compile `stages` chained `MacI16` + `SimdSumI16` vector MACs to Metal 4 `ZMTL0001` + MSL 4.0.
/// Explicitly predicates execution to SIMD lanes `0..7` (`(lid & !7) == 0`) so poisoned
/// lanes `8..31` cannot corrupt the 8-lane vector or `SimdSumI16` horizontal reduction.
pub fn compile_simd_mac8h_metal(stages: usize) -> Result<(Vec<u8>, String), String> {
    if stages == 0 || stages > 16 {
        return Err(format!("SIMD MAC stages must be in 1..=16, got {stages}"));
    }
    let mut ops = vec![
        MetalOp::LaneId { rd: 1 },
        MetalOp::ConstI32 { rd: 8, imm: !7i32 },
        MetalOp::AndI32 { rd: 9, ra: 1, rb: 8 },
        MetalOp::PredMaskEqZero { rs: 9 },
        MetalOp::LdDeviceI16 { rd: 0, buf: 0, idx_reg: 1 },
    ];
    for s in 0..stages {
        ops.push(MetalOp::ConstI32 { rd: 4, imm: (s * 8) as i32 });
        ops.push(MetalOp::AddI32 { rd: 5, ra: 1, rb: 4 });
        ops.push(MetalOp::LdDeviceI16 { rd: 1, buf: 1, idx_reg: 5 });
        ops.push(MetalOp::LdDeviceI16 { rd: 2, buf: 2, idx_reg: 5 });
        ops.push(MetalOp::MacI16 { rd: 0, ra: 1, rb: 2 });
    }
    ops.push(MetalOp::StDeviceI16 { rs: 0, buf: 3, idx_reg: 1 });
    ops.push(MetalOp::SimdSumI16 { rd: 3, rs: 0 });
    ops.push(MetalOp::WidenI16ToI32 { rd: 6, rs: 3 });
    ops.push(MetalOp::PredMaskEqZero { rs: 1 });
    ops.push(MetalOp::ConstI32 { rd: 7, imm: 0 });
    ops.push(MetalOp::StDeviceI32 { rs: 6, buf: 4, idx_reg: 7 });
    ops.push(MetalOp::ResetMask);
    ops.push(MetalOp::ResetMask);
    ops.push(MetalOp::Ret);
    let zmtl = build_zmtl_container(4096, &ops)?;
    let msl = emit_metal4_msl("zero_simd_mac8h_kernel", &ops);
    Ok((zmtl, msl))
}

/// Compile `stages` chained `i16x8.mul` + `i16x8.add` SIMD128 MACs to W3C Wasm32 `.wasm`.
pub fn compile_simd_mac8h_wasm32(stages: usize) -> Result<(Vec<u8>, Vec<u8>), String> {
    if stages == 0 || stages > 16 {
        return Err(format!("SIMD MAC stages must be in 1..=16, got {stages}"));
    }
    let out_off = (16 + 32 * stages) as u32;
    let mut full = vec![
        WasmExecOp::I32Const(out_off as i32),
        WasmExecOp::I32Const(0),
        WasmExecOp::V128Load { align: 4, offset: 0 },
    ];
    for s in 0..stages {
        let base = (16 + 32 * s) as u32;
        full.push(WasmExecOp::I32Const(0));
        full.push(WasmExecOp::V128Load { align: 4, offset: base });
        full.push(WasmExecOp::I32Const(0));
        full.push(WasmExecOp::V128Load { align: 4, offset: base + 16 });
        full.push(WasmExecOp::I16x8Mul);
        full.push(WasmExecOp::I16x8Add);
    }
    full.push(WasmExecOp::V128Store { align: 4, offset: 0 });
    full.push(WasmExecOp::I32Const(out_off as i32));
    full.push(WasmExecOp::I64Load { align: 3, offset: 0 });
    full.push(WasmExecOp::End);
    let mut raw_ops = Vec::new();
    for &op in &full { encode_wasm_op(op, &mut raw_ops); }
    Ok((raw_ops, build_wasm32_module(&[], &[0x7E], &[], &full)))
}

fn simd_mac8h_decl_and_spec(stages: usize) -> (String, Vec<String>) {
    let mut smt = String::from("(set-logic QF_BV)\n");
    let mut lanes = Vec::with_capacity(8);
    for i in 0..8 {
        smt.push_str(&format!("(declare-const acc{i} (_ BitVec 16))\n"));
        lanes.push(format!("acc{i}"));
    }
    for s in 0..stages {
        for i in 0..8 {
            smt.push_str(&format!("(declare-const a{s}_{i} (_ BitVec 16))\n"));
            smt.push_str(&format!("(declare-const b{s}_{i} (_ BitVec 16))\n"));
            lanes[i] = format!("(bvadd {} (bvmul a{s}_{i} b{s}_{i}))", lanes[i]);
        }
    }
    (smt, lanes)
}

/// Live Z3 `QF_BV` byte-decoded TV proving `ARM64 NEON MLA.8H`, `Metal 4 MacI16+SimdSumI16`
/// (with verified `lid & !7 == 0` 8-lane guard), and `Wasm32 SIMD128 i16x8.mul+i16x8.add`
/// all equal the exact `8x i16` MAC spec.
pub fn verify_simd_mac8h_all_z3(
    stages: usize,
    arm_code: &[u8],
    metal_zmtl: &[u8],
    wasm_raw: &[u8],
) -> Result<(String, String, String), String> {
    let (hdr, spec) = simd_mac8h_decl_and_spec(stages);

    // 1. ARM64 NEON MLA.8H byte-decoded TV
    let mut arm_smt = hdr.clone();
    let mut vregs: Vec<[String; 8]> = vec![std::array::from_fn(|_| "#x0000".to_string()); 4];
    let mut st_idx = 0usize;
    let mut stored_arm: Option<[String; 8]> = None;
    for chunk in arm_code.chunks_exact(4) {
        let op = decode_arm64_word(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))?;
        match op {
            Arm64Op::LdrQ128 { rt, imm12_scaled, .. } => {
                let name = if imm12_scaled == 0 {
                    std::array::from_fn(|i| format!("acc{i}"))
                } else {
                    let s = (imm12_scaled as usize - 1) / 2;
                    let pfx = if ((imm12_scaled as usize - 1) % 2) == 1 { "b" } else { "a" };
                    std::array::from_fn(|i| format!("{pfx}{s}_{i}"))
                };
                vregs[usize::from(rt)] = name;
            }
            Arm64Op::NeonMla8H { vd, vn, vm } => {
                let (d, n, m) = (vregs[usize::from(vd)].clone(), vregs[usize::from(vn)].clone(), vregs[usize::from(vm)].clone());
                for i in 0..8 {
                    let nm = format!("nm{st_idx}_{i}");
                    arm_smt.push_str(&format!("(define-fun {nm} () (_ BitVec 16) (bvadd {} (bvmul {} {})))\n", d[i], n[i], m[i]));
                    vregs[usize::from(vd)][i] = nm;
                }
                st_idx += 1;
            }
            Arm64Op::NeonAdd8H { vd, vn, vm } => {
                let (n, m) = (vregs[usize::from(vn)].clone(), vregs[usize::from(vm)].clone());
                for i in 0..8 {
                    let nm = format!("na{st_idx}_{i}");
                    arm_smt.push_str(&format!("(define-fun {nm} () (_ BitVec 16) (bvadd {} {}))\n", n[i], m[i]));
                    vregs[usize::from(vd)][i] = nm;
                }
                st_idx += 1;
            }
            Arm64Op::StrQ128 { rt, .. } => stored_arm = Some(vregs[usize::from(rt)].clone()),
            Arm64Op::Ret => break,
            other => return Err(format!("ARM64 SIMD TV unexpected op: {other:?}")),
        }
    }
    let arm_out = stored_arm.ok_or("ARM64 SIMD TV missing StrQ128")?;
    let arm_dis: Vec<String> = (0..8).map(|i| format!("(distinct {} {})", arm_out[i], spec[i])).collect();
    arm_smt.push_str(&format!("(assert (or {}))\n(check-sat)\n", arm_dis.join(" ")));
    if !run_z3_smt2_unsat(&arm_smt)? {
        return Err("ARM64 NEON MLA.8H TV returned sat/unknown".into());
    }

    // 2. Metal 4 MacI16 + SimdSumI16 byte-decoded TV (requires explicit `lid & !7 == 0` guard)
    let (_, mtl_ops) = decode_zmtl_container(metal_zmtl)?;
    let mut mtl_smt = hdr.clone();
    let mut hregs: Vec<[String; 8]> = vec![std::array::from_fn(|_| "#x0000".to_string()); 8];
    let mut rregs: Vec<String> = vec!["#x00000000".to_string(); 32];
    let mut cur_stage_off = 0usize;
    let mut pred_depth = 0usize;
    let mut saw_lane_mask_const = false;
    let mut saw_lane_mask_and = false;
    let mut saw_lane_guard = false;
    let mut saw_simd_sum = false;
    let mut m_idx = 0usize;
    let mut stored_mtl: Option<[String; 8]> = None;
    let mut stored_hsum: Option<String> = None;
    for op in mtl_ops {
        match op {
            MetalOp::LaneId { .. } | MetalOp::AddI32 { .. } => {}
            MetalOp::WidenI16ToI32 { rd, rs } => {
                let nm = format!("mw{m_idx}");
                mtl_smt.push_str(&format!(
                    "(define-fun {nm} () (_ BitVec 32) ((_ sign_extend 16) {}))\n",
                    hregs[usize::from(rs)][0]
                ));
                rregs[usize::from(rd)] = nm;
                m_idx += 1;
            }
            MetalOp::StDeviceI32 { rs, buf: 4, .. } => {
                stored_hsum = Some(rregs[usize::from(rs)].clone());
            }
            MetalOp::StDeviceI32 { .. } => {}
            MetalOp::ResetMask => {
                if pred_depth == 0 {
                    return Err("Metal SIMD TV unbalanced ResetMask".into());
                }
                pred_depth -= 1;
            }
            MetalOp::ConstI32 { rd: 8, imm } if imm == !7i32 => saw_lane_mask_const = true,
            MetalOp::AndI32 { rd: 9, ra: 1, rb: 8 } if saw_lane_mask_const => saw_lane_mask_and = true,
            MetalOp::PredMaskEqZero { rs: 9 } if saw_lane_mask_and => {
                saw_lane_guard = true;
                pred_depth += 1;
            }
            MetalOp::PredMaskEqZero { .. } => pred_depth += 1,
            MetalOp::ConstI32 { rd: 4, imm } => cur_stage_off = (imm as usize) / 8,
            MetalOp::ConstI32 { .. } => {}
            MetalOp::LdDeviceI16 { rd, buf: 0, .. } => hregs[usize::from(rd)] = std::array::from_fn(|i| format!("acc{i}")),
            MetalOp::LdDeviceI16 { rd, buf: 1, .. } => hregs[usize::from(rd)] = std::array::from_fn(|i| format!("a{cur_stage_off}_{i}")),
            MetalOp::LdDeviceI16 { rd, buf: 2, .. } => hregs[usize::from(rd)] = std::array::from_fn(|i| format!("b{cur_stage_off}_{i}")),
            MetalOp::MacI16 { rd, ra, rb } => {
                let (d, a, b) = (hregs[usize::from(rd)].clone(), hregs[usize::from(ra)].clone(), hregs[usize::from(rb)].clone());
                for i in 0..8 {
                    let nm = format!("mm{m_idx}_{i}");
                    mtl_smt.push_str(&format!("(define-fun {nm} () (_ BitVec 16) (bvadd {} (bvmul {} {})))\n", d[i], a[i], b[i]));
                    hregs[usize::from(rd)][i] = nm;
                }
                m_idx += 1;
            }
            MetalOp::AddI16 { rd, ra, rb } => {
                let (a, b) = (hregs[usize::from(ra)].clone(), hregs[usize::from(rb)].clone());
                for i in 0..8 {
                    let nm = format!("ma{m_idx}_{i}");
                    mtl_smt.push_str(&format!("(define-fun {nm} () (_ BitVec 16) (bvadd {} {}))\n", a[i], b[i]));
                    hregs[usize::from(rd)][i] = nm;
                }
                m_idx += 1;
            }
            MetalOp::StDeviceI16 { rs, buf: 3, .. } => stored_mtl = Some(hregs[usize::from(rs)].clone()),
            MetalOp::SimdSumI16 { rd, rs } => {
                saw_simd_sum = true;
                let src = hregs[usize::from(rs)].clone();
                let sum = src.iter().skip(1).fold(src[0].clone(), |acc, x| format!("(bvadd {acc} {x})"));
                let nm = format!("msum{m_idx}");
                mtl_smt.push_str(&format!("(define-fun {nm} () (_ BitVec 16) {sum})\n"));
                hregs[usize::from(rd)] = std::array::from_fn(|_| nm.clone());
                m_idx += 1;
            }
            MetalOp::Ret => break,
            other => return Err(format!("Metal SIMD TV unexpected op: {other:?}")),
        }
    }
    if !saw_lane_guard || !saw_simd_sum || pred_depth != 0 {
        return Err("Metal SIMD TV requires explicit lid & !7 == 0 guard, SimdSumI16, and balanced ResetMask".into());
    }
    let mtl_out = stored_mtl.ok_or("Metal SIMD TV missing StDeviceI16")?;
    let mtl_hsum = stored_hsum.ok_or("Metal SIMD TV missing StDeviceI32 buf=4 horizontal sum")?;
    let mut mtl_dis: Vec<String> = (0..8).map(|i| format!("(distinct {} {})", mtl_out[i], spec[i])).collect();
    let spec_sum = spec.iter().skip(1).fold(spec[0].clone(), |a, x| format!("(bvadd {a} {x})"));
    mtl_dis.push(format!("(distinct {mtl_hsum} ((_ sign_extend 16) {spec_sum}))"));
    mtl_smt.push_str(&format!("(assert (or {}))\n(check-sat)\n", mtl_dis.join(" ")));
    if !run_z3_smt2_unsat(&mtl_smt)? {
        return Err("Metal 4 MacI16+SimdSumI16 TV returned sat/unknown".into());
    }

    // 3. Wasm32 SIMD128 byte-decoded TV
    let w_ops = decode_wasm_ops(wasm_raw)?;
    let mut w_smt = hdr;
    let mut vstack: Vec<[String; 8]> = Vec::new();
    let mut w_idx = 0usize;
    let mut stored_w: Option<[String; 8]> = None;
    for op in w_ops {
        match op {
            WasmExecOp::I32Const(_) | WasmExecOp::I64Load { .. } => {}
            WasmExecOp::V128Load { offset, .. } => {
                let vec_sym = if offset == 0 {
                    std::array::from_fn(|i| format!("acc{i}"))
                } else {
                    let rel = (offset as usize - 16) / 16;
                    let pfx = if rel % 2 == 1 { "b" } else { "a" };
                    std::array::from_fn(|i| format!("{pfx}{}_{i}", rel / 2))
                };
                vstack.push(vec_sym);
            }
            WasmExecOp::I16x8Mul => {
                let (b, a) = (vstack.pop().ok_or("wasm stack")?, vstack.pop().ok_or("wasm stack")?);
                let out: [String; 8] = std::array::from_fn(|i| {
                    let nm = format!("wm{w_idx}_{i}");
                    w_smt.push_str(&format!("(define-fun {nm} () (_ BitVec 16) (bvmul {} {}))\n", a[i], b[i]));
                    nm
                });
                w_idx += 1;
                vstack.push(out);
            }
            WasmExecOp::I16x8Add | WasmExecOp::I16x8Sub => {
                let sym = if matches!(op, WasmExecOp::I16x8Add) { "bvadd" } else { "bvsub" };
                let (b, a) = (vstack.pop().ok_or("wasm stack")?, vstack.pop().ok_or("wasm stack")?);
                let out: [String; 8] = std::array::from_fn(|i| {
                    let nm = format!("wa{w_idx}_{i}");
                    w_smt.push_str(&format!("(define-fun {nm} () (_ BitVec 16) ({sym} {} {}))\n", a[i], b[i]));
                    nm
                });
                w_idx += 1;
                vstack.push(out);
            }
            WasmExecOp::V128Store { .. } => stored_w = Some(vstack.pop().ok_or("wasm store stack")?),
            WasmExecOp::End => break,
            other => return Err(format!("Wasm32 SIMD TV unexpected op: {other:?}")),
        }
    }
    let w_out = stored_w.ok_or("Wasm32 SIMD TV missing V128Store")?;
    let w_dis: Vec<String> = (0..8).map(|i| format!("(distinct {} {})", w_out[i], spec[i])).collect();
    w_smt.push_str(&format!("(assert (or {}))\n(check-sat)\n", w_dis.join(" ")));
    if !run_z3_smt2_unsat(&w_smt)? {
        return Err("Wasm32 SIMD128 i16x8.mul+i16x8.add TV returned sat/unknown".into());
    }
    Ok((arm_smt, mtl_smt, w_smt))
}

/// Compile, Z3-verify, and seal `ZICF0001` bundles for 128-bit 8x `i16` SIMD vector MAC across all 3 targets.
pub fn certify_simd_mac8h_all_targets(
    stages: usize,
    source_bytes: &[u8],
) -> Result<CertifiedSimdMac8HBundle, String> {
    let (arm_code, macho) = compile_simd_mac8h_arm64(stages)?;
    let (zmtl, metal_msl) = compile_simd_mac8h_metal(stages)?;
    let (wasm_raw, wasm_mod) = compile_simd_mac8h_wasm32(stages)?;
    let (arm_smt, mtl_smt, w_smt) = verify_simd_mac8h_all_z3(stages, &arm_code, &zmtl, &wasm_raw)?;

    let a_wit = VerifiedZ3Witness::from_live_verdict(arm_smt.as_bytes(), true)?;
    let a_cert = IsCompiledFromCert::seal_with_witness(IcfTarget::MachoArm64, source_bytes, &macho, &a_wit)?;
    let arm64_macho_bundled = append_macho_icf_trailer(&macho, &a_cert)?;

    let m_wit = VerifiedZ3Witness::from_live_verdict(mtl_smt.as_bytes(), true)?;
    let m_cert = IsCompiledFromCert::seal_with_witness(IcfTarget::MetalAir, source_bytes, &zmtl, &m_wit)?;
    let metal_zmtl_bundled = append_zmtl_icf_trailer(&zmtl, &m_cert)?;

    let w_wit = VerifiedZ3Witness::from_live_verdict(w_smt.as_bytes(), true)?;
    let w_cert = IsCompiledFromCert::seal_with_witness(IcfTarget::Wasm32Simd128, source_bytes, &wasm_mod, &w_wit)?;
    let wasm32_bundled = append_wasm_icf_section(&wasm_mod, &w_cert)?;

    Ok(CertifiedSimdMac8HBundle {
        stages,
        arm64_code: arm_code,
        arm64_macho_bundled,
        metal_zmtl_bundled,
        metal_msl,
        wasm32_ops_raw: wasm_raw,
        wasm32_bundled,
    })
}
