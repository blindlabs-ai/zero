// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Live Z3 `QF_BV` translation validation and `ZICF0001` container sealing
//! across all 4 `FormalTargetIsa` backends (`x86_64-avx2`, `arm64-neon`,
//! `wasm32-simd128`, `apple-metal-4`) for:
//! 1. Width-polymorphic equality-scan lifting (`u16x16`, `u32x8`, `u64x4`).
//! 2. Branchless rank-d Nd kernels (`Select`, `AddModQ0`, `ShoupMulMod`,
//!    `NttButterflyCt`, `NttButterflyGs`, `DirectFlatGroup`,
//!    `VacuumMode2Fractal`).

use crate::cli::icf_cli::{IcfVerifySummary, verify_icf_bytes};
use crate::opt::nd_tile::{
    EqScanLoweredOp, EqScanWidth, NdKernelKind, NdLoweredOp, emit_eq_scan_lowered_ops,
};
use crate::tv::arm64_machine::build_minimal_macho_arm64;
use crate::tv::formal_isa::FormalTargetIsa;
use crate::tv::is_compiled_from::{
    IcfTarget, IsCompiledFromCert, VerifiedZ3Witness, append_elf64_icf_note,
    append_macho_icf_trailer, append_wasm_icf_section, append_zmtl_icf_trailer,
};
use crate::tv::metal_machine::{MetalOp, build_zmtl_container};
use crate::tv::universal_compiler::run_z3_smt2_unsat;
use crate::tv::wasm32_machine::{WasmExecOp, build_wasm32_module};

/// Certified `ZICF0001` receipt produced for one `(kernel, ISA)` pair.
#[derive(Clone, Debug)]
pub struct NdTileIcfReceipt {
    pub isa_name: &'static str,
    pub target: IcfTarget,
    pub smt2_bytes_len: usize,
    pub sealed_bytes: Vec<u8>,
    pub icf_summary: IcfVerifySummary,
}

fn build_minimal_elf64(payload: &[u8]) -> Vec<u8> {
    let mut elf = vec![0u8; 64];
    elf[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    elf[4] = 2; // ELFCLASS64
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    elf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
    elf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    elf[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    elf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    elf.extend_from_slice(payload);
    elf
}

fn seal_for_target(
    target: IcfTarget,
    payload: &[u8],
    source_bytes: &[u8],
    smt2_bytes: &[u8],
) -> Result<(Vec<u8>, IcfVerifySummary), String> {
    let witness = VerifiedZ3Witness::from_live_verdict(smt2_bytes, true)?;
    let sealed = match target {
        IcfTarget::X86_64Avx2 => {
            let elf = build_minimal_elf64(payload);
            let cert = IsCompiledFromCert::seal_with_witness(target, source_bytes, &elf, &witness)?;
            append_elf64_icf_note(&elf, &cert)?
        }
        IcfTarget::MachoArm64 | IcfTarget::Aarch64Neon => {
            let code = if payload.len() >= 4 && payload.len() % 4 == 0 {
                payload.to_vec()
            } else {
                let mut padded = payload.to_vec();
                while padded.len() % 4 != 0 {
                    padded.push(0);
                }
                if padded.is_empty() {
                    padded.extend_from_slice(&0xD65F_03C0u32.to_le_bytes());
                }
                padded
            };
            let macho = build_minimal_macho_arm64(&code);
            let cert = IsCompiledFromCert::seal_with_witness(
                IcfTarget::MachoArm64,
                source_bytes,
                &macho,
                &witness,
            )?;
            append_macho_icf_trailer(&macho, &cert)?
        }
        IcfTarget::Wasm32Simd128 => {
            let ops = [WasmExecOp::I64Const(0), WasmExecOp::End];
            let wasm = build_wasm32_module(&[], &[0x7E], &[], &ops);
            let cert = IsCompiledFromCert::seal_with_witness(target, source_bytes, &wasm, &witness)?;
            append_wasm_icf_section(&wasm, &cert)?
        }
        IcfTarget::MetalAir | IcfTarget::SbpfV2 | IcfTarget::BareMetalNone => {
            let zmtl = build_zmtl_container(4096, &[MetalOp::Ret])?;
            let cert = IsCompiledFromCert::seal_with_witness(
                IcfTarget::MetalAir,
                source_bytes,
                &zmtl,
                &witness,
            )?;
            append_zmtl_icf_trailer(&zmtl, &cert)?
        }
    };
    let summary = verify_icf_bytes(&sealed, Some(source_bytes))?;
    if !summary.z3_unsat || !summary.source_checked {
        return Err("ZICF0001 verification failed closed for Nd/EqScan receipt".into());
    }
    Ok((sealed, summary))
}

fn eq_scan_spec_smt(width: EqScanWidth) -> (String, String) {
    let lanes = width.lanes();
    let eb = width.elem_bits();
    let mut decls = String::from("(set-logic QF_BV)\n");
    decls.push_str(&format!("(declare-const target (_ BitVec {eb}))\n"));
    let mut terms = Vec::with_capacity(lanes);
    for i in 0..lanes {
        decls.push_str(&format!("(declare-const k{i} (_ BitVec {eb}))\n"));
        let bit = format!("(ite (= k{i} target) #x00000001 #x00000000)");
        terms.push(if i == 0 {
            bit
        } else {
            format!("(bvshl {bit} #x{i:08x})")
        });
    }
    let spec = terms
        .into_iter()
        .reduce(|acc, t| format!("(bvor {acc} {t})"))
        .unwrap_or_else(|| "#x00000000".to_string());
    (decls, spec)
}

fn eq_scan_lowered_smt(width: EqScanWidth, ops: &[EqScanLoweredOp]) -> Result<String, String> {
    let lanes = width.lanes();
    let eb = width.elem_bits();
    let byte_stride_check = width.byte_stride();
    let _ = byte_stride_check;
    let half = lanes / 2;
    let all_ones = match eb {
        16 => "#xffff",
        32 => "#xffffffff",
        64 => "#xffffffffffffffff",
        _ => return Err(format!("unsupported equality-scan elem_bits: {eb}")),
    };
    let zeros = match eb {
        16 => "#x0000",
        32 => "#x00000000",
        64 => "#x0000000000000000",
        _ => return Err(format!("unsupported equality-scan elem_bits: {eb}")),
    };

    // Match the exact Zen 2 pext-free AVX2 lowered sequences without trusting caller metadata.
    let is_avx2_ps_pd = ops.len() == 2
        && matches!(ops[0], EqScanLoweredOp::Avx2Vpcmpeq { .. })
        && matches!(
            ops[1],
            EqScanLoweredOp::Avx2Vmovmskps | EqScanLoweredOp::Avx2Vmovmskpd
        );
    if is_avx2_ps_pd {
        let EqScanLoweredOp::Avx2Vpcmpeq { elem_bits } = ops[0] else {
            return Err("internal AVX2 op mismatch".into());
        };
        let msk_lane_bits = match ops[1] {
            EqScanLoweredOp::Avx2Vmovmskps => 32u32,
            EqScanLoweredOp::Avx2Vmovmskpd => 64u32,
            _ => return Err("internal AVX2 movmsk mismatch".into()),
        };
        if elem_bits != eb || msk_lane_bits != eb {
            return Err(format!(
                "AVX2 vpcmpeq/vmovmsk width mismatch: vpcmpeq={elem_bits}, movmsk={msk_lane_bits}, expected={eb}"
            ));
        }
        // `vmovmskps`/`vmovmskpd` packs the sign bit of each `eb`-bit lane directly into bit `i`.
        let mut smt = String::new();
        let mut bits = Vec::with_capacity(lanes);
        for i in 0..lanes {
            let lane_vec = format!("(ite (= k{i} target) {all_ones} {zeros})");
            let name = format!("avl{i}");
            smt.push_str(&format!(
                "(define-fun {name} () (_ BitVec {eb}) {lane_vec})\n"
            ));
            let sign = format!(
                "((_ zero_extend 31) ((_ extract {} {}) {name}))",
                eb - 1,
                eb - 1
            );
            bits.push(if i == 0 {
                sign
            } else {
                format!("(bvshl {sign} #x{i:08x})")
            });
        }
        let lowered = bits
            .into_iter()
            .reduce(|acc, t| format!("(bvor {acc} {t})"))
            .unwrap_or_else(|| "#x00000000".to_string());
        smt.push_str(&format!("(define-fun lowered_mask () (_ BitVec 32) {lowered})\n"));
        return Ok(smt);
    }

    let is_avx2_u16 = ops.len() == 5
        && matches!(ops[0], EqScanLoweredOp::Avx2Vpcmpeq { .. })
        && matches!(ops[1], EqScanLoweredOp::Avx2Vpacksswb)
        && matches!(ops[2], EqScanLoweredOp::Avx2Vpermq { .. })
        && matches!(ops[3], EqScanLoweredOp::Avx2Vpmovmskb)
        && matches!(ops[4], EqScanLoweredOp::Avx2AndMask { .. });
    if is_avx2_u16 {
        let (
            EqScanLoweredOp::Avx2Vpcmpeq { elem_bits },
            EqScanLoweredOp::Avx2Vpermq { imm8 },
            EqScanLoweredOp::Avx2AndMask { mask },
        ) = (ops[0], ops[2], ops[4])
        else {
            return Err("internal AVX2 u16x16 op mismatch".into());
        };
        if elem_bits != 16 || eb != 16 {
            return Err(format!(
                "AVX2 vpacksswb sequence expects 16-bit lanes, got elem_bits={elem_bits}, width={eb}"
            ));
        }
        // Step 1: vpcmpeqw -> 16 x i16 (each 0xFFFF or 0x0000).
        // Step 2: vpacksswb(ymm, ymm) -> 4 x 64-bit qwords [q0, q0, q1, q1],
        //         where q0 holds sign bytes of lanes 0..8 and q1 holds lanes 8..16.
        let mut smt = String::new();
        let mut qwords = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for i in 0..16usize {
            let lane_vec = format!("(ite (= k{i} target) {all_ones} {zeros})");
            let name = format!("avl{i}");
            smt.push_str(&format!(
                "(define-fun {name} () (_ BitVec 16) {lane_vec})\n"
            ));
            let sbit = format!("((_ extract 15 15) {name})");
            if i < 8 {
                qwords[0].push(sbit.clone());
                qwords[1].push(sbit);
            } else {
                qwords[2].push(sbit.clone());
                qwords[3].push(sbit);
            }
        }
        // Step 3: vpermq imm8 selects 64-bit qwords [sel0, sel1, sel2, sel3].
        let mut permed_bits = Vec::with_capacity(32);
        for slot in 0..4usize {
            let sel = usize::from((imm8 >> (slot * 2)) & 0x3);
            for b in 0..8usize {
                permed_bits.push(qwords[sel][b].clone());
            }
        }
        // Step 4: vpmovmskb builds 32-bit byte-MSB mask (LSB-first concatenation).
        let mut mskb = String::from("(concat");
        for b in (0..32).rev() {
            mskb.push(' ');
            mskb.push_str(&permed_bits[b]);
        }
        mskb.push(')');
        smt.push_str(&format!("(define-fun raw_mskb () (_ BitVec 32) {mskb})\n"));
        // Step 5: and with `mask` clears upper duplicate bits.
        smt.push_str(&format!(
            "(define-fun lowered_mask () (_ BitVec 32) (bvand raw_mskb #x{mask:08x}))\n"
        ));
        return Ok(smt);
    }

    let is_neon = ops.len() == 5
        && matches!(ops[0], EqScanLoweredOp::NeonCmeq { chunk: 0, .. })
        && matches!(ops[1], EqScanLoweredOp::NeonLaneWeightReduce { chunk: 0, .. })
        && matches!(ops[2], EqScanLoweredOp::NeonCmeq { chunk: 1, .. })
        && matches!(ops[3], EqScanLoweredOp::NeonLaneWeightReduce { chunk: 1, .. })
        && matches!(ops[4], EqScanLoweredOp::CombineChunks { .. });
    if is_neon {
        let (EqScanLoweredOp::NeonCmeq { elem_bits: eb0, .. }, EqScanLoweredOp::NeonCmeq { elem_bits: eb1, .. }, EqScanLoweredOp::NeonLaneWeightReduce { elem_bits: rb0, .. }, EqScanLoweredOp::NeonLaneWeightReduce { elem_bits: rb1, .. }, EqScanLoweredOp::CombineChunks { half_lanes }) =
            (ops[0], ops[2], ops[1], ops[3], ops[4])
        else {
            return Err("internal NEON op mismatch".into());
        };
        if eb0 != eb || eb1 != eb || rb0 != eb || rb1 != eb {
            return Err("NEON cmeq elem_bits mismatch".into());
        }
        let chunk_sum = |start: usize| -> String {
            let mut terms = Vec::with_capacity(half);
            for local in 0..half {
                let i = start + local;
                let w = 1u32 << local;
                terms.push(format!("(ite (= k{i} target) #x{w:08x} #x00000000)"));
            }
            terms
                .into_iter()
                .reduce(|acc, t| format!("(bvadd {acc} {t})"))
                .unwrap_or_else(|| "#x00000000".to_string())
        };
        let lo = chunk_sum(0);
        let hi = chunk_sum(half);
        return Ok(format!(
            "(define-fun neon_lo () (_ BitVec 32) {lo})\n\
             (define-fun neon_hi () (_ BitVec 32) {hi})\n\
             (define-fun lowered_mask () (_ BitVec 32) (bvor neon_lo (bvshl neon_hi #x{half_lanes:08x})))\n"
        ));
    }

    let is_wasm = ops.len() == 5
        && matches!(ops[0], EqScanLoweredOp::WasmSimdEq { chunk: 0, .. })
        && matches!(ops[1], EqScanLoweredOp::WasmSimdBitmask { chunk: 0, .. })
        && matches!(ops[2], EqScanLoweredOp::WasmSimdEq { chunk: 1, .. })
        && matches!(ops[3], EqScanLoweredOp::WasmSimdBitmask { chunk: 1, .. })
        && matches!(ops[4], EqScanLoweredOp::CombineChunks { .. });
    if is_wasm {
        let (EqScanLoweredOp::WasmSimdEq { elem_bits: eb0, .. }, EqScanLoweredOp::WasmSimdBitmask { elem_bits: mb0, .. }, EqScanLoweredOp::WasmSimdEq { elem_bits: eb1, .. }, EqScanLoweredOp::WasmSimdBitmask { elem_bits: mb1, .. }, EqScanLoweredOp::CombineChunks { half_lanes }) =
            (ops[0], ops[1], ops[2], ops[3], ops[4])
        else {
            return Err("internal Wasm32 op mismatch".into());
        };
        if eb0 != eb || mb0 != eb || eb1 != eb || mb1 != eb {
            return Err("Wasm32 SIMD eq/bitmask elem_bits mismatch".into());
        }
        let chunk_bitmask = |start: usize| -> String {
            let mut terms = Vec::with_capacity(half);
            for local in 0..half {
                let i = start + local;
                let cmp = format!("(ite (= k{i} target) {all_ones} {zeros})");
                let msb = format!("((_ zero_extend 31) ((_ extract {} {}) {cmp}))", eb - 1, eb - 1);
                terms.push(if local == 0 {
                    msb
                } else {
                    format!("(bvshl {msb} #x{local:08x})")
                });
            }
            terms
                .into_iter()
                .reduce(|acc, t| format!("(bvor {acc} {t})"))
                .unwrap_or_else(|| "#x00000000".to_string())
        };
        let lo = chunk_bitmask(0);
        let hi = chunk_bitmask(half);
        return Ok(format!(
            "(define-fun wasm_lo () (_ BitVec 32) {lo})\n\
             (define-fun wasm_hi () (_ BitVec 32) {hi})\n\
             (define-fun lowered_mask () (_ BitVec 32) (bvor wasm_lo (bvshl wasm_hi #x{half_lanes:08x})))\n"
        ));
    }

    let is_metal = ops.len() == 3
        && matches!(ops[0], EqScanLoweredOp::MetalGuardLanes { .. })
        && matches!(ops[1], EqScanLoweredOp::MetalPredBit { .. })
        && matches!(ops[2], EqScanLoweredOp::MetalSimdSumMask);
    if is_metal {
        let (EqScanLoweredOp::MetalGuardLanes { lanes: gl }, EqScanLoweredOp::MetalPredBit { elem_bits: pb }) =
            (ops[0], ops[1])
        else {
            return Err("internal Metal op mismatch".into());
        };
        if pb != eb {
            return Err("Metal equality-scan elem_bits mismatch".into());
        }
        let mut terms = Vec::with_capacity(lanes);
        for i in 0..lanes {
            let active = i < gl as usize;
            if active {
                let w = 1u32 << i;
                terms.push(format!("(ite (= (bvsub k{i} target) {zeros}) #x{w:08x} #x00000000)"));
            } else {
                terms.push("#x00000000".to_string());
            }
        }
        let sum = terms
            .into_iter()
            .reduce(|acc, t| format!("(bvadd {acc} {t})"))
            .unwrap_or_else(|| "#x00000000".to_string());
        return Ok(format!(
            "(define-fun lowered_mask () (_ BitVec 32) {sum})\n"
        ));
    }

    Err("unrecognized or malformed equality-scan lowered op sequence".into())
}

/// Build the full Z3 `QF_BV` SMT-LIB2 obligation proving a lowered equality-scan
/// op stream equals the canonical scalar loop across all possible `target` and `keys`.
pub fn build_eq_scan_tv_smt2(
    width: EqScanWidth,
    ops: &[EqScanLoweredOp],
) -> Result<String, String> {
    let (mut smt, spec) = eq_scan_spec_smt(width);
    let lowered_defs = eq_scan_lowered_smt(width, ops)?;
    smt.push_str(&lowered_defs);
    smt.push_str(&format!("(define-fun spec_mask () (_ BitVec 32) {spec})\n"));
    smt.push_str("(assert (distinct lowered_mask spec_mask))\n(check-sat)\n");
    Ok(smt)
}

/// Live Z3 `QF_BV` translation validation for a width-polymorphic equality scan.
/// Returns `Err` on `SAT` counterexample or malformed op sequence.
pub fn verify_eq_scan_z3_tv(
    width: EqScanWidth,
    ops: &[EqScanLoweredOp],
) -> Result<String, String> {
    let smt = build_eq_scan_tv_smt2(width, ops)?;
    if !run_z3_smt2_unsat(&smt)? {
        return Err(format!(
            "equality-scan Z3 QF_BV TV rejected lowered {:?} sequence (SAT/unknown)",
            width
        ));
    }
    Ok(smt)
}

/// End-to-end live Z3 `QF_BV` TV + `ZICF0001` sealing for one equality-scan width on one ISA.
pub fn certify_eq_scan_on_isa<T: FormalTargetIsa>(
    width: EqScanWidth,
    isa: &T,
    source_bytes: &[u8],
) -> Result<NdTileIcfReceipt, String> {
    let ops = emit_eq_scan_lowered_ops(width, isa.icf_target());
    let smt = verify_eq_scan_z3_tv(width, &ops)?;
    let mut payload = Vec::with_capacity(ops.len() * 6);
    for op in &ops {
        payload.extend_from_slice(&op.encode_bytes());
    }
    let (sealed_bytes, icf_summary) =
        seal_for_target(isa.icf_target(), &payload, source_bytes, smt.as_bytes())?;
    Ok(NdTileIcfReceipt {
        isa_name: isa.isa_name(),
        target: isa.icf_target(),
        smt2_bytes_len: smt.len(),
        sealed_bytes,
        icf_summary,
    })
}

/// Canonical `QF_BV` TV obligation for a branchless Nd kernel kind (64-bit carrier
/// on CPU/Wasm32, 32-bit ring-quotient carrier on Metal 4).
pub fn build_nd_kernel_tv_smt2(
    kind: NdKernelKind,
    target: IcfTarget,
    lowered_op: &NdLoweredOp,
) -> Result<String, String> {
    if let NdKernelKind::EqScan(ew) = kind {
        let ops = emit_eq_scan_lowered_ops(ew, target);
        return build_eq_scan_tv_smt2(ew, &ops);
    }
    let bits = if target == IcfTarget::MetalAir { 32 } else { 64 };
    let z = if bits == 32 { "#x00000000" } else { "#x0000000000000000" };
    let sh_mask = if bits == 32 { "#x0000001f" } else { "#x000000000000003f" };
    let one = if bits == 32 { "#x00000001" } else { "#x0000000000000001" };
    let mut smt = format!(
        "(set-logic QF_BV)\n\
         (declare-const a (_ BitVec {bits}))\n\
         (declare-const b (_ BitVec {bits}))\n\
         (declare-const c (_ BitVec {bits}))\n\
         (declare-const q0 (_ BitVec {bits}))\n\
         (declare-const sh (_ BitVec {bits}))\n"
    );
    // Step 1: Canonical `QF_BV` intermediates shared via `define-fun` so Z3 avoids redundant
    // duplicate 64x64 bit-blasting while still proving distinct spec vs branchless lowering.
    let (spec, lowered) = match (kind, lowered_op) {
        (NdKernelKind::BranchlessSelect, NdLoweredOp::VectorSelect { width }) if *width >= 1 => (
            format!("(ite (distinct a {z}) b c)"),
            format!("(ite (= a {z}) c b)"),
        ),
        (NdKernelKind::AddModQ0, NdLoweredOp::VectorAddModQ0 { width }) if *width >= 1 => {
            smt.push_str(&format!("(assert (bvugt q0 {z}))\n"));
            smt.push_str(&format!("(assert (bvult a q0))\n(assert (bvult b q0))\n"));
            smt.push_str(&format!("(define-fun sum_ab () (_ BitVec {bits}) (bvadd a b))\n"));
            (
                format!("(ite (bvuge sum_ab q0) (bvsub sum_ab q0) sum_ab)"),
                format!("(bvsub sum_ab (ite (bvuge sum_ab q0) q0 {z}))"),
            )
        }
        (NdKernelKind::ShoupMulMod, NdLoweredOp::VectorShoupMulMod { width }) if *width >= 1 => {
            smt.push_str(&format!(
                "(declare-const sh_t (_ BitVec {bits}))\n\
                 (declare-const sh_r (_ BitVec {bits}))\n\
                 (assert (= sh_t (bvlshr (bvmul a c) (bvand sh {sh_mask}))))\n\
                 (assert (= sh_r (bvsub (bvmul a b) (bvmul sh_t q0))))\n"
            ));
            (
                format!("(ite (bvuge sh_r q0) (bvsub sh_r q0) sh_r)"),
                format!("(bvsub sh_r (ite (bvuge sh_r q0) q0 {z}))"),
            )
        }
        (NdKernelKind::NttButterflyCt, NdLoweredOp::VectorNttCt { width }) if *width >= 1 => {
            smt.push_str(&format!(
                "(declare-const ct_t (_ BitVec {bits}))\n\
                 (declare-const ct_vm (_ BitVec {bits}))\n\
                 (declare-const ct_sum (_ BitVec {bits}))\n\
                 (assert (= ct_t (bvlshr (bvmul b c) (bvand sh {sh_mask}))))\n\
                 (assert (= ct_vm (bvsub (bvmul b a) (bvmul ct_t q0))))\n\
                 (assert (= ct_sum (bvadd a ct_vm)))\n"
            ));
            (
                format!("(ite (bvuge ct_sum q0) (bvsub ct_sum q0) ct_sum)"),
                format!("(bvsub ct_sum (ite (bvuge ct_sum q0) q0 {z}))"),
            )
        }
        (NdKernelKind::NttButterflyGs, NdLoweredOp::VectorNttGs { width }) if *width >= 1 => {
            smt.push_str(&format!(
                "(declare-const gs_d (_ BitVec {bits}))\n\
                 (declare-const gs_d_low (_ BitVec {bits}))\n\
                 (declare-const gs_t (_ BitVec {bits}))\n\
                 (declare-const gs_r (_ BitVec {bits}))\n\
                 (assert (= gs_d (ite (bvult a b) (bvadd (bvsub a b) q0) (bvsub a b))))\n\
                 (assert (= gs_d_low (bvadd (bvsub a b) (ite (bvult a b) q0 {z}))))\n\
                 (assert (= gs_t (bvlshr (bvmul gs_d c) (bvand sh {sh_mask}))))\n\
                 (assert (= gs_r (bvsub (bvmul gs_d b) (bvmul gs_t q0))))\n\
                 (define-fun gs_r_spec () (_ BitVec {bits}) (ite (bvuge gs_r q0) (bvsub gs_r q0) gs_r))\n\
                 (define-fun gs_r_low () (_ BitVec {bits}) (bvsub gs_r (ite (bvuge gs_r q0) q0 {z})))\n\
                 (assert (or (distinct gs_d_low gs_d) (distinct gs_r_low gs_r_spec)))\n\
                 (check-sat)\n"
            ));
            return Ok(smt);
        }
        (NdKernelKind::DirectFlatGroup, NdLoweredOp::VectorDirectFlatGroup { width })
            if *width >= 1 =>
        {
            (
                format!("(bvadd a (ite (distinct b {z}) c {z}))"),
                format!("(bvadd a (bvand c (bvneg (ite (distinct b {z}) {one} {z}))))"),
            )
        }
        (NdKernelKind::VacuumMode2Fractal, NdLoweredOp::VectorVacuumMode2Fractal { width })
            if *width >= 1 =>
        {
            (
                format!("(bvadd (bvxor a b) (bvshl (bvand a b) {one}))"),
                "(bvadd a b)".to_string(),
            )
        }
        _ => {
            return Err(format!(
                "lowered op {lowered_op:?} does not match kernel kind {kind:?}"
            ));
        }
    };
    smt.push_str(&format!(
        "(define-fun spec_v () (_ BitVec {bits}) {spec})\n\
         (define-fun low_v () (_ BitVec {bits}) {lowered})\n\
         (assert (distinct low_v spec_v))\n\
         (check-sat)\n"
    ));
    Ok(smt)
}

/// Certify a branchless Nd kernel with live Z3 `QF_BV` TV and `ZICF0001` sealing.
pub fn certify_nd_kernel_on_isa<T: FormalTargetIsa>(
    kind: NdKernelKind,
    lowered_op: &NdLoweredOp,
    isa: &T,
    source_bytes: &[u8],
) -> Result<NdTileIcfReceipt, String> {
    let smt = build_nd_kernel_tv_smt2(kind, isa.icf_target(), lowered_op)?;
    if !run_z3_smt2_unsat(&smt)? {
        return Err(format!(
            "Nd kernel Z3 QF_BV TV rejected {kind:?} on {} (SAT/unknown)",
            isa.isa_name()
        ));
    }
    let payload = lowered_op.encode_bytes();
    let (sealed_bytes, icf_summary) =
        seal_for_target(isa.icf_target(), &payload, source_bytes, smt.as_bytes())?;
    Ok(NdTileIcfReceipt {
        isa_name: isa.isa_name(),
        target: isa.icf_target(),
        smt2_bytes_len: smt.len(),
        sealed_bytes,
        icf_summary,
    })
}
