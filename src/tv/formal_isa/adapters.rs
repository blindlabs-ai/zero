// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Concrete [`FormalTargetIsa`] adapters for all four silicon targets:
//! - [`X86_64Avx2Isa`] (`ELF64` + `verify_emitted_kernel_bytes` + `.note.zero.icf`)
//! - [`Arm64NeonIsa`] (`Mach-O ARM64` + `Arm64Machine` + `verify_arm64_machine_z3` + `ZICF`)
//! - [`AppleMetal4Isa`] (`ZMTL0001` + `MetalGpuMachine` + `verify_metal_ring_quotient_z3` + `ZICF`)
//! - [`Wasm32SimdIsa`] (W3C `.wasm` + `Wasm32Machine` + `verify_wasm32_machine_z3` + `"zero.icf"`)

use crate::cli::{CertifiedArtifact, CompileTarget, compile_and_verify_function};
use crate::ir::{ArchProfile, ElemTy, Function, Op};
use crate::tv::arm64_machine::{Arm64Machine, verify_arm64_machine_z3};
use crate::tv::formal_isa::x86_eval::eval_x86_64_scalar;
use crate::tv::formal_isa::{
    CompiledIsaArtifact, FormalTargetIsa, IsaTvProof, X86CompiledPayload, canonical_scalar_smt64,
};
use crate::tv::is_compiled_from::{
    IcfTarget, IsCompiledFromCert, append_elf64_icf_note, append_macho_icf_trailer,
    append_wasm_icf_section, append_zmtl_icf_trailer,
};
use crate::tv::metal_machine::{MetalGpuMachine, decode_zmtl_container};
use crate::tv::rvsdg_bv::{
    DEFAULT_MAX_THETA_UNROLL, allocate_shared_inputs, encode_function_bv_bounded_with_bounds,
    return_values_equal,
};
use crate::tv::smt2::{SmtBuilder, TvVerdict, bveq, smt_and, smt_not};
use crate::tv::universal_compiler::{
    compile_rvsdg_to_arm64_macho, compile_rvsdg_to_metal_zmtl, compile_rvsdg_to_wasm32_module,
    verify_metal_ring_quotient_z3,
};
use crate::tv::wasm32_machine::{
    Wasm32Machine, WasmExecOp, WasmVal, decode_wasm_ops, verify_wasm32_machine_z3,
};
use crate::tv::x86_bv::encode_lowering_bv;
use crate::tv::x86_decode::verify_emitted_kernel_bytes;

const X86_TV_TIMEOUT_MS: u64 = 15_000;
const X86_WITNESS_TIMEOUT_MS: u32 = 15_000;
const ARM64_ENTRY_PC: u64 = 0x1000;
const ARM64_INIT_SP: u64 = 0x0010_0000;
const MACHINE_STEP_FUEL: usize = 4096;

/// `x86_64` / AVX2 target adapter (`Z/2^64`, `ELF64` `.note.zero.icf`).
#[derive(Clone, Copy, Debug, Default)]
pub struct X86_64Avx2Isa;

/// ARM64 / NEON target adapter (`Z/2^64`, `Mach-O` ARM64 + `ZICF` trailer).
#[derive(Clone, Copy, Debug, Default)]
pub struct Arm64NeonIsa;

/// Apple Metal 4 GPU target adapter (`Z/2^32` ring quotient, `ZMTL0001` + `ZICF` trailer).
#[derive(Clone, Copy, Debug, Default)]
pub struct AppleMetal4Isa;

/// WebAssembly 32 + SIMD128 target adapter (`Z/2^64`, W3C `.wasm` `"zero.icf"` section).
#[derive(Clone, Copy, Debug, Default)]
pub struct Wasm32SimdIsa;

fn check_artifact_target(
    expected_target: IcfTarget,
    isa_name: &'static str,
    art: &CompiledIsaArtifact,
) -> Result<(), String> {
    if art.target != expected_target {
        return Err(format!(
            "cross-ISA artifact rejected by `{isa_name}`: artifact target {:?} != {:?}",
            art.target, expected_target
        ));
    }
    Ok(())
}

fn build_x86_lowering_smt2(
    opt_func: &Function,
    witness: &crate::ir::EquivWitness,
) -> Result<Vec<u8>, String> {
    let mut builder = SmtBuilder::new();
    let inputs = allocate_shared_inputs(&mut builder, opt_func)
        .map_err(|e| format!("x86_64 allocate_shared_inputs failed: {e}"))?;
    let (ir_out, _, ir_bounds) = encode_function_bv_bounded_with_bounds(
        &mut builder,
        opt_func,
        "ir",
        &inputs,
        DEFAULT_MAX_THETA_UNROLL,
    )
    .map_err(|e| format!("x86_64 encode_function_bv failed: {e}"))?;
    for pred in ir_bounds {
        builder.assert(&pred);
    }
    let asm_out = encode_lowering_bv(&mut builder, opt_func, witness, "asm", &inputs)
        .map_err(|e| format!("x86_64 encode_lowering_bv failed: {e}"))?;
    if ir_out.returns.len() != asm_out.returns.len() {
        return Err(format!(
            "x86_64 lowering return arity mismatch: {} != {}",
            ir_out.returns.len(),
            asm_out.returns.len()
        ));
    }
    let mut eq_terms = Vec::with_capacity(ir_out.returns.len() + ir_out.final_mems.len());
    for (idx, (ir_ret, asm_ret)) in ir_out
        .returns
        .iter()
        .zip(asm_out.returns.iter())
        .enumerate()
    {
        let ty = opt_func.return_tys.get(idx).copied().unwrap_or(ElemTy::I64);
        if ty.is_mem_token() {
            continue;
        }
        eq_terms.push(return_values_equal(ir_ret, asm_ret, ty));
    }
    let uses_mem = opt_func.nodes.iter().any(|n| matches!(n.op, Op::Store { .. }))
        || witness
            .blocks
            .iter()
            .any(|b| b.instrs.iter().any(|i| matches!(i.op, crate::ir::MachineOp::Store { .. })));
    if uses_mem {
        for (ir_mem, asm_mem) in ir_out.final_mems.iter().zip(asm_out.final_mems.iter()) {
            eq_terms.push(bveq(ir_mem, asm_mem));
        }
    }
    builder.assert(&smt_not(&smt_and(&eq_terms)));
    let verdict = builder
        .check_sat_with_timeout(X86_WITNESS_TIMEOUT_MS)
        .map_err(|e| format!("x86_64 lowering Z3 check failed: {e}"))?;
    if verdict != TvVerdict::ProvenEquivalent {
        return Err(format!("x86_64 lowering Z3 witness not unsat: {verdict:?}"));
    }
    let mut smt2 = builder.render_body(X86_WITNESS_TIMEOUT_MS);
    smt2.push_str("(check-sat)\n");
    Ok(smt2.into_bytes())
}

impl FormalTargetIsa for X86_64Avx2Isa {
    fn isa_name(&self) -> &'static str {
        "x86_64-avx2"
    }

    fn icf_target(&self) -> IcfTarget {
        IcfTarget::X86_64Avx2
    }

    fn carrier_bits(&self) -> u32 {
        64
    }

    fn compile_scalar(&self, func: &Function) -> Result<CompiledIsaArtifact, String> {
        let bundle =
            compile_and_verify_function(func, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)?;
        let compiled = match bundle.artifact {
            CertifiedArtifact::X86Object(c) => c,
            _ => return Err("expected X86Object artifact from compile_and_verify_function".into()),
        };
        let code_len = compiled.witness.layout.code_len;
        let const_pool_len = compiled.witness.layout.const_pool_len;
        let payload = X86CompiledPayload {
            opt_func: bundle.opt.optimized.func,
            witness: compiled.witness,
            code_len,
            const_pool_len,
        };
        Ok(CompiledIsaArtifact {
            isa_name: self.isa_name(),
            target: self.icf_target(),
            carrier_bits: self.carrier_bits(),
            code_bytes: compiled.code_bytes,
            container_bytes: compiled.elf_bytes,
            aux_text: None,
            arity: func.params.len(),
            x86_payload: Some(Box::new(payload)),
        })
    }

    fn eval_artifact(&self, art: &CompiledIsaArtifact, args: &[u64]) -> Result<u64, String> {
        check_artifact_target(self.icf_target(), self.isa_name(), art)?;
        let payload = art
            .x86_payload
            .as_deref()
            .ok_or_else(|| "missing x86_payload for x86_64 eval_artifact".to_string())?;
        let code_end = if payload.code_len > 0 {
            payload.code_len.min(art.code_bytes.len())
        } else {
            art.code_bytes.len()
        };
        eval_x86_64_scalar(&art.code_bytes[..code_end], args)
    }

    fn verify_z3_tv(
        &self,
        func: &Function,
        art: &CompiledIsaArtifact,
    ) -> Result<IsaTvProof, String> {
        let _ = func;
        check_artifact_target(self.icf_target(), self.isa_name(), art)?;
        let payload = art
            .x86_payload
            .as_deref()
            .ok_or_else(|| "missing x86_payload for x86_64 verify_z3_tv".to_string())?;
        let kernel_len = payload
            .code_len
            .saturating_add(payload.const_pool_len)
            .min(art.code_bytes.len());
        let kernel_bytes = &art.code_bytes[..kernel_len];
        let report = verify_emitted_kernel_bytes(
            &payload.opt_func,
            &payload.witness,
            kernel_bytes,
            None,
            X86_TV_TIMEOUT_MS,
        )
        .map_err(|e| format!("x86_64 byte-level Z3 TV error: {e}"))?;
        match report.verdict {
            TvVerdict::ProvenEquivalent => {}
            TvVerdict::Counterexample(model) => {
                return Err(format!("x86_64 byte-level Z3 TV sat counterexample: {model}"));
            }
            TvVerdict::Unknown(reason) => {
                return Err(format!("x86_64 byte-level Z3 TV unknown: {reason}"));
            }
        }
        let smt2_bytes = build_x86_lowering_smt2(&payload.opt_func, &payload.witness)?;
        IsaTvProof::from_live_unsat(smt2_bytes, "z3_qf_bv_x86_64_emitted_bytes_unsat")
    }

    fn seal_icf(
        &self,
        func: &Function,
        art: &CompiledIsaArtifact,
        tv: &IsaTvProof,
        source_bytes: &[u8],
    ) -> Result<Vec<u8>, String> {
        let _ = func;
        check_artifact_target(self.icf_target(), self.isa_name(), art)?;
        let cert = IsCompiledFromCert::seal_with_witness(
            IcfTarget::X86_64Avx2,
            source_bytes,
            &art.container_bytes,
            tv.witness(),
        )?;
        append_elf64_icf_note(&art.container_bytes, &cert)
    }
}

impl FormalTargetIsa for Arm64NeonIsa {
    fn isa_name(&self) -> &'static str {
        "arm64-neon"
    }

    fn icf_target(&self) -> IcfTarget {
        IcfTarget::MachoArm64
    }

    fn carrier_bits(&self) -> u32 {
        64
    }

    fn compile_scalar(&self, func: &Function) -> Result<CompiledIsaArtifact, String> {
        let (code, macho) = compile_rvsdg_to_arm64_macho(func)?;
        Ok(CompiledIsaArtifact {
            isa_name: self.isa_name(),
            target: self.icf_target(),
            carrier_bits: self.carrier_bits(),
            code_bytes: code,
            container_bytes: macho,
            aux_text: None,
            arity: func.params.len(),
            x86_payload: None,
        })
    }

    fn eval_artifact(&self, art: &CompiledIsaArtifact, args: &[u64]) -> Result<u64, String> {
        check_artifact_target(self.icf_target(), self.isa_name(), art)?;
        if args.len() > 8 {
            return Err(format!("ARM64 scalar eval supports <= 8 args, got {}", args.len()));
        }
        let mut machine = Arm64Machine::new(ARM64_ENTRY_PC, ARM64_INIT_SP);
        for (i, &v) in args.iter().enumerate() {
            machine.x[i] = v;
        }
        machine.load_code(ARM64_ENTRY_PC, &art.code_bytes);
        machine.run(MACHINE_STEP_FUEL)?;
        if !machine.halted {
            return Err("ARM64 machine did not halt within step fuel".into());
        }
        Ok(machine.x[0])
    }

    fn verify_z3_tv(
        &self,
        func: &Function,
        art: &CompiledIsaArtifact,
    ) -> Result<IsaTvProof, String> {
        check_artifact_target(self.icf_target(), self.isa_name(), art)?;
        let spec64 = canonical_scalar_smt64(func)?;
        let (unsat, smt2) = verify_arm64_machine_z3(&art.code_bytes, &spec64)?;
        if !unsat {
            return Err("ARM64 machine Z3 TV returned sat/unknown".into());
        }
        IsaTvProof::from_live_unsat(smt2.into_bytes(), "z3_qf_bv_arm64_macho_unsat")
    }

    fn seal_icf(
        &self,
        func: &Function,
        art: &CompiledIsaArtifact,
        tv: &IsaTvProof,
        source_bytes: &[u8],
    ) -> Result<Vec<u8>, String> {
        let _ = func;
        check_artifact_target(self.icf_target(), self.isa_name(), art)?;
        let cert = IsCompiledFromCert::seal_with_witness(
            IcfTarget::MachoArm64,
            source_bytes,
            &art.container_bytes,
            tv.witness(),
        )?;
        append_macho_icf_trailer(&art.container_bytes, &cert)
    }
}

impl FormalTargetIsa for AppleMetal4Isa {
    fn isa_name(&self) -> &'static str {
        "apple-metal-4"
    }

    fn icf_target(&self) -> IcfTarget {
        IcfTarget::MetalAir
    }

    fn carrier_bits(&self) -> u32 {
        32
    }

    fn compile_scalar(&self, func: &Function) -> Result<CompiledIsaArtifact, String> {
        let (zmtl, msl, _) = compile_rvsdg_to_metal_zmtl(func)?;
        Ok(CompiledIsaArtifact {
            isa_name: self.isa_name(),
            target: self.icf_target(),
            carrier_bits: self.carrier_bits(),
            code_bytes: zmtl.clone(),
            container_bytes: zmtl,
            aux_text: Some(msl),
            arity: func.params.len(),
            x86_payload: None,
        })
    }

    fn eval_artifact(&self, art: &CompiledIsaArtifact, args: &[u64]) -> Result<u64, String> {
        check_artifact_target(self.icf_target(), self.isa_name(), art)?;
        if args.len() > 8 {
            return Err(format!("Metal 4 scalar eval supports <= 8 args, got {}", args.len()));
        }
        let (tg_budget, ops) = decode_zmtl_container(&art.code_bytes)?;
        let mut gpu = MetalGpuMachine::new(0, usize::try_from(tg_budget).unwrap_or(4096))?;
        for lane in 0..gpu.r_i32.len() {
            for (i, &v) in args.iter().enumerate() {
                gpu.r_i32[lane][i] = (v as u32) as i32;
            }
        }
        gpu.run(&ops, MACHINE_STEP_FUEL)?;
        if !gpu.halted {
            return Err("Metal 4 GPU machine did not halt within step fuel".into());
        }
        Ok(gpu.r_i32[0][0] as u32 as u64)
    }

    fn verify_z3_tv(
        &self,
        func: &Function,
        art: &CompiledIsaArtifact,
    ) -> Result<IsaTvProof, String> {
        check_artifact_target(self.icf_target(), self.isa_name(), art)?;
        // Strictly enforce unrestricted Z/2^64 -> Z/2^32 ring homomorphism
        // (`assume_u32_inputs = false`) so non-homomorphic ops like Ushr fail closed.
        let (unsat, smt2) = verify_metal_ring_quotient_z3(func, &art.code_bytes, false)?;
        if !unsat {
            return Err(
                "Metal 4 ring-quotient Z3 TV failed (sat/unknown against unrestricted 64-bit spec)"
                    .into(),
            );
        }
        IsaTvProof::from_live_unsat(smt2.into_bytes(), "z3_qf_bv_metal_ring_quotient_unsat")
    }

    fn seal_icf(
        &self,
        func: &Function,
        art: &CompiledIsaArtifact,
        tv: &IsaTvProof,
        source_bytes: &[u8],
    ) -> Result<Vec<u8>, String> {
        let _ = func;
        check_artifact_target(self.icf_target(), self.isa_name(), art)?;
        let cert = IsCompiledFromCert::seal_with_witness(
            IcfTarget::MetalAir,
            source_bytes,
            &art.container_bytes,
            tv.witness(),
        )?;
        append_zmtl_icf_trailer(&art.container_bytes, &cert)
    }
}

fn required_wasm_locals(ops: &[WasmExecOp], arity: usize) -> usize {
    let mut max_idx = arity;
    for op in ops {
        match *op {
            WasmExecOp::LocalGet(idx) | WasmExecOp::LocalSet(idx) | WasmExecOp::LocalTee(idx) => {
                let needed = (idx as usize).saturating_add(1);
                if needed > max_idx {
                    max_idx = needed;
                }
            }
            _ => {}
        }
    }
    max_idx
}

impl FormalTargetIsa for Wasm32SimdIsa {
    fn isa_name(&self) -> &'static str {
        "wasm32-simd128"
    }

    fn icf_target(&self) -> IcfTarget {
        IcfTarget::Wasm32Simd128
    }

    fn carrier_bits(&self) -> u32 {
        64
    }

    fn compile_scalar(&self, func: &Function) -> Result<CompiledIsaArtifact, String> {
        let (wasm_raw, wasm_mod) = compile_rvsdg_to_wasm32_module(func)?;
        Ok(CompiledIsaArtifact {
            isa_name: self.isa_name(),
            target: self.icf_target(),
            carrier_bits: self.carrier_bits(),
            code_bytes: wasm_raw,
            container_bytes: wasm_mod,
            aux_text: None,
            arity: func.params.len(),
            x86_payload: None,
        })
    }

    fn eval_artifact(&self, art: &CompiledIsaArtifact, args: &[u64]) -> Result<u64, String> {
        check_artifact_target(self.icf_target(), self.isa_name(), art)?;
        if args.len() != art.arity {
            return Err(format!(
                "Wasm32 scalar eval expected {} args, got {}",
                art.arity,
                args.len()
            ));
        }
        let ops = decode_wasm_ops(&art.code_bytes)?;
        let n_locals = required_wasm_locals(&ops, art.arity);
        let mut locals = vec![WasmVal::I64(0); n_locals];
        for (i, &v) in args.iter().enumerate() {
            locals[i] = WasmVal::I64(v as i64);
        }
        let mut vm = Wasm32Machine::new(1, 4, locals)?;
        let (_, ret) = vm.run(&ops, MACHINE_STEP_FUEL)?;
        match ret {
            Some(WasmVal::I64(v)) => Ok(v as u64),
            other => Err(format!("Wasm32 scalar eval expected Some(I64), got {other:?}")),
        }
    }

    fn verify_z3_tv(
        &self,
        func: &Function,
        art: &CompiledIsaArtifact,
    ) -> Result<IsaTvProof, String> {
        check_artifact_target(self.icf_target(), self.isa_name(), art)?;
        let spec64 = canonical_scalar_smt64(func)?;
        let (unsat, smt2) = verify_wasm32_machine_z3(&art.code_bytes, art.arity, &spec64)?;
        if !unsat {
            return Err("Wasm32 machine Z3 TV returned sat/unknown".into());
        }
        IsaTvProof::from_live_unsat(smt2.into_bytes(), "z3_qf_bv_wasm32_unsat")
    }

    fn seal_icf(
        &self,
        func: &Function,
        art: &CompiledIsaArtifact,
        tv: &IsaTvProof,
        source_bytes: &[u8],
    ) -> Result<Vec<u8>, String> {
        let _ = func;
        check_artifact_target(self.icf_target(), self.isa_name(), art)?;
        let cert = IsCompiledFromCert::seal_with_witness(
            IcfTarget::Wasm32Simd128,
            source_bytes,
            &art.container_bytes,
            tv.witness(),
        )?;
        append_wasm_icf_section(&art.container_bytes, &cert)
    }
}
