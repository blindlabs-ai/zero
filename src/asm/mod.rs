//! `zero-asm`: ISLE instruction selection and direct machine-code / container
//! emission (`x86_64` AVX2/AVX-512 `ELF64`, `AArch64` NEON `ELF64`, `WASM32` SIMD128)
//! with exact `EquivWitness` generation.

#![forbid(unsafe_code)]

pub mod aarch64;
pub mod agx;
mod backend_common;
pub mod elf64;
pub mod isle;
pub mod sbpf;
pub mod target;
pub mod wasm32;
pub mod x86_64;

pub use aarch64::{CompiledAarch64, compile_aarch64_object};
pub use sbpf::{
    CompiledSbpf, EM_BPF, EM_SBPF, SbpfElfInfo, SbpfInsn, SbpfVerifyReport, compile_sbpf_object,
    compile_sbpf_so, disassemble_sbpf, emit_sbpf_elf, parse_sbpf_elf, verify_sbpf_elf,
    verify_sbpf_program,
};
pub use elf64::{
    ELF_EXEC_BASE, ELF_EXEC_TEXT_OFF, ELF_EXEC_TEXT_VADDR, ElfExecSummary, ElfObjectSummary,
    ElfReloc, ElfSymbol, elf64_exec_data_vaddr, emit_elf64_executable, emit_elf64_object,
    verify_elf64_executable, verify_elf64_object,
};
pub use isle::{
    CpuCostModel, CpuOpCost, LoweredBlock, LoweredFunction, LoweredInstr, LoweredOp,
    MonoidAsmSummary, PackedSimdInfo, SelectedClass, UnaryKind, VEC_BASIS_RULES, VecBasisKind,
    VecBasisRule, Zen2Cost, classify_monoid_avx2_summary, default_reg_map, has_zero_d_lut8,
    rule_basis_bytes, score_simd_candidate, select_best_simd_class, select_function,
    select_function_for_target_cpu, select_rule_with_cost, sequentialize_parallel_moves,
    zen2_op_cost,
};
pub use target::{
    ALL_TARGET_CPUS, CPU_SPECS, CpuSpec, CpuVendor, SgemmTileSchedule, TargetCpu, all_target_cpus,
    cpu_arch_profile, cpu_spec, parse_target_cpu, sgemm_tile_schedule,
};
pub use wasm32::{CompiledWasm32, WasmSummary, compile_wasm32, verify_wasm_module};
pub use x86_64::{
    CompiledX86, EM_AARCH64, EM_X86_64, ET_EXEC, ET_REL, EvexDecoded, EvexMem, ExecHostStub,
    ExecSpec, HostCallSegments, HostTableReg, block_is_xmm16_only, build_host_call_segments,
    compile_evex_object, compile_x86_64_exec, compile_x86_64_exec_with_hosts,
    compile_x86_64_object, decode_evex_insn, emit_host_call_trampoline, emit_vex_alu_mem,
    encode_evex_mem_compressed, encode_evex_mem_exact_disp, encode_evex_vbroadcastss_mem,
    encode_evex_vfmadd231ps, encode_evex_vmovss_load, encode_evex_vmovss_store,
    encode_evex_vmovups_load, encode_evex_vmovups_rr, encode_evex_vmovups_store,
    encode_evex_vxorps, encode_vzeroupper, evex_tuple_scale, evex4_bytes,
};

use crate::ir::{ArchProfile, DangerSignal, Function, RegMap, SafetyWitness};

/// Selects and compiles a single RVSDG `Function` into an `x86_64` `ET_REL` object.
pub fn compile_function_x86_64(
    func: &Function,
    safety: Option<&SafetyWitness>,
    reg_map: Option<&RegMap>,
    profile: ArchProfile,
) -> Result<CompiledX86, DangerSignal> {
    let lowered = select_function(func, safety, reg_map, profile)?;
    compile_x86_64_object(&lowered)
}

/// Selects and compiles a single RVSDG `Function` into an `x86_64` `ET_REL` object
/// targeted at `target_cpu` (`Zen1..Zen5`, `XeonSkylake..XeonGraniteRapids`).
pub fn compile_function_for_target_cpu(
    func: &Function,
    safety: Option<&SafetyWitness>,
    reg_map: Option<&RegMap>,
    target_cpu: TargetCpu,
) -> Result<CompiledX86, DangerSignal> {
    let lowered = select_function_for_target_cpu(func, safety, reg_map, target_cpu)?;
    if target_cpu.spec().evex_512
        && lowered.reg_map.frame_bytes > 0
        && lowered.reg_map.stack_slots.is_empty()
        && lowered
            .packed_info
            .is_some_and(|p| p.class == SelectedClass::VecF32x16 && p.is_counted_loop)
    {
        return compile_evex_object(&lowered);
    }
    compile_x86_64_object(&lowered)
}

/// Convenience wrapper compiling a `Function` for `target_cpu` without external witnesses.
pub fn compile_for_target_cpu(
    func: &Function,
    target_cpu: TargetCpu,
) -> Result<CompiledX86, DangerSignal> {
    compile_function_for_target_cpu(func, None, None, target_cpu)
}
