//! Direct `x86_64` scalar, AVX2, AVX-512 EVEX, and strict `W^X` `ELF64`
//! (`ET_REL` and `ET_EXEC`) emitter with exact `EquivWitness` generation.

pub mod affine_stream;
mod bit_step;
pub mod delta_bitpar;
mod encode;
pub mod evex;
mod exec;
mod fp_ext;
pub mod host_call;
mod hot_cold;
pub mod nibble_lut_accum;
mod scalar;
mod scalar_ops;
mod scratch;
mod simd;
pub mod tropical_dp;
mod vex;

pub use crate::ir::util::{EM_AARCH64, EM_X86_64, ET_EXEC, ET_REL};

pub use crate::asm::elf64::{
    ELF_EXEC_BASE, ELF_EXEC_TEXT_OFF, ELF_EXEC_TEXT_VADDR, ElfExecSummary, ElfObjectSummary,
    ElfReloc, ElfSymbol, elf64_exec_data_vaddr, emit_elf64_executable, emit_elf64_object,
    verify_elf64_executable, verify_elf64_object,
};
pub use encode::{emit_vex_alu_mem, evex4_bytes};
pub use evex::{
    EvexDecoded, EvexMem, compile_evex_object, decode_evex_insn, encode_evex_mem_compressed,
    encode_evex_mem_exact_disp, encode_evex_vbroadcastss_mem, encode_evex_vfmadd231ps,
    encode_evex_vmovss_load, encode_evex_vmovss_store, encode_evex_vmovups_load,
    encode_evex_vmovups_rr, encode_evex_vmovups_store, encode_evex_vxorps, encode_vzeroupper,
    evex_tuple_scale,
};
pub use exec::{
    CompiledX86, ExecHostStub, ExecSpec, compile_x86_64_exec, compile_x86_64_exec_with_hosts,
    compile_x86_64_exec_with_hosts_and_layout, compile_x86_64_object,
    compile_x86_64_object_with_layout,
};
pub use host_call::{
    HostCallSegments, HostTableReg, build_host_call_segments, emit_host_call_trampoline,
};
pub use hot_cold::X86HotColdLayout;
pub use scalar::block_is_xmm16_only;
pub use simd::ENABLE_VEC_I64X4_MEM_FOLD;
