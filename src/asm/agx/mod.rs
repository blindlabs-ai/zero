// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Native Apple Silicon M2 Max G14X AGX GPU ISA backend (zero Xcode / zero xcrun):
//! - `binarch`: hardened `MTLBinaryArchive` (`0xcbfebabe`) parser/builder/patcher.
//! - `isa`: G14X AGX encoder, decoder, and disassembler.
//! - `eval`: deterministic 32-lane SIMDgroup G14X AGX software interpreter.
//! - `lower`: `RVSDG` and `ZICF0001`-verified `ZMTL0001` -> raw G14X AGX lowering + parity checker.

pub mod binarch;
pub mod eval;
pub mod isa;
pub mod lower;

pub use binarch::{
    AgxCodeSpan, CPU_TYPE_AIR64, CPU_TYPE_APPLE_GPU, FAT_MAGIC_BE, LC_SEGMENT_64, LC_SYMTAB,
    MACHO64_MAGIC_LE, MH_OBJECT, build_agx_binarch, locate_agx_code, patch_agx_binarch_op,
};
pub use eval::{
    AGX_DEFAULT_FUEL, AGX_NUM_REGS, AGX_SIMD_LANES, AgxMachine, eval_agx_binarch_vec2,
    eval_agx_g14x, eval_agx_g14x_buffers, eval_agx_g14x_vec2,
};
pub use isa::{
    AGX_SR_GID_X, AGX_SR_LANE_ID, AGX_SR_TG_ID_X, AgxInsn, BITOP_LUT_AND, BITOP_LUT_OR,
    BITOP_LUT_XOR, SHIFT_MODE_IMM_LEFT, SHIFT_MODE_REG_LEFT, SHIFT_MODE_REG_LSHR,
    UNIFORM_MODE_CONST_I32, UNIFORM_MODE_PRED_EQ_ZERO, UNIFORM_MODE_RESET_MASK, decode_agx_insn,
    disassemble_agx_code, encode_agx_bitop, encode_agx_device_load, encode_agx_device_store,
    encode_agx_fadd32, encode_agx_ffma32, encode_agx_fmul32, encode_agx_get_sr, encode_agx_iadd,
    encode_agx_imad, encode_agx_imul, encode_agx_ishl, encode_agx_isub, encode_agx_st_uniform,
    encode_agx_stop, encode_agx_trap, encode_agx_wait, encode_g14x_alu8, format_agx_disasm,
};
pub use lower::{
    CompiledAgxArtifact, compile_rvsdg_to_agx_g14x, eval_zmtl_scalar, lower_metal_ops_to_agx_g14x,
    lower_zmtl_to_agx_g14x, splitmix64_next, verify_agx_single_axiom_parity,
};
