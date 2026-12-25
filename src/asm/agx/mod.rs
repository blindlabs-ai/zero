// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Native Apple Silicon M2 Max G14X AGX GPU ISA backend (zero Xcode / zero xcrun):
//! - `binarch`: hardened `MTLBinaryArchive` (`0xcbfebabe`) parser/builder/patcher.
//! - `isa`: G14X AGX encoder, decoder, and disassembler.
//! - `eval`: deterministic 32-lane SIMDgroup G14X AGX software interpreter.
//! - `lower`: `RVSDG` and `ZICF0001`-verified `ZMTL0001` -> raw G14X AGX lowering + parity checker.

pub mod binarch;
pub mod device;
pub mod device_mem;
pub mod e0_topk;
pub mod eval;
pub mod grid_lower;
mod grid_lower_gpu;
pub mod grid_util;
pub mod grid_verify;
pub mod i2_swar;
pub mod isa;
pub mod lower;
pub mod rrf_fuse;
pub mod seatbelt;

pub use binarch::{
    AgxCodeSpan, AgxDriverEnvelopeInfo, CPU_SUBTYPE_AIR64_V2, CPU_SUBTYPE_APPLE_G14X,
    CPU_TYPE_AIR64, CPU_TYPE_APPLE_GPU, FAT_MAGIC_BE, LC_AIR_METADATA, LC_BUILD_VERSION,
    LC_SEGMENT_64, LC_SYMTAB, LC_UUID, MACHO64_MAGIC_LE, MH_GPU_BINARCH, MH_OBJECT,
    build_agx_binarch, build_agx_driver_binarch, inject_agx_code_in_place,
    inspect_agx_binarch_envelope, locate_agx_code, patch_agx_binarch_op,
};
pub use device::{AGX_MAX_TG_THREADS, AgxDevice, AgxDispatchConfig, AgxDispatchStats};
pub use device_mem::{AgxBuffer, read_mem_fmt, write_mem_fmt};
pub use e0_topk::{
    AGX_E0_SORT_TOPK_FN, AGX_E0_SORT_TOPK_MSL, AgxE0TopkArtifact,
    BLINDCORE_CLIENT_KERNEL_WASM_SHA256, build_agx_e0_sort_topk_i64_kernel,
    eval_agx_e0_sort_topk_i64, eval_agx_e0_sort_topk_i64_batch, reference_e0_sort_topk_i64,
};
pub use i2_swar::{
    AGX_I2_COMPOSE_SWAR_FN, AGX_I2_COMPOSE_SWAR_MSL, AgxI2SwarArtifact,
    build_agx_i2_compose_swar_kernel, eval_agx_i2_compose_mod4_bytes, swar_compose_i2_mod4_u32,
    swar_diff_i2_mod4_u32, swar_invert_i2_mod4_u32,
};
pub use eval::{
    AGX_DEFAULT_FUEL, AGX_NUM_REGS, AGX_SIMD_LANES, AgxGridSpec, AgxMachine,
    eval_agx_binarch_vec2, eval_agx_g14x, eval_agx_g14x_buffers, eval_agx_g14x_grid,
    eval_agx_g14x_vec2,
};
pub use grid_lower::{
    CompiledAgxGridArtifact, compile_grid_rvsdg_to_agx_g14x, compile_grid_rvsdg_to_agx_g14x_opt,
};
pub use grid_util::param_name_to_agx_sr;
pub use grid_verify::{
    AGX_GRID_DEFAULT_DIM_2D, AGX_GRID_DEFAULT_LANES_1D, AGX_GRID_DEFAULT_SEED,
    AGX_GRID_MIN_PARITY_LANES, AGX_GRID_REF_LOOP_FUEL, AGX_GRID_Z3_MAX_UNROLL,
    AGX_GRID_Z3_NESTED_UNROLL, AgxGridVerifyReceipt, agx_hex32,
    verify_agx_grid_execution_parity, verify_agx_grid_full, verify_agx_grid_z3_tv,
};
pub use isa::{
    AGX_FMT_F32, AGX_FMT_I8, AGX_FMT_I16, AGX_FMT_U8, AGX_FMT_U16, AGX_FMT_U32, AGX_SR_GID_X,
    AGX_SR_GID_Y, AGX_SR_GID_Z, AGX_SR_GRID_SIZE_X, AGX_SR_GRID_SIZE_Y, AGX_SR_GRID_SIZE_Z,
    AGX_SR_LANE_ID, AGX_SR_LID_X, AGX_SR_LID_Y, AGX_SR_LID_Z, AGX_SR_SIMD_ID, AGX_SR_TG_ID_X,
    AGX_SR_TG_ID_Y, AGX_SR_TG_ID_Z, AGX_SR_TG_SIZE_X, AGX_SR_TG_SIZE_Y, AGX_SR_TG_SIZE_Z,
    AGX_SR_THREAD_IN_TG, ATOMIC_ADD_F32, ATOMIC_ADD_U32, ATOMIC_MAX_U32, ATOMIC_MIN_U32,
    ATOMIC_SUB_U32, ATOMIC_XCHG_U32, AgxInsn, BITCNT_BITNOT, BITCNT_LZCNT, BITCNT_POPCNT,
    BITCNT_TZCNT, BITOP_LUT_AND, BITOP_LUT_OR, BITOP_LUT_XOR, FCMP_OEQ, FCMP_OGE, FCMP_OGT,
    FCMP_OLE, FCMP_OLT, FCMP_ONE, FCVT_F32_TO_I32, FCVT_FABS32, FCVT_FCOS32, FCVT_FEXP32,
    FCVT_FFLOOR32, FCVT_FLOG32, FCVT_FNEG32, FCVT_FRSQRT32, FCVT_FSIN32, FCVT_FSQRT32,
    FCVT_I32_TO_F32, FCVT_U32_TO_F32, ICMP_EQ, ICMP_GES, ICMP_GEU, ICMP_GTS, ICMP_GTU, ICMP_LES,
    ICMP_LEU, ICMP_LTS, ICMP_LTU, ICMP_NE, IDIV_MODE_SDIV, IDIV_MODE_SREM, IDIV_MODE_UDIV,
    IDIV_MODE_UREM, SHIFT_MODE_IMM_LEFT, SHIFT_MODE_REG_ASHR, SHIFT_MODE_REG_LEFT,
    SHIFT_MODE_REG_LSHR, SIMD_OP_BALLOT, SIMD_OP_BROADCAST, SIMD_OP_MAX_F32, SIMD_OP_MIN_F32,
    SIMD_OP_PREFIX_SUM_U32, SIMD_OP_SHUFFLE_DYN, SIMD_OP_SHUFFLE_XOR, SIMD_OP_SUM_F32,
    SIMD_OP_SUM_U32, UNIFORM_MODE_CONST_I32, UNIFORM_MODE_INVERT_MASK, UNIFORM_MODE_LOAD_SLOT,
    UNIFORM_MODE_MASK_AND_NZ, UNIFORM_MODE_POP_MASK, UNIFORM_MODE_PRED_EQ_ZERO,
    UNIFORM_MODE_PUSH_MASK_COPY, UNIFORM_MODE_PUSH_MASK_NZ, UNIFORM_MODE_RESET_MASK,
    decode_agx_insn, disassemble_agx_code, encode_agx_atomic, encode_agx_bitcnt, encode_agx_bitop,
    encode_agx_device_load, encode_agx_device_store, encode_agx_fadd32, encode_agx_fcmp,
    encode_agx_fcvt, encode_agx_fdiv32, encode_agx_ffma32, encode_agx_fldexp32, encode_agx_fmax32,
    encode_agx_fmin32, encode_agx_fmul32, encode_agx_fsub32, encode_agx_get_sr, encode_agx_iadd,
    encode_agx_icmp, encode_agx_idiv, encode_agx_imad, encode_agx_imul, encode_agx_ishl,
    encode_agx_isub, encode_agx_jmp_if_nz, encode_agx_jmp_if_zero, encode_agx_jmp_rel,
    encode_agx_mov, encode_agx_select, encode_agx_simd_op, encode_agx_st_uniform, encode_agx_stop,
    encode_agx_tg_barrier, encode_agx_tg_load, encode_agx_tg_store, encode_agx_trap,
    encode_agx_wait, encode_g14x_alu8, format_agx_disasm, ldexp_f32_exact,
};
pub use lower::{
    CompiledAgxArtifact, compile_rvsdg_to_agx_g14x, eval_zmtl_scalar, lower_metal_ops_to_agx_g14x,
    lower_zmtl_to_agx_g14x, splitmix64_next, verify_agx_single_axiom_parity,
};
pub use rrf_fuse::{
    AGX_RRF_FUSE_FN, AGX_RRF_FUSE_MSL, AgxRrfFuseArtifact, RRF_DEFAULT_K0, RRF_W0_Q20, RRF_W1_Q20,
    RRF_W2_Q20, build_agx_rrf_fuse_kernel, eval_agx_rrf_fuse_trimodal, reference_rrf_score_u32,
};
