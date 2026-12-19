//! Solana sBPF backend: 8-byte LE ISA encoder/decoder, built-in disassembler,
//! `ELF64` (`EM_SBPF = 263` / `EM_BPF = 247`) shared-object emitter/parser,
//! fail-closed bytecode verifier with Agave CU upper-bound estimation, and
//! `LoweredFunction` -> sBPF lowering.

#![forbid(unsafe_code)]

pub mod disasm;
pub mod elf;
pub mod isa;
pub mod lower;
pub mod verify;

pub use disasm::{disassemble_sbpf, format_sbpf_insn};
pub use elf::{EM_BPF, EM_SBPF, SbpfElfInfo, emit_sbpf_elf, parse_sbpf_elf};
pub use isa::{
    BPF_ALU, BPF_ALU64, BPF_B, BPF_DW, BPF_H, BPF_IMM, BPF_JMP, BPF_JMP32, BPF_K, BPF_LD,
    BPF_LDX, BPF_MEM, BPF_ST, BPF_STX, BPF_W, BPF_X, OPC_CALL, OPC_CALLX, OPC_EXIT, OPC_JA,
    OPC_LDDW, R10_FP, SBPF_MAX_FRAME_BYTES, SBPF_REG_COUNT, SbpfAluOp, SbpfInsn, SbpfJmpOp,
    SbpfMemSize, decode_sbpf_stream, encode_sbpf_stream,
};
pub use lower::{CompiledSbpf, compile_sbpf_object, compile_sbpf_so};
pub use verify::{
    AGAVE_CU_PER_INSN, AGAVE_CU_PER_SYSCALL, MAX_VERIFIED_LOOP_TRIP, SbpfVerifyReport,
    verify_sbpf_elf, verify_sbpf_program,
};
