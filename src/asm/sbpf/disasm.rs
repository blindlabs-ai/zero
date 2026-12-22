//! Built-in human-readable Solana sBPF disassembler.

#![forbid(unsafe_code)]

use std::fmt::Write as _;

use crate::asm::backend_common::mal_bin;
use crate::ir::DangerSignal;

use super::isa::{
    BPF_ALU, BPF_ALU64, BPF_IMM, BPF_JMP, BPF_JMP32, BPF_K, BPF_LD, BPF_LDX, BPF_MEM, BPF_ST,
    BPF_STX, BPF_X, OPC_CALL, OPC_CALLX, OPC_EXIT, OPC_JA, OPC_LDDW, SbpfAluOp, SbpfInsn,
    SbpfJmpOp, SbpfMemSize, decode_sbpf_stream,
};

fn fmt_mem_off(off: i16) -> String {
    if off < 0 {
        format!("- {}", i32::from(off).wrapping_neg())
    } else {
        format!("+ {off}")
    }
}

/// Disassembles a single instruction slot (plus optional `LDDW` high slot).
pub fn format_sbpf_insn(insn: SbpfInsn, next: Option<SbpfInsn>) -> Result<(String, usize), DangerSignal> {
    if insn.opc == OPC_LDDW {
        let hi = next.ok_or_else(|| mal_bin("truncated LDDW instruction pair"))?;
        if hi.opc != 0x00 {
            return Err(mal_bin(format!(
                "invalid LDDW second-slot opcode {:#04x}",
                hi.opc
            )));
        }
        let val = (u64::from(insn.imm as u32)) | (u64::from(hi.imm as u32) << 32);
        return Ok((format!("lddw r{}, {val:#018x}", insn.dst), 2));
    }
    let class = insn.opc & 0x07;
    let src_is_reg = (insn.opc & BPF_X) != 0;
    let text = match class {
        BPF_ALU | BPF_ALU64 => {
            let suffix = if class == BPF_ALU64 { "64" } else { "32" };
            if insn.opc == (BPF_ALU | 0xD0 | BPF_K) || insn.opc == (BPF_ALU | 0xD0 | BPF_X) {
                let kind = if src_is_reg { "be" } else { "le" };
                format!("{kind}{} r{}", insn.imm, insn.dst)
            } else {
                let op = SbpfAluOp::from_nibble(insn.opc).ok_or_else(|| {
                    mal_bin(format!("invalid sBPF ALU opcode {:#04x}", insn.opc))
                })?;
                if op == SbpfAluOp::Neg {
                    format!("neg{suffix} r{}", insn.dst)
                } else if src_is_reg {
                    format!("{}{suffix} r{}, r{}", op.mnemonic(), insn.dst, insn.src)
                } else {
                    format!("{}{suffix} r{}, {}", op.mnemonic(), insn.dst, insn.imm)
                }
            }
        }
        BPF_LDX if (insn.opc & 0xE0) == BPF_MEM => {
            let sz = SbpfMemSize::from_opcode(insn.opc)
                .ok_or_else(|| mal_bin(format!("invalid LDX size {:#04x}", insn.opc)))?;
            format!(
                "ldx{} r{}, [r{} {}]",
                sz.suffix(),
                insn.dst,
                insn.src,
                fmt_mem_off(insn.off)
            )
        }
        BPF_ST if (insn.opc & 0xE0) == BPF_MEM => {
            let sz = SbpfMemSize::from_opcode(insn.opc)
                .ok_or_else(|| mal_bin(format!("invalid ST size {:#04x}", insn.opc)))?;
            format!(
                "st{} [r{} {}], {}",
                sz.suffix(),
                insn.dst,
                fmt_mem_off(insn.off),
                insn.imm
            )
        }
        BPF_STX if (insn.opc & 0xE0) == BPF_MEM => {
            let sz = SbpfMemSize::from_opcode(insn.opc)
                .ok_or_else(|| mal_bin(format!("invalid STX size {:#04x}", insn.opc)))?;
            format!(
                "stx{} [r{} {}], r{}",
                sz.suffix(),
                insn.dst,
                fmt_mem_off(insn.off),
                insn.src
            )
        }
        BPF_JMP | BPF_JMP32 => match insn.opc {
            OPC_JA => format!("ja {:+}", insn.off),
            OPC_CALL if insn.src == 1 => format!("call pc{:+} ", insn.imm).trim_end().to_owned(),
            OPC_CALL => format!("call {:#010x}", insn.imm as u32),
            OPC_CALLX => format!("callx r{}", insn.imm),
            OPC_EXIT => "exit".to_owned(),
            _ => {
                let op = SbpfJmpOp::from_nibble(insn.opc).ok_or_else(|| {
                    mal_bin(format!("invalid sBPF JMP opcode {:#04x}", insn.opc))
                })?;
                let pfx = if class == BPF_JMP32 { "32" } else { "" };
                if src_is_reg {
                    format!(
                        "{}{pfx} r{}, r{}, {:+}",
                        op.mnemonic(),
                        insn.dst,
                        insn.src,
                        insn.off
                    )
                } else {
                    format!(
                        "{}{pfx} r{}, {}, {:+}",
                        op.mnemonic(),
                        insn.dst,
                        insn.imm,
                        insn.off
                    )
                }
            }
        },
        BPF_LD if (insn.opc & 0xE0) == BPF_IMM => {
            return Err(mal_bin(format!("unsupported LD opcode {:#04x}", insn.opc)));
        }
        _ => {
            return Err(mal_bin(format!("unknown sBPF opcode {:#04x}", insn.opc)));
        }
    };
    Ok((text, 1))
}

/// Disassembles an entire raw sBPF bytecode buffer with PC indices and raw words.
pub fn disassemble_sbpf(bytes: &[u8]) -> Result<String, DangerSignal> {
    let insns = decode_sbpf_stream(bytes)?;
    let mut out = String::with_capacity(insns.len() * 32);
    let mut pc = 0usize;
    while pc < insns.len() {
        let (text, step) = format_sbpf_insn(insns[pc], insns.get(pc + 1).copied())?;
        let _ = writeln!(out, "{pc:04}: {text}");
        pc += step;
    }
    Ok(out)
}
