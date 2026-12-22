//! Authentic 64-bit little-endian Solana sBPF / eBPF instruction codec.
//!
//! Each instruction slot is exactly 8 bytes LE:
//! `[opcode: u8, (src << 4) | dst: u8, off: i16 LE, imm: i32 LE]`.
//! `LDDW` (`0x18`) spans two contiguous 8-byte slots (16 bytes total), where
//! the second slot carries opcode `0x00` and the upper 32 bits in `imm`.

#![forbid(unsafe_code)]

use crate::asm::backend_common::mal_bin;
use crate::ir::DangerSignal;

/// Maximum per-function stack frame size allowed by Solana's sBPF VM (`512 B`).
pub const SBPF_MAX_FRAME_BYTES: u64 = 512;

/// Number of addressable registers (`r0..=r10`; `r10` is read-only frame pointer).
pub const SBPF_REG_COUNT: u8 = 11;

/// Read-only stack frame pointer register.
pub const R10_FP: u8 = 10;

/// Instruction classes (opcode bits 0..=2).
pub const BPF_LD: u8 = 0x00;
pub const BPF_LDX: u8 = 0x01;
pub const BPF_ST: u8 = 0x02;
pub const BPF_STX: u8 = 0x03;
pub const BPF_ALU: u8 = 0x04;
pub const BPF_JMP: u8 = 0x05;
pub const BPF_JMP32: u8 = 0x06;
pub const BPF_ALU64: u8 = 0x07;

/// Source operand modifier (opcode bit 3).
pub const BPF_K: u8 = 0x00;
pub const BPF_X: u8 = 0x08;

/// Memory sizes (opcode bits 3..=4).
pub const BPF_W: u8 = 0x00;
pub const BPF_H: u8 = 0x08;
pub const BPF_B: u8 = 0x10;
pub const BPF_DW: u8 = 0x18;

/// Memory mode (opcode bits 5..=7).
pub const BPF_IMM: u8 = 0x00;
pub const BPF_MEM: u8 = 0x60;

/// Common single-byte opcodes.
pub const OPC_LDDW: u8 = BPF_LD | BPF_DW | BPF_IMM; // 0x18
pub const OPC_LDXW: u8 = BPF_LDX | BPF_W | BPF_MEM; // 0x61
pub const OPC_LDXH: u8 = BPF_LDX | BPF_H | BPF_MEM; // 0x69
pub const OPC_LDXB: u8 = BPF_LDX | BPF_B | BPF_MEM; // 0x71
pub const OPC_LDXDW: u8 = BPF_LDX | BPF_DW | BPF_MEM; // 0x79
pub const OPC_STW: u8 = BPF_ST | BPF_W | BPF_MEM; // 0x62
pub const OPC_STH: u8 = BPF_ST | BPF_H | BPF_MEM; // 0x6A
pub const OPC_STB: u8 = BPF_ST | BPF_B | BPF_MEM; // 0x72
pub const OPC_STDW: u8 = BPF_ST | BPF_DW | BPF_MEM; // 0x7A
pub const OPC_STXW: u8 = BPF_STX | BPF_W | BPF_MEM; // 0x63
pub const OPC_STXH: u8 = BPF_STX | BPF_H | BPF_MEM; // 0x6B
pub const OPC_STXB: u8 = BPF_STX | BPF_B | BPF_MEM; // 0x73
pub const OPC_STXDW: u8 = BPF_STX | BPF_DW | BPF_MEM; // 0x7B
pub const OPC_JA: u8 = BPF_JMP | 0x00; // 0x05
pub const OPC_CALL: u8 = BPF_JMP | 0x80; // 0x85
pub const OPC_CALLX: u8 = BPF_JMP | 0x80 | BPF_X; // 0x8D
pub const OPC_EXIT: u8 = BPF_JMP | 0x90; // 0x95

/// ALU / ALU64 operation high nibbles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SbpfAluOp {
    Add = 0x00,
    Sub = 0x10,
    Mul = 0x20,
    Div = 0x30,
    Or = 0x40,
    And = 0x50,
    Lsh = 0x60,
    Rsh = 0x70,
    Neg = 0x80,
    Mod = 0x90,
    Xor = 0xA0,
    Mov = 0xB0,
    Arsh = 0xC0,
}

impl SbpfAluOp {
    #[must_use]
    pub const fn from_nibble(n: u8) -> Option<Self> {
        match n & 0xF0 {
            0x00 => Some(Self::Add),
            0x10 => Some(Self::Sub),
            0x20 => Some(Self::Mul),
            0x30 => Some(Self::Div),
            0x40 => Some(Self::Or),
            0x50 => Some(Self::And),
            0x60 => Some(Self::Lsh),
            0x70 => Some(Self::Rsh),
            0x80 => Some(Self::Neg),
            0x90 => Some(Self::Mod),
            0xA0 => Some(Self::Xor),
            0xB0 => Some(Self::Mov),
            0xC0 => Some(Self::Arsh),
            _ => None,
        }
    }

    #[must_use]
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Or => "or",
            Self::And => "and",
            Self::Lsh => "lsh",
            Self::Rsh => "rsh",
            Self::Neg => "neg",
            Self::Mod => "mod",
            Self::Xor => "xor",
            Self::Mov => "mov",
            Self::Arsh => "arsh",
        }
    }
}

/// Conditional jump operation high nibbles (`JMP` / `JMP32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SbpfJmpOp {
    Jeq = 0x10,
    Jgt = 0x20,
    Jge = 0x30,
    Jset = 0x40,
    Jne = 0x50,
    Jsgt = 0x60,
    Jsge = 0x70,
    Jlt = 0xA0,
    Jle = 0xB0,
    Jslt = 0xC0,
    Jsle = 0xD0,
}

impl SbpfJmpOp {
    #[must_use]
    pub const fn from_nibble(n: u8) -> Option<Self> {
        match n & 0xF0 {
            0x10 => Some(Self::Jeq),
            0x20 => Some(Self::Jgt),
            0x30 => Some(Self::Jge),
            0x40 => Some(Self::Jset),
            0x50 => Some(Self::Jne),
            0x60 => Some(Self::Jsgt),
            0x70 => Some(Self::Jsge),
            0xA0 => Some(Self::Jlt),
            0xB0 => Some(Self::Jle),
            0xC0 => Some(Self::Jslt),
            0xD0 => Some(Self::Jsle),
            _ => None,
        }
    }

    #[must_use]
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::Jeq => "jeq",
            Self::Jgt => "jgt",
            Self::Jge => "jge",
            Self::Jset => "jset",
            Self::Jne => "jne",
            Self::Jsgt => "jsgt",
            Self::Jsge => "jsge",
            Self::Jlt => "jlt",
            Self::Jle => "jle",
            Self::Jslt => "jslt",
            Self::Jsle => "jsle",
        }
    }
}

/// Memory access width for `LDX`/`ST`/`STX`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SbpfMemSize {
    B1,
    H2,
    W4,
    DW8,
}

impl SbpfMemSize {
    #[must_use]
    pub const fn bytes(self) -> i16 {
        match self {
            Self::B1 => 1,
            Self::H2 => 2,
            Self::W4 => 4,
            Self::DW8 => 8,
        }
    }

    #[must_use]
    pub const fn bits_code(self) -> u8 {
        match self {
            Self::W4 => BPF_W,
            Self::H2 => BPF_H,
            Self::B1 => BPF_B,
            Self::DW8 => BPF_DW,
        }
    }

    #[must_use]
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::B1 => "b",
            Self::H2 => "h",
            Self::W4 => "w",
            Self::DW8 => "dw",
        }
    }

    #[must_use]
    pub const fn from_opcode(opc: u8) -> Option<Self> {
        match opc & 0x18 {
            BPF_B => Some(Self::B1),
            BPF_H => Some(Self::H2),
            BPF_W => Some(Self::W4),
            BPF_DW => Some(Self::DW8),
            _ => None,
        }
    }
}

/// Raw 8-byte little-endian sBPF instruction slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SbpfInsn {
    pub opc: u8,
    pub dst: u8,
    pub src: u8,
    pub off: i16,
    pub imm: i32,
}

impl SbpfInsn {
    #[must_use]
    pub const fn new(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> Self {
        Self {
            opc,
            dst,
            src,
            off,
            imm,
        }
    }

    #[must_use]
    pub const fn encode(self) -> [u8; 8] {
        let regs = ((self.src & 0x0F) << 4) | (self.dst & 0x0F);
        let ob = self.off.to_le_bytes();
        let ib = self.imm.to_le_bytes();
        [self.opc, regs, ob[0], ob[1], ib[0], ib[1], ib[2], ib[3]]
    }

    #[must_use]
    pub const fn decode(bytes: [u8; 8]) -> Self {
        Self {
            opc: bytes[0],
            dst: bytes[1] & 0x0F,
            src: (bytes[1] >> 4) & 0x0F,
            off: i16::from_le_bytes([bytes[2], bytes[3]]),
            imm: i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        }
    }

    #[must_use]
    pub const fn alu64_reg(op: SbpfAluOp, dst: u8, src: u8) -> Self {
        Self::new(BPF_ALU64 | BPF_X | (op as u8), dst, src, 0, 0)
    }

    #[must_use]
    pub const fn alu64_imm(op: SbpfAluOp, dst: u8, imm: i32) -> Self {
        Self::new(BPF_ALU64 | BPF_K | (op as u8), dst, 0, 0, imm)
    }

    #[must_use]
    pub const fn alu32_reg(op: SbpfAluOp, dst: u8, src: u8) -> Self {
        Self::new(BPF_ALU | BPF_X | (op as u8), dst, src, 0, 0)
    }

    #[must_use]
    pub const fn alu32_imm(op: SbpfAluOp, dst: u8, imm: i32) -> Self {
        Self::new(BPF_ALU | BPF_K | (op as u8), dst, 0, 0, imm)
    }

    #[must_use]
    pub const fn lddw_pair(dst: u8, val: u64) -> [Self; 2] {
        [
            Self::new(OPC_LDDW, dst, 0, 0, val as i32),
            Self::new(0x00, 0, 0, 0, (val >> 32) as i32),
        ]
    }

    #[must_use]
    pub const fn ldx(size: SbpfMemSize, dst: u8, src: u8, off: i16) -> Self {
        Self::new(BPF_LDX | size.bits_code() | BPF_MEM, dst, src, off, 0)
    }

    #[must_use]
    pub const fn st(size: SbpfMemSize, dst: u8, off: i16, imm: i32) -> Self {
        Self::new(BPF_ST | size.bits_code() | BPF_MEM, dst, 0, off, imm)
    }

    #[must_use]
    pub const fn stx(size: SbpfMemSize, dst: u8, src: u8, off: i16) -> Self {
        Self::new(BPF_STX | size.bits_code() | BPF_MEM, dst, src, off, 0)
    }

    #[must_use]
    pub const fn ja(off: i16) -> Self {
        Self::new(OPC_JA, 0, 0, off, 0)
    }

    #[must_use]
    pub const fn jcc_reg(op: SbpfJmpOp, dst: u8, src: u8, off: i16) -> Self {
        Self::new(BPF_JMP | BPF_X | (op as u8), dst, src, off, 0)
    }

    #[must_use]
    pub const fn jcc_imm(op: SbpfJmpOp, dst: u8, imm: i32, off: i16) -> Self {
        Self::new(BPF_JMP | BPF_K | (op as u8), dst, 0, off, imm)
    }

    #[must_use]
    pub const fn call_syscall(imm: i32) -> Self {
        Self::new(OPC_CALL, 0, 0, 0, imm)
    }

    #[must_use]
    pub const fn call_internal(rel_off: i32) -> Self {
        Self::new(OPC_CALL, 0, 1, 0, rel_off)
    }

    #[must_use]
    pub const fn exit() -> Self {
        Self::new(OPC_EXIT, 0, 0, 0, 0)
    }
}

/// Encodes a slice of sBPF instruction slots into little-endian bytes.
#[must_use]
pub fn encode_sbpf_stream(insns: &[SbpfInsn]) -> Vec<u8> {
    let mut out = Vec::with_capacity(insns.len() * 8);
    for insn in insns {
        out.extend_from_slice(&insn.encode());
    }
    out
}

/// Decodes a little-endian byte stream into 8-byte sBPF instruction slots.
pub fn decode_sbpf_stream(bytes: &[u8]) -> Result<Vec<SbpfInsn>, DangerSignal> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(8) {
        return Err(mal_bin(format!(
            "sBPF bytecode length {} must be non-empty and a multiple of 8",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 8);
    for chunk in bytes.chunks_exact(8) {
        let arr: [u8; 8] = [
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ];
        out.push(SbpfInsn::decode(arr));
    }
    Ok(out)
}
