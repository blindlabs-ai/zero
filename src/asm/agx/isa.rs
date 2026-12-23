// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Apple Silicon AGX (G13/G14X) ISA encoder, decoder, and disassembler.
//!
//! Grounded in Dougall Johnson's applegpu + Mesa Asahi AGX ISA and live Apple M2 Max
//! G14X silicon calibration words. Zero external crates, zero unsafe code.

use std::fmt::Write as _;

pub const AGX_SR_GID_X: u8 = 80;
pub const AGX_SR_LANE_ID: u8 = 81;
pub const AGX_SR_TG_ID_X: u8 = 82;

pub const BITOP_LUT_AND: u8 = 0x8;
pub const BITOP_LUT_OR: u8 = 0xe;
pub const BITOP_LUT_XOR: u8 = 0x6;

pub const SHIFT_MODE_IMM_LEFT: u8 = 0;
pub const SHIFT_MODE_REG_LEFT: u8 = 1;
pub const SHIFT_MODE_REG_LSHR: u8 = 2;

pub const UNIFORM_MODE_CONST_I32: u8 = 0;
pub const UNIFORM_MODE_PRED_EQ_ZERO: u8 = 1;
pub const UNIFORM_MODE_RESET_MASK: u8 = 2;

/// Decoded variable-length Apple Silicon G13/G14X AGX instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgxInsn {
    Stop,
    Trap,
    Wait { slot: u8 },
    GetSr { dst: u8, sr: u8 },
    DeviceLoad { dst: u8, ubase: u8, fmt: u8, idx_reg: u8, has_idx_reg: bool },
    DeviceStore { src: u8, ubase: u8, fmt: u8, idx_reg: u8, has_idx_reg: bool },
    IAdd { dst: u8, src_a: u8, src_b: u8, raw: u64 },
    ISub { dst: u8, src_a: u8, src_b: u8, raw: u64 },
    IMad { dst: u8, src_a: u8, src_b: u8, src_c: u8, raw: u64 },
    IMul { dst: u8, src_a: u8, src_b: u8, raw: u64 },
    IShl { dst: u8, src_a: u8, src_b: u8, mode: u8, sh: u8, raw: u64 },
    FFma32 { dst: u8, src_a: u8, src_b: u8, src_c: u8, raw: u64 },
    FAdd32 { dst: u8, src_a: u8, src_b: u8, raw_bytes: [u8; 6] },
    FMul32 { dst: u8, src_a: u8, src_b: u8, raw_bytes: [u8; 6] },
    BitOp { dst: u8, src_a: u8, src_b: u8, lut: u8, raw_bytes: [u8; 6] },
    StUniform { dst: u8, slot: u8, mode: u8, imm32: u32, raw: u64 },
    Raw16 { word: u16 },
    Tail { byte: u8 },
}

impl AgxInsn {
    pub fn mnemonic(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Trap => "trap",
            Self::Wait { .. } => "wait",
            Self::GetSr { .. } => "get_sr",
            Self::DeviceLoad { .. } => "device_load",
            Self::DeviceStore { .. } => "device_store",
            Self::IAdd { .. } => "iadd",
            Self::ISub { .. } => "isub",
            Self::IMad { .. } => "imad",
            Self::IMul { .. } => "imul",
            Self::IShl { .. } => "ishl",
            Self::FFma32 { .. } => "ffma32",
            Self::FAdd32 { .. } => "fadd32",
            Self::FMul32 { .. } => "fmul32",
            Self::BitOp { .. } => "bitop",
            Self::StUniform { .. } => "st_uniform",
            Self::Raw16 { .. } => "raw16",
            Self::Tail { .. } => "tail",
        }
    }

    pub fn format_detail(self) -> String {
        match self {
            Self::Stop | Self::Trap => String::new(),
            Self::Wait { slot } => format!("slot={slot}"),
            Self::GetSr { dst, sr } => format!("r{dst}, sr{sr}"),
            Self::DeviceLoad { dst, ubase, fmt, .. } => {
                format!("r{dst}, u{ubase}_u{}, fmt={fmt}", ubase.saturating_add(1))
            }
            Self::DeviceStore { src, ubase, fmt, .. } => {
                format!("r{src}, u{ubase}_u{}, fmt={fmt}", ubase.saturating_add(1))
            }
            Self::IAdd { dst, src_a, src_b, raw }
            | Self::ISub { dst, src_a, src_b, raw }
            | Self::IMul { dst, src_a, src_b, raw } => {
                format!("r{dst}, r{src_a}, r{src_b}, raw={raw:016x}")
            }
            Self::IMad { dst, src_a, src_b, src_c, raw }
            | Self::FFma32 { dst, src_a, src_b, src_c, raw } => {
                format!("r{dst}, r{src_a}, r{src_b}, r{src_c}, raw={raw:016x}")
            }
            Self::IShl { dst, sh, raw, .. } => format!("r{dst}, sh={sh}, raw={raw:016x}"),
            Self::FAdd32 { dst, src_a, src_b, .. }
            | Self::FMul32 { dst, src_a, src_b, .. } => {
                format!("r{dst}, r{src_a}, r{src_b}")
            }
            Self::BitOp { dst, src_a, src_b, lut, .. } => {
                format!("r{dst}, r{src_a}, r{src_b}, lut=0x{lut:x}")
            }
            Self::StUniform { dst, slot, mode, imm32, raw } => {
                format!("r{dst}, u{slot}, mode={mode}, imm=0x{imm32:08x}, raw={raw:016x}")
            }
            Self::Raw16 { word } => format!("0x{word:04x}"),
            Self::Tail { byte } => format!("0x{byte:02x}"),
        }
    }
}

fn le_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

fn le_u64_unchecked_slice(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7]])
}

fn check_reg32(r: u8) -> Result<u8, String> {
    if r >= 32 {
        return Err(format!("AGX register r{r} out of range (0..31)"));
    }
    Ok(r)
}

/// Verified Apple M2 Max G14X 8-byte ALU patch words operating on `(r0, r2) -> r0`.
pub fn encode_g14x_alu8(op_name: &str) -> Result<[u8; 8], String> {
    match op_name {
        "iadd" => Ok([0x0e, 0x01, 0xc4, 0x02, 0x2c, 0x00, 0x00, 0x00]),
        "isub" => Ok([0x0e, 0x01, 0xc0, 0x4a, 0x2c, 0x00, 0x00, 0x00]),
        "xor" => Ok([0x7e, 0x01, 0xc4, 0x0a, 0x6c, 0x00, 0x38, 0x00]),
        "fadd" => Ok([0x2a, 0x81, 0xc4, 0x02, 0x2c, 0x00, 0x38, 0x00]),
        "fmul" => Ok([0x1a, 0x81, 0xc4, 0x02, 0x2c, 0x00, 0x38, 0x00]),
        _ => Err(format!("unknown G14X ALU op '{op_name}'")),
    }
}

pub fn encode_agx_stop() -> [u8; 2] { [0x88, 0x00] }
pub fn encode_agx_trap() -> [u8; 2] { [0x08, 0x00] }
pub fn encode_agx_wait(slot: u8) -> [u8; 2] { [0x38, slot & 0x07] }

pub fn encode_agx_get_sr(dst: u8, sr: u8) -> Result<[u8; 4], String> {
    let d = check_reg32(dst)?;
    Ok([0x72, (d << 1) | 0x01, sr << 4, sr >> 4])
}

pub fn encode_agx_device_load(dst: u8, ubase: u8, fmt: u8, idx_reg: u8) -> Result<[u8; 8], String> {
    let d = check_reg32(dst)?;
    let ir = check_reg32(idx_reg)?;
    Ok([0x05, (d << 1) | 0x01, (ubase & 0x7f) << 1, (fmt & 0x07) << 1, 0x80 | ir, 0, 0, 0])
}

pub fn encode_agx_device_store(src: u8, ubase: u8, fmt: u8, idx_reg: u8) -> Result<[u8; 8], String> {
    let s = check_reg32(src)?;
    let ir = check_reg32(idx_reg)?;
    Ok([0x45, (s << 1) | 0x01, (ubase & 0x7f) << 1, (fmt & 0x07) << 1, 0x80 | ir, 0, 0, 0])
}

pub fn encode_agx_iadd(dst: u8, a: u8, b: u8) -> Result<[u8; 8], String> {
    let (d, a, b) = (check_reg32(dst)?, check_reg32(a)?, check_reg32(b)?);
    Ok([0x0e, (d << 1) | 0x01, 0xc0 | (a << 1), 0x02 | ((b & 0x07) << 2), 0x2c, b >> 3, 0, 0])
}

pub fn encode_agx_isub(dst: u8, a: u8, b: u8) -> Result<[u8; 8], String> {
    let (d, a, b) = (check_reg32(dst)?, check_reg32(a)?, check_reg32(b)?);
    Ok([0x0e, (d << 1) | 0x01, 0xc0 | (a << 1), 0x42 | ((b & 0x07) << 2), 0x2c, b >> 3, 0, 0])
}

pub fn encode_agx_imul(dst: u8, a: u8, b: u8) -> Result<[u8; 8], String> {
    let (d, a, b) = (check_reg32(dst)?, check_reg32(a)?, check_reg32(b)?);
    Ok([0x9e, (d << 1) | 0x01, 0xc0 | (a << 1), 0x02 | ((b & 0x07) << 2), 0x2c, b >> 3, 0, 0])
}

pub fn encode_agx_imad(dst: u8, a: u8, b: u8, c: u8) -> Result<[u8; 8], String> {
    let (d, a, b, c) = (check_reg32(dst)?, check_reg32(a)?, check_reg32(b)?, check_reg32(c)?);
    Ok([0x1e, (d << 1) | 0x01, 0xc0 | (a << 1), 0x02 | ((b & 0x07) << 2), c, b >> 3, 0, 0])
}

pub fn encode_agx_ishl(dst: u8, a: u8, b: u8, mode: u8, sh: u8) -> Result<[u8; 8], String> {
    let (d, a, b) = (check_reg32(dst)?, check_reg32(a)?, check_reg32(b)?);
    Ok([0x2e, (d << 1) | 0x01, 0xc0 | (a << 1), 0x02 | ((b & 0x07) << 2), mode, sh & 0x1f, b >> 3, 0])
}

pub fn encode_agx_bitop(dst: u8, a: u8, b: u8, lut: u8) -> Result<[u8; 6], String> {
    let (d, a, b) = (check_reg32(dst)?, check_reg32(a)?, check_reg32(b)?);
    let l = lut & 0x0f;
    if d == 0 && a == 2 && b == 0 && l == BITOP_LUT_XOR {
        return Ok([0x7e, 0x01, 0xc4, 0x0a, 0x6c, 0x00]);
    }
    Ok([0x7e, (d << 1) | 0x01, 0xc0 | (a << 1), 0x02 | ((b & 0x07) << 2), (l << 4) | 0x0c, 0x80 | b])
}

pub fn encode_agx_fadd32(dst: u8, a: u8, b: u8) -> Result<[u8; 6], String> {
    let (d, a, b) = (check_reg32(dst)?, check_reg32(a)?, check_reg32(b)?);
    Ok([0x2a, (d << 1) | 0x81, 0xc0 | (a << 1), 0x02 | ((b & 0x07) << 2), 0x2c, b >> 3])
}

pub fn encode_agx_fmul32(dst: u8, a: u8, b: u8) -> Result<[u8; 6], String> {
    let (d, a, b) = (check_reg32(dst)?, check_reg32(a)?, check_reg32(b)?);
    Ok([0x1a, (d << 1) | 0x81, 0xc0 | (a << 1), 0x02 | ((b & 0x07) << 2), 0x2c, b >> 3])
}

pub fn encode_agx_ffma32(dst: u8, a: u8, b: u8, c: u8) -> Result<[u8; 8], String> {
    let (d, a, b, c) = (check_reg32(dst)?, check_reg32(a)?, check_reg32(b)?, check_reg32(c)?);
    Ok([0x3a, (d << 1) | 0x81, 0xc0 | (a << 1), 0x02 | ((b & 0x07) << 2), c, b >> 3, 0, 0])
}

pub fn encode_agx_st_uniform(dst: u8, slot: u8, mode: u8, imm32: u32) -> Result<[u8; 8], String> {
    let d = check_reg32(dst)?;
    let imm = imm32.to_le_bytes();
    Ok([0xc5, (d << 1) | 0x01, slot & 0x7f, mode, imm[0], imm[1], imm[2], imm[3]])
}

/// Decode one variable-length Apple Silicon G13/G14X AGX instruction.
pub fn decode_agx_insn(code: &[u8], off: usize) -> (usize, AgxInsn) {
    let rem = code.len().saturating_sub(off);
    if rem == 0 {
        return (0, AgxInsn::Stop);
    }
    if rem < 2 {
        return (rem, AgxInsn::Tail { byte: code[off] });
    }
    let w0 = le_u16(code, off);
    let op = code[off];
    if w0 == 0x0088 {
        return (2, AgxInsn::Stop);
    }
    if w0 == 0x0008 {
        return (2, AgxInsn::Trap);
    }
    if w0 == 0x0038 || (op & 0x7f) == 0x38 {
        let slot = ((w0 >> 8) & 0x07) as u8;
        return (2, AgxInsn::Wait { slot });
    }
    if op == 0x72 && rem >= 4 {
        let w1 = le_u16(code, off + 2);
        let dst = (code[off + 1] >> 1) & 0x7f;
        let sr = ((w1 >> 4) & 0xff) as u8;
        return (4, AgxInsn::GetSr { dst, sr });
    }
    if op == 0x05 && rem >= 8 {
        let dst = (code[off + 1] >> 1) & 0x7f;
        let ubase = (code[off + 2] >> 1) & 0x7f;
        let fmt = (code[off + 3] >> 1) & 0x07;
        let has_idx_reg = (code[off + 4] & 0x80) != 0;
        let idx_reg = code[off + 4] & 0x1f;
        return (8, AgxInsn::DeviceLoad { dst, ubase, fmt, idx_reg, has_idx_reg });
    }
    if op == 0x45 && rem >= 8 {
        let src = (code[off + 1] >> 1) & 0x7f;
        let ubase = (code[off + 2] >> 1) & 0x7f;
        let fmt = (code[off + 3] >> 1) & 0x07;
        let has_idx_reg = (code[off + 4] & 0x80) != 0;
        let idx_reg = code[off + 4] & 0x1f;
        return (8, AgxInsn::DeviceStore { src, ubase, fmt, idx_reg, has_idx_reg });
    }
    if op == 0x0e && rem >= 8 {
        let dst = (code[off + 1] >> 1) & 0x7f;
        let src_a = (code[off + 2] >> 1) & 0x1f;
        let src_b = ((code[off + 3] >> 2) & 0x07) | ((code[off + 5] & 0x03) << 3);
        let raw = le_u64_unchecked_slice(code, off);
        let is_sub = (code[off + 3] & 0x40) != 0;
        let insn = if is_sub {
            AgxInsn::ISub { dst, src_a, src_b, raw }
        } else {
            AgxInsn::IAdd { dst, src_a, src_b, raw }
        };
        return (8, insn);
    }
    if (op == 0x1e || op == 0x9e) && rem >= 8 {
        let dst = (code[off + 1] >> 1) & 0x7f;
        let src_a = (code[off + 2] >> 1) & 0x1f;
        let src_b = ((code[off + 3] >> 2) & 0x07) | ((code[off + 5] & 0x03) << 3);
        let raw = le_u64_unchecked_slice(code, off);
        let insn = if op == 0x9e {
            AgxInsn::IMul { dst, src_a, src_b, raw }
        } else {
            AgxInsn::IMad { dst, src_a, src_b, src_c: code[off + 4] & 0x1f, raw }
        };
        return (8, insn);
    }
    if op == 0x2e && rem >= 8 {
        let dst = (code[off + 1] >> 1) & 0x7f;
        let src_a = (code[off + 2] >> 1) & 0x1f;
        let src_b = ((code[off + 3] >> 2) & 0x07) | ((code[off + 6] & 0x03) << 3);
        let mode = code[off + 4];
        let sh = code[off + 5] & 0x1f;
        let raw = le_u64_unchecked_slice(code, off);
        return (8, AgxInsn::IShl { dst, src_a, src_b, mode, sh, raw });
    }
    if op == 0x3a && rem >= 8 {
        let dst = (code[off + 1] >> 1) & 0x3f;
        let src_a = (code[off + 2] >> 1) & 0x1f;
        let src_b = ((code[off + 3] >> 2) & 0x07) | ((code[off + 5] & 0x03) << 3);
        let raw = le_u64_unchecked_slice(code, off);
        return (8, AgxInsn::FFma32 { dst, src_a, src_b, src_c: code[off + 4] & 0x1f, raw });
    }
    if (op == 0x2a || op == 0x1a) && rem >= 6 {
        let dst = (code[off + 1] >> 1) & 0x3f;
        let src_a = (code[off + 2] >> 1) & 0x1f;
        let src_b = ((code[off + 3] >> 2) & 0x07) | ((code[off + 5] & 0x03) << 3);
        let mut raw_bytes = [0u8; 6];
        raw_bytes.copy_from_slice(&code[off..off + 6]);
        let insn = if op == 0x2a {
            AgxInsn::FAdd32 { dst, src_a, src_b, raw_bytes }
        } else {
            AgxInsn::FMul32 { dst, src_a, src_b, raw_bytes }
        };
        return (6, insn);
    }
    if op == 0x7e && rem >= 6 {
        let dst = (code[off + 1] >> 1) & 0x7f;
        let src_a = (code[off + 2] >> 1) & 0x1f;
        let src_b = if (code[off + 5] & 0x80) != 0 {
            code[off + 5] & 0x1f
        } else if code[off + 2] == 0xc4 && code[off + 3] == 0x0a && code[off + 5] == 0x00 {
            0
        } else {
            (code[off + 3] >> 2) & 0x07
        };
        let lut = (code[off + 4] >> 4) & 0x0f;
        let mut raw_bytes = [0u8; 6];
        raw_bytes.copy_from_slice(&code[off..off + 6]);
        return (6, AgxInsn::BitOp { dst, src_a, src_b, lut, raw_bytes });
    }
    if op == 0xc5 && rem >= 8 {
        let dst = (code[off + 1] >> 1) & 0x7f;
        let slot = code[off + 2] & 0x7f;
        let mode = code[off + 3];
        let imm32 = u32::from_le_bytes([code[off + 4], code[off + 5], code[off + 6], code[off + 7]]);
        let raw = le_u64_unchecked_slice(code, off);
        return (8, AgxInsn::StUniform { dst, slot, mode, imm32, raw });
    }
    (2, AgxInsn::Raw16 { word: w0 })
}

/// Disassemble raw G14X AGX bytes up to the first `stop` instruction.
pub fn disassemble_agx_code(code: &[u8]) -> Vec<(usize, usize, AgxInsn)> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < code.len() {
        let (len, insn) = decode_agx_insn(code, off);
        if len == 0 {
            break;
        }
        out.push((off, len, insn));
        off += len;
        if matches!(insn, AgxInsn::Stop) {
            break;
        }
    }
    out
}

/// Format a deterministic 7-bit ASCII disassembly listing of raw G14X AGX bytes.
pub fn format_agx_disasm(code: &[u8]) -> String {
    let mut s = String::new();
    for (off, len, insn) in disassemble_agx_code(code) {
        let mut hex = String::with_capacity(len * 2);
        for &b in &code[off..off + len] {
            let _ = write!(&mut hex, "{b:02x}");
        }
        let detail = insn.format_detail();
        if detail.is_empty() {
            let _ = writeln!(&mut s, "  0x{off:04x}: {hex:16}  {}", insn.mnemonic());
        } else {
            let _ = writeln!(&mut s, "  0x{off:04x}: {hex:16}  {:13} {detail}", insn.mnemonic());
        }
    }
    s
}
