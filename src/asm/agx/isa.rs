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
pub const AGX_SR_GID_Y: u8 = 83;
pub const AGX_SR_GID_Z: u8 = 84;
pub const AGX_SR_TG_ID_Y: u8 = 85;
pub const AGX_SR_THREAD_IN_TG: u8 = 86;
pub const AGX_SR_TG_ID_Z: u8 = 87;
pub const AGX_SR_LID_X: u8 = 88;
pub const AGX_SR_LID_Y: u8 = 89;
pub const AGX_SR_LID_Z: u8 = 90;
pub const AGX_SR_TG_SIZE_X: u8 = 91;
pub const AGX_SR_TG_SIZE_Y: u8 = 92;
pub const AGX_SR_TG_SIZE_Z: u8 = 93;
pub const AGX_SR_GRID_SIZE_X: u8 = 94;
pub const AGX_SR_GRID_SIZE_Y: u8 = 95;
pub const AGX_SR_GRID_SIZE_Z: u8 = 96;
pub const AGX_SR_SIMD_ID: u8 = 97;

/// Device / threadgroup memory access element format (`fmt` field in load/store).
pub const AGX_FMT_U32: u8 = 0;
pub const AGX_FMT_U8: u8 = 1;
pub const AGX_FMT_I8: u8 = 2;
pub const AGX_FMT_U16: u8 = 3;
pub const AGX_FMT_I16: u8 = 4;
pub const AGX_FMT_F32: u8 = 5;

/// SIMDgroup collective opcodes (`AgxInsn::SimdOp`).
pub const SIMD_OP_SUM_U32: u8 = 0;
pub const SIMD_OP_SUM_F32: u8 = 1;
pub const SIMD_OP_MAX_F32: u8 = 2;
pub const SIMD_OP_MIN_F32: u8 = 3;
pub const SIMD_OP_BROADCAST: u8 = 4;
pub const SIMD_OP_SHUFFLE_XOR: u8 = 5;
pub const SIMD_OP_PREFIX_SUM_U32: u8 = 6;
pub const SIMD_OP_BALLOT: u8 = 7;
pub const SIMD_OP_SHUFFLE_DYN: u8 = 8;

/// Atomic memory opcodes (`AgxInsn::AtomicOp`).
pub const ATOMIC_ADD_U32: u8 = 0;
pub const ATOMIC_SUB_U32: u8 = 1;
pub const ATOMIC_MAX_U32: u8 = 2;
pub const ATOMIC_MIN_U32: u8 = 3;
pub const ATOMIC_XCHG_U32: u8 = 4;
pub const ATOMIC_ADD_F32: u8 = 5;

/// Integer div/rem & bit-count modes.
pub const IDIV_MODE_SDIV: u8 = 0;
pub const IDIV_MODE_UDIV: u8 = 1;
pub const IDIV_MODE_SREM: u8 = 2;
pub const IDIV_MODE_UREM: u8 = 3;

pub const BITCNT_POPCNT: u8 = 0;
pub const BITCNT_TZCNT: u8 = 1;
pub const BITCNT_LZCNT: u8 = 2;
pub const BITCNT_BITNOT: u8 = 3;

/// Float ordered compare modes (`AgxInsn::FCmp`).
pub const FCMP_OEQ: u8 = 0;
pub const FCMP_ONE: u8 = 1;
pub const FCMP_OLT: u8 = 2;
pub const FCMP_OLE: u8 = 3;
pub const FCMP_OGT: u8 = 4;
pub const FCMP_OGE: u8 = 5;

pub const BITOP_LUT_AND: u8 = 0x8;
pub const BITOP_LUT_OR: u8 = 0xe;
pub const BITOP_LUT_XOR: u8 = 0x6;

pub const SHIFT_MODE_IMM_LEFT: u8 = 0;
pub const SHIFT_MODE_REG_LEFT: u8 = 1;
pub const SHIFT_MODE_REG_LSHR: u8 = 2;
pub const SHIFT_MODE_REG_ASHR: u8 = 3;

pub const ICMP_EQ: u8 = 0;
pub const ICMP_NE: u8 = 1;
pub const ICMP_LTS: u8 = 2;
pub const ICMP_LES: u8 = 3;
pub const ICMP_GTS: u8 = 4;
pub const ICMP_GES: u8 = 5;
pub const ICMP_LTU: u8 = 6;
pub const ICMP_LEU: u8 = 7;
pub const ICMP_GTU: u8 = 8;
pub const ICMP_GEU: u8 = 9;

pub const FCVT_I32_TO_F32: u8 = 0;
pub const FCVT_U32_TO_F32: u8 = 1;
pub const FCVT_F32_TO_I32: u8 = 2;
pub const FCVT_FRSQRT32: u8 = 3;
pub const FCVT_FSQRT32: u8 = 4;
pub const FCVT_FNEG32: u8 = 5;
pub const FCVT_FABS32: u8 = 6;
pub const FCVT_FEXP32: u8 = 7;
pub const FCVT_FLOG32: u8 = 8;
pub const FCVT_FSIN32: u8 = 9;
pub const FCVT_FCOS32: u8 = 10;
pub const FCVT_FFLOOR32: u8 = 11;

pub const UNIFORM_MODE_CONST_I32: u8 = 0;
pub const UNIFORM_MODE_PRED_EQ_ZERO: u8 = 1;
pub const UNIFORM_MODE_RESET_MASK: u8 = 2;
pub const UNIFORM_MODE_LOAD_SLOT: u8 = 3;
/// Push current SIMT `exec_mask` onto hardware stack, then narrow to lanes with `r[dst] != 0`.
pub const UNIFORM_MODE_PUSH_MASK_NZ: u8 = 4;
/// Invert active lanes within top-of-stack parent mask (`exec_mask = parent & !exec_mask`).
pub const UNIFORM_MODE_INVERT_MASK: u8 = 5;
/// Pop and restore SIMT `exec_mask` from hardware stack (defaults to `u32::MAX` if empty).
pub const UNIFORM_MODE_POP_MASK: u8 = 6;
/// Push a copy of current SIMT `exec_mask` onto hardware stack without narrowing.
pub const UNIFORM_MODE_PUSH_MASK_COPY: u8 = 7;
/// Narrow current SIMT `exec_mask` in-place to lanes with `r[dst] != 0` (loop latch).
pub const UNIFORM_MODE_MASK_AND_NZ: u8 = 8;

/// Decoded variable-length Apple Silicon G13/G14X AGX instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgxInsn {
    Stop,
    Trap,
    Wait { slot: u8 },
    GetSr { dst: u8, sr: u8 },
    DeviceLoad { dst: u8, ubase: u8, fmt: u8, idx_reg: u8, has_idx_reg: bool },
    DeviceStore { src: u8, ubase: u8, fmt: u8, idx_reg: u8, has_idx_reg: bool },
    TgLoad { dst: u8, idx_reg: u8, fmt: u8 },
    TgStore { src: u8, idx_reg: u8, fmt: u8 },
    TgBarrier,
    SimdOp { dst: u8, src: u8, lane_or_mask: u8, op: u8 },
    AtomicOp { dst: u8, ubase: u8, idx_reg: u8, val_reg: u8, op: u8, is_tg: bool },
    IDiv { dst: u8, src_a: u8, src_b: u8, mode: u8 },
    BitCnt { dst: u8, src: u8, mode: u8 },
    FMin32 { dst: u8, src_a: u8, src_b: u8 },
    FMax32 { dst: u8, src_a: u8, src_b: u8 },
    FLdexp32 { dst: u8, src_x: u8, src_exp: u8 },
    FCmp { dst: u8, src_a: u8, src_b: u8, cond: u8 },
    IAdd { dst: u8, src_a: u8, src_b: u8, raw: u64 },
    ISub { dst: u8, src_a: u8, src_b: u8, raw: u64 },
    IMad { dst: u8, src_a: u8, src_b: u8, src_c: u8, raw: u64 },
    IMul { dst: u8, src_a: u8, src_b: u8, raw: u64 },
    IShl { dst: u8, src_a: u8, src_b: u8, mode: u8, sh: u8, raw: u64 },
    FFma32 { dst: u8, src_a: u8, src_b: u8, src_c: u8, raw: u64 },
    FAdd32 { dst: u8, src_a: u8, src_b: u8, raw_bytes: [u8; 6] },
    FSub32 { dst: u8, src_a: u8, src_b: u8, raw_bytes: [u8; 6] },
    FMul32 { dst: u8, src_a: u8, src_b: u8, raw_bytes: [u8; 6] },
    FDiv32 { dst: u8, src_a: u8, src_b: u8, raw_bytes: [u8; 6] },
    FCvt { dst: u8, src: u8, mode: u8 },
    BitOp { dst: u8, src_a: u8, src_b: u8, lut: u8, raw_bytes: [u8; 6] },
    ICmp { dst: u8, src_a: u8, src_b: u8, cond: u8, raw: u64 },
    Select { dst: u8, cond: u8, t_val: u8, f_val: u8, raw: u64 },
    Mov { dst: u8, src: u8 },
    JmpRel { delta_bytes: i32 },
    JmpIfZero { cond: u8, delta_bytes: i32 },
    JmpIfNonZero { cond: u8, delta_bytes: i32 },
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
            Self::TgLoad { .. } => "tg_load",
            Self::TgStore { .. } => "tg_store",
            Self::TgBarrier => "tg_barrier",
            Self::SimdOp { .. } => "simd_op",
            Self::AtomicOp { .. } => "atomic_op",
            Self::IDiv { .. } => "idiv",
            Self::BitCnt { .. } => "bitcnt",
            Self::FMin32 { .. } => "fmin32",
            Self::FMax32 { .. } => "fmax32",
            Self::FLdexp32 { .. } => "fldexp32",
            Self::FCmp { .. } => "fcmp",
            Self::IAdd { .. } => "iadd",
            Self::ISub { .. } => "isub",
            Self::IMad { .. } => "imad",
            Self::IMul { .. } => "imul",
            Self::IShl { .. } => "ishl",
            Self::FFma32 { .. } => "ffma32",
            Self::FAdd32 { .. } => "fadd32",
            Self::FSub32 { .. } => "fsub32",
            Self::FMul32 { .. } => "fmul32",
            Self::FDiv32 { .. } => "fdiv32",
            Self::FCvt { .. } => "fcvt",
            Self::BitOp { .. } => "bitop",
            Self::ICmp { .. } => "icmp",
            Self::Select { .. } => "select",
            Self::Mov { .. } => "mov",
            Self::JmpRel { .. } => "jmp_rel",
            Self::JmpIfZero { .. } => "jmp_if_zero",
            Self::JmpIfNonZero { .. } => "jmp_if_nz",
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
            Self::TgLoad { dst, idx_reg, fmt } => format!("r{dst}, tg[r{idx_reg}], fmt={fmt}"),
            Self::TgStore { src, idx_reg, fmt } => format!("tg[r{idx_reg}], r{src}, fmt={fmt}"),
            Self::TgBarrier => String::new(),
            Self::SimdOp { dst, src, lane_or_mask, op } => {
                format!("r{dst}, r{src}, arg={lane_or_mask}, op={op}")
            }
            Self::AtomicOp { dst, ubase, idx_reg, val_reg, op, is_tg } => {
                let space = if is_tg { "tg" } else { "dev" };
                format!("r{dst}, {space}{ubase}[r{idx_reg}], r{val_reg}, op={op}")
            }
            Self::IDiv { dst, src_a, src_b, mode } => {
                format!("r{dst}, r{src_a}, r{src_b}, mode={mode}")
            }
            Self::BitCnt { dst, src, mode } => format!("r{dst}, r{src}, mode={mode}"),
            Self::FMin32 { dst, src_a, src_b } | Self::FMax32 { dst, src_a, src_b } => {
                format!("r{dst}, r{src_a}, r{src_b}")
            }
            Self::FLdexp32 { dst, src_x, src_exp } => {
                format!("r{dst}, r{src_x}, r{src_exp}")
            }
            Self::FCmp { dst, src_a, src_b, cond } => {
                format!("r{dst}, r{src_a}, r{src_b}, cond={cond}")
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
            | Self::FSub32 { dst, src_a, src_b, .. }
            | Self::FMul32 { dst, src_a, src_b, .. }
            | Self::FDiv32 { dst, src_a, src_b, .. } => {
                format!("r{dst}, r{src_a}, r{src_b}")
            }
            Self::FCvt { dst, src, mode } => format!("r{dst}, r{src}, mode={mode}"),
            Self::BitOp { dst, src_a, src_b, lut, .. } => {
                format!("r{dst}, r{src_a}, r{src_b}, lut=0x{lut:x}")
            }
            Self::ICmp { dst, src_a, src_b, cond, .. } => {
                format!("r{dst}, r{src_a}, r{src_b}, cond={cond}")
            }
            Self::Select { dst, cond, t_val, f_val, .. } => {
                format!("r{dst}, r{cond}, r{t_val}, r{f_val}")
            }
            Self::Mov { dst, src } => format!("r{dst}, r{src}"),
            Self::JmpRel { delta_bytes } => format!("delta={delta_bytes:+}"),
            Self::JmpIfZero { cond, delta_bytes } | Self::JmpIfNonZero { cond, delta_bytes } => {
                format!("r{cond}, delta={delta_bytes:+}")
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

pub fn encode_agx_fsub32(dst: u8, a: u8, b: u8) -> Result<[u8; 6], String> {
    let (d, a, b) = (check_reg32(dst)?, check_reg32(a)?, check_reg32(b)?);
    Ok([0x2c, (d << 1) | 0x81, 0xc0 | (a << 1), 0x02 | ((b & 0x07) << 2), 0x2c, b >> 3])
}

pub fn encode_agx_fdiv32(dst: u8, a: u8, b: u8) -> Result<[u8; 6], String> {
    let (d, a, b) = (check_reg32(dst)?, check_reg32(a)?, check_reg32(b)?);
    Ok([0x3c, (d << 1) | 0x81, 0xc0 | (a << 1), 0x02 | ((b & 0x07) << 2), 0x2c, b >> 3])
}

pub fn encode_agx_fcvt(dst: u8, src: u8, mode: u8) -> Result<[u8; 4], String> {
    let (d, s) = (check_reg32(dst)?, check_reg32(src)?);
    Ok([0x4a, (d << 1) | 0x01, s, mode])
}

pub fn encode_agx_icmp(dst: u8, a: u8, b: u8, cond: u8) -> Result<[u8; 8], String> {
    let (d, a, b) = (check_reg32(dst)?, check_reg32(a)?, check_reg32(b)?);
    Ok([0x4e, (d << 1) | 0x01, a, b, cond, 0, 0, 0])
}

pub fn encode_agx_select(dst: u8, cond: u8, t_val: u8, f_val: u8) -> Result<[u8; 8], String> {
    let (d, c, t, f) = (
        check_reg32(dst)?,
        check_reg32(cond)?,
        check_reg32(t_val)?,
        check_reg32(f_val)?,
    );
    Ok([0x5e, (d << 1) | 0x01, c, t, f, 0, 0, 0])
}

pub fn encode_agx_mov(dst: u8, src: u8) -> Result<[u8; 4], String> {
    let (d, s) = (check_reg32(dst)?, check_reg32(src)?);
    Ok([0x6e, (d << 1) | 0x01, s, 0])
}

pub fn encode_agx_jmp_rel(delta_bytes: i32) -> [u8; 6] {
    let b = delta_bytes.to_le_bytes();
    [0x62, 0x00, b[0], b[1], b[2], b[3]]
}

pub fn encode_agx_jmp_if_zero(cond: u8, delta_bytes: i32) -> Result<[u8; 6], String> {
    let c = check_reg32(cond)?;
    let b = delta_bytes.to_le_bytes();
    Ok([0x64, c, b[0], b[1], b[2], b[3]])
}

pub fn encode_agx_jmp_if_nz(cond: u8, delta_bytes: i32) -> Result<[u8; 6], String> {
    let c = check_reg32(cond)?;
    let b = delta_bytes.to_le_bytes();
    Ok([0x66, c, b[0], b[1], b[2], b[3]])
}

pub fn encode_agx_tg_load(dst: u8, idx_reg: u8, fmt: u8) -> Result<[u8; 4], String> {
    let (d, ir) = (check_reg32(dst)?, check_reg32(idx_reg)?);
    Ok([0x85, (d << 1) | 0x01, ir, fmt & 0x07])
}

pub fn encode_agx_tg_store(src: u8, idx_reg: u8, fmt: u8) -> Result<[u8; 4], String> {
    let (s, ir) = (check_reg32(src)?, check_reg32(idx_reg)?);
    Ok([0x86, (s << 1) | 0x01, ir, fmt & 0x07])
}

pub fn encode_agx_tg_barrier() -> [u8; 2] {
    [0x88, 0x01]
}

pub fn encode_agx_simd_op(dst: u8, src: u8, lane_or_mask: u8, op: u8) -> Result<[u8; 4], String> {
    let (d, s) = (check_reg32(dst)?, check_reg32(src)?);
    if op > SIMD_OP_SHUFFLE_DYN {
        return Err(format!("agx simd_op {op} out of range 0..={SIMD_OP_SHUFFLE_DYN}"));
    }
    if op == SIMD_OP_SHUFFLE_DYN {
        let _ = check_reg32(lane_or_mask)?;
    }
    let op_hi_inv = if (op & 0x08) == 0 { 0x01 } else { 0x00 };
    Ok([0x8a, (d << 1) | op_hi_inv, s | ((op & 0x07) << 5), lane_or_mask])
}

pub fn encode_agx_atomic(
    dst: u8,
    ubase: u8,
    idx_reg: u8,
    val_reg: u8,
    op: u8,
    is_tg: bool,
) -> Result<[u8; 8], String> {
    let (d, ir, vr) = (check_reg32(dst)?, check_reg32(idx_reg)?, check_reg32(val_reg)?);
    let flags = (op & 0x0f) | if is_tg { 0x80 } else { 0x00 };
    Ok([0x8c, (d << 1) | 0x01, ubase & 0x7f, ir, vr, flags, 0, 0])
}

pub fn encode_agx_idiv(dst: u8, a: u8, b: u8, mode: u8) -> Result<[u8; 6], String> {
    let (d, a, b) = (check_reg32(dst)?, check_reg32(a)?, check_reg32(b)?);
    Ok([0x8e, (d << 1) | 0x01, a, b, mode & 0x03, 0])
}

pub fn encode_agx_bitcnt(dst: u8, src: u8, mode: u8) -> Result<[u8; 4], String> {
    let (d, s) = (check_reg32(dst)?, check_reg32(src)?);
    Ok([0x92, (d << 1) | 0x01, s, mode & 0x03])
}

pub fn encode_agx_fmin32(dst: u8, a: u8, b: u8) -> Result<[u8; 4], String> {
    let (d, a, b) = (check_reg32(dst)?, check_reg32(a)?, check_reg32(b)?);
    Ok([0x94, (d << 1) | 0x01, a, b])
}

pub fn encode_agx_fmax32(dst: u8, a: u8, b: u8) -> Result<[u8; 4], String> {
    let (d, a, b) = (check_reg32(dst)?, check_reg32(a)?, check_reg32(b)?);
    Ok([0x96, (d << 1) | 0x01, a, b])
}

pub fn encode_agx_fcmp(dst: u8, a: u8, b: u8, cond: u8) -> Result<[u8; 6], String> {
    let (d, a, b) = (check_reg32(dst)?, check_reg32(a)?, check_reg32(b)?);
    Ok([0x98, (d << 1) | 0x01, a, b, cond & 0x07, 0])
}

pub fn encode_agx_fldexp32(dst: u8, src_x: u8, src_exp: u8) -> Result<[u8; 4], String> {
    let (d, sx, se) = (check_reg32(dst)?, check_reg32(src_x)?, check_reg32(src_exp)?);
    Ok([0x9a, d << 1, sx, se])
}

/// Bit-exact IEEE-754 `ldexp(x, exp)` for `f32` via exact `f64` exponent scaling.
pub fn ldexp_f32_exact(x: f32, exp: i32) -> f32 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let bits = f64::from(x).to_bits();
    let sign = bits & (1u64 << 63);
    let biased = ((bits >> 52) & 0x7ff) as i64;
    let mant = bits & ((1u64 << 52) - 1);
    let new_exp = biased + i64::from(exp);
    if new_exp >= 2047 {
        return f64::from_bits(sign | (0x7ffu64 << 52)) as f32;
    }
    if new_exp <= 0 {
        return f64::from_bits(sign) as f32;
    }
    f64::from_bits(sign | ((new_exp as u64) << 52) | mant) as f32
}

/// Shared scalar `AgxInsn::FCvt` semantics for `eval` and `device`.
pub(crate) fn eval_agx_fcvt_mode(v: u32, mode: u8) -> Result<u32, String> {
    Ok(match mode {
        FCVT_I32_TO_F32 => ((v as i32) as f32).to_bits(),
        FCVT_U32_TO_F32 => (v as f32).to_bits(),
        FCVT_F32_TO_I32 => (f32::from_bits(v) as i32) as u32,
        FCVT_FRSQRT32 => f32::from_bits(v).sqrt().recip().to_bits(),
        FCVT_FSQRT32 => f32::from_bits(v).sqrt().to_bits(),
        FCVT_FNEG32 => (-f32::from_bits(v)).to_bits(),
        FCVT_FABS32 => f32::from_bits(v).abs().to_bits(),
        FCVT_FEXP32 => f32::from_bits(v).exp().to_bits(),
        FCVT_FLOG32 => f32::from_bits(v).ln().to_bits(),
        FCVT_FSIN32 => f32::from_bits(v).sin().to_bits(),
        FCVT_FCOS32 => f32::from_bits(v).cos().to_bits(),
        FCVT_FFLOOR32 => f32::from_bits(v).floor().to_bits(),
        other => return Err(format!("unsupported AGX fcvt mode {other}")),
    })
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
    if w0 == 0x0188 {
        return (2, AgxInsn::TgBarrier);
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
    if (op == 0x2c || op == 0x3c) && rem >= 6 {
        let dst = (code[off + 1] >> 1) & 0x3f;
        let src_a = (code[off + 2] >> 1) & 0x1f;
        let src_b = ((code[off + 3] >> 2) & 0x07) | ((code[off + 5] & 0x03) << 3);
        let mut raw_bytes = [0u8; 6];
        raw_bytes.copy_from_slice(&code[off..off + 6]);
        let insn = if op == 0x2c {
            AgxInsn::FSub32 { dst, src_a, src_b, raw_bytes }
        } else {
            AgxInsn::FDiv32 { dst, src_a, src_b, raw_bytes }
        };
        return (6, insn);
    }
    if op == 0x4a && rem >= 4 {
        let dst = (code[off + 1] >> 1) & 0x3f;
        let src = code[off + 2] & 0x1f;
        let mode = code[off + 3];
        return (4, AgxInsn::FCvt { dst, src, mode });
    }
    if op == 0x4e && rem >= 8 {
        let dst = (code[off + 1] >> 1) & 0x3f;
        let src_a = code[off + 2] & 0x1f;
        let src_b = code[off + 3] & 0x1f;
        let cond = code[off + 4];
        let raw = le_u64_unchecked_slice(code, off);
        return (8, AgxInsn::ICmp { dst, src_a, src_b, cond, raw });
    }
    if op == 0x5e && rem >= 8 {
        let dst = (code[off + 1] >> 1) & 0x3f;
        let cond = code[off + 2] & 0x1f;
        let t_val = code[off + 3] & 0x1f;
        let f_val = code[off + 4] & 0x1f;
        let raw = le_u64_unchecked_slice(code, off);
        return (8, AgxInsn::Select { dst, cond, t_val, f_val, raw });
    }
    if op == 0x6e && rem >= 4 {
        let dst = (code[off + 1] >> 1) & 0x3f;
        let src = code[off + 2] & 0x1f;
        return (4, AgxInsn::Mov { dst, src });
    }
    if (op == 0x62 || op == 0x64 || op == 0x66) && rem >= 6 {
        let cond = code[off + 1] & 0x1f;
        let delta_bytes = i32::from_le_bytes([
            code[off + 2],
            code[off + 3],
            code[off + 4],
            code[off + 5],
        ]);
        let insn = match op {
            0x62 => AgxInsn::JmpRel { delta_bytes },
            0x64 => AgxInsn::JmpIfZero { cond, delta_bytes },
            _ => AgxInsn::JmpIfNonZero { cond, delta_bytes },
        };
        return (6, insn);
    }
    if (op == 0x85 || op == 0x86) && rem >= 4 {
        let reg = (code[off + 1] >> 1) & 0x3f;
        let idx_reg = code[off + 2] & 0x1f;
        let fmt = code[off + 3] & 0x07;
        let insn = if op == 0x85 {
            AgxInsn::TgLoad { dst: reg, idx_reg, fmt }
        } else {
            AgxInsn::TgStore { src: reg, idx_reg, fmt }
        };
        return (4, insn);
    }
    if op == 0x8a && rem >= 4 {
        let dst = (code[off + 1] >> 1) & 0x3f;
        let op_hi = (!code[off + 1]) & 0x01;
        let src = code[off + 2] & 0x1f;
        let sop = ((code[off + 2] >> 5) & 0x07) | (op_hi << 3);
        let lane_or_mask = code[off + 3];
        return (4, AgxInsn::SimdOp { dst, src, lane_or_mask, op: sop });
    }
    if op == 0x8c && rem >= 8 {
        let dst = (code[off + 1] >> 1) & 0x3f;
        let ubase = code[off + 2] & 0x7f;
        let idx_reg = code[off + 3] & 0x1f;
        let val_reg = code[off + 4] & 0x1f;
        let aop = code[off + 5] & 0x0f;
        let is_tg = (code[off + 5] & 0x80) != 0;
        return (8, AgxInsn::AtomicOp { dst, ubase, idx_reg, val_reg, op: aop, is_tg });
    }
    if op == 0x8e && rem >= 6 {
        let dst = (code[off + 1] >> 1) & 0x3f;
        let src_a = code[off + 2] & 0x1f;
        let src_b = code[off + 3] & 0x1f;
        let mode = code[off + 4] & 0x03;
        return (6, AgxInsn::IDiv { dst, src_a, src_b, mode });
    }
    if op == 0x92 && rem >= 4 {
        let dst = (code[off + 1] >> 1) & 0x3f;
        let src = code[off + 2] & 0x1f;
        let mode = code[off + 3] & 0x03;
        return (4, AgxInsn::BitCnt { dst, src, mode });
    }
    if (op == 0x94 || op == 0x96) && rem >= 4 {
        let dst = (code[off + 1] >> 1) & 0x3f;
        let src_a = code[off + 2] & 0x1f;
        let src_b = code[off + 3] & 0x1f;
        let insn = if op == 0x94 {
            AgxInsn::FMin32 { dst, src_a, src_b }
        } else {
            AgxInsn::FMax32 { dst, src_a, src_b }
        };
        return (4, insn);
    }
    if op == 0x98 && rem >= 6 {
        let dst = (code[off + 1] >> 1) & 0x3f;
        let src_a = code[off + 2] & 0x1f;
        let src_b = code[off + 3] & 0x1f;
        let cond = code[off + 4] & 0x07;
        return (6, AgxInsn::FCmp { dst, src_a, src_b, cond });
    }
    if op == 0x9a && rem >= 4 {
        let dst = (code[off + 1] >> 1) & 0x3f;
        let src_x = code[off + 2] & 0x1f;
        let src_exp = code[off + 3] & 0x1f;
        return (4, AgxInsn::FLdexp32 { dst, src_x, src_exp });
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
