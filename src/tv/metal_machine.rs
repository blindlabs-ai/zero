// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Formal Executable Apple Metal 4 GPU Computer Model (`ZMTL0001`), MSL Emitter & Live Z3 `QF_BV` TV.
//!
//! Models the Apple Silicon Metal 4 GPU execution substrate:
//! - 32-lane lockstep SIMDgroup (`SIMD_LANES = 32`, `exec_mask: u32`)
//! - Per-lane 32 x `i32` + 32 x `i16` register files (native 2x-rate Apple GPU `short` ALU)
//! - Exact 32 KiB threadgroup SRAM (`TG_SRAM_BYTES = 32_768`) with fail-closed OOB traps
//! - Unified `MTLResourceStorageModeShared` device buffers (`BTreeMap<u8, Vec<u8>>`)
//! - Collective `simd_sum` / `simd_shuffle_xor` and `threadgroup_barrier` epoch tracking
//! - Canonical 8-byte little-endian `ZMTL0001` bytecode container (`ZICF0001` compatible),
//!   deterministic Metal Shading Language 4.0 emitter (`emit_metal4_msl`), and live Z3 `QF_BV`
//!   byte-decoded translation validation (`verify_metal_bytes_z3`).

use std::collections::BTreeMap;

use crate::tv::universal_compiler::run_z3_smt2_unsat;

pub const ZMTL_MAGIC: [u8; 8] = *b"ZMTL0001";
pub const ZMTL_HEADER_LEN: usize = 16;
pub const SIMD_LANES: usize = 32;
pub const TG_SRAM_BYTES: usize = 32_768;

/// Decoded Apple Metal 4 GPU machine instruction (8-byte LE wire encoding).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalOp {
    ConstI32 { rd: u8, imm: i32 },
    ConstI16 { rd: u8, imm: i16 },
    LaneId { rd: u8 },
    TgId { rd: u8 },
    AddI32 { rd: u8, ra: u8, rb: u8 },
    SubI32 { rd: u8, ra: u8, rb: u8 },
    MulI32 { rd: u8, ra: u8, rb: u8 },
    AndI32 { rd: u8, ra: u8, rb: u8 },
    OrI32 { rd: u8, ra: u8, rb: u8 },
    XorI32 { rd: u8, ra: u8, rb: u8 },
    ShlI32 { rd: u8, ra: u8, rb: u8 },
    LshrI32 { rd: u8, ra: u8, rb: u8 },
    AddI16 { rd: u8, ra: u8, rb: u8 },
    MulI16 { rd: u8, ra: u8, rb: u8 },
    MacI16 { rd: u8, ra: u8, rb: u8 },
    WidenI16ToI32 { rd: u8, rs: u8 },
    SimdSumI32 { rd: u8, rs: u8 },
    SimdSumI16 { rd: u8, rs: u8 },
    SimdShuffleXorI32 { rd: u8, rs: u8, mask: u8 },
    LdDeviceI32 { rd: u8, buf: u8, idx_reg: u8 },
    StDeviceI32 { rs: u8, buf: u8, idx_reg: u8 },
    LdDeviceI16 { rd: u8, buf: u8, idx_reg: u8 },
    StDeviceI16 { rs: u8, buf: u8, idx_reg: u8 },
    LdTgI32 { rd: u8, byte_off_reg: u8 },
    StTgI32 { rs: u8, byte_off_reg: u8 },
    TgBarrier,
    PredMaskEqZero { rs: u8 },
    ResetMask,
    Ret,
}

fn check_mreg(r: u8) -> Result<u8, String> {
    if r >= 32 {
        return Err(format!("Metal register index out of range: {r}"));
    }
    Ok(r)
}

/// Encode a `MetalOp` into a fixed 8-byte little-endian instruction word.
pub fn encode_metal_op(op: MetalOp) -> Result<[u8; 8], String> {
    let mut b = [0u8; 8];
    match op {
        MetalOp::ConstI32 { rd, imm } => {
            b[0] = 0x01; b[1] = check_mreg(rd)?; b[4..8].copy_from_slice(&imm.to_le_bytes());
        }
        MetalOp::ConstI16 { rd, imm } => {
            b[0] = 0x02; b[1] = check_mreg(rd)?; b[4..6].copy_from_slice(&imm.to_le_bytes());
        }
        MetalOp::LaneId { rd } => { b[0] = 0x03; b[1] = check_mreg(rd)?; }
        MetalOp::TgId { rd } => { b[0] = 0x04; b[1] = check_mreg(rd)?; }
        MetalOp::AddI32 { rd, ra, rb } => { b[0] = 0x10; b[1] = check_mreg(rd)?; b[2] = check_mreg(ra)?; b[3] = check_mreg(rb)?; }
        MetalOp::SubI32 { rd, ra, rb } => { b[0] = 0x11; b[1] = check_mreg(rd)?; b[2] = check_mreg(ra)?; b[3] = check_mreg(rb)?; }
        MetalOp::MulI32 { rd, ra, rb } => { b[0] = 0x12; b[1] = check_mreg(rd)?; b[2] = check_mreg(ra)?; b[3] = check_mreg(rb)?; }
        MetalOp::AndI32 { rd, ra, rb } => { b[0] = 0x13; b[1] = check_mreg(rd)?; b[2] = check_mreg(ra)?; b[3] = check_mreg(rb)?; }
        MetalOp::OrI32 { rd, ra, rb } => { b[0] = 0x14; b[1] = check_mreg(rd)?; b[2] = check_mreg(ra)?; b[3] = check_mreg(rb)?; }
        MetalOp::XorI32 { rd, ra, rb } => { b[0] = 0x15; b[1] = check_mreg(rd)?; b[2] = check_mreg(ra)?; b[3] = check_mreg(rb)?; }
        MetalOp::ShlI32 { rd, ra, rb } => { b[0] = 0x16; b[1] = check_mreg(rd)?; b[2] = check_mreg(ra)?; b[3] = check_mreg(rb)?; }
        MetalOp::LshrI32 { rd, ra, rb } => { b[0] = 0x17; b[1] = check_mreg(rd)?; b[2] = check_mreg(ra)?; b[3] = check_mreg(rb)?; }
        MetalOp::AddI16 { rd, ra, rb } => { b[0] = 0x20; b[1] = check_mreg(rd)?; b[2] = check_mreg(ra)?; b[3] = check_mreg(rb)?; }
        MetalOp::MulI16 { rd, ra, rb } => { b[0] = 0x21; b[1] = check_mreg(rd)?; b[2] = check_mreg(ra)?; b[3] = check_mreg(rb)?; }
        MetalOp::MacI16 { rd, ra, rb } => { b[0] = 0x22; b[1] = check_mreg(rd)?; b[2] = check_mreg(ra)?; b[3] = check_mreg(rb)?; }
        MetalOp::WidenI16ToI32 { rd, rs } => { b[0] = 0x23; b[1] = check_mreg(rd)?; b[2] = check_mreg(rs)?; }
        MetalOp::SimdSumI32 { rd, rs } => { b[0] = 0x30; b[1] = check_mreg(rd)?; b[2] = check_mreg(rs)?; }
        MetalOp::SimdSumI16 { rd, rs } => { b[0] = 0x31; b[1] = check_mreg(rd)?; b[2] = check_mreg(rs)?; }
        MetalOp::SimdShuffleXorI32 { rd, rs, mask } => {
            b[0] = 0x32; b[1] = check_mreg(rd)?; b[2] = check_mreg(rs)?; b[3] = mask & 31;
        }
        MetalOp::LdDeviceI32 { rd, buf, idx_reg } => { b[0] = 0x40; b[1] = check_mreg(rd)?; b[2] = buf; b[3] = check_mreg(idx_reg)?; }
        MetalOp::StDeviceI32 { rs, buf, idx_reg } => { b[0] = 0x41; b[1] = check_mreg(rs)?; b[2] = buf; b[3] = check_mreg(idx_reg)?; }
        MetalOp::LdDeviceI16 { rd, buf, idx_reg } => { b[0] = 0x42; b[1] = check_mreg(rd)?; b[2] = buf; b[3] = check_mreg(idx_reg)?; }
        MetalOp::StDeviceI16 { rs, buf, idx_reg } => { b[0] = 0x43; b[1] = check_mreg(rs)?; b[2] = buf; b[3] = check_mreg(idx_reg)?; }
        MetalOp::LdTgI32 { rd, byte_off_reg } => { b[0] = 0x44; b[1] = check_mreg(rd)?; b[2] = check_mreg(byte_off_reg)?; }
        MetalOp::StTgI32 { rs, byte_off_reg } => { b[0] = 0x45; b[1] = check_mreg(rs)?; b[2] = check_mreg(byte_off_reg)?; }
        MetalOp::TgBarrier => { b[0] = 0x50; }
        MetalOp::PredMaskEqZero { rs } => { b[0] = 0x51; b[1] = check_mreg(rs)?; }
        MetalOp::ResetMask => { b[0] = 0x52; }
        MetalOp::Ret => { b[0] = 0xFF; }
    }
    Ok(b)
}

/// Decode one 8-byte LE `ZMTL` instruction word fail-closed.
pub fn decode_metal_word(b: &[u8; 8]) -> Result<MetalOp, String> {
    let r = check_mreg;
    let imm32 = i32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    let imm16 = i16::from_le_bytes([b[4], b[5]]);
    match b[0] {
        0x01 => Ok(MetalOp::ConstI32 { rd: r(b[1])?, imm: imm32 }),
        0x02 => Ok(MetalOp::ConstI16 { rd: r(b[1])?, imm: imm16 }),
        0x03 => Ok(MetalOp::LaneId { rd: r(b[1])? }),
        0x04 => Ok(MetalOp::TgId { rd: r(b[1])? }),
        0x10 => Ok(MetalOp::AddI32 { rd: r(b[1])?, ra: r(b[2])?, rb: r(b[3])? }),
        0x11 => Ok(MetalOp::SubI32 { rd: r(b[1])?, ra: r(b[2])?, rb: r(b[3])? }),
        0x12 => Ok(MetalOp::MulI32 { rd: r(b[1])?, ra: r(b[2])?, rb: r(b[3])? }),
        0x13 => Ok(MetalOp::AndI32 { rd: r(b[1])?, ra: r(b[2])?, rb: r(b[3])? }),
        0x14 => Ok(MetalOp::OrI32 { rd: r(b[1])?, ra: r(b[2])?, rb: r(b[3])? }),
        0x15 => Ok(MetalOp::XorI32 { rd: r(b[1])?, ra: r(b[2])?, rb: r(b[3])? }),
        0x16 => Ok(MetalOp::ShlI32 { rd: r(b[1])?, ra: r(b[2])?, rb: r(b[3])? }),
        0x17 => Ok(MetalOp::LshrI32 { rd: r(b[1])?, ra: r(b[2])?, rb: r(b[3])? }),
        0x20 => Ok(MetalOp::AddI16 { rd: r(b[1])?, ra: r(b[2])?, rb: r(b[3])? }),
        0x21 => Ok(MetalOp::MulI16 { rd: r(b[1])?, ra: r(b[2])?, rb: r(b[3])? }),
        0x22 => Ok(MetalOp::MacI16 { rd: r(b[1])?, ra: r(b[2])?, rb: r(b[3])? }),
        0x23 => Ok(MetalOp::WidenI16ToI32 { rd: r(b[1])?, rs: r(b[2])? }),
        0x30 => Ok(MetalOp::SimdSumI32 { rd: r(b[1])?, rs: r(b[2])? }),
        0x31 => Ok(MetalOp::SimdSumI16 { rd: r(b[1])?, rs: r(b[2])? }),
        0x32 => Ok(MetalOp::SimdShuffleXorI32 { rd: r(b[1])?, rs: r(b[2])?, mask: b[3] & 31 }),
        0x40 => Ok(MetalOp::LdDeviceI32 { rd: r(b[1])?, buf: b[2], idx_reg: r(b[3])? }),
        0x41 => Ok(MetalOp::StDeviceI32 { rs: r(b[1])?, buf: b[2], idx_reg: r(b[3])? }),
        0x42 => Ok(MetalOp::LdDeviceI16 { rd: r(b[1])?, buf: b[2], idx_reg: r(b[3])? }),
        0x43 => Ok(MetalOp::StDeviceI16 { rs: r(b[1])?, buf: b[2], idx_reg: r(b[3])? }),
        0x44 => Ok(MetalOp::LdTgI32 { rd: r(b[1])?, byte_off_reg: r(b[2])? }),
        0x45 => Ok(MetalOp::StTgI32 { rs: r(b[1])?, byte_off_reg: r(b[2])? }),
        0x50 => Ok(MetalOp::TgBarrier),
        0x51 => Ok(MetalOp::PredMaskEqZero { rs: r(b[1])? }),
        0x52 => Ok(MetalOp::ResetMask),
        0xFF => Ok(MetalOp::Ret),
        other => Err(format!("unknown ZMTL opcode 0x{other:02x}")),
    }
}

/// Build a canonical `ZMTL0001` binary kernel container from `ops`.
pub fn build_zmtl_container(tg_sram_budget: u32, ops: &[MetalOp]) -> Result<Vec<u8>, String> {
    if tg_sram_budget as usize > TG_SRAM_BYTES {
        return Err(format!("tg_sram_budget {tg_sram_budget} exceeds {TG_SRAM_BYTES} B"));
    }
    let count = u32::try_from(ops.len()).map_err(|_| "too many Metal ops".to_string())?;
    let mut out = Vec::with_capacity(ZMTL_HEADER_LEN + ops.len() * 8);
    out.extend_from_slice(&ZMTL_MAGIC);
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&tg_sram_budget.to_le_bytes());
    for &op in ops {
        out.extend_from_slice(&encode_metal_op(op)?);
    }
    Ok(out)
}

/// Parse a `ZMTL0001` binary kernel container back into `(tg_sram_budget, ops)`.
pub fn decode_zmtl_container(bytes: &[u8]) -> Result<(u32, Vec<MetalOp>), String> {
    if bytes.len() < ZMTL_HEADER_LEN || bytes[..8] != ZMTL_MAGIC {
        return Err("invalid ZMTL0001 container magic/header".into());
    }
    let count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let tg_sram = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    if tg_sram as usize > TG_SRAM_BYTES {
        return Err(format!("ZMTL tg_sram {tg_sram} exceeds {TG_SRAM_BYTES} B"));
    }
    let expected = ZMTL_HEADER_LEN.checked_add(count.checked_mul(8).ok_or("overflow")?).ok_or("overflow")?;
    if bytes.len() != expected {
        return Err(format!("ZMTL length mismatch: got {}, expected {expected}", bytes.len()));
    }
    let mut ops = Vec::with_capacity(count);
    for chunk in bytes[ZMTL_HEADER_LEN..].chunks_exact(8) {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(chunk);
        ops.push(decode_metal_word(&arr)?);
    }
    Ok((tg_sram, ops))
}

/// Complete executable architectural state of an Apple Silicon Metal 4 SIMDgroup GPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalGpuMachine {
    pub r_i32: [[i32; 32]; SIMD_LANES],
    pub r_i16: [[i16; 32]; SIMD_LANES],
    pub exec_mask: u32,
    pub tg_id: u32,
    pub pc: usize,
    pub tg_sram: Vec<u8>,
    pub device_bufs: BTreeMap<u8, Vec<u8>>,
    pub barrier_epoch: u64,
    pub halted: bool,
}

impl MetalGpuMachine {
    pub fn new(tg_id: u32, tg_sram_bytes: usize) -> Result<Self, String> {
        if tg_sram_bytes > TG_SRAM_BYTES {
            return Err(format!("tg_sram_bytes {tg_sram_bytes} exceeds Apple GPU {TG_SRAM_BYTES} B limit"));
        }
        Ok(Self {
            r_i32: [[0i32; 32]; SIMD_LANES],
            r_i16: [[0i16; 32]; SIMD_LANES],
            exec_mask: u32::MAX,
            tg_id,
            pc: 0,
            tg_sram: vec![0u8; tg_sram_bytes],
            device_bufs: BTreeMap::new(),
            barrier_epoch: 0,
            halted: false,
        })
    }

    pub fn bind_device_i32(&mut self, buf: u8, data: &[i32]) {
        let mut raw = Vec::with_capacity(data.len() * 4);
        for &v in data { raw.extend_from_slice(&v.to_le_bytes()); }
        self.device_bufs.insert(buf, raw);
    }

    pub fn bind_device_i16(&mut self, buf: u8, data: &[i16]) {
        let mut raw = Vec::with_capacity(data.len() * 2);
        for &v in data { raw.extend_from_slice(&v.to_le_bytes()); }
        self.device_bufs.insert(buf, raw);
    }

    pub fn read_device_i32(&self, buf: u8) -> Result<Vec<i32>, String> {
        let raw = self.device_bufs.get(&buf).ok_or_else(|| format!("unbound device buf {buf}"))?;
        if raw.len() % 4 != 0 { return Err("device buf not 4-byte aligned".into()); }
        Ok(raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    pub fn step(&mut self, prog: &[MetalOp]) -> Result<(), String> {
        if self.halted { return Ok(()); }
        let &op = prog.get(self.pc).ok_or_else(|| format!("Metal PC OOB: {}", self.pc))?;
        let active = |lane: usize, mask: u32| -> bool { ((mask >> lane) & 1) == 1 };
        match op {
            MetalOp::ConstI32 { rd, imm } => {
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { self.r_i32[l][usize::from(rd)] = imm; } }
            }
            MetalOp::ConstI16 { rd, imm } => {
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { self.r_i16[l][usize::from(rd)] = imm; } }
            }
            MetalOp::LaneId { rd } => {
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { self.r_i32[l][usize::from(rd)] = l as i32; } }
            }
            MetalOp::TgId { rd } => {
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { self.r_i32[l][usize::from(rd)] = self.tg_id as i32; } }
            }
            MetalOp::AddI32 { rd, ra, rb } => {
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { self.r_i32[l][usize::from(rd)] = self.r_i32[l][usize::from(ra)].wrapping_add(self.r_i32[l][usize::from(rb)]); } }
            }
            MetalOp::SubI32 { rd, ra, rb } => {
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { self.r_i32[l][usize::from(rd)] = self.r_i32[l][usize::from(ra)].wrapping_sub(self.r_i32[l][usize::from(rb)]); } }
            }
            MetalOp::MulI32 { rd, ra, rb } => {
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { self.r_i32[l][usize::from(rd)] = self.r_i32[l][usize::from(ra)].wrapping_mul(self.r_i32[l][usize::from(rb)]); } }
            }
            MetalOp::AndI32 { rd, ra, rb } => {
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { self.r_i32[l][usize::from(rd)] = self.r_i32[l][usize::from(ra)] & self.r_i32[l][usize::from(rb)]; } }
            }
            MetalOp::OrI32 { rd, ra, rb } => {
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { self.r_i32[l][usize::from(rd)] = self.r_i32[l][usize::from(ra)] | self.r_i32[l][usize::from(rb)]; } }
            }
            MetalOp::XorI32 { rd, ra, rb } => {
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { self.r_i32[l][usize::from(rd)] = self.r_i32[l][usize::from(ra)] ^ self.r_i32[l][usize::from(rb)]; } }
            }
            MetalOp::ShlI32 { rd, ra, rb } => {
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { let sh = (self.r_i32[l][usize::from(rb)] as u32) & 31; self.r_i32[l][usize::from(rd)] = self.r_i32[l][usize::from(ra)].wrapping_shl(sh); } }
            }
            MetalOp::LshrI32 { rd, ra, rb } => {
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { let sh = (self.r_i32[l][usize::from(rb)] as u32) & 31; self.r_i32[l][usize::from(rd)] = ((self.r_i32[l][usize::from(ra)] as u32).wrapping_shr(sh)) as i32; } }
            }
            MetalOp::AddI16 { rd, ra, rb } => {
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { self.r_i16[l][usize::from(rd)] = self.r_i16[l][usize::from(ra)].wrapping_add(self.r_i16[l][usize::from(rb)]); } }
            }
            MetalOp::MulI16 { rd, ra, rb } => {
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { self.r_i16[l][usize::from(rd)] = self.r_i16[l][usize::from(ra)].wrapping_mul(self.r_i16[l][usize::from(rb)]); } }
            }
            MetalOp::MacI16 { rd, ra, rb } => {
                for l in 0..SIMD_LANES {
                    if active(l, self.exec_mask) {
                        let prod = self.r_i16[l][usize::from(ra)].wrapping_mul(self.r_i16[l][usize::from(rb)]);
                        self.r_i16[l][usize::from(rd)] = self.r_i16[l][usize::from(rd)].wrapping_add(prod);
                    }
                }
            }
            MetalOp::WidenI16ToI32 { rd, rs } => {
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { self.r_i32[l][usize::from(rd)] = i32::from(self.r_i16[l][usize::from(rs)]); } }
            }
            MetalOp::SimdSumI32 { rd, rs } => {
                let mut sum = 0i32;
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { sum = sum.wrapping_add(self.r_i32[l][usize::from(rs)]); } }
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { self.r_i32[l][usize::from(rd)] = sum; } }
            }
            MetalOp::SimdSumI16 { rd, rs } => {
                let mut sum = 0i16;
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { sum = sum.wrapping_add(self.r_i16[l][usize::from(rs)]); } }
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { self.r_i16[l][usize::from(rd)] = sum; } }
            }
            MetalOp::SimdShuffleXorI32 { rd, rs, mask } => {
                let mut tmp = [0i32; SIMD_LANES];
                for l in 0..SIMD_LANES { tmp[l] = self.r_i32[l ^ usize::from(mask & 31)][usize::from(rs)]; }
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) { self.r_i32[l][usize::from(rd)] = tmp[l]; } }
            }
            MetalOp::LdDeviceI32 { rd, buf, idx_reg } => {
                let raw = self.device_bufs.get(&buf).ok_or_else(|| format!("unbound device buf {buf}"))?;
                for l in 0..SIMD_LANES {
                    if active(l, self.exec_mask) {
                        let idx = usize::try_from(self.r_i32[l][usize::from(idx_reg)]).map_err(|_| "negative device index")?;
                        let off = idx.checked_mul(4).ok_or("device offset overflow")?;
                        let sl = raw.get(off..off + 4).ok_or("device buffer i32 load OOB")?;
                        self.r_i32[l][usize::from(rd)] = i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]);
                    }
                }
            }
            MetalOp::StDeviceI32 { rs, buf, idx_reg } => {
                let raw = self.device_bufs.get_mut(&buf).ok_or_else(|| format!("unbound device buf {buf}"))?;
                for l in 0..SIMD_LANES {
                    if active(l, self.exec_mask) {
                        let idx = usize::try_from(self.r_i32[l][usize::from(idx_reg)]).map_err(|_| "negative device index")?;
                        let off = idx.checked_mul(4).ok_or("device offset overflow")?;
                        let sl = raw.get_mut(off..off + 4).ok_or("device buffer i32 store OOB")?;
                        sl.copy_from_slice(&self.r_i32[l][usize::from(rs)].to_le_bytes());
                    }
                }
            }
            MetalOp::LdDeviceI16 { rd, buf, idx_reg } => {
                let raw = self.device_bufs.get(&buf).ok_or_else(|| format!("unbound device buf {buf}"))?;
                for l in 0..SIMD_LANES {
                    if active(l, self.exec_mask) {
                        let idx = usize::try_from(self.r_i32[l][usize::from(idx_reg)]).map_err(|_| "negative device index")?;
                        let off = idx.checked_mul(2).ok_or("device offset overflow")?;
                        let sl = raw.get(off..off + 2).ok_or("device buffer i16 load OOB")?;
                        self.r_i16[l][usize::from(rd)] = i16::from_le_bytes([sl[0], sl[1]]);
                    }
                }
            }
            MetalOp::StDeviceI16 { rs, buf, idx_reg } => {
                let raw = self.device_bufs.get_mut(&buf).ok_or_else(|| format!("unbound device buf {buf}"))?;
                for l in 0..SIMD_LANES {
                    if active(l, self.exec_mask) {
                        let idx = usize::try_from(self.r_i32[l][usize::from(idx_reg)]).map_err(|_| "negative device index")?;
                        let off = idx.checked_mul(2).ok_or("device offset overflow")?;
                        let sl = raw.get_mut(off..off + 2).ok_or("device buffer i16 store OOB")?;
                        sl.copy_from_slice(&self.r_i16[l][usize::from(rs)].to_le_bytes());
                    }
                }
            }
            MetalOp::LdTgI32 { rd, byte_off_reg } => {
                for l in 0..SIMD_LANES {
                    if active(l, self.exec_mask) {
                        let off = usize::try_from(self.r_i32[l][usize::from(byte_off_reg)]).map_err(|_| "negative TG offset")?;
                        let sl = self.tg_sram.get(off..off + 4).ok_or("Metal TG SRAM load OOB")?;
                        self.r_i32[l][usize::from(rd)] = i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]);
                    }
                }
            }
            MetalOp::StTgI32 { rs, byte_off_reg } => {
                for l in 0..SIMD_LANES {
                    if active(l, self.exec_mask) {
                        let off = usize::try_from(self.r_i32[l][usize::from(byte_off_reg)]).map_err(|_| "negative TG offset")?;
                        let sl = self.tg_sram.get_mut(off..off + 4).ok_or("Metal TG SRAM store OOB")?;
                        sl.copy_from_slice(&self.r_i32[l][usize::from(rs)].to_le_bytes());
                    }
                }
            }
            MetalOp::TgBarrier => { self.barrier_epoch = self.barrier_epoch.wrapping_add(1); }
            MetalOp::PredMaskEqZero { rs } => {
                let mut m = 0u32;
                for l in 0..SIMD_LANES { if active(l, self.exec_mask) && self.r_i32[l][usize::from(rs)] == 0 { m |= 1u32 << l; } }
                self.exec_mask = m;
            }
            MetalOp::ResetMask => { self.exec_mask = u32::MAX; }
            MetalOp::Ret => { self.halted = true; return Ok(()); }
        }
        self.pc += 1;
        Ok(())
    }

    pub fn run(&mut self, prog: &[MetalOp], fuel: usize) -> Result<usize, String> {
        let mut steps = 0usize;
        while !self.halted {
            if steps >= fuel { return Err(format!("Metal GPU exceeded fuel limit ({fuel})")); }
            self.step(prog)?;
            steps += 1;
        }
        Ok(steps)
    }
}

/// Emit deterministic Metal Shading Language 4.0 (MSL) from a `ZMTL0001` program.
pub fn emit_metal4_msl(kernel_name: &str, ops: &[MetalOp]) -> String {
    let mut s = String::with_capacity(1024);
    s.push_str("#include <metal_stdlib>\nusing namespace metal;\n\n");
    s.push_str(&format!(
        "kernel void {kernel_name}(\n    device int* buf0 [[buffer(0)]],\n    device short* buf1 [[buffer(1)]],\n    device short* buf2 [[buffer(2)]],\n    uint lid [[thread_index_in_simdgroup]],\n    uint tgid [[threadgroup_position_in_grid]]\n) {{\n    threadgroup int tg_sram[8192];\n    int r[32] = {{0}};\n    short h[32] = {{0}};\n"
    ));
    for &op in ops {
        match op {
            MetalOp::ConstI32 { rd, imm } => s.push_str(&format!("    r[{rd}] = {imm};\n")),
            MetalOp::ConstI16 { rd, imm } => s.push_str(&format!("    h[{rd}] = (short){imm};\n")),
            MetalOp::LaneId { rd } => s.push_str(&format!("    r[{rd}] = (int)lid;\n")),
            MetalOp::TgId { rd } => s.push_str(&format!("    r[{rd}] = (int)tgid;\n")),
            MetalOp::AddI32 { rd, ra, rb } => s.push_str(&format!("    r[{rd}] = r[{ra}] + r[{rb}];\n")),
            MetalOp::SubI32 { rd, ra, rb } => s.push_str(&format!("    r[{rd}] = r[{ra}] - r[{rb}];\n")),
            MetalOp::MulI32 { rd, ra, rb } => s.push_str(&format!("    r[{rd}] = r[{ra}] * r[{rb}];\n")),
            MetalOp::AndI32 { rd, ra, rb } => s.push_str(&format!("    r[{rd}] = r[{ra}] & r[{rb}];\n")),
            MetalOp::OrI32 { rd, ra, rb } => s.push_str(&format!("    r[{rd}] = r[{ra}] | r[{rb}];\n")),
            MetalOp::XorI32 { rd, ra, rb } => s.push_str(&format!("    r[{rd}] = r[{ra}] ^ r[{rb}];\n")),
            MetalOp::ShlI32 { rd, ra, rb } => s.push_str(&format!("    r[{rd}] = r[{ra}] << (r[{rb}] & 31);\n")),
            MetalOp::LshrI32 { rd, ra, rb } => s.push_str(&format!("    r[{rd}] = (int)((uint)r[{ra}] >> (r[{rb}] & 31));\n")),
            MetalOp::AddI16 { rd, ra, rb } => s.push_str(&format!("    h[{rd}] = (short)(h[{ra}] + h[{rb}]);\n")),
            MetalOp::MulI16 { rd, ra, rb } => s.push_str(&format!("    h[{rd}] = (short)(h[{ra}] * h[{rb}]);\n")),
            MetalOp::MacI16 { rd, ra, rb } => s.push_str(&format!("    h[{rd}] = (short)(h[{rd}] + h[{ra}] * h[{rb}]);\n")),
            MetalOp::WidenI16ToI32 { rd, rs } => s.push_str(&format!("    r[{rd}] = (int)h[{rs}];\n")),
            MetalOp::SimdSumI32 { rd, rs } => s.push_str(&format!("    r[{rd}] = simd_sum(r[{rs}]);\n")),
            MetalOp::SimdSumI16 { rd, rs } => s.push_str(&format!("    h[{rd}] = simd_sum(h[{rs}]);\n")),
            MetalOp::SimdShuffleXorI32 { rd, rs, mask } => s.push_str(&format!("    r[{rd}] = simd_shuffle_xor(r[{rs}], {mask});\n")),
            MetalOp::LdDeviceI32 { rd, buf, idx_reg } => s.push_str(&format!("    r[{rd}] = buf{buf}[r[{idx_reg}]];\n")),
            MetalOp::StDeviceI32 { rs, buf, idx_reg } => s.push_str(&format!("    buf{buf}[r[{idx_reg}]] = r[{rs}];\n")),
            MetalOp::LdDeviceI16 { rd, buf, idx_reg } => s.push_str(&format!("    h[{rd}] = buf{buf}[r[{idx_reg}]];\n")),
            MetalOp::StDeviceI16 { rs, buf, idx_reg } => s.push_str(&format!("    buf{buf}[r[{idx_reg}]] = h[{rs}];\n")),
            MetalOp::LdTgI32 { rd, byte_off_reg } => s.push_str(&format!("    r[{rd}] = tg_sram[(uint)r[{byte_off_reg}] >> 2];\n")),
            MetalOp::StTgI32 { rs, byte_off_reg } => s.push_str(&format!("    tg_sram[(uint)r[{byte_off_reg}] >> 2] = r[{rs}];\n")),
            MetalOp::TgBarrier => s.push_str("    threadgroup_barrier(mem_flags::mem_threadgroup);\n"),
            MetalOp::PredMaskEqZero { rs } => s.push_str(&format!("    if (r[{rs}] == 0) {{\n")),
            MetalOp::ResetMask => s.push_str("    }\n"),
            MetalOp::Ret => s.push_str("    return;\n"),
        }
    }
    s.push_str("}\n");
    s
}

/// Emit `QF_BV` SMT-LIB2 translation validation over decoded `ZMTL0001` bytecode
/// (per-lane `i32` / `i16` ALU over inputs `p0..p7` -> `r[0]`).
pub fn emit_metal_tv_smt2(zmtl_bytes: &[u8], expected_r0_smt: &str) -> Result<String, String> {
    let (_, ops) = decode_zmtl_container(zmtl_bytes)?;
    let mut smt = String::with_capacity(2048);
    smt.push_str("(set-logic QF_BV)\n");
    for i in 0..8 {
        smt.push_str(&format!("(declare-const p{i} (_ BitVec 32))\n"));
    }
    let mut r32: Vec<String> = (0..32)
        .map(|i| if i < 8 { format!("p{i}") } else { "#x00000000".to_string() })
        .collect();
    let mut r16: Vec<String> = (0..32)
        .map(|i| if i < 8 { format!("((_ extract 15 0) p{i})") } else { "#x0000".to_string() })
        .collect();
    let mut step_id = 0usize;
    let mut saw_ret = false;

    for op in ops {
        match op {
            MetalOp::ConstI32 { rd, imm } => {
                r32[usize::from(rd)] = format!("#x{:08x}", imm as u32);
            }
            MetalOp::ConstI16 { rd, imm } => {
                r16[usize::from(rd)] = format!("#x{:04x}", imm as u16);
            }
            MetalOp::AddI32 { rd, ra, rb } | MetalOp::SubI32 { rd, ra, rb } | MetalOp::MulI32 { rd, ra, rb }
            | MetalOp::AndI32 { rd, ra, rb } | MetalOp::OrI32 { rd, ra, rb } | MetalOp::XorI32 { rd, ra, rb } => {
                let sym = match op {
                    MetalOp::AddI32 { .. } => "bvadd",
                    MetalOp::SubI32 { .. } => "bvsub",
                    MetalOp::MulI32 { .. } => "bvmul",
                    MetalOp::AndI32 { .. } => "bvand",
                    MetalOp::OrI32 { .. } => "bvor",
                    _ => "bvxor",
                };
                let nm = format!("m{step_id}");
                step_id += 1;
                smt.push_str(&format!("(define-fun {nm} () (_ BitVec 32) ({sym} {} {}))\n", r32[usize::from(ra)], r32[usize::from(rb)]));
                r32[usize::from(rd)] = nm;
            }
            MetalOp::ShlI32 { rd, ra, rb } => {
                let nm = format!("m{step_id}");
                step_id += 1;
                smt.push_str(&format!("(define-fun {nm} () (_ BitVec 32) (bvshl {} (bvand {} #x0000001f)))\n", r32[usize::from(ra)], r32[usize::from(rb)]));
                r32[usize::from(rd)] = nm;
            }
            MetalOp::LshrI32 { rd, ra, rb } => {
                let nm = format!("m{step_id}");
                step_id += 1;
                smt.push_str(&format!("(define-fun {nm} () (_ BitVec 32) (bvlshr {} (bvand {} #x0000001f)))\n", r32[usize::from(ra)], r32[usize::from(rb)]));
                r32[usize::from(rd)] = nm;
            }
            MetalOp::AddI16 { rd, ra, rb } | MetalOp::MulI16 { rd, ra, rb } => {
                let sym = if matches!(op, MetalOp::AddI16 { .. }) { "bvadd" } else { "bvmul" };
                let nm = format!("h{step_id}");
                step_id += 1;
                smt.push_str(&format!("(define-fun {nm} () (_ BitVec 16) ({sym} {} {}))\n", r16[usize::from(ra)], r16[usize::from(rb)]));
                r16[usize::from(rd)] = nm;
            }
            MetalOp::MacI16 { rd, ra, rb } => {
                let nm = format!("h{step_id}");
                step_id += 1;
                smt.push_str(&format!(
                    "(define-fun {nm} () (_ BitVec 16) (bvadd {} (bvmul {} {})))\n",
                    r16[usize::from(rd)], r16[usize::from(ra)], r16[usize::from(rb)]
                ));
                r16[usize::from(rd)] = nm;
            }
            MetalOp::WidenI16ToI32 { rd, rs } => {
                let nm = format!("m{step_id}");
                step_id += 1;
                smt.push_str(&format!("(define-fun {nm} () (_ BitVec 32) ((_ sign_extend 16) {}))\n", r16[usize::from(rs)]));
                r32[usize::from(rd)] = nm;
            }
            MetalOp::TgBarrier => {}
            MetalOp::Ret => { saw_ret = true; break; }
            other => return Err(format!("Metal op {other:?} outside scalar lane QF_BV TV subset")),
        }
    }
    if !saw_ret {
        return Err("ZMTL0001 program missing trailing Ret".into());
    }
    smt.push_str(&format!("(assert (distinct {} {expected_r0_smt}))\n(check-sat)\n", r32[0]));
    Ok(smt)
}

/// Execute live Z3 `QF_BV` translation validation on a `ZMTL0001` binary container.
pub fn verify_metal_bytes_z3(zmtl_bytes: &[u8], expected_r0_smt: &str) -> Result<(bool, String), String> {
    let smt = emit_metal_tv_smt2(zmtl_bytes, expected_r0_smt)?;
    Ok((run_z3_smt2_unsat(&smt)?, smt))
}
