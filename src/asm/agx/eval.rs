// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Deterministic Apple M2 Max G14X AGX native GPU software interpreter.
//!
//! Executes decoded raw G14X machine-code bytes over a 32-lane SIMDgroup register file,
//! uniform slots, and device buffers so `zero` can compile, interpret, and verify
//! native Apple GPU binaries on any host (Linux or macOS).

use std::collections::BTreeMap;

use super::binarch::locate_agx_code;
use super::isa::{
    AGX_SR_GID_X, AGX_SR_LANE_ID, AGX_SR_TG_ID_X, AgxInsn, SHIFT_MODE_IMM_LEFT,
    SHIFT_MODE_REG_LEFT, SHIFT_MODE_REG_LSHR, UNIFORM_MODE_CONST_I32, UNIFORM_MODE_PRED_EQ_ZERO,
    UNIFORM_MODE_RESET_MASK, decode_agx_insn,
};

pub const AGX_SIMD_LANES: usize = 32;
pub const AGX_NUM_REGS: usize = 32;
pub const AGX_DEFAULT_FUEL: usize = 10_000;

/// Executable architectural state for one Apple Silicon G14X AGX SIMDgroup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgxMachine {
    pub r: [[u32; AGX_NUM_REGS]; AGX_SIMD_LANES],
    pub uniforms: [u32; 128],
    pub device_bufs: BTreeMap<u8, Vec<u32>>,
    pub exec_mask: u32,
    pub tg_id: u32,
    pub base_gid: u32,
    pub pc: usize,
    pub steps: usize,
    pub wait_count: u64,
    pub halted: bool,
}

impl Default for AgxMachine {
    fn default() -> Self {
        Self::new(0, 0)
    }
}

impl AgxMachine {
    pub fn new(tg_id: u32, base_gid: u32) -> Self {
        Self {
            r: [[0u32; AGX_NUM_REGS]; AGX_SIMD_LANES],
            uniforms: [0u32; 128],
            device_bufs: BTreeMap::new(),
            exec_mask: u32::MAX,
            tg_id,
            base_gid,
            pc: 0,
            steps: 0,
            wait_count: 0,
            halted: false,
        }
    }

    fn lane_active(&self, lane: usize) -> bool {
        ((self.exec_mask >> lane) & 1) == 1
    }

    fn check_reg(idx: u8) -> Result<usize, String> {
        let i = usize::from(idx);
        if i >= AGX_NUM_REGS {
            return Err(format!("AGX G14X register r{idx} out of bounds"));
        }
        Ok(i)
    }

    /// Apply a 4-bit Boolean truth table bitwise across two `u32` operands.
    fn eval_bitop_lut(lut: u8, a: u32, b: u32) -> u32 {
        let t00 = if (lut & 0x1) != 0 { !a & !b } else { 0 };
        let t01 = if (lut & 0x2) != 0 { !a & b } else { 0 };
        let t10 = if (lut & 0x4) != 0 { a & !b } else { 0 };
        let t11 = if (lut & 0x8) != 0 { a & b } else { 0 };
        t00 | t01 | t10 | t11
    }

    /// Execute one variable-length G14X instruction from raw machine bytes at `self.pc`.
    pub fn step(&mut self, code: &[u8]) -> Result<(), String> {
        if self.halted {
            return Ok(());
        }
        if self.pc >= code.len() {
            return Err("AGX G14X PC reached end of code without stop".into());
        }
        let (len, insn) = decode_agx_insn(code, self.pc);
        if len == 0 {
            return Err("AGX G14X zero-length decode".into());
        }
        match insn {
            AgxInsn::Stop => {
                self.halted = true;
                self.steps += 1;
                return Ok(());
            }
            AgxInsn::Trap => {
                return Err(format!("AGX G14X trap at pc=0x{:x}", self.pc));
            }
            AgxInsn::Wait { .. } => {
                self.wait_count = self.wait_count.wrapping_add(1);
            }
            AgxInsn::GetSr { dst, sr } => {
                let d = Self::check_reg(dst)?;
                for l in 0..AGX_SIMD_LANES {
                    if self.lane_active(l) {
                        self.r[l][d] = match sr {
                            AGX_SR_GID_X => self.base_gid.wrapping_add(l as u32),
                            AGX_SR_LANE_ID => l as u32,
                            AGX_SR_TG_ID_X => self.tg_id,
                            other => {
                                return Err(format!("unsupported AGX special register sr{other}"));
                            }
                        };
                    }
                }
            }
            AgxInsn::DeviceLoad { dst, ubase, idx_reg, has_idx_reg, .. } => {
                let d = Self::check_reg(dst)?;
                let ir = if has_idx_reg { Some(Self::check_reg(idx_reg)?) } else { None };
                let buf = self
                    .device_bufs
                    .get(&ubase)
                    .ok_or_else(|| format!("unbound AGX device buffer u{ubase}"))?;
                for l in 0..AGX_SIMD_LANES {
                    if self.lane_active(l) {
                        let idx = match ir {
                            Some(reg) => self.r[l][reg] as usize,
                            None => self.base_gid.wrapping_add(l as u32) as usize,
                        };
                        let val = *buf
                            .get(idx)
                            .ok_or_else(|| format!("AGX device_load OOB u{ubase}[{idx}]"))?;
                        self.r[l][d] = val;
                    }
                }
            }
            AgxInsn::DeviceStore { src, ubase, idx_reg, has_idx_reg, .. } => {
                let s = Self::check_reg(src)?;
                let ir = if has_idx_reg { Some(Self::check_reg(idx_reg)?) } else { None };
                let exec_mask = self.exec_mask;
                let base_gid = self.base_gid;
                let buf = self
                    .device_bufs
                    .get_mut(&ubase)
                    .ok_or_else(|| format!("unbound AGX device buffer u{ubase}"))?;
                for l in 0..AGX_SIMD_LANES {
                    if ((exec_mask >> l) & 1) == 1 {
                        let idx = match ir {
                            Some(reg) => self.r[l][reg] as usize,
                            None => base_gid.wrapping_add(l as u32) as usize,
                        };
                        let slot = buf
                            .get_mut(idx)
                            .ok_or_else(|| format!("AGX device_store OOB u{ubase}[{idx}]"))?;
                        *slot = self.r[l][s];
                    }
                }
            }
            AgxInsn::IAdd { dst, src_a, src_b, .. } => {
                let (d, a, b) = (Self::check_reg(dst)?, Self::check_reg(src_a)?, Self::check_reg(src_b)?);
                for l in 0..AGX_SIMD_LANES {
                    if self.lane_active(l) {
                        self.r[l][d] = self.r[l][a].wrapping_add(self.r[l][b]);
                    }
                }
            }
            AgxInsn::ISub { dst, src_a, src_b, .. } => {
                let (d, a, b) = (Self::check_reg(dst)?, Self::check_reg(src_a)?, Self::check_reg(src_b)?);
                for l in 0..AGX_SIMD_LANES {
                    if self.lane_active(l) {
                        self.r[l][d] = self.r[l][a].wrapping_sub(self.r[l][b]);
                    }
                }
            }
            AgxInsn::IMul { dst, src_a, src_b, .. } => {
                let (d, a, b) = (Self::check_reg(dst)?, Self::check_reg(src_a)?, Self::check_reg(src_b)?);
                for l in 0..AGX_SIMD_LANES {
                    if self.lane_active(l) {
                        self.r[l][d] = self.r[l][a].wrapping_mul(self.r[l][b]);
                    }
                }
            }
            AgxInsn::IMad { dst, src_a, src_b, src_c, .. } => {
                let (d, a, b, c) = (
                    Self::check_reg(dst)?,
                    Self::check_reg(src_a)?,
                    Self::check_reg(src_b)?,
                    Self::check_reg(src_c)?,
                );
                for l in 0..AGX_SIMD_LANES {
                    if self.lane_active(l) {
                        self.r[l][d] = self.r[l][a].wrapping_mul(self.r[l][b]).wrapping_add(self.r[l][c]);
                    }
                }
            }
            AgxInsn::IShl { dst, src_a, src_b, mode, sh, .. } => {
                let (d, a, b) = (Self::check_reg(dst)?, Self::check_reg(src_a)?, Self::check_reg(src_b)?);
                for l in 0..AGX_SIMD_LANES {
                    if self.lane_active(l) {
                        self.r[l][d] = match mode {
                            SHIFT_MODE_IMM_LEFT => self.r[l][a].wrapping_shl(u32::from(sh & 31)),
                            SHIFT_MODE_REG_LEFT => self.r[l][a].wrapping_shl(self.r[l][b] & 31),
                            SHIFT_MODE_REG_LSHR => self.r[l][a].wrapping_shr(self.r[l][b] & 31),
                            other => {
                                return Err(format!("unsupported AGX ishl mode {other}"));
                            }
                        };
                    }
                }
            }
            AgxInsn::BitOp { dst, src_a, src_b, lut, .. } => {
                let (d, a, b) = (Self::check_reg(dst)?, Self::check_reg(src_a)?, Self::check_reg(src_b)?);
                for l in 0..AGX_SIMD_LANES {
                    if self.lane_active(l) {
                        self.r[l][d] = Self::eval_bitop_lut(lut, self.r[l][a], self.r[l][b]);
                    }
                }
            }
            AgxInsn::FAdd32 { dst, src_a, src_b, .. } => {
                let (d, a, b) = (Self::check_reg(dst)?, Self::check_reg(src_a)?, Self::check_reg(src_b)?);
                for l in 0..AGX_SIMD_LANES {
                    if self.lane_active(l) {
                        let res = f32::from_bits(self.r[l][a]) + f32::from_bits(self.r[l][b]);
                        self.r[l][d] = res.to_bits();
                    }
                }
            }
            AgxInsn::FMul32 { dst, src_a, src_b, .. } => {
                let (d, a, b) = (Self::check_reg(dst)?, Self::check_reg(src_a)?, Self::check_reg(src_b)?);
                for l in 0..AGX_SIMD_LANES {
                    if self.lane_active(l) {
                        let res = f32::from_bits(self.r[l][a]) * f32::from_bits(self.r[l][b]);
                        self.r[l][d] = res.to_bits();
                    }
                }
            }
            AgxInsn::FFma32 { dst, src_a, src_b, src_c, .. } => {
                let (d, a, b, c) = (
                    Self::check_reg(dst)?,
                    Self::check_reg(src_a)?,
                    Self::check_reg(src_b)?,
                    Self::check_reg(src_c)?,
                );
                for l in 0..AGX_SIMD_LANES {
                    if self.lane_active(l) {
                        let res = f32::from_bits(self.r[l][a])
                            .mul_add(f32::from_bits(self.r[l][b]), f32::from_bits(self.r[l][c]));
                        self.r[l][d] = res.to_bits();
                    }
                }
            }
            AgxInsn::StUniform { dst, slot, mode, imm32, .. } => match mode {
                UNIFORM_MODE_CONST_I32 => {
                    let d = Self::check_reg(dst)?;
                    self.uniforms[usize::from(slot & 0x7f)] = imm32;
                    for l in 0..AGX_SIMD_LANES {
                        if self.lane_active(l) {
                            self.r[l][d] = imm32;
                        }
                    }
                }
                UNIFORM_MODE_PRED_EQ_ZERO => {
                    let d = Self::check_reg(dst)?;
                    let mut m = 0u32;
                    for l in 0..AGX_SIMD_LANES {
                        if self.lane_active(l) && self.r[l][d] == 0 {
                            m |= 1u32 << l;
                        }
                    }
                    self.exec_mask = m;
                }
                UNIFORM_MODE_RESET_MASK => {
                    self.exec_mask = u32::MAX;
                }
                other => {
                    return Err(format!("unsupported AGX st_uniform mode {other}"));
                }
            },
            AgxInsn::Raw16 { word } => {
                return Err(format!("unmapped AGX G14X opcode 0x{word:04x} at pc=0x{:x}", self.pc));
            }
            AgxInsn::Tail { byte } => {
                return Err(format!("truncated AGX G14X tail byte 0x{byte:02x} at pc=0x{:x}", self.pc));
            }
        }
        self.pc += len;
        self.steps += 1;
        Ok(())
    }

    pub fn run(&mut self, code: &[u8], fuel: usize) -> Result<usize, String> {
        let mut count = 0usize;
        while !self.halted {
            if count >= fuel {
                return Err(format!("AGX G14X exceeded fuel limit ({fuel})"));
            }
            self.step(code)?;
            count += 1;
        }
        Ok(count)
    }
}

/// Interpret raw G14X AGX scalar kernel bytes on argument vector `args`, returning `r0`.
pub fn eval_agx_g14x(code: &[u8], args: &[u32]) -> Result<u32, String> {
    if args.len() > AGX_NUM_REGS {
        return Err(format!("AGX G14X supports at most {AGX_NUM_REGS} scalar args"));
    }
    let mut m = AgxMachine::new(0, 0);
    m.exec_mask = 1u32;
    for (i, &val) in args.iter().enumerate() {
        m.r[0][i] = val;
    }
    m.run(code, AGX_DEFAULT_FUEL)?;
    Ok(m.r[0][0])
}

/// Interpret raw G14X AGX binary kernel bytes element-wise over `(in0, in1)` -> `out`,
/// using the live Apple M2 Max G14X hardware register convention `(r0, r2) -> r0`.
pub fn eval_agx_g14x_vec2(code: &[u8], in0: &[u32], in1: &[u32]) -> Result<Vec<u32>, String> {
    if in0.len() != in1.len() {
        return Err("AGX vec2 input length mismatch".into());
    }
    let n = in0.len();
    let mut out = vec![0u32; n];
    let mut base = 0usize;
    let mut tg_id = 0u32;
    while base < n {
        let chunk = (n - base).min(AGX_SIMD_LANES);
        let mut m = AgxMachine::new(tg_id, base as u32);
        m.exec_mask = if chunk == 32 { u32::MAX } else { (1u32 << chunk) - 1 };
        for l in 0..chunk {
            m.r[l][0] = in0[base + l];
            m.r[l][2] = in1[base + l];
        }
        m.run(code, AGX_DEFAULT_FUEL)?;
        for l in 0..chunk {
            out[base + l] = m.r[l][0];
        }
        base += chunk;
        tg_id += 1;
    }
    Ok(out)
}

/// Parse an `MTLBinaryArchive` (`0xcbfebabe`) and execute `_agc.main` on `(in0, in1)` -> `out`.
pub fn eval_agx_binarch_vec2(binarch: &[u8], in0: &[u32], in1: &[u32]) -> Result<Vec<u32>, String> {
    let span = locate_agx_code(binarch)?;
    let start = span.file_off.checked_add(span.main_rel).ok_or("main_rel overflow")?;
    let end = span.file_off.checked_add(span.size).ok_or("size overflow")?;
    let code = binarch.get(start..end).ok_or("truncated _agc.main code slice")?;
    eval_agx_g14x_vec2(code, in0, in1)
}

/// Execute raw G14X AGX kernel bytes over explicit device buffers (`ubase -> Vec<u32>`).
pub fn eval_agx_g14x_buffers(
    code: &[u8],
    in_bufs: &[(u8, &[u32])],
    out_slot: u8,
    n_threads: usize,
) -> Result<Vec<u32>, String> {
    let mut out_buf = vec![0u32; n_threads];
    let mut base = 0usize;
    let mut tg_id = 0u32;
    while base < n_threads {
        let chunk = (n_threads - base).min(AGX_SIMD_LANES);
        let mut m = AgxMachine::new(tg_id, base as u32);
        m.exec_mask = if chunk == 32 { u32::MAX } else { (1u32 << chunk) - 1 };
        for &(slot, data) in in_bufs {
            m.device_bufs.insert(slot, data.to_vec());
        }
        m.device_bufs.entry(out_slot).or_insert_with(|| out_buf.clone());
        m.run(code, AGX_DEFAULT_FUEL)?;
        if let Some(res) = m.device_bufs.get(&out_slot) {
            out_buf[base..base + chunk].copy_from_slice(&res[base..base + chunk]);
        }
        base += chunk;
        tg_id += 1;
    }
    Ok(out_buf)
}
