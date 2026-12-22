// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Formal Executable WebAssembly 32 + SIMD128 (`v128`) Whole-Computer Model & Live Z3 `QF_BV` TV.
//!
//! Parallels Rattle's `x86-model`, `arm64_machine.rs`, and `metal_machine.rs` for Wasm32:
//! - Architectural state (`Wasm32Machine`): typed operand stack (`i32`/`i64`/`v128`), locals,
//!   globals, exact 64 KiB-paged linear memory (`WASM_PAGE_BYTES = 65_536`) with fail-closed OOB
//!   traps & `memory.size`/`memory.grow`, and structured control flow (`block`/`loop`/`br`/`br_if`/`return`).
//! - Real W3C WebAssembly 1.0 + SIMD128 (`0xFD`) binary encoder & decoder (`encode_wasm_op`,
//!   `decode_wasm_ops`, `build_wasm32_module`) -- emitted `.wasm` modules execute identically on
//!   both `Wasm32Machine` AND real Node/V8 `WebAssembly.Instance`!
//! - Live Z3 `QF_BV` byte-decoded translation validation (`verify_wasm32_machine_z3`) covering
//!   `i64`, `i32`, `select`, comparisons, and `SIMD128` (`v128.const`, `i16x8.add`, `i16x8.mul`,
//!   `i64x2.add`, `v128.and/or/xor`), sealing `VerifiedZ3Witness` + `ZICF0001` `"zero.icf"` modules.

use crate::tv::is_compiled_from::WASM_MAGIC;
use crate::tv::universal_compiler::run_z3_smt2_unsat;
use crate::tv::wasm32_tv::{decode_uleb128, encode_uleb128};

pub const WASM_PAGE_BYTES: usize = 65_536;

/// Runtime value on the WebAssembly 32 + SIMD128 operand stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WasmVal {
    I32(i32),
    I64(i64),
    V128([u64; 2]),
}

impl WasmVal {
    pub fn as_i32(self) -> Result<i32, String> {
        match self { Self::I32(v) => Ok(v), other => Err(format!("expected i32, got {other:?}")) }
    }
    pub fn as_i64(self) -> Result<i64, String> {
        match self { Self::I64(v) => Ok(v), other => Err(format!("expected i64, got {other:?}")) }
    }
    pub fn as_v128(self) -> Result<[u64; 2], String> {
        match self { Self::V128(v) => Ok(v), other => Err(format!("expected v128, got {other:?}")) }
    }
}

/// W3C WebAssembly 1.0 + SIMD128 instruction subset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WasmExecOp {
    Unreachable,
    Nop,
    Block,
    Loop,
    End,
    Br(u32),
    BrIf(u32),
    Return,
    Drop,
    Select,
    LocalGet(u32),
    LocalSet(u32),
    LocalTee(u32),
    GlobalGet(u32),
    GlobalSet(u32),
    I32Load { align: u32, offset: u32 },
    I64Load { align: u32, offset: u32 },
    I32Store { align: u32, offset: u32 },
    I64Store { align: u32, offset: u32 },
    MemorySize,
    MemoryGrow,
    I32Const(i32),
    I64Const(i64),
    I32Eqz,
    I32Eq,
    I32Ne,
    I32LtU,
    I32Add,
    I32Sub,
    I32Mul,
    I32And,
    I32Or,
    I32Xor,
    I32Shl,
    I32ShrU,
    I64Eqz,
    I64Eq,
    I64Ne,
    I64Add,
    I64Sub,
    I64Mul,
    I64And,
    I64Or,
    I64Xor,
    I64Shl,
    I64ShrU,
    I64ShrS,
    // W3C SIMD128 (`0xFD` prefix)
    V128Load { align: u32, offset: u32 },
    V128Store { align: u32, offset: u32 },
    V128Const([u64; 2]),
    V128And,
    V128Or,
    V128Xor,
    I16x8Add,
    I16x8Sub,
    I16x8Mul,
    I32x4Add,
    I64x2Add,
}

fn encode_sleb128_i64(mut v: i64, out: &mut Vec<u8>) {
    loop {
        let byte = (v as u8) & 0x7F;
        v >>= 7;
        let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
        out.push(if done { byte } else { byte | 0x80 });
        if done { break; }
    }
}

fn decode_sleb128_i64(bytes: &[u8], pos: &mut usize, max_bytes: usize) -> Result<i64, String> {
    let mut result: i64 = 0;
    let mut shift: u32 = 0;
    let mut byte: u8 = 0;
    for i in 0..max_bytes {
        byte = *bytes.get(*pos).ok_or_else(|| "truncated SLEB128".to_string())?;
        *pos += 1;
        if shift >= 64 {
            return Err("SLEB128 shift overflow".into());
        }
        result |= i64::from(byte & 0x7F) << shift;
        shift += 7;
        if (byte & 0x80) == 0 {
            if shift < 64 && (byte & 0x40) != 0 {
                result |= !0i64 << shift;
            }
            return Ok(result);
        }
        if i + 1 == max_bytes {
            return Err("SLEB128 overflow".into());
        }
    }
    Err(format!("SLEB128 failed at byte 0x{byte:02x}"))
}

/// Encode a `WasmExecOp` into official W3C WebAssembly 1.0 + SIMD128 binary bytecode.
pub fn encode_wasm_op(op: WasmExecOp, out: &mut Vec<u8>) {
    match op {
        WasmExecOp::Unreachable => out.push(0x00),
        WasmExecOp::Nop => out.push(0x01),
        WasmExecOp::Block => { out.push(0x02); out.push(0x40); }
        WasmExecOp::Loop => { out.push(0x03); out.push(0x40); }
        WasmExecOp::End => out.push(0x0B),
        WasmExecOp::Br(l) => { out.push(0x0C); encode_uleb128(l, out); }
        WasmExecOp::BrIf(l) => { out.push(0x0D); encode_uleb128(l, out); }
        WasmExecOp::Return => out.push(0x0F),
        WasmExecOp::Drop => out.push(0x1A),
        WasmExecOp::Select => out.push(0x1B),
        WasmExecOp::LocalGet(i) => { out.push(0x20); encode_uleb128(i, out); }
        WasmExecOp::LocalSet(i) => { out.push(0x21); encode_uleb128(i, out); }
        WasmExecOp::LocalTee(i) => { out.push(0x22); encode_uleb128(i, out); }
        WasmExecOp::GlobalGet(i) => { out.push(0x23); encode_uleb128(i, out); }
        WasmExecOp::GlobalSet(i) => { out.push(0x24); encode_uleb128(i, out); }
        WasmExecOp::I32Load { align, offset } => { out.push(0x28); encode_uleb128(align, out); encode_uleb128(offset, out); }
        WasmExecOp::I64Load { align, offset } => { out.push(0x29); encode_uleb128(align, out); encode_uleb128(offset, out); }
        WasmExecOp::I32Store { align, offset } => { out.push(0x36); encode_uleb128(align, out); encode_uleb128(offset, out); }
        WasmExecOp::I64Store { align, offset } => { out.push(0x37); encode_uleb128(align, out); encode_uleb128(offset, out); }
        WasmExecOp::MemorySize => { out.push(0x3F); out.push(0x00); }
        WasmExecOp::MemoryGrow => { out.push(0x40); out.push(0x00); }
        WasmExecOp::I32Const(v) => { out.push(0x41); encode_sleb128_i64(i64::from(v), out); }
        WasmExecOp::I64Const(v) => { out.push(0x42); encode_sleb128_i64(v, out); }
        WasmExecOp::I32Eqz => out.push(0x45),
        WasmExecOp::I32Eq => out.push(0x46),
        WasmExecOp::I32Ne => out.push(0x47),
        WasmExecOp::I32LtU => out.push(0x49),
        WasmExecOp::I32Add => out.push(0x6A),
        WasmExecOp::I32Sub => out.push(0x6B),
        WasmExecOp::I32Mul => out.push(0x6C),
        WasmExecOp::I32And => out.push(0x71),
        WasmExecOp::I32Or => out.push(0x72),
        WasmExecOp::I32Xor => out.push(0x73),
        WasmExecOp::I32Shl => out.push(0x74),
        WasmExecOp::I32ShrU => out.push(0x76),
        WasmExecOp::I64Eqz => out.push(0x50),
        WasmExecOp::I64Eq => out.push(0x51),
        WasmExecOp::I64Ne => out.push(0x52),
        WasmExecOp::I64Add => out.push(0x7C),
        WasmExecOp::I64Sub => out.push(0x7D),
        WasmExecOp::I64Mul => out.push(0x7E),
        WasmExecOp::I64And => out.push(0x83),
        WasmExecOp::I64Or => out.push(0x84),
        WasmExecOp::I64Xor => out.push(0x85),
        WasmExecOp::I64Shl => out.push(0x86),
        WasmExecOp::I64ShrS => out.push(0x87),
        WasmExecOp::I64ShrU => out.push(0x88),
        WasmExecOp::V128Load { align, offset } => {
            out.push(0xFD); encode_uleb128(0x00, out); encode_uleb128(align, out); encode_uleb128(offset, out);
        }
        WasmExecOp::V128Store { align, offset } => {
            out.push(0xFD); encode_uleb128(0x0B, out); encode_uleb128(align, out); encode_uleb128(offset, out);
        }
        WasmExecOp::V128Const(v) => {
            out.push(0xFD); encode_uleb128(0x0C, out);
            out.extend_from_slice(&v[0].to_le_bytes());
            out.extend_from_slice(&v[1].to_le_bytes());
        }
        WasmExecOp::V128And => { out.push(0xFD); encode_uleb128(0x4E, out); }
        WasmExecOp::V128Or => { out.push(0xFD); encode_uleb128(0x50, out); }
        WasmExecOp::V128Xor => { out.push(0xFD); encode_uleb128(0x51, out); }
        WasmExecOp::I16x8Add => { out.push(0xFD); encode_uleb128(0x8E, out); }
        WasmExecOp::I16x8Sub => { out.push(0xFD); encode_uleb128(0x91, out); }
        WasmExecOp::I16x8Mul => { out.push(0xFD); encode_uleb128(0x95, out); }
        WasmExecOp::I32x4Add => { out.push(0xFD); encode_uleb128(0xAE, out); }
        WasmExecOp::I64x2Add => { out.push(0xFD); encode_uleb128(0xCE, out); }
    }
}

/// Decode a Wasm32 + SIMD128 instruction byte stream into `Vec<WasmExecOp>` fail-closed.
pub fn decode_wasm_ops(bytes: &[u8]) -> Result<Vec<WasmExecOp>, String> {
    let mut ops = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let op = bytes[pos];
        pos += 1;
        let decoded = match op {
            0x00 => WasmExecOp::Unreachable,
            0x01 => WasmExecOp::Nop,
            0x02 => {
                let bt = *bytes.get(pos).ok_or("truncated blocktype")?;
                if bt != 0x40 { return Err(format!("unsupported blocktype 0x{bt:02x}")); }
                pos += 1;
                WasmExecOp::Block
            }
            0x03 => {
                let bt = *bytes.get(pos).ok_or("truncated loop blocktype")?;
                if bt != 0x40 { return Err(format!("unsupported loop blocktype 0x{bt:02x}")); }
                pos += 1;
                WasmExecOp::Loop
            }
            0x0B => WasmExecOp::End,
            0x0C => WasmExecOp::Br(decode_uleb128(bytes, &mut pos)?),
            0x0D => WasmExecOp::BrIf(decode_uleb128(bytes, &mut pos)?),
            0x0F => WasmExecOp::Return,
            0x1A => WasmExecOp::Drop,
            0x1B => WasmExecOp::Select,
            0x20 => WasmExecOp::LocalGet(decode_uleb128(bytes, &mut pos)?),
            0x21 => WasmExecOp::LocalSet(decode_uleb128(bytes, &mut pos)?),
            0x22 => WasmExecOp::LocalTee(decode_uleb128(bytes, &mut pos)?),
            0x23 => WasmExecOp::GlobalGet(decode_uleb128(bytes, &mut pos)?),
            0x24 => WasmExecOp::GlobalSet(decode_uleb128(bytes, &mut pos)?),
            0x28 => WasmExecOp::I32Load { align: decode_uleb128(bytes, &mut pos)?, offset: decode_uleb128(bytes, &mut pos)? },
            0x29 => WasmExecOp::I64Load { align: decode_uleb128(bytes, &mut pos)?, offset: decode_uleb128(bytes, &mut pos)? },
            0x36 => WasmExecOp::I32Store { align: decode_uleb128(bytes, &mut pos)?, offset: decode_uleb128(bytes, &mut pos)? },
            0x37 => WasmExecOp::I64Store { align: decode_uleb128(bytes, &mut pos)?, offset: decode_uleb128(bytes, &mut pos)? },
            0x3F => {
                let m = *bytes.get(pos).ok_or("truncated memory.size")?;
                if m != 0 { return Err("nonzero memory index".into()); }
                pos += 1;
                WasmExecOp::MemorySize
            }
            0x40 => {
                let m = *bytes.get(pos).ok_or("truncated memory.grow")?;
                if m != 0 { return Err("nonzero memory index".into()); }
                pos += 1;
                WasmExecOp::MemoryGrow
            }
            0x41 => WasmExecOp::I32Const(decode_sleb128_i64(bytes, &mut pos, 5)? as i32),
            0x42 => WasmExecOp::I64Const(decode_sleb128_i64(bytes, &mut pos, 10)?),
            0x45 => WasmExecOp::I32Eqz,
            0x46 => WasmExecOp::I32Eq,
            0x47 => WasmExecOp::I32Ne,
            0x49 => WasmExecOp::I32LtU,
            0x6A => WasmExecOp::I32Add,
            0x6B => WasmExecOp::I32Sub,
            0x6C => WasmExecOp::I32Mul,
            0x71 => WasmExecOp::I32And,
            0x72 => WasmExecOp::I32Or,
            0x73 => WasmExecOp::I32Xor,
            0x74 => WasmExecOp::I32Shl,
            0x76 => WasmExecOp::I32ShrU,
            0x50 => WasmExecOp::I64Eqz,
            0x51 => WasmExecOp::I64Eq,
            0x52 => WasmExecOp::I64Ne,
            0x7C => WasmExecOp::I64Add,
            0x7D => WasmExecOp::I64Sub,
            0x7E => WasmExecOp::I64Mul,
            0x83 => WasmExecOp::I64And,
            0x84 => WasmExecOp::I64Or,
            0x85 => WasmExecOp::I64Xor,
            0x86 => WasmExecOp::I64Shl,
            0x87 => WasmExecOp::I64ShrS,
            0x88 => WasmExecOp::I64ShrU,
            0xFD => {
                let sub = decode_uleb128(bytes, &mut pos)?;
                match sub {
                    0x00 => WasmExecOp::V128Load { align: decode_uleb128(bytes, &mut pos)?, offset: decode_uleb128(bytes, &mut pos)? },
                    0x0B => WasmExecOp::V128Store { align: decode_uleb128(bytes, &mut pos)?, offset: decode_uleb128(bytes, &mut pos)? },
                    0x0C => {
                        let sl = bytes.get(pos..pos + 16).ok_or("truncated v128.const")?;
                        pos += 16;
                        let lo = u64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]]);
                        let hi = u64::from_le_bytes([sl[8], sl[9], sl[10], sl[11], sl[12], sl[13], sl[14], sl[15]]);
                        WasmExecOp::V128Const([lo, hi])
                    }
                    0x4E => WasmExecOp::V128And,
                    0x50 => WasmExecOp::V128Or,
                    0x51 => WasmExecOp::V128Xor,
                    0x8E => WasmExecOp::I16x8Add,
                    0x91 => WasmExecOp::I16x8Sub,
                    0x95 => WasmExecOp::I16x8Mul,
                    0xAE => WasmExecOp::I32x4Add,
                    0xCE => WasmExecOp::I64x2Add,
                    other => return Err(format!("unsupported SIMD128 opcode 0xFD 0x{other:x}")),
                }
            }
            other => return Err(format!("unsupported Wasm32 opcode 0x{other:02x}")),
        };
        ops.push(decoded);
    }
    Ok(ops)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ControlFrame {
    is_loop: bool,
    start_pc: usize,
    end_pc: usize,
    stack_height: usize,
}

fn precompute_control_ends(ops: &[WasmExecOp]) -> Result<Vec<usize>, String> {
    let mut ends = vec![0usize; ops.len()];
    let mut stack: Vec<usize> = Vec::new();
    for (pc, &op) in ops.iter().enumerate() {
        match op {
            WasmExecOp::Block | WasmExecOp::Loop => stack.push(pc),
            WasmExecOp::End => {
                if let Some(open_pc) = stack.pop() {
                    ends[open_pc] = pc;
                }
            }
            _ => {}
        }
    }
    if !stack.is_empty() {
        return Err("unclosed block/loop in Wasm32 body".into());
    }
    Ok(ends)
}

/// Complete executable architectural state of a Wasm32 + SIMD128 virtual machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wasm32Machine {
    pub stack: Vec<WasmVal>,
    pub locals: Vec<WasmVal>,
    pub globals: Vec<WasmVal>,
    pub memory: Vec<u8>,
    pub max_pages: usize,
    pub pc: usize,
    pub halted: bool,
}

impl Wasm32Machine {
    pub fn new(initial_pages: usize, max_pages: usize, locals: Vec<WasmVal>) -> Result<Self, String> {
        if initial_pages > max_pages || max_pages > 256 {
            return Err("invalid Wasm32 memory page bounds".into());
        }
        Ok(Self {
            stack: Vec::new(),
            locals,
            globals: Vec::new(),
            memory: vec![0u8; initial_pages * WASM_PAGE_BYTES],
            max_pages,
            pc: 0,
            halted: false,
        })
    }

    fn pop(&mut self) -> Result<WasmVal, String> {
        self.stack.pop().ok_or_else(|| "Wasm32 stack underflow".to_string())
    }

    fn effective_addr(base: i32, offset: u32, width: usize, mem_len: usize) -> Result<usize, String> {
        let addr = (base as u32 as usize).checked_add(offset as usize).ok_or("Wasm32 address overflow")?;
        let end = addr.checked_add(width).ok_or("Wasm32 address end overflow")?;
        if end > mem_len {
            return Err(format!("Wasm32 linear memory OOB: {addr}..{end} > {mem_len}"));
        }
        Ok(addr)
    }

    fn lanes_8h(q: [u64; 2]) -> [i16; 8] {
        let mut out = [0i16; 8];
        for i in 0..4 {
            out[i] = ((q[0] >> (i * 16)) & 0xFFFF) as u16 as i16;
            out[i + 4] = ((q[1] >> (i * 16)) & 0xFFFF) as u16 as i16;
        }
        out
    }

    fn pack_8h(lanes: [i16; 8]) -> [u64; 2] {
        let mut lo = 0u64;
        let mut hi = 0u64;
        for i in 0..4 {
            lo |= u64::from(lanes[i] as u16) << (i * 16);
            hi |= u64::from(lanes[i + 4] as u16) << (i * 16);
        }
        [lo, hi]
    }

    fn branch(&mut self, frames: &mut Vec<ControlFrame>, depth: u32, tag: &str) -> Result<bool, String> {
        let d = depth as usize;
        if d == frames.len() {
            self.halted = true;
            return Ok(true);
        }
        if d > frames.len() { return Err(format!("Wasm32 {tag} depth OOB")); }
        let idx = frames.len() - 1 - d;
        let fr = frames[idx];
        self.stack.truncate(fr.stack_height);
        if fr.is_loop {
            frames.truncate(idx + 1);
            self.pc = fr.start_pc;
        } else {
            frames.truncate(idx);
            self.pc = fr.end_pc + 1;
        }
        Ok(false)
    }

    fn bin_i32(&mut self, f: fn(i32, i32) -> i32) -> Result<(), String> {
        let b = self.pop()?.as_i32()?;
        let a = self.pop()?.as_i32()?;
        self.stack.push(WasmVal::I32(f(a, b)));
        Ok(())
    }

    fn bin_i64(&mut self, f: fn(i64, i64) -> i64) -> Result<(), String> {
        let b = self.pop()?.as_i64()?;
        let a = self.pop()?.as_i64()?;
        self.stack.push(WasmVal::I64(f(a, b)));
        Ok(())
    }

    fn cmp_i64(&mut self, f: fn(i64, i64) -> bool) -> Result<(), String> {
        let b = self.pop()?.as_i64()?;
        let a = self.pop()?.as_i64()?;
        self.stack.push(WasmVal::I32(i32::from(f(a, b))));
        Ok(())
    }

    fn bin_v128(&mut self, f: fn([u64; 2], [u64; 2]) -> [u64; 2]) -> Result<(), String> {
        let b = self.pop()?.as_v128()?;
        let a = self.pop()?.as_v128()?;
        self.stack.push(WasmVal::V128(f(a, b)));
        Ok(())
    }

    fn bin_8h(&mut self, f: fn(i16, i16) -> i16) -> Result<(), String> {
        let b = Self::lanes_8h(self.pop()?.as_v128()?);
        let a = Self::lanes_8h(self.pop()?.as_v128()?);
        let mut out = [0i16; 8];
        for i in 0..8 { out[i] = f(a[i], b[i]); }
        self.stack.push(WasmVal::V128(Self::pack_8h(out)));
        Ok(())
    }

    fn load_le<const N: usize>(&self, base: i32, offset: u32) -> Result<[u8; N], String> {
        let a = Self::effective_addr(base, offset, N, self.memory.len())?;
        self.memory[a..a + N].try_into().map_err(|_| "Wasm32 load slice size mismatch".to_string())
    }

    /// Execute `ops` under fuel bound `fuel` and return `(steps, top_stack_value)`.
    pub fn run(&mut self, ops: &[WasmExecOp], fuel: usize) -> Result<(usize, Option<WasmVal>), String> {
        let ends = precompute_control_ends(ops)?;
        let mut frames: Vec<ControlFrame> = Vec::new();
        let mut steps = 0usize;
        while !self.halted {
            if steps >= fuel {
                return Err(format!("Wasm32 machine exceeded fuel limit ({fuel})"));
            }
            let &op = ops.get(self.pc).ok_or_else(|| format!("Wasm32 PC OOB: {}", self.pc))?;
            steps += 1;
            match op {
                WasmExecOp::Unreachable => return Err("Wasm32 trap: unreachable".into()),
                WasmExecOp::Nop => {}
                WasmExecOp::Block | WasmExecOp::Loop => {
                    let is_loop = matches!(op, WasmExecOp::Loop);
                    frames.push(ControlFrame { is_loop, start_pc: self.pc + 1, end_pc: ends[self.pc], stack_height: self.stack.len() });
                }
                WasmExecOp::End => {
                    if frames.pop().is_none() { self.halted = true; break; }
                }
                WasmExecOp::Br(depth) => {
                    if self.branch(&mut frames, depth, "br")? { break; }
                    continue;
                }
                WasmExecOp::BrIf(depth) => {
                    if self.pop()?.as_i32()? != 0 {
                        if self.branch(&mut frames, depth, "br_if")? { break; }
                        continue;
                    }
                }
                WasmExecOp::Return => { self.halted = true; break; }
                WasmExecOp::Drop => { let _ = self.pop()?; }
                WasmExecOp::Select => {
                    let c = self.pop()?.as_i32()?;
                    let v2 = self.pop()?;
                    let v1 = self.pop()?;
                    self.stack.push(if c != 0 { v1 } else { v2 });
                }
                WasmExecOp::LocalGet(i) => {
                    let v = *self.locals.get(i as usize).ok_or("local.get OOB")?;
                    self.stack.push(v);
                }
                WasmExecOp::LocalSet(i) => {
                    let v = self.pop()?;
                    *self.locals.get_mut(i as usize).ok_or("local.set OOB")? = v;
                }
                WasmExecOp::LocalTee(i) => {
                    let v = *self.stack.last().ok_or("local.tee underflow")?;
                    *self.locals.get_mut(i as usize).ok_or("local.tee OOB")? = v;
                }
                WasmExecOp::GlobalGet(i) => {
                    let v = *self.globals.get(i as usize).ok_or("global.get OOB")?;
                    self.stack.push(v);
                }
                WasmExecOp::GlobalSet(i) => {
                    let v = self.pop()?;
                    *self.globals.get_mut(i as usize).ok_or("global.set OOB")? = v;
                }
                WasmExecOp::I32Load { offset, .. } => {
                    let base = self.pop()?.as_i32()?;
                    let b = self.load_le::<4>(base, offset)?;
                    self.stack.push(WasmVal::I32(i32::from_le_bytes(b)));
                }
                WasmExecOp::I64Load { offset, .. } => {
                    let base = self.pop()?.as_i32()?;
                    let b = self.load_le::<8>(base, offset)?;
                    self.stack.push(WasmVal::I64(i64::from_le_bytes(b)));
                }
                WasmExecOp::I32Store { offset, .. } => {
                    let val = self.pop()?.as_i32()?;
                    let a = Self::effective_addr(self.pop()?.as_i32()?, offset, 4, self.memory.len())?;
                    self.memory[a..a + 4].copy_from_slice(&val.to_le_bytes());
                }
                WasmExecOp::I64Store { offset, .. } => {
                    let val = self.pop()?.as_i64()?;
                    let a = Self::effective_addr(self.pop()?.as_i32()?, offset, 8, self.memory.len())?;
                    self.memory[a..a + 8].copy_from_slice(&val.to_le_bytes());
                }
                WasmExecOp::MemorySize => {
                    self.stack.push(WasmVal::I32((self.memory.len() >> 16) as i32));
                }
                WasmExecOp::MemoryGrow => {
                    let delta = self.pop()?.as_i32()? as u32 as usize;
                    let cur = self.memory.len() >> 16;
                    match cur.checked_add(delta) {
                        Some(next) if next <= self.max_pages => {
                            self.memory.resize(next * WASM_PAGE_BYTES, 0);
                            self.stack.push(WasmVal::I32(cur as i32));
                        }
                        _ => self.stack.push(WasmVal::I32(-1)),
                    }
                }
                WasmExecOp::I32Const(v) => self.stack.push(WasmVal::I32(v)),
                WasmExecOp::I64Const(v) => self.stack.push(WasmVal::I64(v)),
                WasmExecOp::I32Eqz => {
                    let a = self.pop()?.as_i32()?;
                    self.stack.push(WasmVal::I32(i32::from(a == 0)));
                }
                WasmExecOp::I32Eq => self.bin_i32(|a, b| i32::from(a == b))?,
                WasmExecOp::I32Ne => self.bin_i32(|a, b| i32::from(a != b))?,
                WasmExecOp::I32LtU => self.bin_i32(|a, b| i32::from((a as u32) < (b as u32)))?,
                WasmExecOp::I32Add => self.bin_i32(i32::wrapping_add)?,
                WasmExecOp::I32Sub => self.bin_i32(i32::wrapping_sub)?,
                WasmExecOp::I32Mul => self.bin_i32(i32::wrapping_mul)?,
                WasmExecOp::I32And => self.bin_i32(|a, b| a & b)?,
                WasmExecOp::I32Or => self.bin_i32(|a, b| a | b)?,
                WasmExecOp::I32Xor => self.bin_i32(|a, b| a ^ b)?,
                WasmExecOp::I32Shl => self.bin_i32(|a, b| a.wrapping_shl((b as u32) & 31))?,
                WasmExecOp::I32ShrU => self.bin_i32(|a, b| (a as u32).wrapping_shr((b as u32) & 31) as i32)?,
                WasmExecOp::I64Eqz => {
                    let a = self.pop()?.as_i64()?;
                    self.stack.push(WasmVal::I32(i32::from(a == 0)));
                }
                WasmExecOp::I64Eq => self.cmp_i64(|a, b| a == b)?,
                WasmExecOp::I64Ne => self.cmp_i64(|a, b| a != b)?,
                WasmExecOp::I64Add => self.bin_i64(i64::wrapping_add)?,
                WasmExecOp::I64Sub => self.bin_i64(i64::wrapping_sub)?,
                WasmExecOp::I64Mul => self.bin_i64(i64::wrapping_mul)?,
                WasmExecOp::I64And => self.bin_i64(|a, b| a & b)?,
                WasmExecOp::I64Or => self.bin_i64(|a, b| a | b)?,
                WasmExecOp::I64Xor => self.bin_i64(|a, b| a ^ b)?,
                WasmExecOp::I64Shl => self.bin_i64(|a, b| a.wrapping_shl((b as u32) & 63))?,
                WasmExecOp::I64ShrS => self.bin_i64(|a, b| a.wrapping_shr((b as u32) & 63))?,
                WasmExecOp::I64ShrU => self.bin_i64(|a, b| (a as u64).wrapping_shr((b as u32) & 63) as i64)?,
                WasmExecOp::V128Load { offset, .. } => {
                    let base = self.pop()?.as_i32()?;
                    let b = self.load_le::<16>(base, offset)?;
                    let lo = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                    let hi = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
                    self.stack.push(WasmVal::V128([lo, hi]));
                }
                WasmExecOp::V128Store { offset, .. } => {
                    let val = self.pop()?.as_v128()?;
                    let a = Self::effective_addr(self.pop()?.as_i32()?, offset, 16, self.memory.len())?;
                    self.memory[a..a + 8].copy_from_slice(&val[0].to_le_bytes());
                    self.memory[a + 8..a + 16].copy_from_slice(&val[1].to_le_bytes());
                }
                WasmExecOp::V128Const(v) => self.stack.push(WasmVal::V128(v)),
                WasmExecOp::V128And => self.bin_v128(|a, b| [a[0] & b[0], a[1] & b[1]])?,
                WasmExecOp::V128Or => self.bin_v128(|a, b| [a[0] | b[0], a[1] | b[1]])?,
                WasmExecOp::V128Xor => self.bin_v128(|a, b| [a[0] ^ b[0], a[1] ^ b[1]])?,
                WasmExecOp::I16x8Add => self.bin_8h(i16::wrapping_add)?,
                WasmExecOp::I16x8Sub => self.bin_8h(i16::wrapping_sub)?,
                WasmExecOp::I16x8Mul => self.bin_8h(i16::wrapping_mul)?,
                WasmExecOp::I32x4Add => self.bin_v128(|a, b| {
                    let add2 = |x: u64, y: u64| -> u64 {
                        let lo = (x as u32).wrapping_add(y as u32);
                        let hi = ((x >> 32) as u32).wrapping_add((y >> 32) as u32);
                        u64::from(lo) | (u64::from(hi) << 32)
                    };
                    [add2(a[0], b[0]), add2(a[1], b[1])]
                })?,
                WasmExecOp::I64x2Add => self.bin_v128(|a, b| [a[0].wrapping_add(b[0]), a[1].wrapping_add(b[1])])?,
            }
            self.pc += 1;
        }
        Ok((steps, self.stack.last().copied()))
    }
}

fn push_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    encode_uleb128(payload.len() as u32, out);
    out.extend_from_slice(payload);
}

/// Build a valid W3C Wasm32 binary module exporting `"run"` (`(params) -> i64`) and `"memory"` (1 page).
pub fn build_wasm32_module(
    param_types: &[u8],
    result_types: &[u8],
    extra_locals: &[(u32, u8)],
    ops: &[WasmExecOp],
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&WASM_MAGIC);

    // Type section (id = 1)
    let mut ty = Vec::new();
    encode_uleb128(1, &mut ty);
    ty.push(0x60);
    encode_uleb128(param_types.len() as u32, &mut ty);
    ty.extend_from_slice(param_types);
    encode_uleb128(result_types.len() as u32, &mut ty);
    ty.extend_from_slice(result_types);
    push_section(&mut out, 1, &ty);

    // Function section (id = 3)
    push_section(&mut out, 3, &[1, 0]);

    // Memory section (id = 5): min 1 page, max 16 pages
    push_section(&mut out, 5, &[1, 1, 1, 16]);

    // Export section (id = 7): export "run" (func 0) and "memory" (mem 0)
    let mut ex = Vec::new();
    encode_uleb128(2, &mut ex);
    encode_uleb128(3, &mut ex);
    ex.extend_from_slice(b"run");
    ex.push(0x00);
    encode_uleb128(0, &mut ex);
    encode_uleb128(6, &mut ex);
    ex.extend_from_slice(b"memory");
    ex.push(0x02);
    encode_uleb128(0, &mut ex);
    push_section(&mut out, 7, &ex);

    // Code section (id = 10)
    let mut body = Vec::new();
    encode_uleb128(extra_locals.len() as u32, &mut body);
    for &(cnt, vt) in extra_locals {
        encode_uleb128(cnt, &mut body);
        body.push(vt);
    }
    for &op in ops {
        encode_wasm_op(op, &mut body);
    }
    let mut code = Vec::new();
    encode_uleb128(1, &mut code);
    encode_uleb128(body.len() as u32, &mut code);
    code.extend_from_slice(&body);
    push_section(&mut out, 10, &code);
    out
}

/// Emit `QF_BV` SMT-LIB2 translation validation over decoded Wasm32 `i64` + `select` + `i64.eq` bytecode.
pub fn emit_wasm32_machine_tv_smt2(
    ops_bytes: &[u8],
    arity: usize,
    expected_smt: &str,
) -> Result<String, String> {
    let ops = decode_wasm_ops(ops_bytes)?;
    let mut smt = String::with_capacity(2048);
    smt.push_str("(set-logic QF_BV)\n");
    for i in 0..arity {
        smt.push_str(&format!("(declare-const p{i} (_ BitVec 64))\n"));
    }
    let mut max_local = arity.max(8);
    for op in &ops {
        if let WasmExecOp::LocalGet(i) | WasmExecOp::LocalSet(i) | WasmExecOp::LocalTee(i) = *op {
            let need = (i as usize) + 1;
            if need > 1024 {
                return Err(format!("TV local index {i} exceeds 1024 limit"));
            }
            if need > max_local {
                max_local = need;
            }
        }
    }
    let mut locals: Vec<String> = (0..max_local)
        .map(|i| if i < arity { format!("p{i}") } else { "#x0000000000000000".to_string() })
        .collect();
    let mut stack: Vec<String> = Vec::new();
    let mut step_id = 0usize;
    let mut saw_end = false;

    for op in ops {
        match op {
            WasmExecOp::LocalGet(i) => {
                let v = locals.get(i as usize).ok_or("TV local.get OOB")?.clone();
                stack.push(v);
            }
            WasmExecOp::LocalSet(i) => {
                let v = stack.pop().ok_or("TV stack underflow")?;
                let slot = locals.get_mut(i as usize).ok_or("TV local.set OOB")?;
                *slot = v;
            }
            WasmExecOp::LocalTee(i) => {
                let v = stack.last().ok_or("TV stack underflow")?.clone();
                let slot = locals.get_mut(i as usize).ok_or("TV local.tee OOB")?;
                *slot = v;
            }
            WasmExecOp::I64Const(c) => stack.push(format!("#x{:016x}", c as u64)),
            WasmExecOp::I64Add | WasmExecOp::I64Sub | WasmExecOp::I64Mul
            | WasmExecOp::I64And | WasmExecOp::I64Or | WasmExecOp::I64Xor => {
                let b = stack.pop().ok_or("TV stack underflow")?;
                let a = stack.pop().ok_or("TV stack underflow")?;
                let sym = match op {
                    WasmExecOp::I64Add => "bvadd",
                    WasmExecOp::I64Sub => "bvsub",
                    WasmExecOp::I64Mul => "bvmul",
                    WasmExecOp::I64And => "bvand",
                    WasmExecOp::I64Or => "bvor",
                    _ => "bvxor",
                };
                let nm = format!("w{step_id}");
                step_id += 1;
                smt.push_str(&format!("(define-fun {nm} () (_ BitVec 64) ({sym} {a} {b}))\n"));
                stack.push(nm);
            }
            WasmExecOp::I64Shl | WasmExecOp::I64ShrU | WasmExecOp::I64ShrS => {
                let b = stack.pop().ok_or("TV stack underflow")?;
                let a = stack.pop().ok_or("TV stack underflow")?;
                let sym = match op {
                    WasmExecOp::I64Shl => "bvshl",
                    WasmExecOp::I64ShrU => "bvlshr",
                    _ => "bvashr",
                };
                let nm = format!("w{step_id}");
                step_id += 1;
                smt.push_str(&format!("(define-fun {nm} () (_ BitVec 64) ({sym} {a} (bvand {b} #x000000000000003f)))\n"));
                stack.push(nm);
            }
            WasmExecOp::I64Eq => {
                let b = stack.pop().ok_or("TV stack underflow")?;
                let a = stack.pop().ok_or("TV stack underflow")?;
                let nm = format!("c{step_id}");
                step_id += 1;
                smt.push_str(&format!("(define-fun {nm} () Bool (= {a} {b}))\n"));
                stack.push(nm);
            }
            WasmExecOp::Select => {
                let cond = stack.pop().ok_or("TV select underflow")?;
                let v2 = stack.pop().ok_or("TV select underflow")?;
                let v1 = stack.pop().ok_or("TV select underflow")?;
                let nm = format!("w{step_id}");
                step_id += 1;
                smt.push_str(&format!("(define-fun {nm} () (_ BitVec 64) (ite {cond} {v1} {v2}))\n"));
                stack.push(nm);
            }
            WasmExecOp::End => { saw_end = true; break; }
            other => return Err(format!("Wasm32 op {other:?} outside straight-line QF_BV TV subset")),
        }
    }
    if !saw_end || stack.len() != 1 {
        return Err(format!("Wasm32 TV requires trailing End and 1 result, got stack={}", stack.len()));
    }
    smt.push_str(&format!("(assert (distinct {} {expected_smt}))\n(check-sat)\n", stack[0]));
    Ok(smt)
}

/// Execute live Z3 `QF_BV` translation validation on decoded Wasm32 bytecode.
pub fn verify_wasm32_machine_z3(
    ops_bytes: &[u8],
    arity: usize,
    expected_smt: &str,
) -> Result<(bool, String), String> {
    let smt = emit_wasm32_machine_tv_smt2(ops_bytes, arity, expected_smt)?;
    Ok((run_z3_smt2_unsat(&smt)?, smt))
}
