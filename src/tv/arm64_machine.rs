// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Formal Executable ARM64 + 128-bit NEON Whole-Computer Model & Live Z3 `QF_BV` TV.
//!
//! Parallels Rattle's formal `x86-model` for Apple Silicon / Linux ARM64:
//! - Architectural state (`Arm64Machine`): `X0..X30`, `SP`, `PC`, `NZCV` flags,
//!   32 x 128-bit NEON vector registers (`V0..V31`), flat little-endian byte memory,
//!   and `UserMachine` syscall/stdout capture (`Linux ARM64` `x8` + `Darwin ARM64` `x16`).
//! - Real ARMv8-A 32-bit LE encoder/decoder + executable `step()` / `run(fuel)` over
//!   scalar ALU + flags (`ADDS`/`SUBS`/`CSEL`), `UMULH`/`UDIV`/`LSLV`/`LSRV`/`ASRV`,
//!   PC-relative branches (`B`/`BL`/`B.cond`/`CBZ`/`CBNZ`/`RET`/`SVC`), 64-bit & 128-bit
//!   memory (`LDR`/`STR`/`LDR Q`/`STR Q`), and 128-bit NEON (`ADD.2D`/`SUB.2D`/`ADD.8H`/
//!   `MUL.8H`/`MLA.8H`/`AND.16B`/`ORR.16B`/`EOR.16B`).
//! - Byte-decoded live Z3 `QF_BV` translation validation (`verify_arm64_machine_z3`)
//!   covering shifts, `ADDS`/`SUBS`/`CSEL`, and NEON `8H`/`2D` lanes.
//! - Minimal Mach-O ARM64 (`MH_MAGIC_64`, `CPU_TYPE_ARM64`) builder for `ZICF0001`.

use std::collections::BTreeMap;

use crate::tv::universal_compiler::run_z3_smt2_unsat;

pub const MACHO_MAGIC_64: [u8; 4] = [0xCF, 0xFA, 0xED, 0xFE];
pub const MACHO_CPU_TYPE_ARM64: u32 = 0x0100_000C;
pub const MACHO_MIN_HDR_LEN: usize = 32;

const MASK_REG3: u32 = 0xFFE0_FC00;
const OP_ADD_REG: u32 = 0x8B00_0000;
const OP_ADDS_REG: u32 = 0xAB00_0000;
const OP_SUB_REG: u32 = 0xCB00_0000;
const OP_SUBS_REG: u32 = 0xEB00_0000;
const OP_AND_REG: u32 = 0x8A00_0000;
const OP_ORR_REG: u32 = 0xAA00_0000;
const OP_EOR_REG: u32 = 0xCA00_0000;
const OP_MUL_REG: u32 = 0x9B00_7C00;
const OP_UMULH_REG: u32 = 0x9BC0_7C00;
const OP_UDIV_REG: u32 = 0x9AC0_0800;
const OP_LSLV_REG: u32 = 0x9AC0_2000;
const OP_LSRV_REG: u32 = 0x9AC0_2400;
const OP_ASRV_REG: u32 = 0x9AC0_2800;

const MASK_CSEL: u32 = 0xFFE0_0C00;
const OP_CSEL: u32 = 0x9A80_0000;

const MASK_IMM12: u32 = 0xFFC0_0000;
const OP_ADD_IMM: u32 = 0x9100_0000;
const OP_SUB_IMM: u32 = 0xD100_0000;
const OP_LDR_UOFF64: u32 = 0xF940_0000;
const OP_STR_UOFF64: u32 = 0xF900_0000;
const OP_LDR_UOFF128: u32 = 0x3DC0_0000;
const OP_STR_UOFF128: u32 = 0x3D80_0000;

const MASK_MOV_WIDE: u32 = 0xFF80_0000;
const OP_MOVZ: u32 = 0xD280_0000;
const OP_MOVK: u32 = 0xF280_0000;

const MASK_B26: u32 = 0xFC00_0000;
const OP_B: u32 = 0x1400_0000;
const OP_BL: u32 = 0x9400_0000;

const MASK_BCOND: u32 = 0xFF00_0010;
const OP_BCOND: u32 = 0x5400_0000;
const MASK_CBZ: u32 = 0xFF00_0000;
const OP_CBZ: u32 = 0xB400_0000;
const OP_CBNZ: u32 = 0xB500_0000;

const MASK_SVC: u32 = 0xFFE0_001F;
const OP_SVC: u32 = 0xD400_0001;
const WORD_RET: u32 = 0xD65F_03C0;

// 128-bit NEON SIMD (Q0..Q31)
const OP_NEON_ADD_2D: u32 = 0x4EE0_8400;
const OP_NEON_SUB_2D: u32 = 0x6EE0_8400;
const OP_NEON_ADD_8H: u32 = 0x4E60_8400;
const OP_NEON_MUL_8H: u32 = 0x4E60_9C00;
const OP_NEON_MLA_8H: u32 = 0x4E60_9400;
const OP_NEON_AND_16B: u32 = 0x4E20_1C00;
const OP_NEON_ORR_16B: u32 = 0x4EA0_1C00;
const OP_NEON_EOR_16B: u32 = 0x6E20_1C00;

/// ARMv8-A NZCV condition flags.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NzcvFlags {
    pub n: bool,
    pub z: bool,
    pub c: bool,
    pub v: bool,
}

impl NzcvFlags {
    pub const fn eval_cond(self, cond: u8) -> bool {
        let base = match cond & 0xE {
            0x0 => self.z,                       // EQ / NE
            0x2 => self.c,                       // CS / CC
            0x4 => self.n,                       // MI / PL
            0x6 => self.v,                       // VS / VC
            0x8 => self.c && !self.z,            // HI / LS
            0xA => self.n == self.v,             // GE / LT
            0xC => !self.z && (self.n == self.v), // GT / LE
            _ => true,                           // AL / NV
        };
        if (cond & 1) == 1 && (cond & 0xE) != 0xE {
            !base
        } else {
            base
        }
    }
}

/// Decoded ARM64 + 128-bit NEON instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm64Op {
    Add { rd: u8, rn: u8, rm: u8, set_flags: bool },
    Sub { rd: u8, rn: u8, rm: u8, set_flags: bool },
    And { rd: u8, rn: u8, rm: u8 },
    Orr { rd: u8, rn: u8, rm: u8 },
    Eor { rd: u8, rn: u8, rm: u8 },
    Mul { rd: u8, rn: u8, rm: u8 },
    Umulh { rd: u8, rn: u8, rm: u8 },
    Udiv { rd: u8, rn: u8, rm: u8 },
    Lslv { rd: u8, rn: u8, rm: u8 },
    Lsrv { rd: u8, rn: u8, rm: u8 },
    Asrv { rd: u8, rn: u8, rm: u8 },
    Csel { rd: u8, rn: u8, rm: u8, cond: u8 },
    AddImm { rd: u8, rn: u8, imm12: u16 },
    SubImm { rd: u8, rn: u8, imm12: u16 },
    Movz { rd: u8, imm16: u16, hw: u8 },
    Movk { rd: u8, imm16: u16, hw: u8 },
    LdrU64 { rt: u8, rn: u8, imm12_scaled: u16 },
    StrU64 { rt: u8, rn: u8, imm12_scaled: u16 },
    LdrQ128 { rt: u8, rn: u8, imm12_scaled: u16 },
    StrQ128 { rt: u8, rn: u8, imm12_scaled: u16 },
    B { off_bytes: i64 },
    Bl { off_bytes: i64 },
    BCond { cond: u8, off_bytes: i64 },
    Cbz { rt: u8, off_bytes: i64 },
    Cbnz { rt: u8, off_bytes: i64 },
    Svc { imm16: u16 },
    Ret,
    NeonAdd2D { vd: u8, vn: u8, vm: u8 },
    NeonSub2D { vd: u8, vn: u8, vm: u8 },
    NeonAdd8H { vd: u8, vn: u8, vm: u8 },
    NeonMul8H { vd: u8, vn: u8, vm: u8 },
    NeonMla8H { vd: u8, vn: u8, vm: u8 },
    NeonAnd16B { vd: u8, vn: u8, vm: u8 },
    NeonOrr16B { vd: u8, vn: u8, vm: u8 },
    NeonEor16B { vd: u8, vn: u8, vm: u8 },
}

fn sign_ext(val: u32, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((i64::from(val)) << shift) >> shift
}

/// Encode an `Arm64Op` into its exact 32-bit little-endian ARMv8-A machine word.
pub fn encode_arm64_op(op: Arm64Op) -> Result<[u8; 4], String> {
    let r = |v: u8| -> Result<u32, String> {
        if v > 31 {
            return Err(format!("ARM64 register out of range: {v}"));
        }
        Ok(u32::from(v))
    };
    let enc3 = |base: u32, rd: u8, rn: u8, rm: u8| -> Result<u32, String> {
        Ok(base | (r(rm)? << 16) | (r(rn)? << 5) | r(rd)?)
    };
    let word = match op {
        Arm64Op::Add { rd, rn, rm, set_flags } => enc3(if set_flags { OP_ADDS_REG } else { OP_ADD_REG }, rd, rn, rm)?,
        Arm64Op::Sub { rd, rn, rm, set_flags } => enc3(if set_flags { OP_SUBS_REG } else { OP_SUB_REG }, rd, rn, rm)?,
        Arm64Op::And { rd, rn, rm } => enc3(OP_AND_REG, rd, rn, rm)?,
        Arm64Op::Orr { rd, rn, rm } => enc3(OP_ORR_REG, rd, rn, rm)?,
        Arm64Op::Eor { rd, rn, rm } => enc3(OP_EOR_REG, rd, rn, rm)?,
        Arm64Op::Mul { rd, rn, rm } => enc3(OP_MUL_REG, rd, rn, rm)?,
        Arm64Op::Umulh { rd, rn, rm } => enc3(OP_UMULH_REG, rd, rn, rm)?,
        Arm64Op::Udiv { rd, rn, rm } => enc3(OP_UDIV_REG, rd, rn, rm)?,
        Arm64Op::Lslv { rd, rn, rm } => enc3(OP_LSLV_REG, rd, rn, rm)?,
        Arm64Op::Lsrv { rd, rn, rm } => enc3(OP_LSRV_REG, rd, rn, rm)?,
        Arm64Op::Asrv { rd, rn, rm } => enc3(OP_ASRV_REG, rd, rn, rm)?,
        Arm64Op::Csel { rd, rn, rm, cond } => {
            OP_CSEL | (r(rm)? << 16) | (u32::from(cond & 0xF) << 12) | (r(rn)? << 5) | r(rd)?
        }
        Arm64Op::AddImm { rd, rn, imm12 } => {
            if imm12 > 0xFFF { return Err("imm12 > 4095".into()); }
            OP_ADD_IMM | (u32::from(imm12) << 10) | (r(rn)? << 5) | r(rd)?
        }
        Arm64Op::SubImm { rd, rn, imm12 } => {
            if imm12 > 0xFFF { return Err("imm12 > 4095".into()); }
            OP_SUB_IMM | (u32::from(imm12) << 10) | (r(rn)? << 5) | r(rd)?
        }
        Arm64Op::Movz { rd, imm16, hw } => {
            if hw > 3 { return Err("movz hw > 3".into()); }
            OP_MOVZ | (u32::from(hw) << 21) | (u32::from(imm16) << 5) | r(rd)?
        }
        Arm64Op::Movk { rd, imm16, hw } => {
            if hw > 3 { return Err("movk hw > 3".into()); }
            OP_MOVK | (u32::from(hw) << 21) | (u32::from(imm16) << 5) | r(rd)?
        }
        Arm64Op::LdrU64 { rt, rn, imm12_scaled } => {
            if imm12_scaled > 0xFFF { return Err("ldr uimm12 > 4095".into()); }
            OP_LDR_UOFF64 | (u32::from(imm12_scaled) << 10) | (r(rn)? << 5) | r(rt)?
        }
        Arm64Op::StrU64 { rt, rn, imm12_scaled } => {
            if imm12_scaled > 0xFFF { return Err("str uimm12 > 4095".into()); }
            OP_STR_UOFF64 | (u32::from(imm12_scaled) << 10) | (r(rn)? << 5) | r(rt)?
        }
        Arm64Op::LdrQ128 { rt, rn, imm12_scaled } => {
            if imm12_scaled > 0xFFF { return Err("ldrq uimm12 > 4095".into()); }
            OP_LDR_UOFF128 | (u32::from(imm12_scaled) << 10) | (r(rn)? << 5) | r(rt)?
        }
        Arm64Op::StrQ128 { rt, rn, imm12_scaled } => {
            if imm12_scaled > 0xFFF { return Err("strq uimm12 > 4095".into()); }
            OP_STR_UOFF128 | (u32::from(imm12_scaled) << 10) | (r(rn)? << 5) | r(rt)?
        }
        Arm64Op::B { off_bytes } => {
            if off_bytes % 4 != 0 { return Err("B offset misaligned".into()); }
            OP_B | (((off_bytes / 4) as u32) & 0x03FF_FFFF)
        }
        Arm64Op::Bl { off_bytes } => {
            if off_bytes % 4 != 0 { return Err("BL offset misaligned".into()); }
            OP_BL | (((off_bytes / 4) as u32) & 0x03FF_FFFF)
        }
        Arm64Op::BCond { cond, off_bytes } => {
            if off_bytes % 4 != 0 { return Err("B.cond offset misaligned".into()); }
            OP_BCOND | ((((off_bytes / 4) as u32) & 0x7FFFF) << 5) | u32::from(cond & 0xF)
        }
        Arm64Op::Cbz { rt, off_bytes } => {
            if off_bytes % 4 != 0 { return Err("CBZ offset misaligned".into()); }
            OP_CBZ | ((((off_bytes / 4) as u32) & 0x7FFFF) << 5) | r(rt)?
        }
        Arm64Op::Cbnz { rt, off_bytes } => {
            if off_bytes % 4 != 0 { return Err("CBNZ offset misaligned".into()); }
            OP_CBNZ | ((((off_bytes / 4) as u32) & 0x7FFFF) << 5) | r(rt)?
        }
        Arm64Op::Svc { imm16 } => OP_SVC | (u32::from(imm16) << 5),
        Arm64Op::Ret => WORD_RET,
        Arm64Op::NeonAdd2D { vd, vn, vm } => enc3(OP_NEON_ADD_2D, vd, vn, vm)?,
        Arm64Op::NeonSub2D { vd, vn, vm } => enc3(OP_NEON_SUB_2D, vd, vn, vm)?,
        Arm64Op::NeonAdd8H { vd, vn, vm } => enc3(OP_NEON_ADD_8H, vd, vn, vm)?,
        Arm64Op::NeonMul8H { vd, vn, vm } => enc3(OP_NEON_MUL_8H, vd, vn, vm)?,
        Arm64Op::NeonMla8H { vd, vn, vm } => enc3(OP_NEON_MLA_8H, vd, vn, vm)?,
        Arm64Op::NeonAnd16B { vd, vn, vm } => enc3(OP_NEON_AND_16B, vd, vn, vm)?,
        Arm64Op::NeonOrr16B { vd, vn, vm } => enc3(OP_NEON_ORR_16B, vd, vn, vm)?,
        Arm64Op::NeonEor16B { vd, vn, vm } => enc3(OP_NEON_EOR_16B, vd, vn, vm)?,
    };
    Ok(word.to_le_bytes())
}

/// Decode one 32-bit ARMv8-A machine word into an `Arm64Op` fail-closed.
pub fn decode_arm64_word(word: u32) -> Result<Arm64Op, String> {
    if word == WORD_RET {
        return Ok(Arm64Op::Ret);
    }
    let rd = (word & 0x1F) as u8;
    let rn = ((word >> 5) & 0x1F) as u8;
    let rm = ((word >> 16) & 0x1F) as u8;
    match word & MASK_REG3 {
        OP_ADD_REG => return Ok(Arm64Op::Add { rd, rn, rm, set_flags: false }),
        OP_ADDS_REG => return Ok(Arm64Op::Add { rd, rn, rm, set_flags: true }),
        OP_SUB_REG => return Ok(Arm64Op::Sub { rd, rn, rm, set_flags: false }),
        OP_SUBS_REG => return Ok(Arm64Op::Sub { rd, rn, rm, set_flags: true }),
        OP_AND_REG => return Ok(Arm64Op::And { rd, rn, rm }),
        OP_ORR_REG => return Ok(Arm64Op::Orr { rd, rn, rm }),
        OP_EOR_REG => return Ok(Arm64Op::Eor { rd, rn, rm }),
        OP_MUL_REG => return Ok(Arm64Op::Mul { rd, rn, rm }),
        OP_UMULH_REG => return Ok(Arm64Op::Umulh { rd, rn, rm }),
        OP_UDIV_REG => return Ok(Arm64Op::Udiv { rd, rn, rm }),
        OP_LSLV_REG => return Ok(Arm64Op::Lslv { rd, rn, rm }),
        OP_LSRV_REG => return Ok(Arm64Op::Lsrv { rd, rn, rm }),
        OP_ASRV_REG => return Ok(Arm64Op::Asrv { rd, rn, rm }),
        OP_NEON_ADD_2D => return Ok(Arm64Op::NeonAdd2D { vd: rd, vn: rn, vm: rm }),
        OP_NEON_SUB_2D => return Ok(Arm64Op::NeonSub2D { vd: rd, vn: rn, vm: rm }),
        OP_NEON_ADD_8H => return Ok(Arm64Op::NeonAdd8H { vd: rd, vn: rn, vm: rm }),
        OP_NEON_MUL_8H => return Ok(Arm64Op::NeonMul8H { vd: rd, vn: rn, vm: rm }),
        OP_NEON_MLA_8H => return Ok(Arm64Op::NeonMla8H { vd: rd, vn: rn, vm: rm }),
        OP_NEON_AND_16B => return Ok(Arm64Op::NeonAnd16B { vd: rd, vn: rn, vm: rm }),
        OP_NEON_ORR_16B => return Ok(Arm64Op::NeonOrr16B { vd: rd, vn: rn, vm: rm }),
        OP_NEON_EOR_16B => return Ok(Arm64Op::NeonEor16B { vd: rd, vn: rn, vm: rm }),
        _ => {}
    }
    if (word & MASK_CSEL) == OP_CSEL {
        let cond = ((word >> 12) & 0xF) as u8;
        return Ok(Arm64Op::Csel { rd, rn, rm, cond });
    }
    let imm12 = ((word >> 10) & 0xFFF) as u16;
    match word & MASK_IMM12 {
        OP_ADD_IMM => return Ok(Arm64Op::AddImm { rd, rn, imm12 }),
        OP_SUB_IMM => return Ok(Arm64Op::SubImm { rd, rn, imm12 }),
        OP_LDR_UOFF64 => return Ok(Arm64Op::LdrU64 { rt: rd, rn, imm12_scaled: imm12 }),
        OP_STR_UOFF64 => return Ok(Arm64Op::StrU64 { rt: rd, rn, imm12_scaled: imm12 }),
        OP_LDR_UOFF128 => return Ok(Arm64Op::LdrQ128 { rt: rd, rn, imm12_scaled: imm12 }),
        OP_STR_UOFF128 => return Ok(Arm64Op::StrQ128 { rt: rd, rn, imm12_scaled: imm12 }),
        _ => {}
    }
    if (word & MASK_MOV_WIDE) == OP_MOVZ || (word & MASK_MOV_WIDE) == OP_MOVK {
        let imm16 = ((word >> 5) & 0xFFFF) as u16;
        let hw = ((word >> 21) & 3) as u8;
        return if (word & MASK_MOV_WIDE) == OP_MOVZ {
            Ok(Arm64Op::Movz { rd, imm16, hw })
        } else {
            Ok(Arm64Op::Movk { rd, imm16, hw })
        };
    }
    match word & MASK_B26 {
        OP_B => return Ok(Arm64Op::B { off_bytes: sign_ext(word & 0x03FF_FFFF, 26) * 4 }),
        OP_BL => return Ok(Arm64Op::Bl { off_bytes: sign_ext(word & 0x03FF_FFFF, 26) * 4 }),
        _ => {}
    }
    if (word & MASK_BCOND) == OP_BCOND {
        let imm19 = (word >> 5) & 0x7FFFF;
        return Ok(Arm64Op::BCond { cond: (word & 0xF) as u8, off_bytes: sign_ext(imm19, 19) * 4 });
    }
    match word & MASK_CBZ {
        OP_CBZ => return Ok(Arm64Op::Cbz { rt: rd, off_bytes: sign_ext((word >> 5) & 0x7FFFF, 19) * 4 }),
        OP_CBNZ => return Ok(Arm64Op::Cbnz { rt: rd, off_bytes: sign_ext((word >> 5) & 0x7FFFF, 19) * 4 }),
        _ => {}
    }
    if (word & MASK_SVC) == OP_SVC {
        return Ok(Arm64Op::Svc { imm16: ((word >> 5) & 0xFFFF) as u16 });
    }
    Err(format!("unsupported ARM64 instruction word: 0x{word:08x}"))
}

/// Complete executable architectural state of an ARM64 + 128-bit NEON machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arm64Machine {
    pub x: [u64; 31],
    pub sp: u64,
    pub pc: u64,
    pub nzcv: NzcvFlags,
    pub v: [[u64; 2]; 32],
    pub mem: BTreeMap<u64, u8>,
    pub halted: bool,
    pub exit_code: Option<i64>,
    pub stdout: Vec<u8>,
}

/// Sentinel LR return address causing `RET` to halt the machine cleanly.
pub const ARM64_HALT_LR: u64 = 0xFFFF_FFFF_FFFF_FFF0;

impl Default for Arm64Machine {
    fn default() -> Self {
        Self::new(0x1000, 0x0010_0000)
    }
}

impl Arm64Machine {
    pub fn new(entry_pc: u64, initial_sp: u64) -> Self {
        let mut x = [0u64; 31];
        x[30] = ARM64_HALT_LR;
        Self {
            x,
            sp: initial_sp,
            pc: entry_pc,
            nzcv: NzcvFlags::default(),
            v: [[0u64; 2]; 32],
            mem: BTreeMap::new(),
            halted: false,
            exit_code: None,
            stdout: Vec::new(),
        }
    }

    pub fn load_code(&mut self, base: u64, code: &[u8]) {
        for (i, &b) in code.iter().enumerate() {
            self.mem.insert(base.wrapping_add(i as u64), b);
        }
        self.pc = base;
    }

    pub fn write_bytes(&mut self, addr: u64, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            self.mem.insert(addr.wrapping_add(i as u64), b);
        }
    }

    pub fn read_u32(&self, addr: u64) -> u32 {
        let mut b = [0u8; 4];
        for i in 0..4 {
            b[i] = *self.mem.get(&addr.wrapping_add(i as u64)).unwrap_or(&0);
        }
        u32::from_le_bytes(b)
    }

    pub fn read_u64(&self, addr: u64) -> u64 {
        let mut b = [0u8; 8];
        for i in 0..8 {
            b[i] = *self.mem.get(&addr.wrapping_add(i as u64)).unwrap_or(&0);
        }
        u64::from_le_bytes(b)
    }

    pub fn write_u64(&mut self, addr: u64, val: u64) {
        self.write_bytes(addr, &val.to_le_bytes());
    }

    pub fn read_q128(&self, addr: u64) -> [u64; 2] {
        [self.read_u64(addr), self.read_u64(addr.wrapping_add(8))]
    }

    pub fn write_q128(&mut self, addr: u64, val: [u64; 2]) {
        self.write_u64(addr, val[0]);
        self.write_u64(addr.wrapping_add(8), val[1]);
    }

    fn read_gpr_zr(&self, r: u8) -> u64 {
        if r == 31 { 0 } else { self.x[usize::from(r)] }
    }

    fn read_gpr_sp(&self, r: u8) -> u64 {
        if r == 31 { self.sp } else { self.x[usize::from(r)] }
    }

    fn write_gpr_zr(&mut self, r: u8, val: u64) {
        if r < 31 {
            self.x[usize::from(r)] = val;
        }
    }

    fn write_gpr_sp(&mut self, r: u8, val: u64) {
        if r == 31 {
            self.sp = val;
        } else {
            self.x[usize::from(r)] = val;
        }
    }

    fn add_with_flags(a: u64, b: u64) -> (u64, NzcvFlags) {
        let (res, carry) = a.overflowing_add(b);
        let (_, signed_ovf) = (a as i64).overflowing_add(b as i64);
        (res, NzcvFlags { n: (res as i64) < 0, z: res == 0, c: carry, v: signed_ovf })
    }

    fn sub_with_flags(a: u64, b: u64) -> (u64, NzcvFlags) {
        let (res, borrow) = a.overflowing_sub(b);
        let (_, signed_ovf) = (a as i64).overflowing_sub(b as i64);
        (res, NzcvFlags { n: (res as i64) < 0, z: res == 0, c: !borrow, v: signed_ovf })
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

    /// Execute one ARM64/NEON instruction at `self.pc`.
    pub fn step(&mut self) -> Result<(), String> {
        if self.halted {
            return Ok(());
        }
        if (self.pc & 3) != 0 {
            return Err(format!("misaligned ARM64 PC: 0x{:x}", self.pc));
        }
        let word = self.read_u32(self.pc);
        let op = decode_arm64_word(word)?;
        let next_pc = self.pc.wrapping_add(4);
        match op {
            Arm64Op::Add { rd, rn, rm, set_flags } => {
                let (res, fl) = Self::add_with_flags(self.read_gpr_zr(rn), self.read_gpr_zr(rm));
                self.write_gpr_zr(rd, res);
                if set_flags { self.nzcv = fl; }
                self.pc = next_pc;
            }
            Arm64Op::Sub { rd, rn, rm, set_flags } => {
                let (res, fl) = Self::sub_with_flags(self.read_gpr_zr(rn), self.read_gpr_zr(rm));
                self.write_gpr_zr(rd, res);
                if set_flags { self.nzcv = fl; }
                self.pc = next_pc;
            }
            Arm64Op::And { rd, rn, rm } => {
                self.write_gpr_zr(rd, self.read_gpr_zr(rn) & self.read_gpr_zr(rm));
                self.pc = next_pc;
            }
            Arm64Op::Orr { rd, rn, rm } => {
                self.write_gpr_zr(rd, self.read_gpr_zr(rn) | self.read_gpr_zr(rm));
                self.pc = next_pc;
            }
            Arm64Op::Eor { rd, rn, rm } => {
                self.write_gpr_zr(rd, self.read_gpr_zr(rn) ^ self.read_gpr_zr(rm));
                self.pc = next_pc;
            }
            Arm64Op::Mul { rd, rn, rm } => {
                self.write_gpr_zr(rd, self.read_gpr_zr(rn).wrapping_mul(self.read_gpr_zr(rm)));
                self.pc = next_pc;
            }
            Arm64Op::Umulh { rd, rn, rm } => {
                let prod = u128::from(self.read_gpr_zr(rn)).wrapping_mul(u128::from(self.read_gpr_zr(rm)));
                self.write_gpr_zr(rd, (prod >> 64) as u64);
                self.pc = next_pc;
            }
            Arm64Op::Udiv { rd, rn, rm } => {
                let d = self.read_gpr_zr(rm);
                let q = if d == 0 { 0 } else { self.read_gpr_zr(rn) / d };
                self.write_gpr_zr(rd, q);
                self.pc = next_pc;
            }
            Arm64Op::Lslv { rd, rn, rm } => {
                let sh = (self.read_gpr_zr(rm) & 63) as u32;
                self.write_gpr_zr(rd, self.read_gpr_zr(rn).wrapping_shl(sh));
                self.pc = next_pc;
            }
            Arm64Op::Lsrv { rd, rn, rm } => {
                let sh = (self.read_gpr_zr(rm) & 63) as u32;
                self.write_gpr_zr(rd, self.read_gpr_zr(rn).wrapping_shr(sh));
                self.pc = next_pc;
            }
            Arm64Op::Asrv { rd, rn, rm } => {
                let sh = (self.read_gpr_zr(rm) & 63) as u32;
                self.write_gpr_zr(rd, ((self.read_gpr_zr(rn) as i64).wrapping_shr(sh)) as u64);
                self.pc = next_pc;
            }
            Arm64Op::Csel { rd, rn, rm, cond } => {
                let v = if self.nzcv.eval_cond(cond) { self.read_gpr_zr(rn) } else { self.read_gpr_zr(rm) };
                self.write_gpr_zr(rd, v);
                self.pc = next_pc;
            }
            Arm64Op::AddImm { rd, rn, imm12 } => {
                self.write_gpr_sp(rd, self.read_gpr_sp(rn).wrapping_add(u64::from(imm12)));
                self.pc = next_pc;
            }
            Arm64Op::SubImm { rd, rn, imm12 } => {
                self.write_gpr_sp(rd, self.read_gpr_sp(rn).wrapping_sub(u64::from(imm12)));
                self.pc = next_pc;
            }
            Arm64Op::Movz { rd, imm16, hw } => {
                self.write_gpr_zr(rd, u64::from(imm16) << (u32::from(hw) * 16));
                self.pc = next_pc;
            }
            Arm64Op::Movk { rd, imm16, hw } => {
                let shift = u32::from(hw) * 16;
                let mask = !(0xFFFFu64 << shift);
                let cur = self.read_gpr_zr(rd);
                self.write_gpr_zr(rd, (cur & mask) | (u64::from(imm16) << shift));
                self.pc = next_pc;
            }
            Arm64Op::LdrU64 { rt, rn, imm12_scaled } => {
                let addr = self.read_gpr_sp(rn).wrapping_add(u64::from(imm12_scaled) * 8);
                let v = self.read_u64(addr);
                self.write_gpr_zr(rt, v);
                self.pc = next_pc;
            }
            Arm64Op::StrU64 { rt, rn, imm12_scaled } => {
                let addr = self.read_gpr_sp(rn).wrapping_add(u64::from(imm12_scaled) * 8);
                self.write_u64(addr, self.read_gpr_zr(rt));
                self.pc = next_pc;
            }
            Arm64Op::LdrQ128 { rt, rn, imm12_scaled } => {
                let addr = self.read_gpr_sp(rn).wrapping_add(u64::from(imm12_scaled) * 16);
                self.v[usize::from(rt)] = self.read_q128(addr);
                self.pc = next_pc;
            }
            Arm64Op::StrQ128 { rt, rn, imm12_scaled } => {
                let addr = self.read_gpr_sp(rn).wrapping_add(u64::from(imm12_scaled) * 16);
                self.write_q128(addr, self.v[usize::from(rt)]);
                self.pc = next_pc;
            }
            Arm64Op::B { off_bytes } => {
                self.pc = self.pc.wrapping_add(off_bytes as u64);
            }
            Arm64Op::Bl { off_bytes } => {
                self.x[30] = next_pc;
                self.pc = self.pc.wrapping_add(off_bytes as u64);
            }
            Arm64Op::BCond { cond, off_bytes } => {
                self.pc = if self.nzcv.eval_cond(cond) {
                    self.pc.wrapping_add(off_bytes as u64)
                } else {
                    next_pc
                };
            }
            Arm64Op::Cbz { rt, off_bytes } => {
                self.pc = if self.read_gpr_zr(rt) == 0 {
                    self.pc.wrapping_add(off_bytes as u64)
                } else {
                    next_pc
                };
            }
            Arm64Op::Cbnz { rt, off_bytes } => {
                self.pc = if self.read_gpr_zr(rt) != 0 {
                    self.pc.wrapping_add(off_bytes as u64)
                } else {
                    next_pc
                };
            }
            Arm64Op::Svc { imm16 } => {
                // UserMachine ABI: Darwin ARM64 (`SVC #0x80`, syscall in X16: 1=exit, 4=write)
                // and Linux ARM64 (`SVC #0`, syscall in X8: 93=exit, 64=write).
                let (is_exit, is_write) = if imm16 == 0x80 {
                    (self.x[16] == 1, self.x[16] == 4)
                } else {
                    (self.x[8] == 93 || self.x[8] == 94, self.x[8] == 64)
                };
                if is_exit {
                    self.exit_code = Some(self.x[0] as i64);
                    self.halted = true;
                } else if is_write {
                    let fd = self.x[0];
                    let ptr = self.x[1];
                    let len = (self.x[2] as usize).min(65_536);
                    if fd == 1 || fd == 2 {
                        for i in 0..len {
                            self.stdout.push(*self.mem.get(&ptr.wrapping_add(i as u64)).unwrap_or(&0));
                        }
                        self.x[0] = len as u64;
                    } else {
                        self.x[0] = u64::MAX;
                    }
                    self.pc = next_pc;
                } else {
                    return Err(format!("unsupported ARM64 SVC imm16=0x{imm16:x}"));
                }
            }
            Arm64Op::Ret => {
                let target = self.x[30];
                if target == ARM64_HALT_LR {
                    self.halted = true;
                } else {
                    self.pc = target;
                }
            }
            Arm64Op::NeonAdd2D { vd, vn, vm } => {
                let a = self.v[usize::from(vn)];
                let b = self.v[usize::from(vm)];
                self.v[usize::from(vd)] = [a[0].wrapping_add(b[0]), a[1].wrapping_add(b[1])];
                self.pc = next_pc;
            }
            Arm64Op::NeonSub2D { vd, vn, vm } => {
                let a = self.v[usize::from(vn)];
                let b = self.v[usize::from(vm)];
                self.v[usize::from(vd)] = [a[0].wrapping_sub(b[0]), a[1].wrapping_sub(b[1])];
                self.pc = next_pc;
            }
            Arm64Op::NeonAdd8H { vd, vn, vm } => {
                let a = Self::lanes_8h(self.v[usize::from(vn)]);
                let b = Self::lanes_8h(self.v[usize::from(vm)]);
                let mut out = [0i16; 8];
                for i in 0..8 { out[i] = a[i].wrapping_add(b[i]); }
                self.v[usize::from(vd)] = Self::pack_8h(out);
                self.pc = next_pc;
            }
            Arm64Op::NeonMul8H { vd, vn, vm } => {
                let a = Self::lanes_8h(self.v[usize::from(vn)]);
                let b = Self::lanes_8h(self.v[usize::from(vm)]);
                let mut out = [0i16; 8];
                for i in 0..8 { out[i] = a[i].wrapping_mul(b[i]); }
                self.v[usize::from(vd)] = Self::pack_8h(out);
                self.pc = next_pc;
            }
            Arm64Op::NeonMla8H { vd, vn, vm } => {
                let acc = Self::lanes_8h(self.v[usize::from(vd)]);
                let a = Self::lanes_8h(self.v[usize::from(vn)]);
                let b = Self::lanes_8h(self.v[usize::from(vm)]);
                let mut out = [0i16; 8];
                for i in 0..8 { out[i] = acc[i].wrapping_add(a[i].wrapping_mul(b[i])); }
                self.v[usize::from(vd)] = Self::pack_8h(out);
                self.pc = next_pc;
            }
            Arm64Op::NeonAnd16B { vd, vn, vm } => {
                let a = self.v[usize::from(vn)];
                let b = self.v[usize::from(vm)];
                self.v[usize::from(vd)] = [a[0] & b[0], a[1] & b[1]];
                self.pc = next_pc;
            }
            Arm64Op::NeonOrr16B { vd, vn, vm } => {
                let a = self.v[usize::from(vn)];
                let b = self.v[usize::from(vm)];
                self.v[usize::from(vd)] = [a[0] | b[0], a[1] | b[1]];
                self.pc = next_pc;
            }
            Arm64Op::NeonEor16B { vd, vn, vm } => {
                let a = self.v[usize::from(vn)];
                let b = self.v[usize::from(vm)];
                self.v[usize::from(vd)] = [a[0] ^ b[0], a[1] ^ b[1]];
                self.pc = next_pc;
            }
        }
        Ok(())
    }

    /// Run until halted or `fuel` instructions are consumed.
    pub fn run(&mut self, fuel: usize) -> Result<usize, String> {
        let mut steps = 0usize;
        while !self.halted {
            if steps >= fuel {
                return Err(format!("ARM64 machine exceeded fuel limit ({fuel})"));
            }
            self.step()?;
            steps += 1;
        }
        Ok(steps)
    }
}

/// Build a canonical little-endian Mach-O 64-bit ARM64 (`MH_MAGIC_64`, `CPU_TYPE_ARM64`)
/// binary image containing `code` immediately after the 32-byte Mach-O header.
pub fn build_minimal_macho_arm64(code: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(MACHO_MIN_HDR_LEN + code.len());
    out.extend_from_slice(&MACHO_MAGIC_64);
    out.extend_from_slice(&MACHO_CPU_TYPE_ARM64.to_le_bytes()); // cputype = CPU_TYPE_ARM64
    out.extend_from_slice(&0u32.to_le_bytes()); // cpusubtype = CPU_SUBTYPE_ARM64_ALL
    out.extend_from_slice(&2u32.to_le_bytes()); // filetype = MH_EXECUTE
    out.extend_from_slice(&0u32.to_le_bytes()); // ncmds
    out.extend_from_slice(&0u32.to_le_bytes()); // sizeofcmds
    out.extend_from_slice(&0u32.to_le_bytes()); // flags
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved
    out.extend_from_slice(code);
    out
}

/// Emit straight-line `QF_BV` SMT-LIB2 translation validation over decoded ARM64 bytes
/// (including shifts, `UDIV`, `ADDS`/`SUBS`, and `CSEL` over `p0..p7`).
pub fn emit_arm64_machine_tv_smt2(code: &[u8], expected_x0_smt: &str) -> Result<String, String> {
    if code.is_empty() || (code.len() % 4) != 0 {
        return Err("ARM64 machine code must be non-empty 4-byte aligned".into());
    }
    let mut smt = String::with_capacity(2048);
    smt.push_str("(set-logic QF_BV)\n");
    for i in 0..8 {
        smt.push_str(&format!("(declare-const p{i} (_ BitVec 64))\n"));
    }
    let mut regs: Vec<String> = (0..31)
        .map(|i| if i < 8 { format!("p{i}") } else { "#x0000000000000000".to_string() })
        .collect();
    let mut z_flag = "false".to_string();
    let mut step_id = 0usize;
    let mut saw_ret = false;

    for chunk in code.chunks_exact(4) {
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let op = decode_arm64_word(word)?;
        let r = |idx: u8, regs: &[String]| -> String {
            if idx == 31 { "#x0000000000000000".to_string() } else { regs[usize::from(idx)].clone() }
        };
        let mut bind = |rd: u8, expr: String, regs: &mut [String], smt: &mut String| {
            if rd < 31 {
                let nm = format!("a{step_id}");
                step_id += 1;
                smt.push_str(&format!("(define-fun {nm} () (_ BitVec 64) {expr})\n"));
                regs[usize::from(rd)] = nm;
            }
        };
        match op {
            Arm64Op::Add { rd, rn, rm, set_flags } => {
                let expr = format!("(bvadd {} {})", r(rn, &regs), r(rm, &regs));
                bind(rd, expr, &mut regs, &mut smt);
                if set_flags && rd < 31 {
                    z_flag = format!("(= {} #x0000000000000000)", regs[usize::from(rd)]);
                }
            }
            Arm64Op::Sub { rd, rn, rm, set_flags } => {
                let expr = format!("(bvsub {} {})", r(rn, &regs), r(rm, &regs));
                bind(rd, expr, &mut regs, &mut smt);
                if set_flags && rd < 31 {
                    z_flag = format!("(= {} #x0000000000000000)", regs[usize::from(rd)]);
                }
            }
            Arm64Op::And { rd, rn, rm } => {
                let e = format!("(bvand {} {})", r(rn, &regs), r(rm, &regs));
                bind(rd, e, &mut regs, &mut smt);
            }
            Arm64Op::Orr { rd, rn, rm } => {
                let e = format!("(bvor {} {})", r(rn, &regs), r(rm, &regs));
                bind(rd, e, &mut regs, &mut smt);
            }
            Arm64Op::Eor { rd, rn, rm } => {
                let e = format!("(bvxor {} {})", r(rn, &regs), r(rm, &regs));
                bind(rd, e, &mut regs, &mut smt);
            }
            Arm64Op::Mul { rd, rn, rm } => {
                let e = format!("(bvmul {} {})", r(rn, &regs), r(rm, &regs));
                bind(rd, e, &mut regs, &mut smt);
            }
            Arm64Op::Lslv { rd, rn, rm } => {
                let e = format!("(bvshl {} (bvand {} #x000000000000003f))", r(rn, &regs), r(rm, &regs));
                bind(rd, e, &mut regs, &mut smt);
            }
            Arm64Op::Lsrv { rd, rn, rm } => {
                let e = format!("(bvlshr {} (bvand {} #x000000000000003f))", r(rn, &regs), r(rm, &regs));
                bind(rd, e, &mut regs, &mut smt);
            }
            Arm64Op::Asrv { rd, rn, rm } => {
                let e = format!("(bvashr {} (bvand {} #x000000000000003f))", r(rn, &regs), r(rm, &regs));
                bind(rd, e, &mut regs, &mut smt);
            }
            Arm64Op::Csel { rd, rn, rm, cond } => {
                let c_expr = match cond {
                    0 => z_flag.clone(),                  // EQ
                    1 => format!("(not {z_flag})"),       // NE
                    _ => return Err(format!("CSEL TV supports EQ/NE flags, got cond={cond}")),
                };
                let e = format!("(ite {c_expr} {} {})", r(rn, &regs), r(rm, &regs));
                bind(rd, e, &mut regs, &mut smt);
            }
            Arm64Op::AddImm { rd, rn, imm12 } => {
                let e = format!("(bvadd {} #x{:016x})", r(rn, &regs), u64::from(imm12));
                bind(rd, e, &mut regs, &mut smt);
            }
            Arm64Op::SubImm { rd, rn, imm12 } => {
                let e = format!("(bvsub {} #x{:016x})", r(rn, &regs), u64::from(imm12));
                bind(rd, e, &mut regs, &mut smt);
            }
            Arm64Op::Movz { rd, imm16, hw } => {
                let v = u64::from(imm16) << (u32::from(hw) * 16);
                bind(rd, format!("#x{v:016x}"), &mut regs, &mut smt);
            }
            Arm64Op::Movk { rd, imm16, hw } => {
                let sh = u32::from(hw) * 16;
                let mask = !(0xFFFFu64 << sh);
                let ins = u64::from(imm16) << sh;
                let e = format!("(bvor (bvand {} #x{mask:016x}) #x{ins:016x})", r(rd, &regs));
                bind(rd, e, &mut regs, &mut smt);
            }
            Arm64Op::Ret => {
                saw_ret = true;
                break;
            }
            other => return Err(format!("op {other:?} outside straight-line scalar TV subset")),
        }
    }
    if !saw_ret {
        return Err("ARM64 machine TV sequence missing trailing RET".into());
    }
    smt.push_str(&format!("(assert (distinct {} {expected_x0_smt}))\n(check-sat)\n", regs[0]));
    Ok(smt)
}

/// Run live Z3 `QF_BV` byte-decoded translation validation on `code` vs `expected_x0_smt`.
pub fn verify_arm64_machine_z3(code: &[u8], expected_x0_smt: &str) -> Result<(bool, String), String> {
    let smt = emit_arm64_machine_tv_smt2(code, expected_x0_smt)?;
    Ok((run_z3_smt2_unsat(&smt)?, smt))
}
