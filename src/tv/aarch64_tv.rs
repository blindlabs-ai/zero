// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! AArch64 32-bit LE instruction decoder, machine-word emitters, and live
//! Z3 `QF_BV` byte-decoded translation validation (`IsCompiledFrom` Lane 1).

use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Command, Stdio};

use crate::tv::smt2::resolve_z3_executable;

const MASK_REG3: u32 = 0xFFE0_FC00;
const OP_ADD_REG: u32 = 0x8B00_0000;
const OP_SUB_REG: u32 = 0xCB00_0000;
const OP_AND_REG: u32 = 0x8A00_0000;
const OP_ORR_REG: u32 = 0xAA00_0000;
const OP_EOR_REG: u32 = 0xCA00_0000;
const OP_MUL_REG: u32 = 0x9B00_7C00;

const MASK_ADD_SUB_IMM: u32 = 0xFFC0_0000;
const OP_ADD_IMM: u32 = 0x9100_0000;
const OP_SUB_IMM: u32 = 0xD100_0000;
const MASK_SP_IMM: u32 = 0xFFC0_03FF;
const OP_ADD_SP_IMM: u32 = 0x9100_03FF;
const OP_SUB_SP_IMM: u32 = 0xD100_03FF;

const MASK_MOV_WIDE: u32 = 0xFF80_0000;
const OP_MOVZ: u32 = 0xD280_0000;
const OP_MOVK: u32 = 0xF280_0000;

const MASK_SP_PAIR: u32 = 0xFFC0_03E0;
const OP_STP_SP_OFF: u32 = 0xA900_03E0;
const OP_LDP_SP_OFF: u32 = 0xA940_03E0;
const OP_STP_SP_PRE: u32 = 0xA980_03E0;
const OP_LDP_SP_POST: u32 = 0xA8C0_03E0;

const WORD_RET: u32 = 0xD65F_03C0;

const REG_XZR: u8 = 31;
const NUM_GPRS: usize = 31;
const NUM_ABI_PARAMS: usize = 8;

/// Decoded 64-bit AArch64 instruction subset matching `CompiledAarch64` emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Aarch64Insn {
    AddReg { rd: u8, rn: u8, rm: u8 },
    SubReg { rd: u8, rn: u8, rm: u8 },
    AndReg { rd: u8, rn: u8, rm: u8 },
    OrrReg { rd: u8, rn: u8, rm: u8 },
    EorReg { rd: u8, rn: u8, rm: u8 },
    MulReg { rd: u8, rn: u8, rm: u8 },
    AddImm { rd: u8, rn: u8, imm12: u16 },
    AddSpImm { imm12: u16 },
    SubSpImm { imm12: u16 },
    Movz { rd: u8, imm16: u16, hw: u8 },
    Movk { rd: u8, imm16: u16, hw: u8 },
    StpSpOff { rt1: u8, rt2: u8, off_bytes: i64 },
    LdpSpOff { rt1: u8, rt2: u8, off_bytes: i64 },
    StpSpPre { rt1: u8, rt2: u8, off_bytes: i64 },
    LdpSpPost { rt1: u8, rt2: u8, off_bytes: i64 },
    Ret,
}

/// Receipt produced by running live Z3 on SMT-LIB2 generated from AArch64 bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Aarch64TvReceipt {
    pub verdict: String,
    pub insn_count: usize,
    pub smt2_bytes: usize,
    pub z3_bin: String,
    pub raw_output: String,
}

fn check_reg(reg: u8) -> u32 {
    assert!(reg <= REG_XZR, "AArch64 register index out of range: {reg}");
    u32::from(reg)
}

fn encode_reg3(base: u32, rd: u8, rn: u8, rm: u8) -> [u8; 4] {
    let word = base | (check_reg(rm) << 16) | (check_reg(rn) << 5) | check_reg(rd);
    word.to_le_bytes()
}

fn encode_imm7_bytes(off_bytes: i16) -> u32 {
    assert!(
        off_bytes % 8 == 0,
        "AArch64 STP/LDP offset must be 8-byte aligned: {off_bytes}"
    );
    let imm7 = off_bytes / 8;
    assert!(
        (-64..=63).contains(&imm7),
        "AArch64 STP/LDP imm7 out of range: {imm7}"
    );
    u32::from(((imm7 as i8) as u8) & 0x7F)
}

fn decode_imm7_bytes(word: u32) -> i64 {
    let raw = ((word >> 15) & 0x7F) as u8;
    let signed = ((raw << 1) as i8) >> 1;
    i64::from(signed) * 8
}

fn encode_sp_pair(base: u32, rt1: u8, rt2: u8, off_bytes: i16) -> [u8; 4] {
    let imm7 = encode_imm7_bytes(off_bytes);
    let word = base | (imm7 << 15) | (check_reg(rt2) << 10) | check_reg(rt1);
    word.to_le_bytes()
}

/// Emit `ADD Xd, Xn, Xm` (`0x8B00_0000`, LSL #0).
pub fn emit_a64_add(rd: u8, rn: u8, rm: u8) -> [u8; 4] {
    encode_reg3(OP_ADD_REG, rd, rn, rm)
}

/// Emit `SUB Xd, Xn, Xm` (`0xCB00_0000`, LSL #0).
pub fn emit_a64_sub(rd: u8, rn: u8, rm: u8) -> [u8; 4] {
    encode_reg3(OP_SUB_REG, rd, rn, rm)
}

/// Emit `AND Xd, Xn, Xm` (`0x8A00_0000`, LSL #0).
pub fn emit_a64_and(rd: u8, rn: u8, rm: u8) -> [u8; 4] {
    encode_reg3(OP_AND_REG, rd, rn, rm)
}

/// Emit `ORR Xd, Xn, Xm` (`0xAA00_0000`, LSL #0).
pub fn emit_a64_orr(rd: u8, rn: u8, rm: u8) -> [u8; 4] {
    encode_reg3(OP_ORR_REG, rd, rn, rm)
}

/// Emit `EOR Xd, Xn, Xm` (`0xCA00_0000`, LSL #0).
pub fn emit_a64_eor(rd: u8, rn: u8, rm: u8) -> [u8; 4] {
    encode_reg3(OP_EOR_REG, rd, rn, rm)
}

/// Emit `MUL Xd, Xn, Xm` (`0x9B00_7C00`, alias of `MADD Xd, Xn, Xm, XZR`).
pub fn emit_a64_mul(rd: u8, rn: u8, rm: u8) -> [u8; 4] {
    encode_reg3(OP_MUL_REG, rd, rn, rm)
}

/// Emit `ADD Xd, Xn, #imm12` (`0x9100_0000`, shift 0, non-SP GPRs).
pub fn emit_a64_add_imm(rd: u8, rn: u8, imm12: u16) -> [u8; 4] {
    assert!(rd < REG_XZR, "ADD imm Rd cannot be SP (31)");
    assert!(rn < REG_XZR, "ADD imm Rn cannot be SP (31)");
    assert!(imm12 <= 0x0FFF, "ADD imm12 out of range: {imm12}");
    let word = OP_ADD_IMM | (u32::from(imm12) << 10) | (check_reg(rn) << 5) | check_reg(rd);
    word.to_le_bytes()
}

/// Emit `ADD SP, SP, #imm12` (`0x9100_03FF`, shift 0).
pub fn emit_a64_add_sp_imm(imm12: u16) -> [u8; 4] {
    assert!(imm12 <= 0x0FFF, "ADD SP imm12 out of range: {imm12}");
    (OP_ADD_SP_IMM | (u32::from(imm12) << 10)).to_le_bytes()
}

/// Emit `SUB SP, SP, #imm12` (`0xD100_03FF`, shift 0).
pub fn emit_a64_sub_sp_imm(imm12: u16) -> [u8; 4] {
    assert!(imm12 <= 0x0FFF, "SUB SP imm12 out of range: {imm12}");
    (OP_SUB_SP_IMM | (u32::from(imm12) << 10)).to_le_bytes()
}

/// Emit `MOVZ Xd, #imm16, LSL #(hw*16)` (`0xD280_0000`, `hw in 0..=3`).
pub fn emit_a64_movz_hw(rd: u8, imm16: u16, hw: u8) -> [u8; 4] {
    assert!(hw <= 3, "MOVZ hw out of range: {hw}");
    let word = OP_MOVZ | (u32::from(hw) << 21) | (u32::from(imm16) << 5) | check_reg(rd);
    word.to_le_bytes()
}

/// Emit `MOVZ Xd, #imm16` (`0xD280_0000`, LSL #0).
pub fn emit_a64_movz(rd: u8, imm16: u16) -> [u8; 4] {
    emit_a64_movz_hw(rd, imm16, 0)
}

/// Emit `MOVK Xd, #imm16, LSL #(hw*16)` (`0xF280_0000`, `hw in 0..=3`).
pub fn emit_a64_movk(rd: u8, imm16: u16, hw: u8) -> [u8; 4] {
    assert!(hw <= 3, "MOVK hw out of range: {hw}");
    let word = OP_MOVK | (u32::from(hw) << 21) | (u32::from(imm16) << 5) | check_reg(rd);
    word.to_le_bytes()
}

/// Emit signed-offset `STP Rt1, Rt2, [SP, #off_bytes]` (`0xA900_03E0`).
pub fn emit_a64_stp_sp_off(rt1: u8, rt2: u8, off_bytes: i16) -> [u8; 4] {
    encode_sp_pair(OP_STP_SP_OFF, rt1, rt2, off_bytes)
}

/// Emit signed-offset `LDP Rt1, Rt2, [SP, #off_bytes]` (`0xA940_03E0`).
pub fn emit_a64_ldp_sp_off(rt1: u8, rt2: u8, off_bytes: i16) -> [u8; 4] {
    encode_sp_pair(OP_LDP_SP_OFF, rt1, rt2, off_bytes)
}

/// Emit pre-index `STP Rt1, Rt2, [SP, #off_bytes]!` (`0xA980_03E0`, `CompiledAarch64`).
pub fn emit_a64_stp_sp_pre(rt1: u8, rt2: u8, off_bytes: i16) -> [u8; 4] {
    encode_sp_pair(OP_STP_SP_PRE, rt1, rt2, off_bytes)
}

/// Emit post-index `LDP Rt1, Rt2, [SP], #off_bytes` (`0xA8C0_03E0`, `CompiledAarch64`).
pub fn emit_a64_ldp_sp_post(rt1: u8, rt2: u8, off_bytes: i16) -> [u8; 4] {
    encode_sp_pair(OP_LDP_SP_POST, rt1, rt2, off_bytes)
}

/// Emit `RET` (`0xD65F_03C0`, returns via `x30`).
pub fn emit_a64_ret() -> [u8; 4] {
    WORD_RET.to_le_bytes()
}

/// Decode a single 32-bit AArch64 instruction word, failing closed on unknown encodings.
pub fn decode_aarch64_insn(word: u32) -> Result<Aarch64Insn, String> {
    if word == WORD_RET {
        return Ok(Aarch64Insn::Ret);
    }

    let rd = (word & 0x1F) as u8;
    let rn = ((word >> 5) & 0x1F) as u8;
    let rm = ((word >> 16) & 0x1F) as u8;

    match word & MASK_REG3 {
        OP_ADD_REG => return Ok(Aarch64Insn::AddReg { rd, rn, rm }),
        OP_SUB_REG => return Ok(Aarch64Insn::SubReg { rd, rn, rm }),
        OP_AND_REG => return Ok(Aarch64Insn::AndReg { rd, rn, rm }),
        OP_ORR_REG => return Ok(Aarch64Insn::OrrReg { rd, rn, rm }),
        OP_EOR_REG => return Ok(Aarch64Insn::EorReg { rd, rn, rm }),
        OP_MUL_REG => return Ok(Aarch64Insn::MulReg { rd, rn, rm }),
        _ => {}
    }

    match word & MASK_SP_IMM {
        OP_ADD_SP_IMM => {
            let imm12 = ((word >> 10) & 0x0FFF) as u16;
            return Ok(Aarch64Insn::AddSpImm { imm12 });
        }
        OP_SUB_SP_IMM => {
            let imm12 = ((word >> 10) & 0x0FFF) as u16;
            return Ok(Aarch64Insn::SubSpImm { imm12 });
        }
        _ => {}
    }

    if (word & MASK_ADD_SUB_IMM) == OP_ADD_IMM {
        if rd == REG_XZR || rn == REG_XZR {
            return Err(format!(
                "unsupported mixed SP operand in ADD imm word 0x{word:08x}"
            ));
        }
        let imm12 = ((word >> 10) & 0x0FFF) as u16;
        return Ok(Aarch64Insn::AddImm { rd, rn, imm12 });
    }

    if (word & MASK_ADD_SUB_IMM) == OP_SUB_IMM {
        return Err(format!(
            "unsupported non-SP SUB imm word 0x{word:08x}"
        ));
    }

    match word & MASK_MOV_WIDE {
        OP_MOVZ => {
            let hw = ((word >> 21) & 0x3) as u8;
            let imm16 = ((word >> 5) & 0xFFFF) as u16;
            return Ok(Aarch64Insn::Movz { rd, imm16, hw });
        }
        OP_MOVK => {
            let hw = ((word >> 21) & 0x3) as u8;
            let imm16 = ((word >> 5) & 0xFFFF) as u16;
            return Ok(Aarch64Insn::Movk { rd, imm16, hw });
        }
        _ => {}
    }

    let rt2 = ((word >> 10) & 0x1F) as u8;
    let off_bytes = decode_imm7_bytes(word);
    match word & MASK_SP_PAIR {
        OP_STP_SP_OFF => return Ok(Aarch64Insn::StpSpOff { rt1: rd, rt2, off_bytes }),
        OP_LDP_SP_OFF => return Ok(Aarch64Insn::LdpSpOff { rt1: rd, rt2, off_bytes }),
        OP_STP_SP_PRE => return Ok(Aarch64Insn::StpSpPre { rt1: rd, rt2, off_bytes }),
        OP_LDP_SP_POST => return Ok(Aarch64Insn::LdpSpPost { rt1: rd, rt2, off_bytes }),
        _ => {}
    }

    Err(format!("unknown AArch64 opcode word 0x{word:08x}"))
}

/// Decode a 4-byte-aligned little-endian AArch64 buffer ending with a single `RET`.
pub fn decode_aarch64_program(code: &[u8]) -> Result<Vec<Aarch64Insn>, String> {
    if code.is_empty() {
        return Err("empty AArch64 code buffer".to_string());
    }
    if code.len() % 4 != 0 {
        return Err(format!(
            "unaligned AArch64 code buffer length: {} (must be multiple of 4)",
            code.len()
        ));
    }

    let word_count = code.len() / 4;
    let mut insns = Vec::with_capacity(word_count);
    for (idx, chunk) in code.chunks_exact(4).enumerate() {
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let insn = decode_aarch64_insn(word)
            .map_err(|e| format!("at instruction {idx} (byte {}): {e}", idx * 4))?;
        if insn == Aarch64Insn::Ret && idx + 1 != word_count {
            return Err(format!(
                "unexpected early RET at instruction {idx} (expected trailing RET at {})",
                word_count - 1
            ));
        }
        insns.push(insn);
    }

    if insns.last() != Some(&Aarch64Insn::Ret) {
        return Err("missing trailing RET (0xd65f03c0) instruction".to_string());
    }

    Ok(insns)
}

fn reg_ref(env: &[String; NUM_GPRS], reg: u8) -> &str {
    if reg == REG_XZR {
        "(_ bv0 64)"
    } else {
        env[usize::from(reg)].as_str()
    }
}

fn push_ssa_assign(
    smt: &mut String,
    env: &mut [String; NUM_GPRS],
    ssa_id: &mut usize,
    rd: u8,
    rhs: String,
) {
    if rd == REG_XZR {
        return;
    }
    *ssa_id += 1;
    let next = format!("x{rd}_s{}", *ssa_id);
    smt.push_str(&format!("(declare-const {next} (_ BitVec 64))\n"));
    smt.push_str(&format!("(assert (= {next} {rhs}))\n"));
    env[usize::from(rd)] = next;
}

fn store_frame_pair(
    slots: &mut BTreeMap<i64, String>,
    env: &[String; NUM_GPRS],
    eff: i64,
    rt1: u8,
    rt2: u8,
) -> Result<(), String> {
    let eff2 = eff
        .checked_add(8)
        .ok_or_else(|| "stack slot offset overflow in STP".to_string())?;
    if eff >= 0 || eff2 >= 0 {
        return Err(format!(
            "STP writes outside callee stack frame (eff={eff}, eff2={eff2})"
        ));
    }
    slots.insert(eff, reg_ref(env, rt1).to_string());
    slots.insert(eff2, reg_ref(env, rt2).to_string());
    Ok(())
}

fn load_frame_pair(
    slots: &BTreeMap<i64, String>,
    smt: &mut String,
    env: &mut [String; NUM_GPRS],
    ssa_id: &mut usize,
    eff: i64,
    rt1: u8,
    rt2: u8,
) -> Result<(), String> {
    let eff2 = eff
        .checked_add(8)
        .ok_or_else(|| "stack slot offset overflow in LDP".to_string())?;
    let v1 = slots
        .get(&eff)
        .ok_or_else(|| format!("LDP reads uninitialized stack slot at sp_delta={eff}"))?
        .clone();
    let v2 = slots
        .get(&eff2)
        .ok_or_else(|| format!("LDP reads uninitialized stack slot at sp_delta={eff2}"))?
        .clone();
    push_ssa_assign(smt, env, ssa_id, rt1, v1);
    push_ssa_assign(smt, env, ssa_id, rt2, v2);
    Ok(())
}

/// Decode `code` as AArch64 LE machine words and emit SMT-LIB2 `QF_BV` asserting
/// `(not (= x0_final spec_expr))` over `x0..x30` with canonical ABI aliases `p0..p7`.
/// Enforces balanced stack pointer delta (`sp_delta == 0`) at `RET` fail-closed.
pub fn emit_aarch64_tv_smt2(code: &[u8], spec_expr: &str) -> Result<String, String> {
    if spec_expr.trim().is_empty() {
        return Err("empty SMT-LIB2 spec_expr".to_string());
    }
    let insns = decode_aarch64_program(code)?;

    let mut smt = String::with_capacity(2560 + insns.len() * 128);
    smt.push_str("(set-logic QF_BV)\n");

    let mut env: [String; NUM_GPRS] = std::array::from_fn(|i| format!("x{i}"));
    for name in &env {
        smt.push_str(&format!("(declare-const {name} (_ BitVec 64))\n"));
    }
    for i in 0..NUM_ABI_PARAMS {
        smt.push_str(&format!("(define-fun p{i} () (_ BitVec 64) x{i})\n"));
    }

    let mut ssa_id: usize = 0;
    let mut sp_delta: i64 = 0;
    let mut stack_slots: BTreeMap<i64, String> = BTreeMap::new();

    for insn in &insns {
        match *insn {
            Aarch64Insn::AddReg { rd, rn, rm } => {
                let rhs = format!("(bvadd {} {})", reg_ref(&env, rn), reg_ref(&env, rm));
                push_ssa_assign(&mut smt, &mut env, &mut ssa_id, rd, rhs);
            }
            Aarch64Insn::SubReg { rd, rn, rm } => {
                let rhs = format!("(bvsub {} {})", reg_ref(&env, rn), reg_ref(&env, rm));
                push_ssa_assign(&mut smt, &mut env, &mut ssa_id, rd, rhs);
            }
            Aarch64Insn::AndReg { rd, rn, rm } => {
                let rhs = format!("(bvand {} {})", reg_ref(&env, rn), reg_ref(&env, rm));
                push_ssa_assign(&mut smt, &mut env, &mut ssa_id, rd, rhs);
            }
            Aarch64Insn::OrrReg { rd, rn, rm } => {
                let rhs = format!("(bvor {} {})", reg_ref(&env, rn), reg_ref(&env, rm));
                push_ssa_assign(&mut smt, &mut env, &mut ssa_id, rd, rhs);
            }
            Aarch64Insn::EorReg { rd, rn, rm } => {
                let rhs = format!("(bvxor {} {})", reg_ref(&env, rn), reg_ref(&env, rm));
                push_ssa_assign(&mut smt, &mut env, &mut ssa_id, rd, rhs);
            }
            Aarch64Insn::MulReg { rd, rn, rm } => {
                let rhs = format!("(bvmul {} {})", reg_ref(&env, rn), reg_ref(&env, rm));
                push_ssa_assign(&mut smt, &mut env, &mut ssa_id, rd, rhs);
            }
            Aarch64Insn::AddImm { rd, rn, imm12 } => {
                let rhs = format!("(bvadd {} (_ bv{imm12} 64))", reg_ref(&env, rn));
                push_ssa_assign(&mut smt, &mut env, &mut ssa_id, rd, rhs);
            }
            Aarch64Insn::AddSpImm { imm12 } => {
                sp_delta = sp_delta
                    .checked_add(i64::from(imm12))
                    .ok_or_else(|| "stack pointer delta overflow on ADD SP".to_string())?;
                if sp_delta > 0 {
                    return Err(format!(
                        "stack pointer underflow above entry frame: sp_delta={sp_delta}"
                    ));
                }
            }
            Aarch64Insn::SubSpImm { imm12 } => {
                sp_delta = sp_delta
                    .checked_sub(i64::from(imm12))
                    .ok_or_else(|| "stack pointer delta overflow on SUB SP".to_string())?;
            }
            Aarch64Insn::Movz { rd, imm16, hw } => {
                let shift = u32::from(hw) * 16;
                let val = u64::from(imm16) << shift;
                push_ssa_assign(&mut smt, &mut env, &mut ssa_id, rd, format!("(_ bv{val} 64)"));
            }
            Aarch64Insn::Movk { rd, imm16, hw } => {
                let shift = u32::from(hw) * 16;
                let keep_mask = !(0xFFFFu64 << shift);
                let lane_bits = u64::from(imm16) << shift;
                let rhs = format!(
                    "(bvor (bvand {} (_ bv{keep_mask} 64)) (_ bv{lane_bits} 64))",
                    reg_ref(&env, rd)
                );
                push_ssa_assign(&mut smt, &mut env, &mut ssa_id, rd, rhs);
            }
            Aarch64Insn::StpSpOff {
                rt1,
                rt2,
                off_bytes,
            } => {
                let eff = sp_delta
                    .checked_add(off_bytes)
                    .ok_or_else(|| "stack offset overflow on STP".to_string())?;
                store_frame_pair(&mut stack_slots, &env, eff, rt1, rt2)?;
            }
            Aarch64Insn::LdpSpOff {
                rt1,
                rt2,
                off_bytes,
            } => {
                let eff = sp_delta
                    .checked_add(off_bytes)
                    .ok_or_else(|| "stack offset overflow on LDP".to_string())?;
                load_frame_pair(&stack_slots, &mut smt, &mut env, &mut ssa_id, eff, rt1, rt2)?;
            }
            Aarch64Insn::StpSpPre {
                rt1,
                rt2,
                off_bytes,
            } => {
                sp_delta = sp_delta
                    .checked_add(off_bytes)
                    .ok_or_else(|| "stack offset overflow on STP pre-index".to_string())?;
                if sp_delta > 0 {
                    return Err(format!(
                        "stack pointer underflow on STP pre-index: sp_delta={sp_delta}"
                    ));
                }
                store_frame_pair(&mut stack_slots, &env, sp_delta, rt1, rt2)?;
            }
            Aarch64Insn::LdpSpPost {
                rt1,
                rt2,
                off_bytes,
            } => {
                load_frame_pair(
                    &stack_slots,
                    &mut smt,
                    &mut env,
                    &mut ssa_id,
                    sp_delta,
                    rt1,
                    rt2,
                )?;
                sp_delta = sp_delta
                    .checked_add(off_bytes)
                    .ok_or_else(|| "stack offset overflow on LDP post-index".to_string())?;
                if sp_delta > 0 {
                    return Err(format!(
                        "stack pointer underflow on LDP post-index: sp_delta={sp_delta}"
                    ));
                }
            }
            Aarch64Insn::Ret => {
                if sp_delta != 0 {
                    return Err(format!(
                        "unbalanced stack pointer delta at RET: sp_delta={sp_delta} (expected 0)"
                    ));
                }
                break;
            }
        }
    }

    smt.push_str(&format!("(assert (not (= {} {spec_expr})))\n", env[0]));
    smt.push_str("(check-sat)\n");
    Ok(smt)
}

fn z3_candidates() -> Vec<String> {
    let mut out = Vec::with_capacity(3);
    if let Ok(val) = std::env::var("Z3_BIN") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
    }
    out.push(resolve_z3_executable().to_string());
    out.push("/usr/bin/z3".to_string());
    out
}

/// Execute live Z3 over `smt2` returning `(first_line_verdict, raw_stdout, z3_bin)`.
pub(crate) fn run_z3_raw(
    smt2: &str,
    timeout_secs: Option<u32>,
) -> Result<(String, String, String), String> {
    let candidates = z3_candidates();
    let mut errors = Vec::new();
    for bin in &candidates {
        let mut cmd = Command::new(bin);
        cmd.args(["-in", "-smt2"]);
        if let Some(secs) = timeout_secs {
            cmd.arg(format!("-T:{secs}"));
        }
        let mut child = match cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                errors.push(format!("{bin}: {e}"));
                continue;
            }
        };
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| format!("failed to open stdin pipe for {bin}"))?;
        stdin
            .write_all(smt2.as_bytes())
            .map_err(|e| format!("failed writing SMT2 to {bin}: {e}"))?;
        drop(stdin);
        let output = child
            .wait_with_output()
            .map_err(|e| format!("failed waiting on {bin}: {e}"))?;
        let raw_stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        if !output.status.success() {
            return Err(format!(
                "z3 ({bin}) failed with status {}: stdout={:?} stderr={stderr:?}",
                output.status,
                raw_stdout.trim()
            ));
        }
        let verdict = raw_stdout
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .ok_or_else(|| format!("z3 ({bin}) produced empty output"))?
            .to_string();
        return Ok((verdict, raw_stdout, bin.clone()));
    }
    Err(format!(
        "unable to execute z3 solver (tried {}): {}",
        candidates.join(", "),
        errors.join("; ")
    ))
}

/// Decode `code`, generate `QF_BV` SMT-LIB2, and execute live Z3.
pub fn verify_aarch64_bytes_z3(code: &[u8], spec_expr: &str) -> Result<Aarch64TvReceipt, String> {
    let insns = decode_aarch64_program(code)?;
    let smt2 = emit_aarch64_tv_smt2(code, spec_expr)?;
    let smt2_bytes = smt2.len();
    let (verdict, raw_stdout, z3_bin) = run_z3_raw(&smt2, Some(5))?;
    let stdout = raw_stdout.trim().to_string();
    if verdict != "unsat" && verdict != "sat" && verdict != "unknown" {
        return Err(format!("unexpected z3 ({z3_bin}) output: stdout={stdout:?}"));
    }
    Ok(Aarch64TvReceipt {
        verdict,
        insn_count: insns.len(),
        smt2_bytes,
        z3_bin,
        raw_output: stdout,
    })
}
