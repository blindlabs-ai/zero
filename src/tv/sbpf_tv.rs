// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! sBPF v2 (Solana/eBPF 64-bit LE) instruction decoder, emitters, and live
//! Z3 `QF_BV` byte-decoded translation validation.
//!
//! Each instruction slot is 8 bytes LE:
//! `[opcode: u8, (src << 4) | dst: u8, off: i16 LE, imm: i32 LE]`.
//! `LDDW` (`0x18`) spans two contiguous 8-byte slots (16 bytes total), where
//! the second slot carries opcode `0x00`, `dst = 0`, `src = 0`, `off = 0`, and
//! the upper 32 bits in `imm`.

use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Command, Stdio};

const SBPF_CLASS_MASK: u8 = 0x07;
const SBPF_ALU64: u8 = 0x07;
const SBPF_SRC_MASK: u8 = 0x08;
const SBPF_K: u8 = 0x00;
const SBPF_X: u8 = 0x08;

pub const SBPF_OP_ADD64_IMM: u8 = 0x07;
pub const SBPF_OP_ADD64_REG: u8 = 0x0F;
pub const SBPF_OP_SUB64_IMM: u8 = 0x17;
pub const SBPF_OP_SUB64_REG: u8 = 0x1F;
pub const SBPF_OP_MUL64_IMM: u8 = 0x27;
pub const SBPF_OP_MUL64_REG: u8 = 0x2F;
pub const SBPF_OP_OR64_IMM: u8 = 0x47;
pub const SBPF_OP_OR64_REG: u8 = 0x4F;
pub const SBPF_OP_AND64_IMM: u8 = 0x57;
pub const SBPF_OP_AND64_REG: u8 = 0x5F;
pub const SBPF_OP_LSH64_IMM: u8 = 0x67;
pub const SBPF_OP_LSH64_REG: u8 = 0x6F;
pub const SBPF_OP_RSH64_IMM: u8 = 0x77;
pub const SBPF_OP_RSH64_REG: u8 = 0x7F;
pub const SBPF_OP_NEG64: u8 = 0x87;
pub const SBPF_OP_XOR64_IMM: u8 = 0xA7;
pub const SBPF_OP_XOR64_REG: u8 = 0xAF;
pub const SBPF_OP_MOV64_IMM: u8 = 0xB7;
pub const SBPF_OP_MOV64_REG: u8 = 0xBF;
pub const SBPF_OP_ARSH64_IMM: u8 = 0xC7;
pub const SBPF_OP_ARSH64_REG: u8 = 0xCF;
pub const SBPF_OP_LDDW: u8 = 0x18;
pub const SBPF_OP_LDXDW: u8 = 0x79;
pub const SBPF_OP_STXDW: u8 = 0x7B;
pub const SBPF_OP_EXIT: u8 = 0x95;

const SBPF_NUM_REGS: usize = 11;
const SBPF_MAX_REG: u8 = 10;
const SBPF_R10_FP: u8 = 10;
const SBPF_NUM_ABI_PARAMS: usize = 5;
const SBPF_FRAME_MIN_OFF: i16 = -512;
const SBPF_FRAME_MAX_OFF: i16 = -8;
const SHIFT_MASK_BV64: &str = "#x000000000000003f";

/// Binary ALU64 operation kinds supported by the sBPF v2 `QF_BV` validator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SbpfTvAluOp {
    Add,
    Sub,
    Mul,
    Or,
    And,
    Lsh,
    Rsh,
    Xor,
    Mov,
    Arsh,
}

impl SbpfTvAluOp {
    const fn nibble(self) -> u8 {
        match self {
            Self::Add => 0x00,
            Self::Sub => 0x10,
            Self::Mul => 0x20,
            Self::Or => 0x40,
            Self::And => 0x50,
            Self::Lsh => 0x60,
            Self::Rsh => 0x70,
            Self::Xor => 0xA0,
            Self::Mov => 0xB0,
            Self::Arsh => 0xC0,
        }
    }

    const fn from_nibble(n: u8) -> Option<Self> {
        match n & 0xF0 {
            0x00 => Some(Self::Add),
            0x10 => Some(Self::Sub),
            0x20 => Some(Self::Mul),
            0x40 => Some(Self::Or),
            0x50 => Some(Self::And),
            0x60 => Some(Self::Lsh),
            0x70 => Some(Self::Rsh),
            0xA0 => Some(Self::Xor),
            0xB0 => Some(Self::Mov),
            0xC0 => Some(Self::Arsh),
            _ => None,
        }
    }

    const fn is_shift(self) -> bool {
        matches!(self, Self::Lsh | Self::Rsh | Self::Arsh)
    }
}

/// Decoded logical sBPF v2 instruction for `QF_BV` translation validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SbpfTvInsn {
    Alu64Reg { op: SbpfTvAluOp, dst: u8, src: u8 },
    Alu64Imm { op: SbpfTvAluOp, dst: u8, imm: i32 },
    Neg64 { dst: u8 },
    Lddw { dst: u8, value: u64 },
    Ldxdw { dst: u8, off: i16 },
    Stxdw { src: u8, off: i16 },
    Exit,
}

/// Receipt produced by running live Z3 on SMT-LIB2 generated from sBPF v2 bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SbpfTvReceipt {
    pub verdict: String,
    pub insn_count: usize,
    pub smt2_bytes: usize,
    pub z3_bin: String,
    pub raw_output: String,
}

fn check_reg(reg: u8, label: &str) -> Result<(), String> {
    if reg > SBPF_MAX_REG {
        return Err(format!("sBPF {label} register r{reg} out of bounds 0..=10"));
    }
    Ok(())
}

fn check_writable_reg(dst: u8, slot_idx: usize) -> Result<(), String> {
    if dst > SBPF_MAX_REG {
        return Err(format!(
            "slot {slot_idx}: dst register r{dst} out of bounds 0..=10"
        ));
    }
    if dst == SBPF_R10_FP {
        return Err(format!(
            "slot {slot_idx}: illegal write to read-only frame pointer r10"
        ));
    }
    Ok(())
}

fn check_frame_off(off: i16) -> Result<(), String> {
    if !(SBPF_FRAME_MIN_OFF..=SBPF_FRAME_MAX_OFF).contains(&off) || off % 8 != 0 {
        return Err(format!(
            "sBPF stack offset {off} out of aligned frame bounds -512..=-8"
        ));
    }
    Ok(())
}

fn pack_slot(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> Result<[u8; 8], String> {
    check_reg(dst, "dst")?;
    check_reg(src, "src")?;
    let regs = (src << 4) | dst;
    let ob = off.to_le_bytes();
    let ib = imm.to_le_bytes();
    Ok([opc, regs, ob[0], ob[1], ib[0], ib[1], ib[2], ib[3]])
}

/// Emit an 8-byte LE `ALU64` register-to-register instruction.
pub fn emit_sbpf_alu64_reg(op: SbpfTvAluOp, dst: u8, src: u8) -> Result<[u8; 8], String> {
    if dst == SBPF_R10_FP {
        return Err("illegal write to read-only frame pointer r10".to_string());
    }
    pack_slot(SBPF_ALU64 | SBPF_X | op.nibble(), dst, src, 0, 0)
}

/// Emit an 8-byte LE `ALU64` immediate instruction (sign-extended `i32 -> i64`).
pub fn emit_sbpf_alu64_imm(op: SbpfTvAluOp, dst: u8, imm: i32) -> Result<[u8; 8], String> {
    if dst == SBPF_R10_FP {
        return Err("illegal write to read-only frame pointer r10".to_string());
    }
    if op.is_shift() && !(0..64).contains(&imm) {
        return Err(format!("shift immediate {imm} out of bounds 0..64"));
    }
    pack_slot(SBPF_ALU64 | SBPF_K | op.nibble(), dst, 0, 0, imm)
}

/// Emit an 8-byte LE `NEG64` (`0x87`) instruction.
pub fn emit_sbpf_neg64(dst: u8) -> Result<[u8; 8], String> {
    if dst == SBPF_R10_FP {
        return Err("illegal write to read-only frame pointer r10".to_string());
    }
    pack_slot(SBPF_OP_NEG64, dst, 0, 0, 0)
}

/// Emit a 16-byte LE `LDDW` instruction pair loading a 64-bit immediate into `dst`.
pub fn emit_sbpf_lddw(dst: u8, value: u64) -> Result<[u8; 16], String> {
    if dst == SBPF_R10_FP {
        return Err("illegal write to read-only frame pointer r10 via LDDW".to_string());
    }
    let lo = pack_slot(SBPF_OP_LDDW, dst, 0, 0, value as i32)?;
    let hi = pack_slot(0x00, 0, 0, 0, (value >> 32) as i32)?;
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&lo);
    out[8..].copy_from_slice(&hi);
    Ok(out)
}

/// Emit an 8-byte LE `LDXDW r_dst, [r10 + off]` (`0x79`) frame load.
pub fn emit_sbpf_ldxdw_fp(dst: u8, off: i16) -> Result<[u8; 8], String> {
    if dst == SBPF_R10_FP {
        return Err("illegal LDXDW write to read-only frame pointer r10".to_string());
    }
    check_frame_off(off)?;
    pack_slot(SBPF_OP_LDXDW, dst, SBPF_R10_FP, off, 0)
}

/// Emit an 8-byte LE `STXDW [r10 + off], r_src` (`0x7B`) frame store.
pub fn emit_sbpf_stxdw_fp(off: i16, src: u8) -> Result<[u8; 8], String> {
    check_frame_off(off)?;
    pack_slot(SBPF_OP_STXDW, SBPF_R10_FP, src, off, 0)
}

/// Emit a canonical 8-byte LE `EXIT` (`0x95`) instruction.
pub fn emit_sbpf_exit() -> [u8; 8] {
    [SBPF_OP_EXIT, 0, 0, 0, 0, 0, 0, 0]
}

fn decode_raw_slot(bytes: &[u8]) -> (u8, u8, u8, i16, i32) {
    let opc = bytes[0];
    let regs = bytes[1];
    let dst = regs & 0x0F;
    let src = regs >> 4;
    let off = i16::from_le_bytes([bytes[2], bytes[3]]);
    let imm = i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    (opc, dst, src, off, imm)
}

/// Decode an 8-byte-aligned little-endian sBPF v2 buffer ending with a single `EXIT`.
pub fn decode_sbpf_program(code: &[u8]) -> Result<Vec<SbpfTvInsn>, String> {
    if code.is_empty() {
        return Err("empty sBPF code buffer".to_string());
    }
    if code.len() % 8 != 0 {
        return Err(format!(
            "unaligned sBPF code buffer length: {} (must be multiple of 8)",
            code.len()
        ));
    }

    let slot_count = code.len() / 8;
    let mut insns = Vec::with_capacity(slot_count);
    let mut slot = 0usize;

    while slot < slot_count {
        let off_bytes = slot * 8;
        let (opc, dst, src, off, imm) = decode_raw_slot(&code[off_bytes..off_bytes + 8]);

        if opc == SBPF_OP_LDDW {
            check_writable_reg(dst, slot)?;
            if src != 0 || off != 0 {
                return Err(format!(
                    "slot {slot}: non-zero src ({src}) or off ({off}) on LDDW"
                ));
            }
            if slot + 1 >= slot_count {
                return Err(format!("slot {slot}: truncated LDDW instruction pair"));
            }
            let hi_off = (slot + 1) * 8;
            let (hi_opc, hi_dst, hi_src, hi_off_field, hi_imm) =
                decode_raw_slot(&code[hi_off..hi_off + 8]);
            if hi_opc != 0x00 || hi_dst != 0 || hi_src != 0 || hi_off_field != 0 {
                return Err(format!(
                    "slot {slot}: malformed LDDW high slot (opc=0x{hi_opc:02x}, dst={hi_dst}, src={hi_src}, off={hi_off_field})"
                ));
            }
            let value = u64::from(imm as u32) | (u64::from(hi_imm as u32) << 32);
            insns.push(SbpfTvInsn::Lddw { dst, value });
            slot += 2;
            continue;
        }

        if opc == SBPF_OP_LDXDW {
            check_writable_reg(dst, slot)?;
            if src != SBPF_R10_FP {
                return Err(format!(
                    "slot {slot}: LDXDW base must be r10 frame pointer (got r{src})"
                ));
            }
            if imm != 0 {
                return Err(format!("slot {slot}: non-zero imm ({imm}) in LDXDW"));
            }
            check_frame_off(off).map_err(|e| format!("slot {slot}: {e}"))?;
            insns.push(SbpfTvInsn::Ldxdw { dst, off });
            slot += 1;
            continue;
        }

        if opc == SBPF_OP_STXDW {
            if dst != SBPF_R10_FP {
                return Err(format!(
                    "slot {slot}: STXDW base must be r10 frame pointer (got r{dst})"
                ));
            }
            check_reg(src, "src").map_err(|e| format!("slot {slot}: {e}"))?;
            if imm != 0 {
                return Err(format!("slot {slot}: non-zero imm ({imm}) in STXDW"));
            }
            check_frame_off(off).map_err(|e| format!("slot {slot}: {e}"))?;
            insns.push(SbpfTvInsn::Stxdw { src, off });
            slot += 1;
            continue;
        }

        if opc == SBPF_OP_EXIT {
            if dst != 0 || src != 0 || off != 0 || imm != 0 {
                return Err(format!(
                    "slot {slot}: non-canonical EXIT encoding (dst={dst}, src={src}, off={off}, imm={imm})"
                ));
            }
            if slot + 1 != slot_count {
                return Err(format!(
                    "slot {slot}: unexpected early EXIT (expected trailing EXIT at slot {})",
                    slot_count - 1
                ));
            }
            insns.push(SbpfTvInsn::Exit);
            slot += 1;
            continue;
        }

        if opc == SBPF_OP_NEG64 {
            check_writable_reg(dst, slot)?;
            if src != 0 || off != 0 || imm != 0 {
                return Err(format!(
                    "slot {slot}: malformed NEG64 (src={src}, off={off}, imm={imm})"
                ));
            }
            insns.push(SbpfTvInsn::Neg64 { dst });
            slot += 1;
            continue;
        }

        if (opc & SBPF_CLASS_MASK) == SBPF_ALU64 {
            let op = SbpfTvAluOp::from_nibble(opc).ok_or_else(|| {
                format!("slot {slot} (byte {off_bytes}): unknown sBPF ALU64 opcode 0x{opc:02x}")
            })?;
            check_writable_reg(dst, slot)?;
            if off != 0 {
                return Err(format!(
                    "slot {slot}: non-zero off ({off}) in ALU64 opcode 0x{opc:02x}"
                ));
            }
            if (opc & SBPF_SRC_MASK) == SBPF_X {
                check_reg(src, "src").map_err(|e| format!("slot {slot}: {e}"))?;
                insns.push(SbpfTvInsn::Alu64Reg { op, dst, src });
            } else {
                if src != 0 {
                    return Err(format!(
                        "slot {slot}: non-zero src ({src}) in ALU64 immediate opcode 0x{opc:02x}"
                    ));
                }
                if op.is_shift() && !(0..64).contains(&imm) {
                    return Err(format!(
                        "slot {slot}: shift immediate {imm} out of range 0..64"
                    ));
                }
                insns.push(SbpfTvInsn::Alu64Imm { op, dst, imm });
            }
            slot += 1;
            continue;
        }

        return Err(format!(
            "slot {slot} (byte {off_bytes}): unknown or unsupported sBPF opcode 0x{opc:02x}"
        ));
    }

    if insns.last() != Some(&SbpfTvInsn::Exit) {
        return Err("missing trailing EXIT (0x95) instruction".to_string());
    }

    Ok(insns)
}

fn push_ssa_assign(
    smt: &mut String,
    env: &mut [String; SBPF_NUM_REGS],
    ssa_id: &mut usize,
    dst: u8,
    rhs: String,
) {
    *ssa_id += 1;
    let next = format!("r{dst}_s{}", *ssa_id);
    smt.push_str(&format!("(declare-const {next} (_ BitVec 64))\n"));
    smt.push_str(&format!("(assert (= {next} {rhs}))\n"));
    env[usize::from(dst)] = next;
}

fn alu_rhs(op: SbpfTvAluOp, lhs: &str, rhs: &str) -> String {
    match op {
        SbpfTvAluOp::Add => format!("(bvadd {lhs} {rhs})"),
        SbpfTvAluOp::Sub => format!("(bvsub {lhs} {rhs})"),
        SbpfTvAluOp::Mul => format!("(bvmul {lhs} {rhs})"),
        SbpfTvAluOp::Or => format!("(bvor {lhs} {rhs})"),
        SbpfTvAluOp::And => format!("(bvand {lhs} {rhs})"),
        SbpfTvAluOp::Lsh => format!("(bvshl {lhs} (bvand {rhs} {SHIFT_MASK_BV64}))"),
        SbpfTvAluOp::Rsh => format!("(bvlshr {lhs} (bvand {rhs} {SHIFT_MASK_BV64}))"),
        SbpfTvAluOp::Arsh => format!("(bvashr {lhs} (bvand {rhs} {SHIFT_MASK_BV64}))"),
        SbpfTvAluOp::Xor => format!("(bvxor {lhs} {rhs})"),
        SbpfTvAluOp::Mov => rhs.to_string(),
    }
}

/// Decode `code` as sBPF v2 LE instructions and emit SMT-LIB2 `QF_BV` asserting
/// `(not (= r0_final spec_expr))` over `r0..r10` with canonical ABI aliases
/// `p0..p4` mapped to `r1..r5` and symbolic `r10` stack-frame modeling.
pub fn emit_sbpf_tv_smt2(code: &[u8], spec_expr: &str) -> Result<String, String> {
    if spec_expr.trim().is_empty() {
        return Err("empty SMT-LIB2 spec_expr".to_string());
    }
    let insns = decode_sbpf_program(code)?;
    build_smt2_from_insns(&insns, spec_expr)
}

fn build_smt2_from_insns(insns: &[SbpfTvInsn], spec_expr: &str) -> Result<String, String> {
    let mut smt = String::with_capacity(1280 + insns.len() * 128);
    smt.push_str("(set-logic QF_BV)\n");

    let mut env: [String; SBPF_NUM_REGS] = std::array::from_fn(|i| format!("r{i}"));
    for name in &env {
        smt.push_str(&format!("(declare-const {name} (_ BitVec 64))\n"));
    }
    for i in 0..SBPF_NUM_ABI_PARAMS {
        smt.push_str(&format!("(define-fun p{i} () (_ BitVec 64) r{})\n", i + 1));
    }

    let mut ssa_id: usize = 0;
    let mut frame_slots: BTreeMap<i16, String> = BTreeMap::new();
    for insn in insns {
        match *insn {
            SbpfTvInsn::Alu64Reg { op, dst, src } => {
                let lhs = &env[usize::from(dst)];
                let rhs_op = &env[usize::from(src)];
                let rhs = alu_rhs(op, lhs, rhs_op);
                push_ssa_assign(&mut smt, &mut env, &mut ssa_id, dst, rhs);
            }
            SbpfTvInsn::Alu64Imm { op, dst, imm } => {
                let lhs = &env[usize::from(dst)];
                let sext_u64 = (i64::from(imm)) as u64;
                let rhs_op = format!("(_ bv{sext_u64} 64)");
                let rhs = alu_rhs(op, lhs, &rhs_op);
                push_ssa_assign(&mut smt, &mut env, &mut ssa_id, dst, rhs);
            }
            SbpfTvInsn::Neg64 { dst } => {
                let rhs = format!("(bvneg {})", env[usize::from(dst)]);
                push_ssa_assign(&mut smt, &mut env, &mut ssa_id, dst, rhs);
            }
            SbpfTvInsn::Lddw { dst, value } => {
                let rhs = format!("(_ bv{value} 64)");
                push_ssa_assign(&mut smt, &mut env, &mut ssa_id, dst, rhs);
            }
            SbpfTvInsn::Ldxdw { dst, off } => {
                let val = frame_slots
                    .get(&off)
                    .ok_or_else(|| format!("LDXDW reads uninitialized stack slot [r10 {off:+}]"))?
                    .clone();
                push_ssa_assign(&mut smt, &mut env, &mut ssa_id, dst, val);
            }
            SbpfTvInsn::Stxdw { src, off } => {
                frame_slots.insert(off, env[usize::from(src)].clone());
            }
            SbpfTvInsn::Exit => break,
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
    out.push("z3".to_string());
    out.push("/usr/bin/z3".to_string());
    out
}

/// Decode `code`, generate `QF_BV` SMT-LIB2, and execute live Z3.
pub fn verify_sbpf_bytes_z3(code: &[u8], spec_expr: &str) -> Result<SbpfTvReceipt, String> {
    if spec_expr.trim().is_empty() {
        return Err("empty SMT-LIB2 spec_expr".to_string());
    }
    let insns = decode_sbpf_program(code)?;
    let smt2 = build_smt2_from_insns(&insns, spec_expr)?;
    let smt2_bytes = smt2.len();

    let mut errors = Vec::new();
    for bin in z3_candidates() {
        let spawned = Command::new(&bin)
            .arg("-in")
            .arg("-smt2")
            .arg("-T:5")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn();

        let mut child = match spawned {
            Ok(c) => c,
            Err(e) => {
                errors.push(format!("{bin}: {e}"));
                continue;
            }
        };

        if let Some(mut stdin) = child.stdin.take() {
            if let Err(e) = stdin.write_all(smt2.as_bytes()) {
                return Err(format!("failed writing SMT2 to {bin}: {e}"));
            }
        } else {
            return Err(format!("failed to open stdin pipe for {bin}"));
        }

        let output = child
            .wait_with_output()
            .map_err(|e| format!("failed waiting on {bin}: {e}"))?;
        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();

        if !output.status.success() {
            return Err(format!(
                "z3 ({bin}) failed with status {}: stdout={stdout:?} stderr={stderr:?}",
                output.status
            ));
        }

        let verdict = stdout
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .unwrap_or("")
            .to_string();
        if verdict != "unsat" && verdict != "sat" && verdict != "unknown" {
            return Err(format!(
                "unexpected z3 ({bin}) output: stdout={stdout:?} stderr={stderr:?}"
            ));
        }

        return Ok(SbpfTvReceipt {
            verdict,
            insn_count: insns.len(),
            smt2_bytes,
            z3_bin: bin,
            raw_output: stdout,
        });
    }

    Err(format!(
        "unable to execute z3 solver (tried {}): {}",
        z3_candidates().join(", "),
        errors.join("; ")
    ))
}
