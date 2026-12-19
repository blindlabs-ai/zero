//! Fail-closed Solana sBPF bytecode verifier and Agave CU upper-bound estimator.
//!
//! Enforces:
//! - Non-empty 8-byte aligned instruction stream; valid `LDDW` 16-byte pairs.
//! - Register bounds `0..=10`; `r10` is strictly read-only (writes rejected).
//! - Stack frame cap `<= 512 B` and `[r10 + off]` bounds checking:
//!   `off >= -(frame_bytes as i32)` and `off + access_bytes <= 0`.
//! - Valid opcode whitelist; no immediate div/mod by zero; shift imm bounds
//!   (`< 64` for `ALU64`, `< 32` for `ALU32`).
//! - Jump and internal-call targets in bounds and never mid-`LDDW`.
//! - Rejects unguarded backward branches (only strictly bounded, decreasing
//!   constant-initialized countdown loops with `1 <= trip <= 1024` are accepted).
//! - Every reachable non-jumping path ends cleanly with `EXIT` (`0x95`).
//! - Exact monotonic Agave CU upper bound (`1 CU` per instruction, `100 CU` per
//!   external syscall `CALL`; topological longest-path DP on acyclic CFG, plus
//!   `trip_count * body_cu` on verified bounded loops).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use crate::asm::backend_common::mal_bin;
use crate::ir::DangerSignal;

use super::elf::{SbpfElfInfo, parse_sbpf_elf};
use super::isa::{
    BPF_ALU, BPF_ALU64, BPF_JMP, BPF_JMP32, BPF_K, BPF_LDX, BPF_MEM, BPF_ST, BPF_STX, BPF_X,
    OPC_CALL, OPC_EXIT, OPC_JA, OPC_LDDW, R10_FP, SBPF_MAX_FRAME_BYTES, SBPF_REG_COUNT,
    SbpfAluOp, SbpfInsn, SbpfJmpOp, SbpfMemSize, decode_sbpf_stream,
};

/// Default base CU cost per regular instruction in Agave's sBPF interpreter.
pub const AGAVE_CU_PER_INSN: u64 = 1;
/// Conservative base CU cost per external syscall invocation (`CALL src=0`).
pub const AGAVE_CU_PER_SYSCALL: u64 = 100;
/// Maximum static trip count accepted for bounded countdown loops by the verifier.
pub const MAX_VERIFIED_LOOP_TRIP: u64 = 1024;

/// Verification summary returned by [`verify_sbpf_program`] and [`verify_sbpf_elf`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SbpfVerifyReport {
    pub insn_slots: usize,
    pub logical_insns: usize,
    pub frame_bytes: u64,
    pub max_stack_depth_observed: u64,
    pub syscall_count: usize,
    pub verified_bounded_loops: usize,
    pub cu_upper_bound: u64,
    pub elf_info: Option<SbpfElfInfo>,
}

fn check_r10_stack_access(
    off: i16,
    sz: SbpfMemSize,
    frame_bytes: u64,
    pc: usize,
    max_obs: &mut u64,
) -> Result<(), DangerSignal> {
    let off32 = i32::from(off);
    let end32 = off32 + i32::from(sz.bytes());
    let floor32 = -(frame_bytes as i32);
    if off32 >= 0 || end32 > 0 {
        return Err(mal_bin(format!(
            "pc {pc}: stack access [r10 {off32:+}] width {} escapes frame top",
            sz.bytes()
        )));
    }
    if off32 < -(SBPF_MAX_FRAME_BYTES as i32) || off32 < floor32 {
        return Err(mal_bin(format!(
            "pc {pc}: stack access [r10 {off32:+}] exceeds frame_bytes={frame_bytes} (max 512)"
        )));
    }
    let depth = off32.unsigned_abs() as u64;
    if depth > *max_obs {
        *max_obs = depth;
    }
    Ok(())
}

fn find_bounded_countdown_trip(
    insns: &[SbpfInsn],
    target: usize,
    latch_pc: usize,
    reg: u8,
    jmp_op: SbpfJmpOp,
    jmp_imm: i32,
    lddw_hi: &[bool],
) -> Option<(usize, u64)> {
    if !matches!(jmp_op, SbpfJmpOp::Jgt | SbpfJmpOp::Jne | SbpfJmpOp::Jsgt) || jmp_imm != 0 {
        return None;
    }
    // Check that the latch decrements `reg` by 1 right before or inside the loop
    // and nothing else in `target..=latch_pc` modifies `reg`.
    let mut dec_count = 0usize;
    for pc in target..latch_pc {
        if lddw_hi[pc] {
            continue;
        }
        let ins = insns[pc];
        let cls = ins.opc & 0x07;
        let writes_reg = matches!(cls, BPF_ALU | BPF_ALU64 | BPF_LDX) || ins.opc == OPC_LDDW;
        if writes_reg && ins.dst == reg {
            let is_dec1 = (ins.opc == (BPF_ALU64 | BPF_K | (SbpfAluOp::Sub as u8)) && ins.imm == 1)
                || (ins.opc == (BPF_ALU64 | BPF_K | (SbpfAluOp::Add as u8)) && ins.imm == -1);
            if !is_dec1 {
                return None;
            }
            dec_count += 1;
        }
        // Reject internal jumps inside the loop body that could bypass the decrement,
        // and reject calls that could clobber caller-saved counter registers (`r0..=r5`).
        let is_safe_syscall = ins.opc == OPC_CALL && ins.src == 0 && (6..=9).contains(&reg);
        if (cls == BPF_JMP || cls == BPF_JMP32) && ins.opc != OPC_EXIT && !is_safe_syscall {
            return None;
        }
    }
    if dec_count != 1 {
        return None;
    }
    // Walk backward from `target` to locate a static positive constant init of `reg`.
    let mut init_info: Option<(usize, u64)> = None;
    let mut p = target;
    while p > 0 {
        p -= 1;
        if lddw_hi[p] {
            continue;
        }
        let ins = insns[p];
        let cls = ins.opc & 0x07;
        let writes_reg = matches!(cls, BPF_ALU | BPF_ALU64 | BPF_LDX) || ins.opc == OPC_LDDW;
        if writes_reg && ins.dst == reg {
            if ins.opc == (BPF_ALU64 | BPF_K | (SbpfAluOp::Mov as u8)) && ins.imm > 0 {
                init_info = Some((p, ins.imm as u64));
            } else if ins.opc == OPC_LDDW
                && let Some(hi) = insns.get(p + 1)
            {
                let v = u64::from(ins.imm as u32) | (u64::from(hi.imm as u32) << 32);
                if v > 0 {
                    init_info = Some((p, v));
                }
            }
            break;
        }
        let is_safe_syscall = ins.opc == OPC_CALL && ins.src == 0 && (6..=9).contains(&reg);
        if (cls == BPF_JMP || cls == BPF_JMP32) && !is_safe_syscall {
            break;
        }
    }
    init_info.filter(|&(_, v)| v >= 1 && v <= MAX_VERIFIED_LOOP_TRIP)
}

/// Fail-closed verifier for raw sBPF bytecode bytes.
pub fn verify_sbpf_program(bytes: &[u8], frame_bytes: u64) -> Result<SbpfVerifyReport, DangerSignal> {
    if frame_bytes > SBPF_MAX_FRAME_BYTES {
        return Err(mal_bin(format!(
            "sBPF stack frame {frame_bytes} B exceeds Solana 512 B cap"
        )));
    }
    let insns = decode_sbpf_stream(bytes)?;
    let n = insns.len();
    let mut lddw_hi = vec![false; n];
    let mut node_cost = vec![0u64; n];
    let mut is_valid_pc = vec![false; n];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut logical_insns = 0usize;
    let mut syscall_count = 0usize;
    let mut max_obs = 0u64;
    let mut back_edges: BTreeMap<(usize, usize), (usize, u64)> = BTreeMap::new();
    let mut internal_calls: Vec<(usize, usize)> = Vec::new();

    // Pass 1: decode instructions, validate opcodes, registers, stack bounds, immediates.
    let mut pc = 0usize;
    while pc < n {
        is_valid_pc[pc] = true;
        let ins = insns[pc];
        logical_insns += 1;
        node_cost[pc] = AGAVE_CU_PER_INSN;

        if ins.opc == OPC_LDDW {
            if ins.dst >= SBPF_REG_COUNT {
                return Err(mal_bin(format!("pc {pc}: invalid dst register r{}", ins.dst)));
            }
            if ins.dst == R10_FP {
                return Err(mal_bin(format!("pc {pc}: illegal write to read-only r10 via LDDW")));
            }
            if ins.src != 0 || ins.off != 0 {
                return Err(mal_bin(format!("pc {pc}: non-zero src/off on LDDW")));
            }
            let hi = insns
                .get(pc + 1)
                .ok_or_else(|| mal_bin(format!("pc {pc}: truncated LDDW pair")))?;
            if hi.opc != 0x00 || hi.dst != 0 || hi.src != 0 || hi.off != 0 {
                return Err(mal_bin(format!("pc {pc}: malformed LDDW high slot")));
            }
            lddw_hi[pc + 1] = true;
            if pc + 2 >= n {
                return Err(mal_bin(format!("pc {pc}: fallthrough past end of .text after LDDW")));
            }
            succs[pc].push(pc + 2);
            pc += 2;
            continue;
        }

        let cls = ins.opc & 0x07;
        let src_is_reg = (ins.opc & BPF_X) != 0;
        if ins.dst >= SBPF_REG_COUNT || ins.src >= SBPF_REG_COUNT {
            return Err(mal_bin(format!(
                "pc {pc}: register out of range (dst=r{}, src=r{})",
                ins.dst, ins.src
            )));
        }

        match cls {
            BPF_ALU | BPF_ALU64 => {
                if ins.dst == R10_FP {
                    return Err(mal_bin(format!(
                        "pc {pc}: illegal write to read-only frame pointer r10"
                    )));
                }
                if !src_is_reg && ins.src != 0 {
                    return Err(mal_bin(format!("pc {pc}: non-zero src in K-mode ALU")));
                }
                let is_end = cls == BPF_ALU
                    && (ins.opc == (BPF_ALU | 0xD0 | BPF_K)
                        || ins.opc == (BPF_ALU | 0xD0 | BPF_X));
                if is_end {
                    if !matches!(ins.imm, 16 | 32 | 64) {
                        return Err(mal_bin(format!("pc {pc}: invalid endian width {}", ins.imm)));
                    }
                } else {
                    let op = SbpfAluOp::from_nibble(ins.opc)
                        .ok_or_else(|| mal_bin(format!("pc {pc}: invalid ALU opcode {:#04x}", ins.opc)))?;
                    if op == SbpfAluOp::Neg && (src_is_reg || ins.src != 0 || ins.imm != 0) {
                        return Err(mal_bin(format!("pc {pc}: malformed NEG instruction")));
                    }
                    if !src_is_reg && matches!(op, SbpfAluOp::Div | SbpfAluOp::Mod) && ins.imm == 0 {
                        return Err(mal_bin(format!("pc {pc}: division/modulo by immediate zero")));
                    }
                    if !src_is_reg && matches!(op, SbpfAluOp::Lsh | SbpfAluOp::Rsh | SbpfAluOp::Arsh) {
                        let bits = if cls == BPF_ALU64 { 64 } else { 32 };
                        if ins.imm < 0 || ins.imm >= bits {
                            return Err(mal_bin(format!(
                                "pc {pc}: shift immediate {} out of range 0..{bits}",
                                ins.imm
                            )));
                        }
                    }
                }
                if pc + 1 >= n {
                    return Err(mal_bin(format!("pc {pc}: fallthrough past end without EXIT")));
                }
                succs[pc].push(pc + 1);
            }
            BPF_LDX => {
                if (ins.opc & 0xE0) != BPF_MEM {
                    return Err(mal_bin(format!("pc {pc}: invalid LDX mode {:#04x}", ins.opc)));
                }
                let sz = SbpfMemSize::from_opcode(ins.opc)
                    .ok_or_else(|| mal_bin(format!("pc {pc}: invalid LDX size {:#04x}", ins.opc)))?;
                if ins.dst == R10_FP {
                    return Err(mal_bin(format!("pc {pc}: illegal LDX write to read-only r10")));
                }
                if ins.src == R10_FP {
                    check_r10_stack_access(ins.off, sz, frame_bytes, pc, &mut max_obs)?;
                }
                if pc + 1 >= n {
                    return Err(mal_bin(format!("pc {pc}: fallthrough past end without EXIT")));
                }
                succs[pc].push(pc + 1);
            }
            BPF_ST => {
                if (ins.opc & 0xE0) != BPF_MEM || ins.src != 0 {
                    return Err(mal_bin(format!("pc {pc}: invalid ST opcode {:#04x}", ins.opc)));
                }
                let sz = SbpfMemSize::from_opcode(ins.opc)
                    .ok_or_else(|| mal_bin(format!("pc {pc}: invalid ST size {:#04x}", ins.opc)))?;
                if ins.dst == R10_FP {
                    check_r10_stack_access(ins.off, sz, frame_bytes, pc, &mut max_obs)?;
                }
                if pc + 1 >= n {
                    return Err(mal_bin(format!("pc {pc}: fallthrough past end without EXIT")));
                }
                succs[pc].push(pc + 1);
            }
            BPF_STX => {
                if (ins.opc & 0xE0) != BPF_MEM {
                    return Err(mal_bin(format!("pc {pc}: invalid STX mode {:#04x}", ins.opc)));
                }
                let sz = SbpfMemSize::from_opcode(ins.opc)
                    .ok_or_else(|| mal_bin(format!("pc {pc}: invalid STX size {:#04x}", ins.opc)))?;
                if ins.dst == R10_FP {
                    check_r10_stack_access(ins.off, sz, frame_bytes, pc, &mut max_obs)?;
                }
                if pc + 1 >= n {
                    return Err(mal_bin(format!("pc {pc}: fallthrough past end without EXIT")));
                }
                succs[pc].push(pc + 1);
            }
            BPF_JMP | BPF_JMP32 => match ins.opc {
                OPC_EXIT => {
                    if ins.dst != 0 || ins.src != 0 || ins.off != 0 || ins.imm != 0 {
                        return Err(mal_bin(format!("pc {pc}: non-canonical EXIT encoding")));
                    }
                }
                OPC_JA => {
                    if ins.dst != 0 || ins.src != 0 || ins.imm != 0 {
                        return Err(mal_bin(format!("pc {pc}: non-canonical JA encoding")));
                    }
                    let tgt = (pc as i64) + 1 + i64::from(ins.off);
                    if tgt < 0 || tgt >= n as i64 {
                        return Err(mal_bin(format!("pc {pc}: JA target {tgt} out of bounds 0..{n}")));
                    }
                    let tu = tgt as usize;
                    if tu <= pc {
                        return Err(mal_bin(format!("pc {pc}: unguarded backward JA to pc {tu}")));
                    }
                    succs[pc].push(tu);
                }
                OPC_CALL => {
                    if ins.dst != 0 || ins.off != 0 {
                        return Err(mal_bin(format!("pc {pc}: malformed CALL encoding")));
                    }
                    if ins.src == 0 {
                        syscall_count += 1;
                        node_cost[pc] = AGAVE_CU_PER_SYSCALL;
                    } else if ins.src == 1 {
                        let tgt = (pc as i64) + 1 + i64::from(ins.imm);
                        if tgt < 0 || tgt >= n as i64 {
                            return Err(mal_bin(format!(
                                "pc {pc}: internal CALL target {tgt} out of bounds 0..{n}"
                            )));
                        }
                        internal_calls.push((pc, tgt as usize));
                    } else {
                        return Err(mal_bin(format!("pc {pc}: unsupported CALL src={}", ins.src)));
                    }
                    if pc + 1 >= n {
                        return Err(mal_bin(format!("pc {pc}: fallthrough past end after CALL")));
                    }
                    succs[pc].push(pc + 1);
                }
                _ => {
                    let op = SbpfJmpOp::from_nibble(ins.opc)
                        .ok_or_else(|| mal_bin(format!("pc {pc}: invalid JMP opcode {:#04x}", ins.opc)))?;
                    if !src_is_reg && ins.src != 0 {
                        return Err(mal_bin(format!("pc {pc}: non-zero src in K-mode JMP")));
                    }
                    if pc + 1 >= n {
                        return Err(mal_bin(format!("pc {pc}: conditional branch fallthrough past end")));
                    }
                    let tgt = (pc as i64) + 1 + i64::from(ins.off);
                    if tgt < 0 || tgt >= n as i64 {
                        return Err(mal_bin(format!("pc {pc}: branch target {tgt} out of bounds 0..{n}")));
                    }
                    let tu = tgt as usize;
                    succs[pc].push(pc + 1);
                    if tu <= pc {
                        let trip = if !src_is_reg && cls == BPF_JMP {
                            find_bounded_countdown_trip(&insns, tu, pc, ins.dst, op, ins.imm, &lddw_hi)
                        } else {
                            None
                        };
                        let Some(bound) = trip else {
                            return Err(mal_bin(format!(
                                "pc {pc}: unguarded backward branch to pc {tu}"
                            )));
                        };
                        back_edges.insert((pc, tu), bound);
                    } else {
                        succs[pc].push(tu);
                    }
                }
            },
            _ => {
                return Err(mal_bin(format!("pc {pc}: disallowed sBPF opcode {:#04x}", ins.opc)));
            }
        }
        pc += 1;
    }

    // Pass 2: verify no branch or internal call lands on an LDDW high word.
    for (u, edges) in succs.iter().enumerate() {
        for &v in edges {
            if lddw_hi[v] || !is_valid_pc[v] {
                return Err(mal_bin(format!("pc {u}: jump target pc {v} lands inside LDDW pair")));
            }
        }
    }
    for &(u, v) in &internal_calls {
        if lddw_hi[v] || !is_valid_pc[v] {
            return Err(mal_bin(format!("pc {u}: internal call target pc {v} lands inside LDDW pair")));
        }
        if v <= u {
            return Err(mal_bin(format!("pc {u}: recursive or backward internal call to pc {v}")));
        }
    }
    for &(_, tu) in back_edges.keys() {
        if lddw_hi[tu] || !is_valid_pc[tu] {
            return Err(mal_bin(format!("backward branch target pc {tu} lands inside LDDW pair")));
        }
    }
    // Enforce init-dominated single-entry bounded loops: no external jump or internal call
    // may enter `(init_pc + 1)..=latch`, allowing only immediate non-JA fallthrough along
    // `init_pc..=target`.
    for (&(latch, target), &(init_pc, _)) in &back_edges {
        for (u, edges) in succs.iter().enumerate() {
            if u >= target && u <= latch {
                continue;
            }
            for &v in edges {
                if v > init_pc && v <= latch {
                    let is_fallthrough = u >= init_pc
                        && u < target
                        && v <= target
                        && insns[u].opc != OPC_JA
                        && (u + 1 == v || (insns[u].opc == OPC_LDDW && u + 2 == v));
                    if !is_fallthrough {
                        return Err(mal_bin(format!(
                            "pc {u}: external jump into bounded loop init-cone {}..={latch} at pc {v}",
                            init_pc + 1
                        )));
                    }
                }
            }
        }
        for &(u, v) in &internal_calls {
            if v > init_pc && v <= latch {
                return Err(mal_bin(format!(
                    "pc {u}: internal call into bounded loop init-cone {}..={latch} at pc {v}",
                    init_pc + 1
                )));
            }
        }
    }

    // Pass 3: reachability check from pc=0 and topological longest-path CU DP.
    let mut visited = BTreeSet::new();
    let mut stack = vec![0usize];
    while let Some(u) = stack.pop() {
        if !visited.insert(u) {
            continue;
        }
        for &v in &succs[u] {
            stack.push(v);
        }
    }
    let mut has_exit = false;
    for &u in &visited {
        if insns[u].opc == OPC_EXIT {
            has_exit = true;
        }
    }
    if !has_exit {
        return Err(mal_bin("sBPF program has no reachable EXIT (0x95) instruction"));
    }

    // Map each verified bounded loop `(latch, target) -> trip` to extra CU over its body.
    let mut loop_extra: BTreeMap<usize, u64> = BTreeMap::new();
    for (&(latch, target), &(_, trip)) in &back_edges {
        if visited.contains(&latch) {
            let mut body_cu = 0u64;
            for p in target..=latch {
                if is_valid_pc[p] {
                    body_cu = body_cu.saturating_add(node_cost[p]);
                }
            }
            // Latch executes `trip` times total: 1 base pass already counted in DP + (trip - 1) repeats.
            let extra = trip.saturating_sub(1).saturating_mul(body_cu);
            *loop_extra.entry(latch).or_insert(0) += extra;
        }
    }

    // Forward DAG DP (every edge in `succs` is strictly forward `v > u`).
    let mut dp = vec![0u64; n];
    dp[0] = node_cost[0].saturating_add(loop_extra.get(&0).copied().unwrap_or(0));
    let mut cu_upper_bound = dp[0];
    for u in 0..n {
        if !visited.contains(&u) {
            continue;
        }
        let here = dp[u];
        if insns[u].opc == OPC_EXIT && here > cu_upper_bound {
            cu_upper_bound = here;
        }
        for &v in &succs[u] {
            let cand = here
                .saturating_add(node_cost[v])
                .saturating_add(loop_extra.get(&v).copied().unwrap_or(0));
            if cand > dp[v] {
                dp[v] = cand;
            }
        }
    }
    // Charge internal forward calls conservatively by adding callee worst-case CU.
    for &(u, tgt) in &internal_calls {
        if visited.contains(&u) {
            let mut callee_max = 0u64;
            for p in tgt..n {
                if is_valid_pc[p] {
                    callee_max = callee_max
                        .saturating_add(node_cost[p])
                        .saturating_add(loop_extra.get(&p).copied().unwrap_or(0));
                    if insns[p].opc == OPC_EXIT {
                        break;
                    }
                }
            }
            cu_upper_bound = cu_upper_bound.saturating_add(callee_max);
        }
    }

    Ok(SbpfVerifyReport {
        insn_slots: n,
        logical_insns,
        frame_bytes,
        max_stack_depth_observed: max_obs,
        syscall_count,
        verified_bounded_loops: back_edges.len(),
        cu_upper_bound,
        elf_info: None,
    })
}

/// Parses and fail-closed verifies a complete Solana sBPF `ELF64` shared object.
pub fn verify_sbpf_elf(elf_bytes: &[u8], frame_bytes: u64) -> Result<SbpfVerifyReport, DangerSignal> {
    let info = parse_sbpf_elf(elf_bytes)?;
    let mut rep = verify_sbpf_program(&info.text_bytes, frame_bytes)?;
    rep.elf_info = Some(info);
    Ok(rep)
}
