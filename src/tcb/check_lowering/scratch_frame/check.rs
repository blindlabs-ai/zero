use std::collections::BTreeSet;

use zero_ir::*;

use super::super::reg_alloc::instr_dst;
use super::super::scratch_bounds::{compute_cfg_gpr_bounds, step_gpr_bounds};
use super::super::{fail_bin, fail_ref};
use super::decode::*;
use super::*;

const MAX_UNPROBED_SCRATCH_FRAME_BYTES: u32 = 16_384;
const MAX_PROBED_STACK_BYTES: u32 = 131_072;
const STACK_PROBE_PAGE_BYTES: u32 = 4_096;

/// Returns `true` if `EquivWitness` activates an aligned scratch frame.
fn has_scratch_frame(equiv: &EquivWitness) -> bool {
    if has_scratch_buf_in_blocks(&equiv.blocks) {
        return true;
    }
    if !matches!(
        equiv.profile,
        ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512
    ) {
        return false;
    }
    for blk in &equiv.blocks {
        let mut off = 0usize;
        for instr in &blk.instrs {
            if let Some(slice) = instr_slice(equiv, blk, off, instr.byte_len)
                && (is_and_rsp_neg32(slice) || is_mov_rsp_rbp(slice))
            {
                return true;
            }
            off += usize::from(instr.byte_len);
        }
    }
    false
}

/// Checks all four VETO-1 aligned scratch-frame invariants and all `[rsp + disp]` /
/// `[rsp + idx + disp]` bounds when a scratch frame or sentinel `buf = u8::MAX` is present.
pub(in crate::tcb::check_lowering) fn check_scratch_frame(
    func: &Function,
    equiv: &EquivWitness,
) -> Result<(), DangerSignal> {
    if !has_scratch_frame(equiv) {
        return Ok(());
    }
    if !matches!(
        equiv.profile,
        ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512
    ) {
        return Err(fail_bin(
            "sentinel scratch frame (buf = u8::MAX) requires x86_64 profile",
        ));
    }
    if func.bufs.len() >= usize::from(u8::MAX) {
        return Err(fail_ref(
            0,
            format!(
                "scratch frame sentinel u8::MAX requires func.bufs.len() < 255, got {}",
                func.bufs.len()
            ),
        ));
    }
    if !equiv.reg_map.stack_slots.is_empty() || equiv.reg_map.spills > 0 {
        return Err(fail_ref(
            0,
            "scratch frame forbids cold stack_slots / spills (must be disjoint)",
        ));
    }
    let frame_bytes = equiv.reg_map.frame_bytes;
    if !(32..=MAX_PROBED_STACK_BYTES).contains(&frame_bytes) || frame_bytes % 32 != 0 {
        return Err(fail_bin(format!(
            "scratch frame_bytes {frame_bytes} must satisfy 32 <= frame_bytes <= {MAX_PROBED_STACK_BYTES} and % 32 == 0"
        )));
    }

    // Invariant (i): exact aligned prologue (with unrolled 4 KiB stack probes when > 16 KiB)
    // ONLY at blocks[0] entry.
    let blk0 = equiv
        .blocks
        .first()
        .ok_or_else(|| fail_bin("scratch frame missing blocks[0]"))?;
    if blk0.instrs.len() < 4 {
        return Err(fail_bin(
            "scratch frame blocks[0] too short for aligned prologue",
        ));
    }
    let mut b0_slices = Vec::with_capacity(blk0.instrs.len());
    let mut off0 = 0usize;
    for instr in &blk0.instrs {
        let s = instr_slice(equiv, blk0, off0, instr.byte_len)
            .ok_or_else(|| fail_bin("blocks[0] instruction slice out of bounds"))?;
        b0_slices.push(s);
        off0 += usize::from(instr.byte_len);
    }
    for idx in 0..3 {
        if blk0.instrs[idx].op != MachineOp::NopMarker {
            return Err(fail_bin(format!(
                "scratch frame blocks[0][{idx}] must be MachineOp::NopMarker"
            )));
        }
    }
    if b0_slices[0] != [0x55] {
        return Err(fail_bin(
            "scratch frame blocks[0][0] must be push rbp (0x55)",
        ));
    }
    if !is_mov_rbp_rsp(b0_slices[1]) {
        return Err(fail_bin("scratch frame blocks[0][1] must be mov rbp, rsp"));
    }
    if !is_and_rsp_neg32(b0_slices[2]) {
        return Err(fail_bin("scratch frame blocks[0][2] must be and rsp, -32"));
    }

    let mut entry_end = 3usize;
    if frame_bytes <= MAX_UNPROBED_SCRATCH_FRAME_BYTES {
        if blk0.instrs[entry_end].op != MachineOp::NopMarker
            || decode_sub_rsp_imm(b0_slices[entry_end]) != Some(frame_bytes)
        {
            return Err(fail_bin(format!(
                "scratch frame blocks[0][3] must be sub rsp, {frame_bytes}"
            )));
        }
        entry_end += 1;
    } else {
        let pages = (frame_bytes / STACK_PROBE_PAGE_BYTES) as usize;
        let rem = frame_bytes % STACK_PROBE_PAGE_BYTES;
        let needed = 3 + pages * 2 + usize::from(rem > 0);
        if blk0.instrs.len() < needed {
            return Err(fail_bin(format!(
                "probed scratch frame ({frame_bytes} B) missing unrolled 4 KiB probe NopMarkers"
            )));
        }
        for page_idx in 0..pages {
            if blk0.instrs[entry_end].op != MachineOp::NopMarker
                || b0_slices[entry_end] != [0x48, 0x81, 0xEC, 0x00, 0x10, 0x00, 0x00]
            {
                return Err(fail_bin(format!(
                    "probed scratch frame page {page_idx} missing sub rsp, 4096 (48 81 EC 00 10 00 00)"
                )));
            }
            if blk0.instrs[entry_end + 1].op != MachineOp::NopMarker
                || b0_slices[entry_end + 1] != [0x48, 0x89, 0x2C, 0x24]
            {
                return Err(fail_bin(format!(
                    "probed scratch frame page {page_idx} missing mov [rsp], rbp (48 89 2C 24)"
                )));
            }
            entry_end += 2;
        }
        if rem > 0 {
            if blk0.instrs[entry_end].op != MachineOp::NopMarker
                || decode_sub_rsp_imm(b0_slices[entry_end]) != Some(rem)
            {
                return Err(fail_bin(format!(
                    "probed scratch frame missing trailing sub rsp, {rem}"
                )));
            }
            entry_end += 1;
        }
    }

    // Parse optional callee-saved GPR saves `[rsp + disp]` immediately after stack allocation.
    let callee_hw_set: BTreeSet<u8> = equiv
        .reg_map
        .callee_saved
        .iter()
        .filter_map(|&r| phys_reg_to_hw_gpr(r))
        .collect();
    let mut saved_cs: Vec<(u8, i32)> = Vec::new();
    while entry_end < blk0.instrs.len() {
        if blk0.instrs[entry_end].op != MachineOp::NopMarker {
            break;
        }
        let Some((is_store, hw_cs, disp)) = decode_callee_save_rsp_mem(b0_slices[entry_end]) else {
            break;
        };
        if !is_store || !callee_hw_set.contains(&hw_cs) {
            return Err(fail_bin(
                "scratch frame prologue callee-save store for unreserved/non-callee GPR",
            ));
        }
        if disp < 0 || disp % 8 != 0 || (disp as u32) + 8 > frame_bytes {
            return Err(fail_bin(format!(
                "scratch frame callee-save disp {disp} out of [0, {frame_bytes})"
            )));
        }
        if saved_cs.iter().any(|&(r, d)| r == hw_cs || d == disp) {
            return Err(fail_bin(
                "duplicate scratch frame callee-save slot/register",
            ));
        }
        saved_cs.push((hw_cs, disp));
        entry_end += 1;
    }
    let panel_limit: u32 = saved_cs
        .iter()
        .map(|&(_, d)| d as u32)
        .min()
        .unwrap_or(frame_bytes);

    // Check RBP immutability in RegMap (Invariant ii) and StackArgLoad compatibility (Invariant iv).
    for (&nid, &reg) in &equiv.reg_map.assignments {
        if reg == PhysReg::gpr(LOGICAL_RBP) {
            return Err(fail_ref(
                nid,
                "scratch frame forbids assigning RBP in RegMap",
            ));
        }
    }
    for (&buf, &reg) in &equiv.reg_map.buf_regs {
        if reg == PhysReg::gpr(LOGICAL_RBP) {
            return Err(fail_ref(
                usize::from(buf),
                "scratch frame forbids assigning RBP as buf_reg",
            ));
        }
    }
    if equiv.reg_map.scratch_gpr == Some(PhysReg::gpr(LOGICAL_RBP)) {
        return Err(fail_ref(0, "scratch frame forbids RBP as scratch_gpr"));
    }
    for &(nid, _, reg) in &equiv.reg_map.hoisted_consts {
        if reg == PhysReg::gpr(LOGICAL_RBP) {
            return Err(fail_ref(nid, "scratch frame forbids RBP in hoisted_consts"));
        }
    }
    for (rid, moves) in &equiv.reg_map.loop_back_edges {
        for mv in moves {
            if mv.dst == PhysReg::gpr(LOGICAL_RBP) || mv.src == PhysReg::gpr(LOGICAL_RBP) {
                return Err(fail_ref(
                    *rid,
                    "scratch frame forbids RBP in loop_back_edges",
                ));
            }
        }
    }

    verify_body_and_epilogues(equiv, entry_end, &saved_cs)?;
    verify_scratch_mem_bounds(equiv, panel_limit)
}

fn verify_body_and_epilogues(
    equiv: &EquivWitness,
    entry_end: usize,
    saved_cs: &[(u8, i32)],
) -> Result<(), DangerSignal> {
    // Scan every block for Invariant (i) uniqueness, (ii) body RBP/RSP immutability, (iii) Ret epilogue.
    let mut epilogue_ranges: Vec<(usize, usize)> =
        vec![(usize::MAX, usize::MAX); equiv.blocks.len()];
    for (bi, blk) in equiv.blocks.iter().enumerate() {
        let mut slices = Vec::with_capacity(blk.instrs.len());
        let mut off = 0usize;
        for instr in &blk.instrs {
            let s = instr_slice(equiv, blk, off, instr.byte_len)
                .ok_or_else(|| fail_bin("instruction slice out of bounds"))?;
            slices.push(s);
            off += usize::from(instr.byte_len);
        }

        if let Some(ret_pos) = blk
            .instrs
            .iter()
            .position(|i| matches!(i.op, MachineOp::Ret { .. }))
        {
            if ret_pos + 1 != blk.instrs.len() {
                return Err(fail_bin("MachineOp::Ret must be last instruction in block"));
            }
            if ret_pos < 2
                || blk.instrs[ret_pos - 1].op != MachineOp::NopMarker
                || slices[ret_pos - 1] != [0x5D]
                || blk.instrs[ret_pos - 2].op != MachineOp::NopMarker
                || !is_mov_rsp_rbp(slices[ret_pos - 2])
            {
                return Err(fail_bin(
                    "scratch frame Ret must be immediately preceded by mov rsp, rbp; pop rbp",
                ));
            }
            let mut ep_start = ret_pos - 2;
            if ep_start > 0
                && blk.instrs[ep_start - 1].op == MachineOp::NopMarker
                && slices[ep_start - 1] == [0xC5, 0xF8, 0x77]
            {
                ep_start -= 1;
            }
            let mut restored = Vec::new();
            while ep_start > 0 && blk.instrs[ep_start - 1].op == MachineOp::NopMarker {
                let Some((is_store, hw_cs, disp)) =
                    decode_callee_save_rsp_mem(slices[ep_start - 1])
                else {
                    break;
                };
                if is_store || !saved_cs.contains(&(hw_cs, disp)) {
                    return Err(fail_bin(
                        "scratch frame epilogue callee-save restore mismatch",
                    ));
                }
                restored.push((hw_cs, disp));
                ep_start -= 1;
            }
            if restored.len() != saved_cs.len()
                || saved_cs.iter().any(|pair| !restored.contains(pair))
            {
                return Err(fail_bin(
                    "scratch frame Ret epilogue missing callee-save register restore",
                ));
            }
            epilogue_ranges[bi] = (ep_start, blk.instrs.len());
        }

        let body_start = if bi == 0 { entry_end } else { 0 };
        let body_end = epilogue_ranges[bi].0.min(blk.instrs.len());
        if body_start > body_end {
            return Err(fail_bin(
                "scratch frame prologue overlaps epilogue without body boundary",
            ));
        }
        for (ii, instr) in blk.instrs.iter().enumerate() {
            let nid = instr.source_node.unwrap_or(0);
            if instr_dst(&instr.op) == Some(PhysReg::gpr(LOGICAL_RBP)) {
                return Err(fail_ref(nid, "scratch frame forbids writing RBP in body"));
            }
            if ii >= body_start && ii < body_end {
                if scalar_writes_rsp_or_rbp(slices[ii]).map_err(fail_bin)? {
                    return Err(fail_ref(
                        nid,
                        "scratch frame forbids modifying RSP or RBP in function body",
                    ));
                }
                if is_and_rsp_neg32(slices[ii])
                    || is_mov_rbp_rsp(slices[ii])
                    || is_mov_rsp_rbp(slices[ii])
                    || decode_sub_rsp_imm(slices[ii]).is_some()
                {
                    return Err(fail_bin(
                        "scratch frame prologue/epilogue opcode disallowed in function body",
                    ));
                }
                if instr.op == MachineOp::NopMarker && !is_allowed_body_nop_marker(slices[ii]) {
                    return Err(fail_bin(
                        "scratch frame body NopMarker must be NOP, vzeroupper, or valid prefetcht0",
                    ));
                }
                if matches!(
                    instr.op,
                    MachineOp::Jump { target_block: 0 }
                        | MachineOp::BranchIf {
                            target_block: 0,
                            ..
                        }
                        | MachineOp::CmpBranch {
                            target_block: 0,
                            ..
                        }
                ) {
                    return Err(fail_bin(
                        "scratch frame forbids control-flow edge targeting entry block 0",
                    ));
                }
                if matches!(
                    instr.op,
                    MachineOp::SpillStore { .. } | MachineOp::SpillLoad { .. }
                ) {
                    return Err(fail_ref(
                        nid,
                        "scratch frame forbids SpillStore/SpillLoad instructions",
                    ));
                }
                if let MachineOp::Store { buf, .. } = &instr.op
                    && *buf != u8::MAX
                {
                    let mem = decode_mem_access(slices[ii]).map_err(fail_bin)?;
                    if mem.hw_base == HW_RSP || mem.hw_base == HW_RBP {
                        return Err(fail_ref(
                            nid,
                            "non-scratch Store cannot target RSP or RBP in scratch-frame function",
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

fn verify_scratch_mem_bounds(equiv: &EquivWitness, panel_limit: u32) -> Result<(), DangerSignal> {
    // Verify all [rsp + disp] and [rsp + idx + disp] accesses for buf == u8::MAX.
    let cfg_bounds = compute_cfg_gpr_bounds(equiv)?;
    for (bi, blk) in equiv.blocks.iter().enumerate() {
        let mut cur_bounds = match cfg_bounds[bi] {
            Some(b) => b,
            None => continue, // unreachable dead block
        };
        let mut off = 0usize;
        for instr in &blk.instrs {
            let slice = instr_slice(equiv, blk, off, instr.byte_len)
                .ok_or_else(|| fail_bin("instruction slice out of bounds"))?;
            off += usize::from(instr.byte_len);
            let nid = instr.source_node.unwrap_or(0);
            match &instr.op {
                MachineOp::Load {
                    buf: u8::MAX,
                    idx,
                    elem_ty,
                    ..
                }
                | MachineOp::Store {
                    buf: u8::MAX,
                    idx,
                    elem_ty,
                    ..
                } => {
                    let mem = decode_mem_access(slice).map_err(fail_bin)?;
                    if mem.hw_base != HW_RSP {
                        return Err(fail_ref(
                            nid,
                            "sentinel buf=u8::MAX access must use RSP base",
                        ));
                    }
                    if mem.disp < 0 {
                        return Err(fail_ref(
                            nid,
                            format!("negative scratch disp {} disallowed", mem.disp),
                        ));
                    }
                    let disp_u64 = mem.disp as u64;
                    let width_u64 = u64::from(mem.access_bytes.max(u32::from(elem_ty.bytes())));
                    let panel_u64 = u64::from(panel_limit);
                    match (idx, mem.hw_index) {
                        (MachineOperand::Imm(0), None)
                        | (MachineOperand::Mem { index: None, .. }, None) => {
                            if let MachineOperand::Mem { disp: wd, .. } = idx
                                && *wd != mem.disp
                            {
                                return Err(fail_ref(nid, "scratch disp witness/bytes mismatch"));
                            }
                            if disp_u64.saturating_add(width_u64) > panel_u64 {
                                return Err(fail_ref(
                                    nid,
                                    format!(
                                        "constant scratch [rsp + {}] + {width_u64} exceeds panel_limit {panel_limit}",
                                        mem.disp
                                    ),
                                ));
                            }
                        }
                        (MachineOperand::Reg(idx_reg), Some(hw_idx))
                        | (
                            MachineOperand::Mem {
                                index: Some(idx_reg),
                                ..
                            },
                            Some(hw_idx),
                        ) => {
                            if phys_reg_to_hw_gpr(*idx_reg) != Some(hw_idx) {
                                return Err(fail_ref(
                                    nid,
                                    format!(
                                        "scratch index witness {idx_reg:?} disagrees with SIB index {hw_idx}"
                                    ),
                                ));
                            }
                            if mem.scale_shift != 0 && mem.scale_shift != elem_ty.scale_shift() {
                                return Err(fail_ref(
                                    nid,
                                    format!(
                                        "unexpected SIB scale_shift {} on scratch access",
                                        mem.scale_shift
                                    ),
                                ));
                            }
                            let Some(idx_hi) = cur_bounds[usize::from(idx_reg.index)] else {
                                return Err(fail_ref(
                                    nid,
                                    format!(
                                        "unguarded dynamic index {idx_reg:?} on scratch [rsp + idx + {}]",
                                        mem.disp
                                    ),
                                ));
                            };
                            let scaled_hi = idx_hi
                                .checked_shl(u32::from(mem.scale_shift))
                                .ok_or_else(|| fail_ref(nid, "scratch index scale overflow"))?;
                            let end = scaled_hi
                                .checked_add(disp_u64)
                                .and_then(|v| v.checked_add(width_u64))
                                .ok_or_else(|| fail_ref(nid, "scratch end offset overflow"))?;
                            if end > panel_u64 {
                                return Err(fail_ref(
                                    nid,
                                    format!(
                                        "guarded scratch max end {end} (idx_hi={idx_hi}, disp={}, width={width_u64}) exceeds panel_limit {panel_limit}",
                                        mem.disp
                                    ),
                                ));
                            }
                        }
                        _ => {
                            return Err(fail_ref(
                                nid,
                                "scratch MachineOperand::idx disagrees with encoded SIB index",
                            ));
                        }
                    }
                }
                _ => {}
            }
            step_gpr_bounds(&instr.op, &mut cur_bounds);
        }
    }
    Ok(())
}
