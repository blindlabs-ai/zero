//! ELF64 `.text` extraction and untrusted-witness structural validation.

use std::collections::{BTreeMap, BTreeSet};

use crate::asm::elf64::{find_text_offset_in_elf, verify_elf64_executable};
use crate::ir::{ElemTy, Function, NodeId, Op};
use crate::tv::bisim::ops::online_mutate::locate_rel_text_span;
use crate::tv::smt2::TvError;
use crate::tv::x86_decode::decode::decode_insn;
use crate::tv::x86_decode::{DecodedInsn, X86Op};

use super::emit::{abi_gpr_or_stack_loc, expected_abi_returns};
use super::schema::{UntrustedWitness, WitnessBlockSpan, WitnessLoc};

pub(super) fn extract_elf_text(elf: &[u8]) -> Result<&[u8], TvError> {
    if elf.len() < 64 || !elf.starts_with(b"\x7fELF") {
        return Err(TvError::LoweringStructure(
            "invalid ELF64 header".to_owned(),
        ));
    }
    let e_type = u16::from_le_bytes([elf[16], elf[17]]);
    let (off, len) = match e_type {
        1 => locate_rel_text_span(elf)?,
        2 => {
            let sum = verify_elf64_executable(elf)
                .map_err(|e| TvError::LoweringStructure(format!("bad ET_EXEC: {e:?}")))?;
            let off = find_text_offset_in_elf(elf)
                .map_err(|e| TvError::LoweringStructure(format!("missing .text: {e:?}")))?;
            (off, sum.text_size as usize)
        }
        _ => {
            return Err(TvError::LoweringStructure(format!(
                "bad ELF e_type {e_type}"
            )));
        }
    };
    let end = off
        .checked_add(len)
        .filter(|&e| e <= elf.len())
        .ok_or_else(|| TvError::LoweringStructure(".text exceeds ELF bounds".to_owned()))?;
    Ok(&elf[off..end])
}

pub(super) fn validate_abi_against_ir(ir: &Function, w: &UntrustedWitness) -> Result<(), TvError> {
    let mut used_bufs = BTreeSet::new();
    for p in &ir.params {
        if let Some(b) = p.buf {
            used_bufs.insert(b);
        }
    }
    for n in &ir.nodes {
        match n.op {
            Op::BufPtr(b)
            | Op::Load { buf: b, .. }
            | Op::Store { buf: b, .. }
            | Op::Alloc { buf: b, .. }
            | Op::Free { buf: b, .. }
            | Op::Init { buf: b, .. }
            | Op::CheckGen { buf: b, .. } => {
                used_bufs.insert(b);
            }
            _ => {}
        }
    }
    let ptr_map: BTreeMap<u8, WitnessLoc> = w.abi.buf_ptrs.iter().copied().collect();
    let len_map: BTreeMap<u8, WitnessLoc> = w.abi.buf_lens.iter().copied().collect();
    if ptr_map.len() != w.abi.buf_ptrs.len() || len_map.len() != w.abi.buf_lens.len() {
        return Err(TvError::LoweringStructure(
            "duplicate buffer ABI entries".to_owned(),
        ));
    }
    for &b in &used_bufs {
        if !ptr_map.contains_key(&b) {
            return Err(TvError::LoweringStructure(format!(
                "missing ABI buf_ptr[{b}]"
            )));
        }
    }
    let mut abi_idx = 0usize;
    for b_id in 0..ir.bufs.len() {
        let b = b_id as u8;
        if let Some(&loc) = ptr_map.get(&b) {
            let exp = abi_gpr_or_stack_loc(abi_idx);
            if loc != exp {
                return Err(TvError::LoweringStructure(format!(
                    "ABI buf_ptr[{b}] mismatch"
                )));
            }
            abi_idx += 1;
        }
        if ir.bufs[b_id].known_len().is_none() {
            let got = len_map
                .get(&b)
                .copied()
                .ok_or_else(|| TvError::LoweringStructure(format!("missing buf_len[{b}]")))?;
            if got != abi_gpr_or_stack_loc(abi_idx) {
                return Err(TvError::LoweringStructure(format!(
                    "ABI buf_len[{b}] mismatch"
                )));
            }
            abi_idx += 1;
        } else if len_map.contains_key(&b) {
            return Err(TvError::LoweringStructure(format!(
                "unexpected buf_len[{b}]"
            )));
        }
    }
    let (mut exp_scalars, mut xmm_idx) = (Vec::new(), 0u8);
    for (idx, &arg_id) in ir.regions[ir.root_region].arguments.iter().enumerate() {
        let node = &ir.nodes[arg_id];
        if ir.params.get(idx).and_then(|p| p.buf).is_some() || node.ty.is_mem_token() {
            continue;
        }
        let loc = if node.ty == ElemTy::F32 {
            let l = WitnessLoc::Xmm(xmm_idx);
            xmm_idx += 1;
            l
        } else {
            let l = abi_gpr_or_stack_loc(abi_idx);
            abi_idx += 1;
            l
        };
        exp_scalars.push((arg_id, node.ty, loc));
    }
    if w.abi.scalar_params != exp_scalars || w.abi.returns != expected_abi_returns(ir) {
        return Err(TvError::LoweringStructure(
            "witness ABI disagrees with IR".to_owned(),
        ));
    }
    Ok(())
}

pub(super) fn validate_coverage_and_decode<'a>(
    ir: &Function,
    text: &[u8],
    w: &'a UntrustedWitness,
) -> Result<BTreeMap<usize, &'a WitnessBlockSpan>, TvError> {
    if w.code_len == 0
        || w.code_len > text.len()
        || w.entry_pc >= w.code_len
        || w.blocks.is_empty()
        || w.steps.is_empty()
    {
        return Err(TvError::LoweringStructure(
            "invalid witness bounds".to_owned(),
        ));
    }
    let mut blk_map = BTreeMap::new();
    let mut blk_cursor = 0usize;
    for blk in &w.blocks {
        if blk.pc_start != blk_cursor || blk.pc_end < blk.pc_start || blk.pc_end > w.code_len {
            return Err(TvError::LoweringStructure(format!(
                "non-contiguous block {}",
                blk.block_id
            )));
        }
        if blk_map.insert(blk.block_id, blk).is_some() {
            return Err(TvError::LoweringStructure(format!(
                "duplicate block {}",
                blk.block_id
            )));
        }
        blk_cursor = blk.pc_end;
    }
    if blk_cursor != w.code_len {
        return Err(TvError::LoweringStructure(format!(
            "blocks end {blk_cursor} != {}",
            w.code_len
        )));
    }
    let mut step_cursor = 0usize;
    let mut decoded_blocks: BTreeMap<usize, Vec<(usize, DecodedInsn)>> = BTreeMap::new();
    for (idx, st) in w.steps.iter().enumerate() {
        if st.step_idx != idx
            || st.pc_start != step_cursor
            || st.pc_end <= st.pc_start
            || st.pc_end > w.code_len
        {
            return Err(TvError::LoweringStructure(format!("step {idx} bad span")));
        }
        let blk = blk_map
            .get(&st.block_id)
            .ok_or_else(|| TvError::LoweringStructure(format!("unknown blk {}", st.block_id)))?;
        if st.pc_start < blk.pc_start || st.pc_end > blk.pc_end {
            return Err(TvError::LoweringStructure(format!(
                "step {idx} outside block {}",
                blk.block_id
            )));
        }
        let mut pc = st.pc_start;
        while pc < st.pc_end {
            let insn = decode_insn(text, pc)?;
            if matches!(insn.op, X86Op::Evex(_)) {
                return Err(TvError::UnsupportedIr(
                    "EVEX outside local AVX2 bisim".to_owned(),
                ));
            }
            let npc = insn.next_pc;
            decoded_blocks
                .entry(blk.block_id)
                .or_default()
                .push((pc, insn));
            pc = npc;
        }
        if pc != st.pc_end {
            return Err(TvError::LoweringStructure(format!(
                "step {idx} decoded pc {pc} != {}",
                st.pc_end
            )));
        }
        step_cursor = st.pc_end;
    }
    if step_cursor != w.code_len {
        return Err(TvError::LoweringStructure(format!(
            "steps end {step_cursor} != {}",
            w.code_len
        )));
    }
    for blk in &w.blocks {
        let Some(insns) = decoded_blocks.get(&blk.block_id) else {
            continue;
        };
        for &(pc, ref insn) in insns {
            if let X86Op::Jmp { target } | X86Op::Jcc { target, .. } = insn.op {
                let is_succ = target < w.code_len
                    && blk
                        .succs
                        .iter()
                        .any(|&sid| blk_map.get(&sid).is_some_and(|sb| sb.pc_start == target));
                let is_intra_fwd = target > pc
                    && target < blk.pc_end
                    && insns.iter().any(|&(ipc, _)| ipc == target);
                if !is_succ && !is_intra_fwd {
                    return Err(TvError::LoweringStructure(format!(
                        "branch pc {pc}->{target} not in succs"
                    )));
                }
            }
        }
    }
    for (i, blk) in w.blocks.iter().enumerate() {
        let last = decoded_blocks
            .get(&blk.block_id)
            .and_then(|v| v.last())
            .map(|(_, d)| &d.op);
        if !matches!(last, Some(X86Op::Ret | X86Op::Jmp { .. }))
            && let Some(nxt) = w.blocks.get(i + 1)
            && !blk.succs.contains(&nxt.block_id)
        {
            return Err(TvError::LoweringStructure(format!(
                "block {} missing fallthrough",
                blk.block_id
            )));
        }
    }
    validate_cutpoints(ir, w, &blk_map, &decoded_blocks)?;
    Ok(blk_map)
}

fn validate_cutpoints(
    ir: &Function,
    w: &UntrustedWitness,
    blk_map: &BTreeMap<usize, &WitnessBlockSpan>,
    decoded_blocks: &BTreeMap<usize, Vec<(usize, DecodedInsn)>>,
) -> Result<(), TvError> {
    let theta_ids: BTreeSet<NodeId> = ir
        .nodes
        .iter()
        .filter_map(|n| matches!(n.op, Op::Theta { .. }).then_some(n.id))
        .collect();
    if w.loop_cutpoints.len() != theta_ids.len() {
        return Err(TvError::LoweringStructure(
            "cutpoint count != IR Theta count".to_owned(),
        ));
    }
    let mut seen_t = BTreeSet::new();
    for cp in &w.loop_cutpoints {
        if !theta_ids.contains(&cp.theta_node) || !seen_t.insert(cp.theta_node) {
            return Err(TvError::LoweringStructure(
                "invalid or duplicate cutpoint".to_owned(),
            ));
        }
        let Op::Theta { inputs, body, .. } = &ir.nodes[cp.theta_node].op else {
            unreachable!()
        };
        let breg = &ir.regions[*body];
        if cp.body_region != *body
            || cp.cont_pred_node != breg.results[0]
            || cp.carry_slots.len() != inputs.len()
        {
            return Err(TvError::LoweringStructure(
                "cutpoint Theta mismatch".to_owned(),
            ));
        }
        for (j, slot) in cp.carry_slots.iter().enumerate() {
            let aid = breg.arguments[j];
            if slot.slot_idx != j
                || slot.init_node != inputs[j]
                || slot.arg_node != aid
                || slot.result_node != breg.results[j + 1]
                || slot.elem_ty != ir.nodes[aid].ty
            {
                return Err(TvError::LoweringStructure(format!(
                    "cutpoint slot {j} mismatch"
                )));
            }
            if !slot.elem_ty.is_mem_token() && matches!(slot.loc, WitnessLoc::Imm(_)) {
                let has_vec_or_multi_hdr = w.blocks.iter().filter(|b| b.is_loop_header).count() > 1
                    || decoded_blocks.values().flatten().any(|(_, d)| {
                        matches!(
                            d.op,
                            X86Op::VexLoad { .. }
                                | X86Op::VexVecAlu { .. }
                                | X86Op::VexPsadbw { .. }
                        )
                    });
                if !has_vec_or_multi_hdr {
                    return Err(TvError::LoweringStructure(format!("slot {j} has Imm loc")));
                }
            }
        }
        let hdr = blk_map
            .get(&cp.header_block_id)
            .ok_or_else(|| TvError::LoweringStructure("missing header blk".to_owned()))?;
        if cp.header_pc != hdr.pc_start || !blk_map.contains_key(&cp.exit_block_id) {
            return Err(TvError::LoweringStructure(
                "cutpoint bad header/exit".to_owned(),
            ));
        }
    }
    if theta_ids.is_empty() {
        for insns in decoded_blocks.values() {
            for &(pc, ref insn) in insns {
                if let X86Op::Jmp { target } | X86Op::Jcc { target, .. } = insn.op
                    && target <= pc
                {
                    return Err(TvError::LoweringStructure(format!(
                        "back-edge {pc}->{target} without cutpoint"
                    )));
                }
            }
        }
    }
    Ok(())
}
