//! Untrusted witness emitter extracting `UntrustedWitness` from lowering data.

use std::collections::{BTreeMap, BTreeSet};

use crate::asm::LoweredFunction;
use crate::ir::{
    ArchProfile, BlockLoweringWitness, ElemTy, EquivWitness, Function, MachineOp, NodeId, Op,
    PhysReg, RegClass, RegionId,
};
use crate::tv::bisim::ops::online_mutate::phys_to_hw_gpr;
use crate::tv::smt2::TvError;
use crate::tv::x86_decode::decode::decode_insn;
use crate::tv::x86_decode::{RAX, RDX, X86_ABI_ARGS, X86Op};

use super::schema::{
    UntrustedWitness, WitnessAbiEntry, WitnessBlockSpan, WitnessCarrySlot, WitnessLoc,
    WitnessLoopCutpoint, WitnessNodeStep, WitnessStepKind,
};

pub fn emit_untrusted_witness(
    ir: &Function,
    lf: &LoweredFunction,
    equiv: &EquivWitness,
) -> Result<UntrustedWitness, TvError> {
    emit_inner(ir, Some(lf), equiv)
}

pub fn emit_untrusted_witness_from_equiv(
    ir: &Function,
    equiv: &EquivWitness,
) -> Result<UntrustedWitness, TvError> {
    emit_inner(ir, None, equiv)
}

pub(super) fn abi_gpr_or_stack_loc(abi_idx: usize) -> WitnessLoc {
    if let Some(&reg) = X86_ABI_ARGS.get(abi_idx) {
        WitnessLoc::Gpr(reg)
    } else {
        WitnessLoc::StackSlot((8 + 8 * (abi_idx - X86_ABI_ARGS.len())) as u16)
    }
}

pub(super) fn expected_abi_returns(ir: &Function) -> Vec<(ElemTy, WitnessLoc)> {
    let ret_tys: Vec<ElemTy> = ir
        .return_tys
        .iter()
        .copied()
        .filter(|t| !t.is_mem_token())
        .collect();
    if ret_tys.len() >= 2 && ret_tys[0] == ElemTy::F32 && ret_tys[1] == ElemTy::F32 {
        return vec![
            (ElemTy::F32, WitnessLoc::Xmm(0)),
            (ElemTy::F32, WitnessLoc::Xmm(0)),
        ];
    }
    ret_tys
        .iter()
        .take(2)
        .enumerate()
        .map(|(slot, &rty)| {
            let loc = if rty == ElemTy::F32 {
                WitnessLoc::Xmm(0)
            } else if slot == 0 || ret_tys[0] == ElemTy::F32 {
                WitnessLoc::Gpr(RAX)
            } else {
                WitnessLoc::Gpr(RDX)
            };
            (rty, loc)
        })
        .collect()
}

fn is_vector_node(
    ir: &Function,
    lf: Option<&LoweredFunction>,
    equiv: &EquivWitness,
    nid: NodeId,
) -> bool {
    if matches!(
        ir.nodes[nid].op,
        Op::Broadcast { .. } | Op::Shuffle { .. } | Op::NarrowPack { .. }
    ) || lf.is_some_and(|l| l.packed_info.is_some())
    {
        return true;
    }
    equiv.blocks.iter().flat_map(|b| &b.instrs).any(|mi| {
        mi.source_node == Some(nid)
            && matches!(
                mi.op,
                MachineOp::SimdPack { .. }
                    | MachineOp::SimdBroadcast { .. }
                    | MachineOp::SimdBroadcastConst { .. }
                    | MachineOp::SimdShuffle { .. }
                    | MachineOp::SimdFma { .. }
                    | MachineOp::SimdConstMask { .. }
            )
    })
}

fn phys_to_loc(pr: PhysReg, is_vec: bool, profile: ArchProfile) -> Result<WitnessLoc, TvError> {
    match pr.class {
        RegClass::Gpr => phys_to_hw_gpr(pr)
            .map(WitnessLoc::Gpr)
            .ok_or_else(|| TvError::LoweringStructure(format!("unmapped GPR {}", pr.index))),
        RegClass::Vec => {
            let max_v = if profile == ArchProfile::X86_64Avx512 {
                32
            } else {
                16
            };
            let idx = pr.index % max_v;
            Ok(if is_vec {
                WitnessLoc::Ymm(idx)
            } else {
                WitnessLoc::Xmm(idx)
            })
        }
    }
}

fn build_abi_entry(ir: &Function, equiv: &EquivWitness) -> WitnessAbiEntry {
    let (mut buf_ptrs, mut buf_lens, mut abi_idx) = (Vec::new(), Vec::new(), 0usize);
    for b_id in 0..ir.bufs.len() {
        let uses =
            equiv.reg_map.buf_regs.is_empty() || equiv.reg_map.buf_regs.contains_key(&(b_id as u8));
        if uses {
            buf_ptrs.push((b_id as u8, abi_gpr_or_stack_loc(abi_idx)));
            abi_idx += 1;
        }
        if ir.bufs[b_id].known_len().is_none() {
            buf_lens.push((b_id as u8, abi_gpr_or_stack_loc(abi_idx)));
            abi_idx += 1;
        }
    }
    let (mut scalar_params, mut xmm_idx) = (Vec::new(), 0u8);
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
        scalar_params.push((arg_id, node.ty, loc));
    }
    WitnessAbiEntry {
        buf_ptrs,
        buf_lens,
        scalar_params,
        returns: expected_abi_returns(ir),
        frame_bytes: equiv.reg_map.frame_bytes,
    }
}

fn build_node_locs(
    ir: &Function,
    lf: Option<&LoweredFunction>,
    equiv: &EquivWitness,
    abi: &WitnessAbiEntry,
) -> Result<BTreeMap<NodeId, WitnessLoc>, TvError> {
    let mut locs = BTreeMap::new();
    for (&nid, &pr) in &equiv.reg_map.assignments {
        let is_vec = is_vector_node(ir, lf, equiv, nid);
        locs.insert(nid, phys_to_loc(pr, is_vec, equiv.profile)?);
    }
    for (&nid, &slot) in &equiv.reg_map.stack_slots {
        locs.entry(nid).or_insert(WitnessLoc::StackSlot(slot));
    }
    for &(nid, _, pr) in &equiv.reg_map.hoisted_consts {
        let is_vec = is_vector_node(ir, lf, equiv, nid);
        locs.entry(nid)
            .or_insert(phys_to_loc(pr, is_vec, equiv.profile)?);
    }
    for node in &ir.nodes {
        match node.op {
            Op::BufPtr(b) => {
                if let Some(&pr) = equiv.reg_map.buf_regs.get(&b) {
                    locs.entry(node.id)
                        .or_insert(phys_to_loc(pr, false, equiv.profile)?);
                }
            }
            Op::SliceLen(b) => {
                if let Some(&pr) = equiv.reg_map.buf_len_regs.get(&b) {
                    locs.entry(node.id)
                        .or_insert(phys_to_loc(pr, false, equiv.profile)?);
                }
            }
            _ => {}
        }
    }
    for &(arg_id, _, loc) in &abi.scalar_params {
        locs.entry(arg_id).or_insert(loc);
    }
    Ok(locs)
}

fn infer_succs(
    blocks: &[BlockLoweringWitness],
    idx: usize,
    text: &[u8],
    pc_to_blk: &BTreeMap<usize, Vec<usize>>,
) -> Result<Vec<usize>, TvError> {
    let blk = &blocks[idx];
    let mut succs = BTreeSet::new();
    let mut ends_uncond = false;
    let end = blk.byte_offset + blk.byte_len;
    if blk.byte_len > 0 && text.len() >= end {
        let mut pc = blk.byte_offset;
        while pc < end {
            let insn = decode_insn(text, pc)?;
            match insn.op {
                X86Op::Jmp { target } => {
                    if let Some(ids) = pc_to_blk.get(&target) {
                        succs.extend(ids.iter().copied());
                    }
                    if insn.next_pc == end {
                        ends_uncond = true;
                    }
                }
                X86Op::Jcc { target, .. } => {
                    if let Some(ids) = pc_to_blk.get(&target) {
                        succs.extend(ids.iter().copied());
                    }
                }
                X86Op::Ret if insn.next_pc == end => ends_uncond = true,
                _ => {}
            }
            pc = insn.next_pc;
        }
    } else {
        for mi in &blk.instrs {
            match mi.op {
                MachineOp::Jump { target_block } => {
                    succs.insert(target_block);
                    ends_uncond = true;
                }
                MachineOp::BranchIf { target_block, .. }
                | MachineOp::CmpBranch { target_block, .. } => {
                    succs.insert(target_block);
                }
                MachineOp::Ret { .. } => ends_uncond = true,
                _ => {}
            }
        }
    }
    if !ends_uncond && let Some(nxt) = blocks.get(idx + 1) {
        succs.insert(nxt.block_id);
    }
    Ok(succs.into_iter().collect())
}

fn classify_step(
    op: &MachineOp,
    is_entry: bool,
    seen_eval: bool,
    theta_regs: &BTreeSet<RegionId>,
    reg: RegionId,
) -> WitnessStepKind {
    match op {
        MachineOp::NopMarker | MachineOp::StackArgLoad { .. } => {
            if is_entry && !seen_eval {
                WitnessStepKind::PrologueAbi
            } else {
                WitnessStepKind::PaddingNop
            }
        }
        MachineOp::Store { .. } => WitnessStepKind::Store,
        MachineOp::Jump { .. } | MachineOp::BranchIf { .. } | MachineOp::CmpBranch { .. } => {
            if theta_regs.contains(&reg) {
                WitnessStepKind::LoopBackEdge
            } else {
                WitnessStepKind::Branch
            }
        }
        MachineOp::Ret { .. } => WitnessStepKind::EpilogueRet,
        _ => WitnessStepKind::EvalNode,
    }
}

fn emit_inner(
    ir: &Function,
    lf: Option<&LoweredFunction>,
    equiv: &EquivWitness,
) -> Result<UntrustedWitness, TvError> {
    if equiv.blocks.is_empty() {
        return Err(TvError::LoweringStructure(
            "EquivWitness has no blocks".to_owned(),
        ));
    }
    let text = if equiv.bytes.starts_with(b"\x7fELF") {
        super::validate::extract_elf_text(&equiv.bytes)?
    } else {
        &equiv.bytes
    };
    let sum_len: usize = equiv.blocks.iter().map(|b| b.byte_len).sum();
    let code_len = if equiv.layout.code_len > 0 {
        equiv.layout.code_len
    } else {
        sum_len
    };
    if code_len == 0 || code_len != sum_len || code_len > text.len() {
        return Err(TvError::LoweringStructure(format!(
            "code_len mismatch: {code_len} vs sum={sum_len} text={}",
            text.len()
        )));
    }
    let abi = build_abi_entry(ir, equiv);
    let node_locs = build_node_locs(ir, lf, equiv, &abi)?;
    let theta_regs: BTreeSet<RegionId> = ir
        .nodes
        .iter()
        .filter_map(|n| match n.op {
            Op::Theta { body, .. } => Some(body),
            _ => None,
        })
        .collect();
    let lf_headers: BTreeSet<usize> = lf
        .map(|l| {
            l.blocks
                .iter()
                .filter(|b| b.is_loop_header)
                .map(|b| b.id)
                .collect()
        })
        .unwrap_or_default();
    let mut pc_to_blk: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for blk in &equiv.blocks {
        pc_to_blk
            .entry(blk.byte_offset)
            .or_default()
            .push(blk.block_id);
    }
    let mut blocks = Vec::with_capacity(equiv.blocks.len());
    let mut steps = Vec::new();
    let mut op_buf = Vec::new();
    for (idx, blk) in equiv.blocks.iter().enumerate() {
        let succs = infer_succs(&equiv.blocks, idx, text, &pc_to_blk)?;
        let is_header = if lf.is_some() {
            lf_headers.contains(&blk.block_id)
        } else {
            theta_regs.contains(&blk.region)
                && equiv.blocks[..idx].iter().all(|p| p.region != blk.region)
        };
        blocks.push(WitnessBlockSpan {
            block_id: blk.block_id,
            region_id: blk.region,
            pc_start: blk.byte_offset,
            pc_end: blk.byte_offset + blk.byte_len,
            succs,
            is_loop_header: is_header,
        });
        let (mut pc, mut seen_eval) = (blk.byte_offset, false);
        for mi in &blk.instrs {
            let blen = usize::from(mi.byte_len);
            if blen == 0 {
                continue;
            }
            let kind = classify_step(&mi.op, idx == 0, seen_eval, &theta_regs, blk.region);
            if !matches!(
                kind,
                WitnessStepKind::PrologueAbi | WitnessStepKind::PaddingNop
            ) {
                seen_eval = true;
            }
            let dst_loc = mi.source_node.and_then(|nid| node_locs.get(&nid).copied());
            let mut operand_locs = Vec::new();
            if let Some(nid) = mi.source_node {
                op_buf.clear();
                ir.nodes[nid].op.operands(&mut op_buf);
                for &oid in &op_buf {
                    if let Some(&l) = node_locs.get(&oid) {
                        operand_locs.push((oid, l));
                    }
                }
            }
            steps.push(WitnessNodeStep {
                step_idx: steps.len(),
                block_id: blk.block_id,
                region_id: blk.region,
                node_id: mi.source_node,
                pc_start: pc,
                pc_end: pc + blen,
                dst_loc,
                operand_locs,
                kind,
            });
            pc += blen;
        }
        if pc != blk.byte_offset + blk.byte_len {
            return Err(TvError::LoweringStructure(format!(
                "block {} byte_len mismatch",
                blk.block_id
            )));
        }
    }
    let mut loop_cutpoints = Vec::new();
    for node in &ir.nodes {
        let Op::Theta { inputs, body, .. } = &node.op else {
            continue;
        };
        let breg = &ir.regions[*body];
        if breg.arguments.len() != inputs.len() || breg.results.len() != inputs.len() + 1 {
            return Err(TvError::InvalidIr(format!(
                "Theta {} arity mismatch",
                node.id
            )));
        }
        let hpos = blocks
            .iter()
            .position(|b| b.region_id == *body && b.is_loop_header)
            .or_else(|| blocks.iter().position(|b| b.region_id == *body))
            .ok_or_else(|| {
                TvError::LoweringStructure(format!("Theta {} missing header", node.id))
            })?;
        let in_body = |mut rid: RegionId| -> bool {
            loop {
                if rid == *body {
                    return true;
                }
                match ir.regions.get(rid).and_then(|r| r.parent) {
                    Some(p) => rid = p,
                    None => return false,
                }
            }
        };
        let body_blks: BTreeSet<usize> = blocks
            .iter()
            .filter(|b| in_body(b.region_id))
            .map(|b| b.block_id)
            .collect();
        let latch_pc_end = blocks
            .iter()
            .filter(|b| body_blks.contains(&b.block_id))
            .map(|b| b.pc_end)
            .max()
            .unwrap_or(blocks[hpos].pc_end);
        let exit_blk = blocks
            .iter()
            .filter(|b| body_blks.contains(&b.block_id))
            .flat_map(|b| b.succs.iter().copied())
            .find(|sid| !body_blks.contains(sid))
            .and_then(|sid| blocks.iter().find(|b| b.block_id == sid))
            .or_else(|| blocks[hpos..].iter().find(|b| b.region_id == node.region))
            .ok_or_else(|| TvError::LoweringStructure(format!("Theta {} missing exit", node.id)))?;
        let is_int_acc_theta = ir.bufs.iter().all(|b| !b.elem_ty.is_float())
            && breg
                .arguments
                .iter()
                .filter(|&&aid| !ir.nodes[aid].ty.is_mem_token())
                .count()
                >= 2;
        let is_multi_phase = is_int_acc_theta
            && super::multi_phase_cfg::build_decoded_cfg(
                text,
                code_len,
                0,
                ir.return_tys.iter().any(|t| matches!(t, ElemTy::F32)),
            )
            .is_ok_and(|cfg| {
                cfg.phases.len() > 1
                    || cfg.has_cold_back_jump
                    || (cfg.phases.len() == 1
                        && (cfg.phases[0].header_pc != blocks[hpos].pc_start
                            || cfg.phases[0].live_in_ymms != 0))
            });
        let mut carry_slots = Vec::with_capacity(inputs.len());
        for (slot_idx, (&init_node, &arg_node)) in inputs.iter().zip(&breg.arguments).enumerate() {
            let elem_ty = ir.nodes[arg_node].ty;
            let loc = if elem_ty.is_mem_token() {
                WitnessLoc::Imm(0)
            } else if let Some(&l) = node_locs.get(&arg_node) {
                l
            } else if is_multi_phase {
                WitnessLoc::Imm(0)
            } else {
                return Err(TvError::LoweringStructure(format!(
                    "Theta {} arg {} missing loc",
                    node.id, arg_node
                )));
            };
            carry_slots.push(WitnessCarrySlot {
                slot_idx,
                init_node,
                arg_node,
                result_node: breg.results[slot_idx + 1],
                elem_ty,
                loc,
            });
        }
        loop_cutpoints.push(WitnessLoopCutpoint {
            theta_node: node.id,
            body_region: *body,
            header_block_id: blocks[hpos].block_id,
            exit_block_id: exit_blk.block_id,
            header_pc: blocks[hpos].pc_start,
            latch_pc_end,
            carry_slots,
            cont_pred_node: breg.results[0],
        });
    }
    Ok(UntrustedWitness {
        fn_name: ir.name.clone(),
        profile: equiv.profile,
        code_len,
        entry_pc: 0,
        abi,
        blocks,
        steps,
        loop_cutpoints,
        node_locs,
    })
}
