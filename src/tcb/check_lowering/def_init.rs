use std::collections::{BTreeSet, VecDeque};

use crate::ir::{
    ArchProfile, BlockLoweringWitness, DangerSignal, EquivWitness, Function, MachineOp, PhysReg,
};

use super::fail_ref;
use super::reg_alloc::{instr_dst, instr_src_regs, instr_stack_slots};
use super::scratch_frame::{decode_prefetch_t0_regs, hw_gpr_to_phys_reg, is_prefetch_t0_bytes};

#[derive(Clone, PartialEq, Eq)]
struct DefInitState {
    regs: BTreeSet<PhysReg>,
    slots: BTreeSet<u16>,
}

fn def_init_transfer(blk: &BlockLoweringWitness, in_set: &DefInitState) -> DefInitState {
    let mut cur = in_set.clone();
    for instr in &blk.instrs {
        if let Some(dst) = instr_dst(&instr.op) {
            cur.regs.insert(dst);
        }
        for (slot, is_write) in instr_stack_slots(&instr.op) {
            if is_write {
                cur.slots.insert(slot);
            }
        }
    }
    cur
}

fn intersect_in_set(acc: Option<DefInitState>, other: &DefInitState) -> DefInitState {
    match acc {
        None => other.clone(),
        Some(mut s) => {
            s.regs.retain(|r| other.regs.contains(r));
            s.slots.retain(|slot| other.slots.contains(slot));
            s
        }
    }
}

/// Verifies forward must-definite-assignment of physical registers over the lowered CFG.
pub(super) fn verify_def_init(func: &Function, equiv: &EquivWitness) -> Result<(), DangerSignal> {
    let blocks = &equiv.blocks;
    let n = blocks.len();
    if n == 0 {
        return Ok(());
    }

    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, blk) in blocks.iter().enumerate() {
        if blk.block_id != i {
            return Err(fail_ref(
                0,
                format!("block index {i} has mismatched block_id {}", blk.block_id),
            ));
        }
        let mut falls_through = true;
        for instr in &blk.instrs {
            let nid = instr.source_node.unwrap_or(0);
            match &instr.op {
                MachineOp::BranchIf { target_block, .. }
                | MachineOp::CmpBranch { target_block, .. } => {
                    if *target_block >= n {
                        return Err(fail_ref(
                            nid,
                            format!(
                                "BranchIf/CmpBranch target_block {target_block} out of range (blocks={n})"
                            ),
                        ));
                    }
                    if !succs[i].contains(target_block) {
                        succs[i].push(*target_block);
                    }
                }
                MachineOp::Jump { target_block } => {
                    if *target_block >= n {
                        return Err(fail_ref(
                            nid,
                            format!("Jump target_block {target_block} out of range (blocks={n})"),
                        ));
                    }
                    if !succs[i].contains(target_block) {
                        succs[i].push(*target_block);
                    }
                    falls_through = false;
                }
                MachineOp::Ret { .. } => {
                    falls_through = false;
                }
                _ => {}
            }
        }
        if falls_through && i + 1 < n && !succs[i].contains(&(i + 1)) {
            succs[i].push(i + 1);
        }
        for &s in &succs[i] {
            preds[s].push(i);
        }
    }

    let mut reachable = vec![false; n];
    let mut rpo_order = Vec::with_capacity(n);
    let mut queue = VecDeque::new();
    reachable[0] = true;
    queue.push_back(0usize);
    while let Some(u) = queue.pop_front() {
        rpo_order.push(u);
        for &v in &succs[u] {
            if !reachable[v] {
                reachable[v] = true;
                queue.push_back(v);
            }
        }
    }

    let mut entry_regs = BTreeSet::new();
    for &reg in equiv
        .reg_map
        .buf_regs
        .values()
        .chain(equiv.reg_map.buf_len_regs.values())
    {
        entry_regs.insert(reg);
    }
    let root_region = &func.regions[func.root_region];
    for (i, &arg_id) in root_region.arguments.iter().enumerate() {
        let is_buf = func.params.get(i).and_then(|p| p.buf).is_some()
            || func.nodes[arg_id].ty.is_mem_token();
        if !is_buf && let Some(&reg) = equiv.reg_map.assignments.get(&arg_id) {
            entry_regs.insert(reg);
        }
    }
    let entry_init = DefInitState {
        regs: entry_regs,
        slots: BTreeSet::new(),
    };

    let mut in_sets: Vec<Option<DefInitState>> = vec![None; n];
    let mut out_sets: Vec<Option<DefInitState>> = vec![None; n];
    in_sets[0] = Some(entry_init.clone());
    out_sets[0] = Some(def_init_transfer(&blocks[0], &entry_init));

    let mut changed = true;
    while changed {
        changed = false;
        for &b in &rpo_order {
            let mut acc = if b == 0 {
                Some(entry_init.clone())
            } else {
                None
            };
            for &p in &preds[b] {
                if reachable[p]
                    && let Some(p_out) = &out_sets[p]
                {
                    acc = Some(intersect_in_set(acc, p_out));
                }
            }
            if let Some(new_in) = acc
                && in_sets[b].as_ref() != Some(&new_in)
            {
                let new_out = def_init_transfer(&blocks[b], &new_in);
                in_sets[b] = Some(new_in);
                out_sets[b] = Some(new_out);
                changed = true;
            }
        }
    }

    for &b in &rpo_order {
        let mut cur = in_sets[b]
            .as_ref()
            .ok_or_else(|| {
                fail_ref(
                    0,
                    format!("uninitialized block {} in CFG", blocks[b].block_id),
                )
            })?
            .clone();
        let mut in_blk_off = 0usize;
        for instr in &blocks[b].instrs {
            let nid = instr.source_node.unwrap_or(0);
            if matches!(
                equiv.profile,
                ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512
            ) {
                let slice = equiv
                    .layout
                    .code_offset
                    .checked_add(blocks[b].byte_offset)
                    .and_then(|o| o.checked_add(in_blk_off))
                    .and_then(|s| {
                        s.checked_add(usize::from(instr.byte_len))
                            .and_then(|e| equiv.bytes.get(s..e))
                    });
                if let Some(slice) = slice
                    && is_prefetch_t0_bytes(slice)
                {
                    let (hw_base, hw_index) =
                        decode_prefetch_t0_regs(slice).map_err(|e| fail_ref(nid, e))?;
                    if hw_base != 4
                        && !hw_gpr_to_phys_reg(hw_base).is_some_and(|pr| cur.regs.contains(&pr))
                    {
                        return Err(fail_ref(
                            nid,
                            format!(
                                "prefetcht0 reads uninitialized base GPR hw={hw_base} in block {}",
                                blocks[b].block_id
                            ),
                        ));
                    }
                    if let Some(hw_idx) = hw_index
                        && !hw_gpr_to_phys_reg(hw_idx).is_some_and(|pr| cur.regs.contains(&pr))
                    {
                        return Err(fail_ref(
                            nid,
                            format!(
                                "prefetcht0 reads uninitialized index GPR hw={hw_idx} in block {}",
                                blocks[b].block_id
                            ),
                        ));
                    }
                }
            }
            in_blk_off += usize::from(instr.byte_len);
            for src_r in instr_src_regs(&instr.op) {
                if !cur.regs.contains(&src_r) {
                    return Err(fail_ref(
                        nid,
                        format!(
                            "uninitialized physical register {src_r:?} read in block {}",
                            blocks[b].block_id
                        ),
                    ));
                }
            }
            let slots = instr_stack_slots(&instr.op);
            for &(slot, is_write) in &slots {
                if !is_write && !cur.slots.contains(&slot) {
                    return Err(fail_ref(
                        nid,
                        format!(
                            "uninitialized stack slot {slot} read in block {}",
                            blocks[b].block_id
                        ),
                    ));
                }
            }
            if let Some(dst) = instr_dst(&instr.op) {
                cur.regs.insert(dst);
            }
            for (slot, is_write) in slots {
                if is_write {
                    cur.slots.insert(slot);
                }
            }
        }
    }

    Ok(())
}
