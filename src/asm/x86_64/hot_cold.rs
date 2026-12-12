//! Physical hot/cold basic-block layout segregation for `x86_64`.
//!
//! Preserves `blocks[0]` as entry, keeps all hot blocks in original relative
//! order, and moves cold `HostBarrier` bailout/exit blocks strictly after all
//! hot blocks while preserving `def_init.rs` `block_id == idx`, explicit jumps
//! where implicit fallthrough changed, and `align16 == false` on the first cold
//! block so zero padding NOPs enter the last hot block.

use std::borrow::Cow;
use std::collections::{BTreeMap, VecDeque};

use crate::asm::isle::{LoweredBlock, LoweredFunction, LoweredInstr, LoweredOp};
use crate::ir::MachineOp;

/// Byte-level hot/cold physical code layout of a compiled `x86_64` kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86HotColdLayout {
    pub hot_code_bytes: usize,
    pub cold_code_bytes: usize,
    pub total_code_bytes: usize,
    pub first_cold_offset: usize,
}

pub(super) struct SegregatedBlocks<'a> {
    pub blocks: Cow<'a, [LoweredBlock]>,
    pub first_cold_idx: Option<usize>,
}

enum IdMap {
    Dense(Vec<usize>),
    Sparse(BTreeMap<usize, usize>),
}

impl IdMap {
    fn from_blocks(blocks: &[LoweredBlock]) -> Self {
        let max_id = blocks.iter().map(|b| b.id).max().unwrap_or(0);
        if max_id <= blocks.len().saturating_mul(4).max(64) {
            let mut v = vec![usize::MAX; max_id + 1];
            for (i, b) in blocks.iter().enumerate() {
                v[b.id] = i;
            }
            Self::Dense(v)
        } else {
            Self::Sparse(blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect())
        }
    }

    #[inline]
    fn get(&self, id: usize) -> Option<usize> {
        match self {
            Self::Dense(v) => v.get(id).copied().filter(|&x| x != usize::MAX),
            Self::Sparse(m) => m.get(&id).copied(),
        }
    }
}

fn remap_target(map: &IdMap, target_block: usize) -> usize {
    map.get(target_block).unwrap_or(target_block)
}

fn remap_instr_targets(instr: &mut LoweredInstr, map: &IdMap) {
    match &mut instr.op {
        LoweredOp::BranchIf { target_block, .. }
        | LoweredOp::CmpBranch { target_block, .. }
        | LoweredOp::Jump { target_block } => {
            *target_block = remap_target(map, *target_block);
        }
        _ => {}
    }
    match &mut instr.witness_op {
        MachineOp::BranchIf { target_block, .. }
        | MachineOp::CmpBranch { target_block, .. }
        | MachineOp::Jump { target_block } => {
            *target_block = remap_target(map, *target_block);
        }
        _ => {}
    }
}

fn build_cfg(
    blocks: &[LoweredBlock],
    id_to_idx: &IdMap,
) -> (Vec<Vec<usize>>, Vec<Vec<usize>>, Vec<bool>) {
    let n = blocks.len();
    let (mut succs, mut preds, mut falls_through) =
        (vec![Vec::new(); n], vec![Vec::new(); n], vec![true; n]);
    for (i, blk) in blocks.iter().enumerate() {
        for instr in &blk.instrs {
            match &instr.op {
                LoweredOp::BranchIf { target_block, .. }
                | LoweredOp::CmpBranch { target_block, .. } => {
                    if let Some(t) = id_to_idx.get(*target_block)
                        && !succs[i].contains(&t)
                    {
                        succs[i].push(t);
                    }
                }
                LoweredOp::Jump { target_block } => {
                    if let Some(t) = id_to_idx.get(*target_block)
                        && !succs[i].contains(&t)
                    {
                        succs[i].push(t);
                    }
                    falls_through[i] = false;
                }
                LoweredOp::Ret { .. } => {
                    falls_through[i] = false;
                }
                _ => {}
            }
        }
        if falls_through[i] && i + 1 < n && !succs[i].contains(&(i + 1)) {
            succs[i].push(i + 1);
        }
        for &s in &succs[i] {
            preds[s].push(i);
        }
    }
    (succs, preds, falls_through)
}

pub(super) fn partition_hot_cold_blocks(lf: &LoweredFunction) -> SegregatedBlocks<'_> {
    let n = lf.blocks.len();
    if n <= 1
        || !lf.blocks.iter().skip(1).any(|blk| {
            !blk.is_loop_header
                && blk
                    .instrs
                    .iter()
                    .any(|ins| matches!(ins.op, LoweredOp::HostBarrier { .. }))
        })
    {
        return SegregatedBlocks {
            blocks: Cow::Borrowed(&lf.blocks),
            first_cold_idx: None,
        };
    }

    let id_to_idx = IdMap::from_blocks(&lf.blocks);
    let (succs, preds, falls_through) = build_cfg(&lf.blocks, &id_to_idx);

    let mut is_cold = vec![false; n];
    let mut cold_succs = vec![0usize; n];
    let mut cold_preds = vec![0usize; n];
    let mut queue = VecDeque::new();
    for (i, blk) in lf.blocks.iter().enumerate().skip(1) {
        if !blk.is_loop_header
            && blk
                .instrs
                .iter()
                .any(|ins| matches!(ins.op, LoweredOp::HostBarrier { .. }))
        {
            is_cold[i] = true;
            queue.push_back(i);
        }
    }

    while let Some(c) = queue.pop_front() {
        for &p in &preds[c] {
            cold_succs[p] += 1;
            if p != 0
                && !is_cold[p]
                && !lf.blocks[p].is_loop_header
                && cold_succs[p] == succs[p].len()
            {
                is_cold[p] = true;
                queue.push_back(p);
            }
        }
        for &s in &succs[c] {
            cold_preds[s] += 1;
            if s != 0
                && !is_cold[s]
                && !lf.blocks[s].is_loop_header
                && cold_preds[s] == preds[s].len()
            {
                is_cold[s] = true;
                queue.push_back(s);
            }
        }
    }

    let mut order = Vec::with_capacity(n);
    order.push(0);
    for (i, &cold) in is_cold.iter().enumerate().skip(1) {
        if !cold {
            order.push(i);
        }
    }
    let first_cold_idx = order.len();
    for (i, &cold) in is_cold.iter().enumerate().skip(1) {
        if cold {
            order.push(i);
        }
    }

    let mut dense_map = vec![usize::MAX; n];
    for (new_idx, &orig_idx) in order.iter().enumerate() {
        dense_map[orig_idx] = new_idx;
    }
    let old_id_to_new_id = if lf.blocks.iter().enumerate().all(|(i, b)| b.id == i) {
        IdMap::Dense(dense_map)
    } else {
        let max_id = lf.blocks.iter().map(|b| b.id).max().unwrap_or(0);
        if max_id <= n.saturating_mul(4).max(64) {
            let mut m = vec![usize::MAX; max_id + 1];
            for (new_idx, &orig_idx) in order.iter().enumerate() {
                m[lf.blocks[orig_idx].id] = new_idx;
            }
            IdMap::Dense(m)
        } else {
            IdMap::Sparse(
                order
                    .iter()
                    .enumerate()
                    .map(|(new_idx, &orig_idx)| (lf.blocks[orig_idx].id, new_idx))
                    .collect(),
            )
        }
    };

    let mut out = Vec::with_capacity(n);
    for (new_idx, &orig_idx) in order.iter().enumerate() {
        let mut blk = lf.blocks[orig_idx].clone();
        blk.id = new_idx;
        if new_idx == first_cold_idx {
            blk.align16 = false;
        }
        for ins in &mut blk.instrs {
            remap_instr_targets(ins, &old_id_to_new_id);
        }
        if falls_through[orig_idx] && orig_idx + 1 < n {
            let new_fall_id = remap_target(&old_id_to_new_id, lf.blocks[orig_idx + 1].id);
            if new_fall_id != new_idx + 1 {
                blk.instrs.push(LoweredInstr::jmp(new_fall_id, None));
            }
        }
        out.push(blk);
    }

    SegregatedBlocks {
        blocks: Cow::Owned(out),
        first_cold_idx: Some(first_cold_idx),
    }
}
