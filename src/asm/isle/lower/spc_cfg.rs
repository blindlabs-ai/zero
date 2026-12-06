//! CFG jump-threading, single-pred merging, and fallthrough simplification.

use crate::ir::{ArchProfile, Function, RegionId, RegionKind};

use super::super::patterns::{LoweredBlock, LoweredInstr, LoweredOp};

fn is_gamma_branch0(func: &Function, region: RegionId) -> bool {
    func.regions
        .get(region)
        .is_some_and(|r| matches!(r.kind, RegionKind::GammaBranch { branch_idx: 0, .. }))
}

fn has_host_barrier(blk: &LoweredBlock) -> bool {
    blk.instrs
        .iter()
        .any(|ins| matches!(ins.op, LoweredOp::HostBarrier { .. }))
}

fn rewrite_ctrl_target(ins: &mut LoweredInstr, new_target: usize) {
    let new_op = match ins.op.clone() {
        LoweredOp::Jump { .. } => LoweredOp::Jump {
            target_block: new_target,
        },
        LoweredOp::BranchIf { cond, invert, .. } => LoweredOp::BranchIf {
            cond,
            invert,
            target_block: new_target,
        },
        LoweredOp::CmpBranch {
            kind,
            lhs,
            rhs,
            invert,
            ..
        } => LoweredOp::CmpBranch {
            kind,
            lhs,
            rhs,
            invert,
            target_block: new_target,
        },
        _ => return,
    };
    *ins = LoweredInstr::from_op(new_op, ins.class, ins.source_node);
}

fn resolve_fwd(fwd: &mut [Option<usize>], t: usize) -> usize {
    let mut cur = t;
    let mut steps = 0usize;
    while steps < fwd.len() {
        let Some(next) = fwd.get(cur).copied().flatten() else {
            break;
        };
        if next == cur {
            break;
        }
        cur = next;
        steps += 1;
    }
    if cur != t && t < fwd.len() {
        fwd[t] = Some(cur);
    }
    cur
}

pub(in super::super) fn thread_and_clean_cfg(
    func: &Function,
    profile: ArchProfile,
    blocks: &mut Vec<LoweredBlock>,
) {
    if matches!(profile, ArchProfile::Wasm32Simd128) || blocks.len() <= 1 {
        return;
    }
    for _ in 0..3 {
        let n = blocks.len();
        let mut fwd: Vec<Option<usize>> = vec![None; n];
        for (b, blk) in blocks.iter().enumerate() {
            if b == 0 || blk.is_loop_header || blk.align16 || has_host_barrier(blk) {
                continue;
            }
            if blk.instrs.len() == 1
                && let LoweredOp::Jump { target_block } = blk.instrs[0].op
                && target_block != b
            {
                fwd[b] = Some(target_block);
            } else if blk.instrs.is_empty() && b + 1 < n {
                fwd[b] = Some(b + 1);
            }
        }
        let is_br0: Vec<bool> = blocks
            .iter()
            .map(|b| is_gamma_branch0(func, b.region))
            .collect();
        for blk in blocks.iter_mut() {
            for ins in &mut blk.instrs {
                match ins.op {
                    LoweredOp::Jump { target_block }
                    | LoweredOp::CmpBranch { target_block, .. } => {
                        let nt = resolve_fwd(&mut fwd, target_block);
                        if nt != target_block {
                            rewrite_ctrl_target(ins, nt);
                        }
                    }
                    LoweredOp::BranchIf { target_block, .. } => {
                        let nt = resolve_fwd(&mut fwd, target_block);
                        if nt != target_block && is_br0[nt] == is_br0[target_block] {
                            rewrite_ctrl_target(ins, nt);
                        }
                    }
                    _ => {}
                }
            }
        }
        merge_single_pred_blocks(blocks);
        prune_unreachable_and_renumber(blocks);
    }
    prune_unreachable_and_renumber(blocks);
    simplify_fallthrough_jumps(blocks);
}

fn merge_single_pred_blocks(blocks: &mut Vec<LoweredBlock>) {
    let n = blocks.len();
    let mut preds = vec![0usize; n];
    let mut fall_pred = vec![false; n];
    for (i, blk) in blocks.iter().enumerate() {
        let mut falls = true;
        for ins in &blk.instrs {
            match ins.op {
                LoweredOp::Jump { target_block } => {
                    if target_block < n {
                        preds[target_block] += 1;
                    }
                    falls = false;
                }
                LoweredOp::BranchIf { target_block, .. }
                | LoweredOp::CmpBranch { target_block, .. } => {
                    if target_block < n {
                        preds[target_block] += 1;
                    }
                }
                LoweredOp::Ret { .. } => falls = false,
                _ => {}
            }
        }
        if falls && i + 1 < n {
            preds[i + 1] += 1;
            fall_pred[i + 1] = true;
        }
    }
    for src in 0..n {
        if blocks[src].instrs.is_empty() {
            continue;
        }
        while let Some(last) = blocks[src].instrs.last()
            && let LoweredOp::Jump { target_block: dst } = last.op
            && dst > 0
            && dst < n
            && dst != src
            && preds[dst] == 1
            && !fall_pred[dst]
            && !blocks[dst].is_loop_header
            && !blocks[dst].align16
            && blocks[src].region == blocks[dst].region
            && !blocks[dst].instrs.is_empty()
        {
            preds[dst] = 0;
            blocks[src].instrs.pop();
            let moved = std::mem::take(&mut blocks[dst].instrs);
            blocks[src].instrs.extend(moved);
        }
    }
}

fn prune_unreachable_and_renumber(blocks: &mut Vec<LoweredBlock>) {
    let n = blocks.len();
    if n <= 1 {
        return;
    }
    let mut reach = vec![false; n];
    let mut stack = vec![0usize];
    reach[0] = true;
    while let Some(b) = stack.pop() {
        let mut falls = true;
        for ins in &blocks[b].instrs {
            match ins.op {
                LoweredOp::Jump { target_block } => {
                    if target_block < n && !reach[target_block] {
                        reach[target_block] = true;
                        stack.push(target_block);
                    }
                    falls = false;
                }
                LoweredOp::BranchIf { target_block, .. }
                | LoweredOp::CmpBranch { target_block, .. } => {
                    if target_block < n && !reach[target_block] {
                        reach[target_block] = true;
                        stack.push(target_block);
                    }
                }
                LoweredOp::Ret { .. } => falls = false,
                _ => {}
            }
        }
        if falls && b + 1 < n && !reach[b + 1] {
            reach[b + 1] = true;
            stack.push(b + 1);
        }
    }
    let mut remap = vec![usize::MAX; n];
    let mut next_id = 0usize;
    for (i, &ok) in reach.iter().enumerate() {
        if ok {
            remap[i] = next_id;
            next_id += 1;
        }
    }
    let mut new_blocks = Vec::with_capacity(next_id);
    for (old_i, mut blk) in blocks.drain(..).enumerate() {
        if !reach[old_i] {
            continue;
        }
        blk.id = remap[old_i];
        for ins in &mut blk.instrs {
            match ins.op {
                LoweredOp::Jump { target_block }
                | LoweredOp::BranchIf { target_block, .. }
                | LoweredOp::CmpBranch { target_block, .. } => {
                    let nt = remap[target_block];
                    if nt != target_block {
                        rewrite_ctrl_target(ins, nt);
                    }
                }
                _ => {}
            }
        }
        new_blocks.push(blk);
    }
    *blocks = new_blocks;
}

fn simplify_fallthrough_jumps(blocks: &mut [LoweredBlock]) {
    let n = blocks.len();
    for b in 0..n {
        let len = blocks[b].instrs.len();
        if len >= 2
            && let LoweredOp::Jump { target_block: f } = blocks[b].instrs[len - 1].op
        {
            match blocks[b].instrs[len - 2].op {
                LoweredOp::CmpBranch {
                    kind,
                    lhs,
                    rhs,
                    invert,
                    target_block: t,
                } => {
                    if t == f {
                        let sn = blocks[b].instrs[len - 1].source_node;
                        blocks[b].instrs.pop();
                        blocks[b].instrs.pop();
                        blocks[b].instrs.push(LoweredInstr::jmp(f, sn));
                    } else if t == b + 1 && f != b + 1 && b + 1 < n {
                        let sn_c = blocks[b].instrs[len - 2].source_node;
                        let sn_j = blocks[b].instrs[len - 1].source_node;
                        blocks[b].instrs[len - 2] =
                            LoweredInstr::cbr(kind, lhs, rhs, !invert, f, sn_c);
                        blocks[b].instrs[len - 1] = LoweredInstr::jmp(b + 1, sn_j);
                    }
                }
                LoweredOp::BranchIf {
                    cond,
                    invert,
                    target_block: t,
                } => {
                    if t == f {
                        let sn = blocks[b].instrs[len - 1].source_node;
                        blocks[b].instrs.pop();
                        blocks[b].instrs.pop();
                        blocks[b].instrs.push(LoweredInstr::jmp(f, sn));
                    } else if t == b + 1 && f != b + 1 && b + 1 < n {
                        let sn_c = blocks[b].instrs[len - 2].source_node;
                        let sn_j = blocks[b].instrs[len - 1].source_node;
                        blocks[b].instrs[len - 2] = LoweredInstr::br_if(cond, !invert, f, sn_c);
                        blocks[b].instrs[len - 1] = LoweredInstr::jmp(b + 1, sn_j);
                    }
                }
                _ => {}
            }
        }
        if let Some(last) = blocks[b].instrs.last()
            && let LoweredOp::Jump { target_block } = last.op
            && target_block == b + 1
            && b + 1 < n
        {
            blocks[b].instrs.pop();
        }
    }
}
