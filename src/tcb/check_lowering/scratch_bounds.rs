use std::collections::VecDeque;

use crate::ir::{
    AluKind, CmpKind, DangerSignal, EquivWitness, MachineOp, MachineOperand, RegClass,
};

use super::fail_bin;
use super::reg_alloc::instr_dst;
use super::scratch_frame::{NUM_LOGICAL_GPRS, instr_slice, phys_reg_to_hw_gpr};

/// Verifies encoded bytes of `Mov(dst, Imm)` / `Alu(Add, dst, lhs, Imm)` / `CmpBranch`
/// used in proving GPR upper bounds for `[rsp + idx + disp]`.
pub(super) fn verify_bound_op_bytes(op: &MachineOp, slice: &[u8]) -> Result<(), String> {
    match op {
        MachineOp::Mov {
            dst,
            src: MachineOperand::Imm(imm),
        } => {
            let Some(hw) = phys_reg_to_hw_gpr(*dst) else {
                return Err("Mov bound dst invalid GPR".to_owned());
            };
            if *imm == 0 {
                let expected_no_rex = [0x31, 0xC0 | ((hw & 7) << 3) | (hw & 7)];
                let expected_rex = [
                    0x40 | (((hw >> 3) & 1) << 2) | ((hw >> 3) & 1),
                    0x31,
                    0xC0 | ((hw & 7) << 3) | (hw & 7),
                ];
                if slice == expected_no_rex || slice == expected_rex {
                    return Ok(());
                }
            }
            if let Ok(i32v) = i32::try_from(*imm) {
                if i32v >= 0 {
                    let tail = (i32v as u32).to_le_bytes();
                    if slice.len() == 5 && hw < 8 && slice[0] == 0xB8 + hw && slice[1..5] == tail {
                        return Ok(());
                    }
                    if slice.len() == 6
                        && slice[0] == (0x40 | ((hw >> 3) & 1))
                        && slice[1] == 0xB8 + (hw & 7)
                        && slice[2..6] == tail
                    {
                        return Ok(());
                    }
                } else if slice.len() == 7
                    && slice[0] == (0x48 | ((hw >> 3) & 1))
                    && slice[1] == 0xC7
                    && slice[2] == (0xC0 | (hw & 7))
                    && slice[3..7] == i32v.to_le_bytes()
                {
                    return Ok(());
                }
            }
            if slice.len() == 10
                && slice[0] == (0x48 | ((hw >> 3) & 1))
                && slice[1] == 0xB8 + (hw & 7)
                && slice[2..10] == imm.to_le_bytes()
            {
                return Ok(());
            }
            Err(format!("Mov Imm({imm}) byte mismatch for {dst:?}"))
        }
        MachineOp::Alu {
            kind: AluKind::Add,
            dst,
            lhs,
            rhs: MachineOperand::Imm(imm),
            width_bits: 64,
        } if dst == lhs => {
            let Some(hw) = phys_reg_to_hw_gpr(*dst) else {
                return Err("Add bound dst invalid GPR".to_owned());
            };
            let rex = 0x48 | ((hw >> 3) & 1);
            if let Ok(i8v) = i8::try_from(*imm)
                && slice == [rex, 0x83, 0xC0 | (hw & 7), i8v as u8]
            {
                return Ok(());
            }
            if let Ok(i32v) = i32::try_from(*imm)
                && slice.len() == 7
                && slice[0..3] == [rex, 0x81, 0xC0 | (hw & 7)]
                && slice[3..7] == i32v.to_le_bytes()
            {
                return Ok(());
            }
            Err(format!("Alu Add Imm({imm}) byte mismatch for {dst:?}"))
        }
        _ => Ok(()),
    }
}

/// Verifies encoded bytes of a `CmpBranch` group (`cmp` + `jcc` slices concatenated).
fn verify_cmp_branch_group(op: &MachineOp, slice: &[u8]) -> Result<(), String> {
    let MachineOp::CmpBranch {
        kind,
        lhs,
        rhs: MachineOperand::Imm(imm),
        ..
    } = op
    else {
        return Ok(());
    };
    let Some(hw) = phys_reg_to_hw_gpr(*lhs) else {
        return Err("CmpBranch lhs invalid GPR".to_owned());
    };
    let rex = 0x48 | ((hw >> 3) & 1);
    let want_jcc = match kind {
        CmpKind::Eq => 0x84,
        CmpKind::Ne => 0x85,
        CmpKind::Lt => 0x8C,
        CmpKind::Le => 0x8E,
        CmpKind::Gt => 0x8F,
        CmpKind::Ge => 0x8D,
        CmpKind::Ult => 0x82,
        CmpKind::Ule => 0x86,
        CmpKind::Ugt => 0x87,
        CmpKind::Uge => 0x83,
    };
    let jcc_len =
        if slice.len() >= 6 && slice[slice.len() - 6] == 0x0F && slice[slice.len() - 5] == want_jcc
        {
            6usize
        } else if slice.len() >= 2 && slice[slice.len() - 2] == (want_jcc - 0x10) {
            2usize
        } else {
            return Err(format!(
                "CmpBranch {kind:?} missing matching 0x0F {want_jcc:#04x}"
            ));
        };
    let cmp_part = &slice[..slice.len() - jcc_len];
    if let Ok(i8v) = i8::try_from(*imm)
        && cmp_part == [rex, 0x83, 0xF8 | (hw & 7), i8v as u8]
    {
        return Ok(());
    }
    if let Ok(i32v) = i32::try_from(*imm) {
        if cmp_part.len() == 7
            && cmp_part[0..3] == [rex, 0x81, 0xF8 | (hw & 7)]
            && cmp_part[3..7] == i32v.to_le_bytes()
        {
            return Ok(());
        }
        if hw == 0
            && cmp_part.len() == 6
            && cmp_part[0..2] == [0x48, 0x3D]
            && cmp_part[2..6] == i32v.to_le_bytes()
        {
            return Ok(());
        }
    }
    Err(format!("CmpBranch Imm({imm}) byte mismatch for {lhs:?}"))
}

type GprBounds = [Option<u64>; NUM_LOGICAL_GPRS];

fn join_gpr_bounds(
    acc: &mut Option<GprBounds>,
    incoming: &GprBounds,
    increase_counts: &mut [u8; NUM_LOGICAL_GPRS],
) -> bool {
    match acc {
        None => {
            *acc = Some(*incoming);
            true
        }
        Some(cur) => {
            let mut changed = false;
            for r in 0..NUM_LOGICAL_GPRS {
                let merged = match (cur[r], incoming[r]) {
                    (Some(a), Some(b)) => {
                        if b > a {
                            if increase_counts[r] >= 4 {
                                None
                            } else {
                                increase_counts[r] += 1;
                                Some(b)
                            }
                        } else {
                            Some(a)
                        }
                    }
                    _ => None,
                };
                if cur[r] != merged {
                    cur[r] = merged;
                    changed = true;
                }
            }
            changed
        }
    }
}

fn refine_edge_bound(kind: CmpKind, cur: Option<u64>, lim: u64) -> (bool, Option<u64>) {
    match kind {
        CmpKind::Ult => {
            if lim == 0 {
                (false, None)
            } else {
                let bound = lim - 1;
                (true, Some(cur.map_or(bound, |h| h.min(bound))))
            }
        }
        CmpKind::Ule => (true, Some(cur.map_or(lim, |h| h.min(lim)))),
        CmpKind::Lt => {
            if cur.is_some_and(|h| h <= i64::MAX as u64) && lim <= i64::MAX as u64 {
                if lim == 0 {
                    (false, None)
                } else {
                    let bound = lim - 1;
                    (true, Some(cur.map_or(bound, |h| h.min(bound))))
                }
            } else {
                (true, cur)
            }
        }
        CmpKind::Le => {
            if cur.is_some_and(|h| h <= i64::MAX as u64) && lim <= i64::MAX as u64 {
                (true, Some(cur.map_or(lim, |h| h.min(lim))))
            } else {
                (true, cur)
            }
        }
        _ => (true, cur),
    }
}

pub(super) fn step_gpr_bounds(op: &MachineOp, bounds: &mut GprBounds) {
    match op {
        MachineOp::Mov {
            dst,
            src: MachineOperand::Imm(imm),
        } if dst.class == RegClass::Gpr && usize::from(dst.index) < NUM_LOGICAL_GPRS => {
            bounds[usize::from(dst.index)] = u64::try_from(*imm).ok();
        }
        MachineOp::Alu {
            kind: AluKind::Add,
            dst,
            lhs,
            rhs: MachineOperand::Imm(imm),
            width_bits: 64,
        } if dst == lhs
            && dst.class == RegClass::Gpr
            && usize::from(dst.index) < NUM_LOGICAL_GPRS =>
        {
            let i = usize::from(dst.index);
            bounds[i] = match (bounds[i], u64::try_from(*imm).ok()) {
                (Some(h), Some(c)) => h.checked_add(c),
                _ => None,
            };
        }
        _ => {
            if let Some(dst) = instr_dst(op)
                && dst.class == RegClass::Gpr
                && usize::from(dst.index) < NUM_LOGICAL_GPRS
            {
                bounds[usize::from(dst.index)] = None;
            }
        }
    }
}

/// Computes dominating unsigned upper bounds for every GPR at the entry of every reachable block.
pub(super) fn compute_cfg_gpr_bounds(
    equiv: &EquivWitness,
) -> Result<Vec<Option<GprBounds>>, DangerSignal> {
    let blocks = &equiv.blocks;
    let n = blocks.len();
    let mut edges: Vec<Vec<(usize, Option<(CmpKind, usize, u64)>)>> = vec![Vec::new(); n];
    for (i, blk) in blocks.iter().enumerate() {
        let mut falls_through = true;
        let mut slices = Vec::with_capacity(blk.instrs.len());
        let mut off = 0usize;
        for instr in &blk.instrs {
            let slice = instr_slice(equiv, blk, off, instr.byte_len)
                .ok_or_else(|| fail_bin("instruction bytes out of bounds in CFG bound check"))?;
            off += usize::from(instr.byte_len);
            verify_bound_op_bytes(&instr.op, slice).map_err(fail_bin)?;
            slices.push(slice);
        }
        let mut ii = 0usize;
        while ii < blk.instrs.len() {
            let instr = &blk.instrs[ii];
            match &instr.op {
                MachineOp::BranchIf { target_block, .. } => {
                    if *target_block == 0 {
                        return Err(fail_bin("scratch frame forbids branching to entry block 0"));
                    }
                    edges[i].push((*target_block, None));
                    ii += 1;
                }
                MachineOp::CmpBranch {
                    kind,
                    lhs,
                    rhs,
                    target_block,
                } => {
                    if *target_block == 0 {
                        return Err(fail_bin("scratch frame forbids CmpBranch to entry block 0"));
                    }
                    let mut end = ii + 1;
                    while end < blk.instrs.len() && blk.instrs[end].op == instr.op {
                        end += 1;
                    }
                    let mut combined = Vec::new();
                    for s in &slices[ii..end] {
                        combined.extend_from_slice(s);
                    }
                    verify_cmp_branch_group(&instr.op, &combined).map_err(fail_bin)?;
                    let cond = match rhs {
                        MachineOperand::Imm(lim)
                            if lhs.class == RegClass::Gpr
                                && usize::from(lhs.index) < NUM_LOGICAL_GPRS
                                && *lim >= 0 =>
                        {
                            Some((*kind, usize::from(lhs.index), *lim as u64))
                        }
                        _ => None,
                    };
                    let neg_cond = cond.map(|(k, r, l)| (k.negate(), r, l));
                    edges[i].push((*target_block, cond));
                    if end == blk.instrs.len() {
                        if i + 1 < n {
                            edges[i].push((i + 1, neg_cond));
                        }
                        ii = end;
                    } else if end + 1 == blk.instrs.len()
                        && let MachineOp::Jump {
                            target_block: else_blk,
                        } = &blk.instrs[end].op
                    {
                        if *else_blk == 0 {
                            return Err(fail_bin("scratch frame forbids jumping to entry block 0"));
                        }
                        edges[i].push((*else_blk, neg_cond));
                        ii = end + 1;
                    } else {
                        return Err(fail_bin(
                            "scratch frame requires CmpBranch to terminate block or be followed only by a single Jump",
                        ));
                    }
                    falls_through = false;
                }
                MachineOp::Jump { target_block } => {
                    if *target_block == 0 {
                        return Err(fail_bin("scratch frame forbids jumping to entry block 0"));
                    }
                    edges[i].push((*target_block, None));
                    falls_through = false;
                    ii += 1;
                }
                MachineOp::Ret { .. } => {
                    falls_through = false;
                    ii += 1;
                }
                _ => {
                    ii += 1;
                }
            }
        }
        if falls_through && i + 1 < n {
            edges[i].push((i + 1, None));
        }
    }

    let mut reachable = vec![false; n];
    let mut rpo = Vec::with_capacity(n);
    let mut q = VecDeque::new();
    reachable[0] = true;
    q.push_back(0usize);
    while let Some(u) = q.pop_front() {
        rpo.push(u);
        for &(v, _) in &edges[u] {
            if v < n && !reachable[v] {
                reachable[v] = true;
                q.push_back(v);
            }
        }
    }

    let mut in_bounds: Vec<Option<GprBounds>> = vec![None; n];
    in_bounds[0] = Some([None; NUM_LOGICAL_GPRS]);
    let mut inc_counts: Vec<[u8; NUM_LOGICAL_GPRS]> = vec![[0; NUM_LOGICAL_GPRS]; n];

    let mut changed = true;
    while changed {
        changed = false;
        for &b in &rpo {
            let Some(mut cur) = in_bounds[b] else {
                continue;
            };
            for instr in &blocks[b].instrs {
                step_gpr_bounds(&instr.op, &mut cur);
            }
            for &(succ, cond) in &edges[b] {
                if succ >= n {
                    continue;
                }
                let mut edge_out = cur;
                if let Some((kind, reg_idx, lim)) = cond {
                    let (feasible, refined) = refine_edge_bound(kind, edge_out[reg_idx], lim);
                    if !feasible {
                        continue;
                    }
                    edge_out[reg_idx] = refined;
                }
                if join_gpr_bounds(&mut in_bounds[succ], &edge_out, &mut inc_counts[succ]) {
                    changed = true;
                }
            }
        }
    }
    Ok(in_bounds)
}
