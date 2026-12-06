use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    ArchProfile, BlockLoweringWitness, DangerSignal, Function, MachineOp, MachineOperand, NodeId,
    Op, PhysReg, RegClass, RegMap, RegionId, RegionKind,
};

use super::fail_ref;

fn is_callee_saved(profile: ArchProfile, reg: PhysReg) -> bool {
    match (profile, reg.class) {
        // Logical GPR pool indices 8..=13 map to RBX, RBP, R12..R15 in `zero-asm`.
        (ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512, RegClass::Gpr) => {
            (8..=13).contains(&reg.index)
        }
        (ArchProfile::Aarch64Neon, RegClass::Gpr) => (19..=28).contains(&reg.index),
        (ArchProfile::Aarch64Neon, RegClass::Vec) => (8..=15).contains(&reg.index),
        _ => false,
    }
}

fn check_reg_in_budget(
    profile: ArchProfile,
    reg: PhysReg,
    node: NodeId,
) -> Result<(), DangerSignal> {
    let budget = profile.budget();
    let ok = match reg.class {
        RegClass::Gpr => usize::from(reg.index) < budget.max_gprs,
        RegClass::Vec => usize::from(reg.index) < budget.max_vecs,
    };
    if !ok {
        return Err(fail_ref(
            node,
            format!("register {reg:?} exceeds {} budget", profile.name()),
        ));
    }
    Ok(())
}

pub(super) fn instr_dst(op: &MachineOp) -> Option<PhysReg> {
    match op {
        MachineOp::Mov { dst, .. }
        | MachineOp::Alu { dst, .. }
        | MachineOp::Cmp { dst, .. }
        | MachineOp::Select { dst, .. }
        | MachineOp::Load { dst, .. }
        | MachineOp::SpillLoad { dst, .. }
        | MachineOp::SimdPack { dst, .. }
        | MachineOp::SimdBroadcast { dst, .. }
        | MachineOp::SimdBroadcastConst { dst, .. }
        | MachineOp::SimdShuffle { dst, .. }
        | MachineOp::BarrettMulShift { dst, .. }
        | MachineOp::MersenneFold { dst, .. }
        | MachineOp::SimdFma { dst, .. }
        | MachineOp::SimdConstMask { dst, .. }
        | MachineOp::StackArgLoad { dst, .. } => Some(*dst),
        MachineOp::HostBarrier { dst, .. } => *dst,
        MachineOp::NopMarker
        | MachineOp::Store { .. }
        | MachineOp::SpillStore { .. }
        | MachineOp::BranchIf { .. }
        | MachineOp::CmpBranch { .. }
        | MachineOp::Jump { .. }
        | MachineOp::Ret { .. } => None,
    }
}

fn collect_operand_regs(op: &MachineOperand, out: &mut Vec<PhysReg>) {
    match op {
        MachineOperand::Reg(r) => out.push(*r),
        MachineOperand::Mem { index: Some(r), .. } => out.push(*r),
        MachineOperand::Imm(_)
        | MachineOperand::Mem { index: None, .. }
        | MachineOperand::StackSlot(_) => {}
    }
}

fn collect_operand_slot(op: &MachineOperand, out: &mut Vec<(u16, bool)>) {
    if let MachineOperand::StackSlot(slot) = op {
        out.push((*slot, false));
    }
}

pub(super) fn instr_stack_slots(op: &MachineOp) -> Vec<(u16, bool)> {
    let mut out = Vec::new();
    match op {
        MachineOp::SpillStore { slot, .. } => out.push((*slot, true)),
        MachineOp::SpillLoad { slot, .. } => out.push((*slot, false)),
        MachineOp::Mov { src, .. } => collect_operand_slot(src, &mut out),
        MachineOp::Alu { rhs, .. }
        | MachineOp::Cmp { rhs, .. }
        | MachineOp::CmpBranch { rhs, .. } => collect_operand_slot(rhs, &mut out),
        MachineOp::Load { idx, .. } | MachineOp::Store { idx, .. } => {
            collect_operand_slot(idx, &mut out);
        }
        MachineOp::SimdFma { .. } | MachineOp::StackArgLoad { .. } => {}
        _ => {}
    }
    out
}

pub(super) fn instr_src_regs(op: &MachineOp) -> Vec<PhysReg> {
    let mut out = Vec::new();
    match op {
        MachineOp::Mov { src, .. } => collect_operand_regs(src, &mut out),
        MachineOp::Alu { lhs, rhs, .. }
        | MachineOp::Cmp { lhs, rhs, .. }
        | MachineOp::CmpBranch { lhs, rhs, .. } => {
            out.push(*lhs);
            collect_operand_regs(rhs, &mut out);
        }
        MachineOp::Select {
            cond, t_val, f_val, ..
        } => {
            out.push(*cond);
            out.push(*t_val);
            out.push(*f_val);
        }
        MachineOp::Load { idx, .. } => collect_operand_regs(idx, &mut out),
        MachineOp::Store { idx, src, .. } => {
            collect_operand_regs(idx, &mut out);
            out.push(*src);
        }
        MachineOp::SpillStore { src, .. } => out.push(*src),
        MachineOp::SpillLoad { .. } => {}
        MachineOp::HostBarrier { args, .. } => out.extend_from_slice(args),
        MachineOp::SimdPack { lhs, rhs, .. } | MachineOp::SimdShuffle { lhs, rhs, .. } => {
            out.push(*lhs);
            out.push(*rhs);
        }
        MachineOp::SimdBroadcast { src, .. }
        | MachineOp::SimdConstMask { lhs: src, .. }
        | MachineOp::BarrettMulShift { src, .. }
        | MachineOp::MersenneFold { src, .. } => out.push(*src),
        MachineOp::SimdFma { a, b, c, .. } => {
            out.push(*a);
            out.push(*b);
            out.push(*c);
        }
        MachineOp::BranchIf { cond, .. } => out.push(*cond),
        MachineOp::NopMarker
        | MachineOp::SimdBroadcastConst { .. }
        | MachineOp::StackArgLoad { .. }
        | MachineOp::Jump { .. } => {}
        MachineOp::Ret { vals } => out.extend_from_slice(vals),
    }
    out
}

struct RegionLivenessIndex {
    pos: Vec<Option<(RegionId, bool, usize)>>,
    last_use: Vec<Option<usize>>,
}

impl RegionLivenessIndex {
    fn build(func: &Function) -> Self {
        let mut pos = vec![None; func.nodes.len()];
        for reg in &func.regions {
            for (i, &arg_id) in reg.arguments.iter().enumerate() {
                if let Some(slot) = pos.get_mut(arg_id) {
                    *slot = Some((reg.id, true, i));
                }
            }
            for (i, &nid) in reg.nodes.iter().enumerate() {
                if let Some(slot) = pos.get_mut(nid) {
                    *slot = Some((reg.id, false, i));
                }
            }
        }
        let mut last_use = vec![None; func.nodes.len()];
        let mut ops = Vec::new();
        for reg in &func.regions {
            for (k, &nid) in reg.nodes.iter().enumerate() {
                ops.clear();
                func.nodes[nid].op.operands(&mut ops);
                for &op_id in &ops {
                    if let Some((op_reg, _, _)) = pos.get(op_id).copied().flatten()
                        && op_reg == reg.id
                    {
                        last_use[op_id] = Some(k);
                    }
                }
            }
            for &res_id in &reg.results {
                if let Some((res_reg, _, _)) = pos.get(res_id).copied().flatten()
                    && res_reg == reg.id
                {
                    last_use[res_id] = Some(usize::MAX);
                }
            }
        }
        Self { pos, last_use }
    }

    fn check_disjoint_group(
        &self,
        region_id: RegionId,
        nodes: &[NodeId],
        label: &str,
    ) -> Result<(), DangerSignal> {
        if nodes.len() <= 1 {
            return Ok(());
        }
        let mut intervals: Vec<(usize, usize, NodeId)> = Vec::with_capacity(nodes.len());
        for &nid in nodes {
            let Some((nid_reg, is_arg, p)) = self.pos.get(nid).copied().flatten() else {
                continue;
            };
            if nid_reg != region_id {
                continue;
            }
            let lu = self.last_use.get(nid).copied().flatten();
            if is_arg {
                let Some(lu_pos) = lu else {
                    continue;
                };
                let end = if lu_pos == usize::MAX {
                    usize::MAX
                } else {
                    lu_pos + 1
                };
                intervals.push((0, end, nid));
            } else {
                let start = p + 1;
                let end = match lu {
                    Some(usize::MAX) => usize::MAX,
                    Some(lu_pos) if lu_pos > p => lu_pos + 1,
                    _ => start,
                };
                intervals.push((start, end, nid));
            }
        }
        intervals.sort_unstable_by_key(|&(start, _, nid)| (start, nid));
        let mut active: Option<(usize, NodeId)> = None;
        for (start, end, nid) in intervals {
            if let Some((prev_end, prev_nid)) = active
                && start < prev_end
            {
                let (lo_id, hi_id) = if prev_nid < nid {
                    (prev_nid, nid)
                } else {
                    (nid, prev_nid)
                };
                return Err(fail_ref(
                    hi_id,
                    format!("{label} between live nodes {lo_id} and {hi_id}"),
                ));
            }
            if active.is_none_or(|(pe, _)| end > pe) {
                active = Some((end, nid));
            }
        }
        Ok(())
    }
}

fn collect_region_used_outer(
    func: &Function,
    region_id: RegionId,
    memo: &mut BTreeMap<RegionId, BTreeSet<NodeId>>,
) -> BTreeSet<NodeId> {
    if let Some(existing) = memo.get(&region_id) {
        return existing.clone();
    }
    let region = &func.regions[region_id];
    let mut used = BTreeSet::new();
    let mut ops = Vec::new();
    for &nid in &region.nodes {
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        for &op_id in &ops {
            if func.nodes[op_id].region != region_id {
                used.insert(op_id);
            }
        }
        match &func.nodes[nid].op {
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    for u in collect_region_used_outer(func, br, memo) {
                        if func.nodes[u].region != region_id {
                            used.insert(u);
                        }
                    }
                }
            }
            Op::Theta { body, .. } => {
                for u in collect_region_used_outer(func, *body, memo) {
                    if func.nodes[u].region != region_id {
                        used.insert(u);
                    }
                }
            }
            _ => {}
        }
    }
    for &res in &region.results {
        if func.nodes[res].region != region_id {
            used.insert(res);
        }
    }
    memo.insert(region_id, used.clone());
    used
}

#[derive(Clone, Copy)]
enum ParentRegion<'a> {
    Gamma {
        inputs: &'a [NodeId],
    },
    Theta {
        theta_node: NodeId,
        inputs: &'a [NodeId],
    },
}

fn has_live_reg(
    func: &Function,
    reg_map: &RegMap,
    emitted_nodes: &BTreeSet<NodeId>,
    nid: NodeId,
) -> bool {
    reg_map.assignments.contains_key(&nid)
        && (!matches!(func.nodes[nid].op, Op::ConstInt(_) | Op::ConstF32(_))
            || emitted_nodes.contains(&nid))
}

fn insert_live<K: Ord + Copy>(
    key_map: &BTreeMap<NodeId, K>,
    live: &mut BTreeSet<NodeId>,
    by_key: &mut BTreeMap<K, BTreeSet<NodeId>>,
    nid: NodeId,
) {
    if live.insert(nid)
        && let Some(&k) = key_map.get(&nid)
    {
        by_key.entry(k).or_default().insert(nid);
    }
}

fn remove_live<K: Ord + Copy>(
    key_map: &BTreeMap<NodeId, K>,
    live: &mut BTreeSet<NodeId>,
    by_key: &mut BTreeMap<K, BTreeSet<NodeId>>,
    nid: NodeId,
) {
    if live.remove(&nid)
        && let Some(&k) = key_map.get(&nid)
        && let Some(bucket) = by_key.get_mut(&k)
    {
        bucket.remove(&nid);
        if bucket.is_empty() {
            by_key.remove(&k);
        }
    }
}

fn check_projects_disjoint_from_live(
    func: &Function,
    reg_map: &RegMap,
    emitted_nodes: &BTreeSet<NodeId>,
    projects_by_owner: &[Vec<NodeId>],
    owner: NodeId,
    live_by_reg: &BTreeMap<PhysReg, BTreeSet<NodeId>>,
) -> Result<(), DangerSignal> {
    let Some(projs) = projects_by_owner.get(owner) else {
        return Ok(());
    };
    for &proj_id in projs {
        if !has_live_reg(func, reg_map, emitted_nodes, proj_id) {
            continue;
        }
        let Some(&proj_reg) = reg_map.assignments.get(&proj_id) else {
            continue;
        };
        if let Some(bucket) = live_by_reg.get(&proj_reg)
            && bucket.iter().any(|&live_id| live_id != proj_id)
        {
            return Err(fail_ref(
                proj_id,
                "cross-region register clobber of enclosing live value",
            ));
        }
    }
    Ok(())
}

fn check_region_cross_liveness(
    func: &Function,
    reg_map: &RegMap,
    emitted_nodes: &BTreeSet<NodeId>,
    projects_by_owner: &[Vec<NodeId>],
    region_id: RegionId,
    parent: Option<ParentRegion<'_>>,
    enclosing_live: &BTreeSet<NodeId>,
    outer_memo: &BTreeMap<RegionId, BTreeSet<NodeId>>,
) -> Result<(), DangerSignal> {
    let region = &func.regions[region_id];
    let is_theta_body = matches!(parent, Some(ParentRegion::Theta { .. }));

    let mut persistent_outer = enclosing_live.clone();
    if is_theta_body && let Some(used_outer) = outer_memo.get(&region_id) {
        for &u in used_outer {
            if has_live_reg(func, reg_map, emitted_nodes, u) {
                persistent_outer.insert(u);
            }
        }
    }

    let mut live = BTreeSet::new();
    let mut live_by_reg: BTreeMap<PhysReg, BTreeSet<NodeId>> = BTreeMap::new();
    for &u in &persistent_outer {
        insert_live(&reg_map.assignments, &mut live, &mut live_by_reg, u);
    }
    for &res_id in &region.results {
        if has_live_reg(func, reg_map, emitted_nodes, res_id) {
            insert_live(&reg_map.assignments, &mut live, &mut live_by_reg, res_id);
        }
    }

    let mut ops = Vec::new();
    for &nid in region.nodes.iter().rev() {
        if has_live_reg(func, reg_map, emitted_nodes, nid)
            && let Some(&nid_reg) = reg_map.assignments.get(&nid)
            && let Some(bucket) = live_by_reg.get(&nid_reg)
            && bucket
                .iter()
                .any(|&live_id| live_id != nid && func.nodes[live_id].region != region_id)
        {
            return Err(fail_ref(
                nid,
                "cross-region register clobber of enclosing live value",
            ));
        }

        remove_live(&reg_map.assignments, &mut live, &mut live_by_reg, nid);

        match &func.nodes[nid].op {
            Op::Gamma {
                inputs, branches, ..
            } => {
                check_projects_disjoint_from_live(
                    func,
                    reg_map,
                    emitted_nodes,
                    projects_by_owner,
                    nid,
                    &live_by_reg,
                )?;
                for &br in branches {
                    check_region_cross_liveness(
                        func,
                        reg_map,
                        emitted_nodes,
                        projects_by_owner,
                        br,
                        Some(ParentRegion::Gamma { inputs }),
                        &live,
                        outer_memo,
                    )?;
                }
                for &br in branches {
                    if let Some(used) = outer_memo.get(&br) {
                        for &u in used {
                            if has_live_reg(func, reg_map, emitted_nodes, u) {
                                insert_live(&reg_map.assignments, &mut live, &mut live_by_reg, u);
                            }
                        }
                    }
                }
            }
            Op::Theta { inputs, body, .. } => {
                check_projects_disjoint_from_live(
                    func,
                    reg_map,
                    emitted_nodes,
                    projects_by_owner,
                    nid,
                    &live_by_reg,
                )?;
                check_region_cross_liveness(
                    func,
                    reg_map,
                    emitted_nodes,
                    projects_by_owner,
                    *body,
                    Some(ParentRegion::Theta {
                        theta_node: nid,
                        inputs,
                    }),
                    &live,
                    outer_memo,
                )?;
                if let Some(used) = outer_memo.get(body) {
                    for &u in used {
                        if has_live_reg(func, reg_map, emitted_nodes, u) {
                            insert_live(&reg_map.assignments, &mut live, &mut live_by_reg, u);
                        }
                    }
                }
            }
            _ => {}
        }

        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        for &op_id in &ops {
            if has_live_reg(func, reg_map, emitted_nodes, op_id) {
                insert_live(&reg_map.assignments, &mut live, &mut live_by_reg, op_id);
            }
        }
    }

    match parent {
        None => {}
        Some(ParentRegion::Gamma { inputs }) => {
            for (slot, &arg_id) in region.arguments.iter().enumerate() {
                if !has_live_reg(func, reg_map, emitted_nodes, arg_id) {
                    continue;
                }
                let Some(&arg_reg) = reg_map.assignments.get(&arg_id) else {
                    continue;
                };
                let in_id = inputs.get(slot).copied();
                if let Some(bucket) = live_by_reg.get(&arg_reg)
                    && bucket.iter().any(|&live_id| {
                        func.nodes[live_id].region != region_id && in_id != Some(live_id)
                    })
                {
                    return Err(fail_ref(
                        arg_id,
                        "cross-region register clobber of enclosing live value",
                    ));
                }
            }
        }
        Some(ParentRegion::Theta { theta_node, inputs }) => {
            let mut persistent_by_reg: BTreeMap<PhysReg, BTreeSet<NodeId>> = BTreeMap::new();
            for &outer in &persistent_outer {
                if let Some(&r) = reg_map.assignments.get(&outer) {
                    persistent_by_reg.entry(r).or_default().insert(outer);
                }
            }
            for (slot, &arg_id) in region.arguments.iter().enumerate() {
                if !has_live_reg(func, reg_map, emitted_nodes, arg_id) {
                    continue;
                }
                let Some(&arg_reg) = reg_map.assignments.get(&arg_id) else {
                    continue;
                };
                let in_id = inputs.get(slot).copied();
                let next_id = region.results.get(slot + 1).copied();
                if let Some(bucket) = persistent_by_reg.get(&arg_reg) {
                    for &outer in bucket {
                        let ro_passthrough = in_id == Some(outer) && next_id == Some(arg_id);
                        if !ro_passthrough {
                            return Err(fail_ref(
                                arg_id,
                                "cross-region register clobber of enclosing live value",
                            ));
                        }
                    }
                }
            }
            if let Some(moves) = reg_map.loop_back_edges.get(&region_id) {
                for mv in moves {
                    if mv.dst == mv.src {
                        continue;
                    }
                    if persistent_by_reg.contains_key(&mv.dst) {
                        return Err(fail_ref(
                            theta_node,
                            "cross-region register clobber of enclosing live value",
                        ));
                    }
                }
            }
        }
    }

    Ok(())
}

fn check_cross_region_clobbers(
    func: &Function,
    reg_map: &RegMap,
    blocks: &[BlockLoweringWitness],
    outer_memo: &BTreeMap<RegionId, BTreeSet<NodeId>>,
) -> Result<(), DangerSignal> {
    let mut emitted_nodes = BTreeSet::new();
    for blk in blocks {
        for instr in &blk.instrs {
            if let Some(nid) = instr.source_node
                && instr_dst(&instr.op).is_some()
            {
                emitted_nodes.insert(nid);
            }
        }
    }
    let mut projects_by_owner = vec![Vec::new(); func.nodes.len()];
    for node in &func.nodes {
        if let Op::Project { owner, .. } = node.op
            && let Some(bucket) = projects_by_owner.get_mut(owner)
        {
            bucket.push(node.id);
        }
    }
    check_region_cross_liveness(
        func,
        reg_map,
        &emitted_nodes,
        &projects_by_owner,
        func.root_region,
        None,
        &BTreeSet::new(),
        outer_memo,
    )
}

fn compute_regions_in_theta(func: &Function) -> Vec<bool> {
    let n = func.regions.len();
    let mut memo: Vec<Option<bool>> = vec![None; n];
    for r in 0..n {
        let mut cur = r;
        let mut path = Vec::new();
        let mut res = false;
        let mut depth = 0usize;
        while depth < n {
            if let Some(cached) = memo.get(cur).copied().flatten() {
                res = cached;
                break;
            }
            path.push(cur);
            let Some(reg) = func.regions.get(cur) else {
                res = false;
                break;
            };
            match reg.kind {
                RegionKind::ThetaBody { .. } => {
                    res = true;
                    break;
                }
                RegionKind::GammaBranch { gamma_node, .. } => {
                    let Some(node) = func.nodes.get(gamma_node) else {
                        res = false;
                        break;
                    };
                    cur = node.region;
                }
                RegionKind::Root => {
                    res = false;
                    break;
                }
            }
            depth += 1;
        }
        for rid in path {
            if let Some(slot) = memo.get_mut(rid) {
                *slot = Some(res);
            }
        }
    }
    memo.into_iter().map(|v| v.unwrap_or(false)).collect()
}

fn check_slot_bounds(slot: u16, frame_bytes: u32, node: NodeId) -> Result<(), DangerSignal> {
    if frame_bytes == 0 || frame_bytes % 16 != 0 {
        return Err(fail_ref(
            node,
            format!("stack frame_bytes {frame_bytes} violates SysV 16-byte alignment"),
        ));
    }
    let end_byte = u32::from(slot) * 8 + 8;
    if end_byte > frame_bytes {
        return Err(fail_ref(
            node,
            format!("stack slot {slot} out of bounds (end={end_byte} > frame_bytes={frame_bytes})"),
        ));
    }
    Ok(())
}

fn check_stack_slot_cross_liveness(
    func: &Function,
    stack_slots: &BTreeMap<NodeId, u16>,
    region_id: RegionId,
    enclosing_live: &BTreeSet<NodeId>,
    outer_memo: &BTreeMap<RegionId, BTreeSet<NodeId>>,
) -> Result<(), DangerSignal> {
    let region = &func.regions[region_id];
    let mut live = BTreeSet::new();
    let mut live_by_slot: BTreeMap<u16, BTreeSet<NodeId>> = BTreeMap::new();
    for &u in enclosing_live {
        insert_live(stack_slots, &mut live, &mut live_by_slot, u);
    }
    for &res_id in &region.results {
        if stack_slots.contains_key(&res_id) {
            insert_live(stack_slots, &mut live, &mut live_by_slot, res_id);
        }
    }
    let mut ops = Vec::new();
    for &nid in region.nodes.iter().rev() {
        if let Some(&nid_slot) = stack_slots.get(&nid)
            && let Some(bucket) = live_by_slot.get(&nid_slot)
            && bucket
                .iter()
                .any(|&live_id| live_id != nid && func.nodes[live_id].region != region_id)
        {
            return Err(fail_ref(
                nid,
                format!("cross-region stack slot collision on slot {nid_slot}"),
            ));
        }
        remove_live(stack_slots, &mut live, &mut live_by_slot, nid);
        match &func.nodes[nid].op {
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    check_stack_slot_cross_liveness(func, stack_slots, br, &live, outer_memo)?;
                }
                for &br in branches {
                    if let Some(used) = outer_memo.get(&br) {
                        for &u in used {
                            if stack_slots.contains_key(&u) {
                                insert_live(stack_slots, &mut live, &mut live_by_slot, u);
                            }
                        }
                    }
                }
            }
            Op::Theta { body, .. } => {
                if let Some(used) = outer_memo.get(body) {
                    for &u in used {
                        if stack_slots.contains_key(&u) {
                            insert_live(stack_slots, &mut live, &mut live_by_slot, u);
                        }
                    }
                }
            }
            _ => {}
        }
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        for &op_id in &ops {
            if stack_slots.contains_key(&op_id) {
                insert_live(stack_slots, &mut live, &mut live_by_slot, op_id);
            }
        }
    }
    Ok(())
}

pub(super) fn check_reg_map(
    func: &Function,
    profile: ArchProfile,
    reg_map: &RegMap,
    blocks: &[BlockLoweringWitness],
) -> Result<(), DangerSignal> {
    let budget = profile.budget();
    if reg_map.profile != profile {
        return Err(fail_ref(
            0,
            format!(
                "RegMap profile {:?} disagrees with EquivWitness {:?}",
                reg_map.profile, profile
            ),
        ));
    }
    if reg_map.hot_spills > 0
        || reg_map.spills != reg_map.stack_slots.len()
        || reg_map.peak_gprs > budget.max_gprs
        || reg_map.peak_vecs > budget.max_vecs
    {
        return Err(DangerSignal::RegisterSpill {
            profile,
            peak_gprs: reg_map.peak_gprs,
            max_gprs: budget.max_gprs,
            peak_vecs: reg_map.peak_vecs,
            max_vecs: budget.max_vecs,
        });
    }
    if (!reg_map.stack_slots.is_empty() || reg_map.frame_bytes > 0)
        && (reg_map.frame_bytes == 0 || reg_map.frame_bytes % 16 != 0)
    {
        return Err(fail_ref(
            0,
            format!(
                "frame_bytes {} violates SysV 16-byte stack alignment",
                reg_map.frame_bytes
            ),
        ));
    }
    let has_scratch_buf = super::scratch_frame::has_scratch_buf_in_blocks(blocks);
    if has_scratch_buf {
        if func.bufs.len() >= usize::from(u8::MAX) {
            return Err(fail_ref(
                0,
                format!(
                    "sentinel buf=u8::MAX requires func.bufs.len() < 255, got {}",
                    func.bufs.len()
                ),
            ));
        }
        if !reg_map.stack_slots.is_empty() {
            return Err(fail_ref(
                0,
                "sentinel buf=u8::MAX requires empty RegMap.stack_slots",
            ));
        }
    }
    let reject_rbp = |reg: PhysReg, ctx_nid: NodeId, where_str: &str| -> Result<(), DangerSignal> {
        if has_scratch_buf && reg == PhysReg::gpr(9) {
            return Err(fail_ref(
                ctx_nid,
                format!("scratch frame forbids RBP ({reg:?}) in {where_str}"),
            ));
        }
        Ok(())
    };
    let in_theta = compute_regions_in_theta(func);
    for (&nid, &slot) in &reg_map.stack_slots {
        check_slot_bounds(slot, reg_map.frame_bytes, nid)?;
        if let Some(node) = func.nodes.get(nid)
            && in_theta.get(node.region).copied().unwrap_or(false)
        {
            return Err(DangerSignal::RegisterSpill {
                profile,
                peak_gprs: reg_map.peak_gprs,
                max_gprs: budget.max_gprs,
                peak_vecs: reg_map.peak_vecs,
                max_vecs: budget.max_vecs,
            });
        }
    }

    let callee_set: BTreeSet<PhysReg> = reg_map.callee_saved.iter().copied().collect();
    for &cs in &reg_map.callee_saved {
        check_reg_in_budget(profile, cs, 0)?;
    }

    for (&nid, &reg) in &reg_map.assignments {
        check_reg_in_budget(profile, reg, nid)?;
        reject_rbp(reg, nid, "assignments")?;
        if is_callee_saved(profile, reg) && !callee_set.contains(&reg) {
            return Err(fail_ref(
                nid,
                format!("callee-saved register {reg:?} assigned to node {nid} without save"),
            ));
        }
    }

    let mut seen_buf_regs = BTreeSet::new();
    for (&buf, &reg) in &reg_map.buf_regs {
        check_reg_in_budget(profile, reg, usize::from(buf))?;
        reject_rbp(reg, usize::from(buf), "buf_regs")?;
        if !seen_buf_regs.insert(reg) {
            return Err(fail_ref(
                usize::from(buf),
                format!("duplicate buffer base register {reg:?} for buf {buf}"),
            ));
        }
    }
    if let Some(sg) = reg_map.scratch_gpr {
        check_reg_in_budget(profile, sg, 0)?;
        reject_rbp(sg, 0, "scratch_gpr")?;
    }
    if let Some(sv) = reg_map.scratch_vec {
        check_reg_in_budget(profile, sv, 0)?;
    }
    for &(nid, _, reg) in &reg_map.hoisted_consts {
        check_reg_in_budget(profile, reg, nid)?;
        reject_rbp(reg, nid, "hoisted_consts")?;
    }

    for reg in &func.regions {
        if let RegionKind::ThetaBody { .. } = reg.kind {
            if let Some(moves) = reg_map.loop_back_edges.get(&reg.id) {
                for mv in moves {
                    check_reg_in_budget(profile, mv.dst, reg.id)?;
                    check_reg_in_budget(profile, mv.src, reg.id)?;
                    reject_rbp(mv.dst, reg.id, "loop_back_edges.dst")?;
                    reject_rbp(mv.src, reg.id, "loop_back_edges.src")?;
                    if seen_buf_regs.contains(&mv.dst) {
                        return Err(fail_ref(
                            reg.id,
                            format!("Theta back-edge move clobbers buffer pointer {:?}", mv.dst),
                        ));
                    }
                }
            }
        }
    }

    for blk in blocks {
        let blk_in_theta = in_theta.get(blk.region).copied().unwrap_or(false);
        for instr in &blk.instrs {
            let nid = instr.source_node.unwrap_or(0);
            match &instr.op {
                MachineOp::SimdFma { dst, a, b, c, .. } => {
                    if dst.class != RegClass::Vec
                        || a.class != RegClass::Vec
                        || b.class != RegClass::Vec
                        || c.class != RegClass::Vec
                    {
                        return Err(fail_ref(nid, "SimdFma requires RegClass::Vec registers"));
                    }
                }
                MachineOp::StackArgLoad { dst, arg_index } => {
                    if dst.class != RegClass::Gpr {
                        return Err(fail_ref(nid, "StackArgLoad dst must be RegClass::Gpr"));
                    }
                    if *arg_index < 6 {
                        return Err(fail_ref(
                            nid,
                            format!("StackArgLoad arg_index {arg_index} < 6"),
                        ));
                    }
                }
                MachineOp::SimdConstMask {
                    dst, lhs, lanes, ..
                } => {
                    if dst.class != RegClass::Vec
                        || lhs.class != RegClass::Vec
                        || !matches!(*lanes, 16 | 32)
                    {
                        return Err(fail_ref(
                            nid,
                            "SimdConstMask requires RegClass::Vec and lanes 16|32",
                        ));
                    }
                }
                _ => {}
            }
            let slots = instr_stack_slots(&instr.op);
            if !slots.is_empty() && blk_in_theta {
                return Err(DangerSignal::RegisterSpill {
                    profile,
                    peak_gprs: reg_map.peak_gprs,
                    max_gprs: budget.max_gprs,
                    peak_vecs: reg_map.peak_vecs,
                    max_vecs: budget.max_vecs,
                });
            }
            for (slot, _) in slots {
                check_slot_bounds(slot, reg_map.frame_bytes, nid)?;
                if let Some(src_nid) = instr.source_node
                    && let Some(&expected_slot) = reg_map.stack_slots.get(&src_nid)
                    && slot != expected_slot
                {
                    return Err(fail_ref(
                        src_nid,
                        format!(
                            "node {src_nid} stack spill uses slot {slot} != RegMap slot {expected_slot}"
                        ),
                    ));
                }
            }
            for src_r in instr_src_regs(&instr.op) {
                check_reg_in_budget(profile, src_r, nid)?;
            }
            if let Some(dst) = instr_dst(&instr.op) {
                check_reg_in_budget(profile, dst, nid)?;
                reject_rbp(dst, nid, "instr_dst")?;
                if is_callee_saved(profile, dst) && !callee_set.contains(&dst) {
                    return Err(fail_ref(
                        nid,
                        format!("callee-saved register {dst:?} written without save in RegMap"),
                    ));
                }
                if seen_buf_regs.contains(&dst)
                    && !matches!(
                        instr.op,
                        MachineOp::Mov { .. } | MachineOp::StackArgLoad { .. }
                    )
                {
                    return Err(fail_ref(
                        nid,
                        format!("instruction overwrites buffer pointer register {dst:?}"),
                    ));
                }
                if let Some(src_nid) = instr.source_node {
                    if let Some(&expected_reg) = reg_map.assignments.get(&src_nid) {
                        if dst != expected_reg {
                            return Err(fail_ref(
                                src_nid,
                                format!(
                                    "node {src_nid} lowered to {dst:?} but RegMap assigns {expected_reg:?}"
                                ),
                            ));
                        }
                    }
                }
            }
            if let MachineOp::Ret { vals } = &instr.op {
                if vals.len() != func.return_tys.len() {
                    return Err(fail_ref(
                        nid,
                        format!(
                            "Ret arity {} != function return_tys {}",
                            vals.len(),
                            func.return_tys.len()
                        ),
                    ));
                }
            }
        }
    }

    let liveness = RegionLivenessIndex::build(func);
    let mut active_in_region: BTreeMap<(usize, PhysReg), Vec<NodeId>> = BTreeMap::new();
    for (&nid, &reg) in &reg_map.assignments {
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        active_in_region
            .entry((node.region, reg))
            .or_default()
            .push(nid);
    }
    for ((region_id, reg), peers) in &active_in_region {
        liveness.check_disjoint_group(
            *region_id,
            peers,
            &format!("register collision on {reg:?}"),
        )?;
    }

    let mut outer_memo = BTreeMap::new();
    for r in 0..func.regions.len() {
        collect_region_used_outer(func, r, &mut outer_memo);
    }
    check_cross_region_clobbers(func, reg_map, blocks, &outer_memo)?;

    if !reg_map.stack_slots.is_empty() {
        let mut active_slots: BTreeMap<(usize, u16), Vec<NodeId>> = BTreeMap::new();
        for (&nid, &slot) in &reg_map.stack_slots {
            let Some(node) = func.nodes.get(nid) else {
                continue;
            };
            active_slots
                .entry((node.region, slot))
                .or_default()
                .push(nid);
        }
        for ((region_id, slot), peers) in &active_slots {
            liveness.check_disjoint_group(
                *region_id,
                peers,
                &format!("stack slot collision on slot {slot}"),
            )?;
        }
        check_stack_slot_cross_liveness(
            func,
            &reg_map.stack_slots,
            func.root_region,
            &BTreeSet::new(),
            &outer_memo,
        )?;
    }

    Ok(())
}
