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

const CLOBBER_MSG: &str = "cross-region register clobber of enclosing live value";

fn req_ref(ok: bool, node: NodeId, msg: impl Into<String>) -> Result<(), DangerSignal> {
    if ok { Ok(()) } else { Err(fail_ref(node, msg)) }
}

fn check_reg_in_budget(p: ArchProfile, reg: PhysReg, node: NodeId) -> Result<(), DangerSignal> {
    let b = p.budget();
    let ok = match reg.class {
        RegClass::Gpr => usize::from(reg.index) < b.max_gprs,
        RegClass::Vec => usize::from(reg.index) < b.max_vecs,
    };
    req_ref(ok, node, format!("{reg:?} exceeds {} budget", p.name()))
}

pub(super) fn instr_dst(op: &MachineOp) -> Option<PhysReg> {
    use MachineOp::*;
    match op {
        Mov { dst, .. }
        | Alu { dst, .. }
        | Cmp { dst, .. }
        | Select { dst, .. }
        | Load { dst, .. }
        | SpillLoad { dst, .. }
        | SimdPack { dst, .. }
        | SimdBroadcast { dst, .. }
        | SimdBroadcastConst { dst, .. }
        | SimdShuffle { dst, .. }
        | BarrettMulShift { dst, .. }
        | MersenneFold { dst, .. }
        | SimdFma { dst, .. }
        | SimdConstMask { dst, .. }
        | StackArgLoad { dst, .. } => Some(*dst),
        HostBarrier { dst, .. } => *dst,
        _ => None,
    }
}

fn collect_operand_regs(op: &MachineOperand, out: &mut Vec<PhysReg>) {
    match op {
        MachineOperand::Reg(r) | MachineOperand::Mem { index: Some(r), .. } => out.push(*r),
        _ => {}
    }
}

fn collect_operand_slot(op: &MachineOperand, out: &mut Vec<(u16, bool)>) {
    if let MachineOperand::StackSlot(slot) = op {
        out.push((*slot, false));
    }
}

pub(super) fn instr_stack_slots(op: &MachineOp) -> Vec<(u16, bool)> {
    use MachineOp::*;
    let mut out = Vec::new();
    match op {
        SpillStore { slot, .. } => out.push((*slot, true)),
        SpillLoad { slot, .. } => out.push((*slot, false)),
        Mov { src, .. } => collect_operand_slot(src, &mut out),
        Alu { rhs, .. } | Cmp { rhs, .. } | CmpBranch { rhs, .. } => {
            collect_operand_slot(rhs, &mut out)
        }
        Load { idx, .. } | Store { idx, .. } => collect_operand_slot(idx, &mut out),
        _ => {}
    }
    out
}

pub(super) fn instr_src_regs(op: &MachineOp) -> Vec<PhysReg> {
    use MachineOp::*;
    let mut out = Vec::new();
    match op {
        Mov { src, .. } | Load { idx: src, .. } => collect_operand_regs(src, &mut out),
        Alu { lhs, rhs, .. } | Cmp { lhs, rhs, .. } | CmpBranch { lhs, rhs, .. } => {
            out.push(*lhs);
            collect_operand_regs(rhs, &mut out);
        }
        Select {
            cond, t_val, f_val, ..
        } => out.extend([*cond, *t_val, *f_val]),
        Store { idx, src, .. } => {
            collect_operand_regs(idx, &mut out);
            out.push(*src);
        }
        SpillStore { src, .. }
        | SimdBroadcast { src, .. }
        | SimdConstMask { lhs: src, .. }
        | BarrettMulShift { src, .. }
        | MersenneFold { src, .. }
        | BranchIf { cond: src, .. } => out.push(*src),
        HostBarrier { args, .. } | Ret { vals: args } => out.extend_from_slice(args),
        SimdPack { lhs, rhs, .. } | SimdShuffle { lhs, rhs, .. } => out.extend([*lhs, *rhs]),
        SimdFma { a, b, c, .. } => out.extend([*a, *b, *c]),
        _ => {}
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
            for (is_arg, list) in [(true, &reg.arguments), (false, &reg.nodes)] {
                for (i, &id) in list.iter().enumerate() {
                    if let Some(s) = pos.get_mut(id) {
                        *s = Some((reg.id, is_arg, i));
                    }
                }
            }
        }
        let (mut last_use, mut ops) = (vec![None; func.nodes.len()], Vec::new());
        for reg in &func.regions {
            for (k, &nid) in reg.nodes.iter().enumerate() {
                ops.clear();
                func.nodes[nid].op.operands(&mut ops);
                for &op in &ops {
                    if pos
                        .get(op)
                        .copied()
                        .flatten()
                        .is_some_and(|(r, _, _)| r == reg.id)
                    {
                        last_use[op] = Some(k);
                    }
                }
            }
            for &res in &reg.results {
                if pos
                    .get(res)
                    .copied()
                    .flatten()
                    .is_some_and(|(r, _, _)| r == reg.id)
                {
                    last_use[res] = Some(usize::MAX);
                }
            }
        }
        Self { pos, last_use }
    }

    fn check_disjoint_group(
        &self,
        region_id: RegionId,
        nodes: &[NodeId],
        extra_entry: Option<(usize, NodeId)>,
        label: &str,
    ) -> Result<(), DangerSignal> {
        if nodes.len() + usize::from(extra_entry.is_some()) <= 1 {
            return Ok(());
        }
        let mut intervals: Vec<(usize, usize, NodeId)> =
            Vec::with_capacity(nodes.len() + usize::from(extra_entry.is_some()));
        if let Some((end, rep_nid)) = extra_entry {
            intervals.push((0, end, rep_nid));
        }
        for &nid in nodes {
            let Some((nid_reg, is_arg, p)) = self.pos.get(nid).copied().flatten() else {
                continue;
            };
            if nid_reg != region_id {
                continue;
            }
            let lu = self.last_use.get(nid).copied().flatten();
            let (start, end) = if is_arg {
                let Some(lu_pos) = lu else {
                    continue;
                };
                (0, lu_pos.saturating_add(1))
            } else {
                let s = p + 1;
                (s, lu.filter(|&k| k > p).map_or(s, |k| k.saturating_add(1)))
            };
            intervals.push((start, end, nid));
        }
        intervals.sort_unstable_by_key(|&(start, _, nid)| (start, nid));
        let mut active: Option<(usize, NodeId)> = None;
        for (start, end, nid) in intervals {
            if let Some((prev_end, prev_nid)) = active
                && start < prev_end
            {
                let (lo_id, hi_id) = (prev_nid.min(nid), prev_nid.max(nid));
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
        let sub: &[RegionId] = match &func.nodes[nid].op {
            Op::Gamma { branches, .. } => branches,
            Op::Theta { body, .. } => std::slice::from_ref(body),
            _ => &[],
        };
        for &sr in sub {
            for u in collect_region_used_outer(func, sr, memo) {
                if func.nodes[u].region != region_id {
                    used.insert(u);
                }
            }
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
        && (!matches!(
            func.nodes[nid].op,
            Op::ConstInt(_) | Op::ConstF32(_) | Op::ConstF64(_)
        )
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

fn insert_outer_live<K: Ord + Copy>(
    outer_memo: &BTreeMap<RegionId, BTreeSet<NodeId>>,
    regions: &[RegionId],
    key_map: &BTreeMap<NodeId, K>,
    live: &mut BTreeSet<NodeId>,
    by_key: &mut BTreeMap<K, BTreeSet<NodeId>>,
    pred: impl Fn(NodeId) -> bool,
) {
    for &rid in regions {
        if let Some(used) = outer_memo.get(&rid) {
            for &u in used {
                if pred(u) {
                    insert_live(key_map, live, by_key, u);
                }
            }
        }
    }
}

struct CrossLiveCtx<'a> {
    func: &'a Function,
    reg_map: &'a RegMap,
    emitted: &'a BTreeSet<NodeId>,
    projs: &'a [Vec<NodeId>],
    outer: &'a BTreeMap<RegionId, BTreeSet<NodeId>>,
    imm_lens: &'a BTreeSet<PhysReg>,
    root_lu: &'a BTreeMap<PhysReg, usize>,
}

fn check_projects_disjoint_from_live(
    ctx: &CrossLiveCtx<'_>,
    owner: NodeId,
    live_by_reg: &BTreeMap<PhysReg, BTreeSet<NodeId>>,
    live_lens: &BTreeSet<PhysReg>,
) -> Result<(), DangerSignal> {
    let Some(projs) = ctx.projs.get(owner) else {
        return Ok(());
    };
    for &pid in projs {
        if !has_live_reg(ctx.func, ctx.reg_map, ctx.emitted, pid) {
            continue;
        }
        let pr = ctx.reg_map.assignments[&pid];
        let bad = live_lens.contains(&pr)
            || live_by_reg
                .get(&pr)
                .is_some_and(|b| b.iter().any(|&id| id != pid));
        req_ref(!bad, pid, CLOBBER_MSG)?;
    }
    Ok(())
}

fn check_region_cross_liveness(
    ctx: &CrossLiveCtx<'_>,
    region_id: RegionId,
    parent: Option<ParentRegion<'_>>,
    enclosing_live: &BTreeSet<NodeId>,
    live_lens: &BTreeSet<PhysReg>,
) -> Result<(), DangerSignal> {
    let (func, reg_map, emitted) = (ctx.func, ctx.reg_map, ctx.emitted);
    let region = &func.regions[region_id];
    let mut pers = enclosing_live.clone();
    if matches!(parent, Some(ParentRegion::Theta { .. }))
        && let Some(used_outer) = ctx.outer.get(&region_id)
    {
        for &u in used_outer {
            if has_live_reg(func, reg_map, emitted, u) {
                pers.insert(u);
            }
        }
    }

    let mut live = BTreeSet::new();
    let mut by_r: BTreeMap<PhysReg, BTreeSet<NodeId>> = BTreeMap::new();
    for &u in &pers {
        insert_live(&reg_map.assignments, &mut live, &mut by_r, u);
    }
    for &res_id in &region.results {
        if has_live_reg(func, reg_map, emitted, res_id) {
            insert_live(&reg_map.assignments, &mut live, &mut by_r, res_id);
        }
    }

    let mut ops = Vec::new();
    for (idx, &nid) in region.nodes.iter().enumerate().rev() {
        let is_self_len = matches!(
            func.nodes[nid].op,
            Op::SliceLen(b) if reg_map.buf_len_regs.get(&b) == reg_map.assignments.get(&nid)
        );
        let clobbers = has_live_reg(func, reg_map, emitted, nid)
            && reg_map.assignments.get(&nid).is_some_and(|r| {
                (!is_self_len && live_lens.contains(r))
                    || by_r.get(r).is_some_and(|b| {
                        b.iter()
                            .any(|&id| id != nid && func.nodes[id].region != region_id)
                    })
            });
        req_ref(!clobbers, nid, CLOBBER_MSG)?;
        remove_live(&reg_map.assignments, &mut live, &mut by_r, nid);

        let sub: Option<(&[RegionId], ParentRegion<'_>)> = match &func.nodes[nid].op {
            Op::Gamma {
                inputs, branches, ..
            } => Some((branches, ParentRegion::Gamma { inputs })),
            Op::Theta { inputs, body, .. } => Some((
                std::slice::from_ref(body),
                ParentRegion::Theta {
                    theta_node: nid,
                    inputs,
                },
            )),
            _ => None,
        };
        if let Some((regs, child_parent)) = sub {
            let child_lens = if region_id == func.root_region {
                let mut s = ctx.imm_lens.clone();
                s.extend(
                    ctx.root_lu
                        .iter()
                        .filter(|&(_, &lp)| lp > idx)
                        .map(|(&r, _)| r),
                );
                s
            } else {
                live_lens.clone()
            };
            check_projects_disjoint_from_live(ctx, nid, &by_r, &child_lens)?;
            for &r in regs {
                check_region_cross_liveness(ctx, r, Some(child_parent), &live, &child_lens)?;
            }
            insert_outer_live(
                ctx.outer,
                regs,
                &reg_map.assignments,
                &mut live,
                &mut by_r,
                |u| has_live_reg(func, reg_map, emitted, u),
            );
        }

        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        for &op_id in &ops {
            if has_live_reg(func, reg_map, emitted, op_id) {
                insert_live(&reg_map.assignments, &mut live, &mut by_r, op_id);
            }
        }
    }

    match parent {
        None => {}
        Some(ParentRegion::Gamma { inputs }) => {
            for (slot, &arg_id) in region.arguments.iter().enumerate() {
                if !has_live_reg(func, reg_map, emitted, arg_id) {
                    continue;
                }
                let arg_reg = reg_map.assignments[&arg_id];
                let in_id = inputs.get(slot).copied();
                let bad_len = live_lens.contains(&arg_reg)
                    && !in_id.is_some_and(|id| {
                        matches!(func.nodes.get(id).map(|n| &n.op), Some(Op::SliceLen(b)) if reg_map.buf_len_regs.get(b) == Some(&arg_reg))
                    });
                let bad = bad_len
                    || by_r.get(&arg_reg).is_some_and(|b| {
                        b.iter()
                            .any(|&id| func.nodes[id].region != region_id && in_id != Some(id))
                    });
                req_ref(!bad, arg_id, CLOBBER_MSG)?;
            }
        }
        Some(ParentRegion::Theta { theta_node, inputs }) => {
            let mut p_reg: BTreeMap<PhysReg, BTreeSet<NodeId>> = BTreeMap::new();
            for &outer in &pers {
                if let Some(&r) = reg_map.assignments.get(&outer) {
                    p_reg.entry(r).or_default().insert(outer);
                }
            }
            for (slot, &arg_id) in region.arguments.iter().enumerate() {
                if !has_live_reg(func, reg_map, emitted, arg_id) {
                    continue;
                }
                let arg_reg = reg_map.assignments[&arg_id];
                req_ref(!live_lens.contains(&arg_reg), arg_id, CLOBBER_MSG)?;
                let in_id = inputs.get(slot).copied();
                let next_id = region.results.get(slot + 1).copied();
                if let Some(bucket) = p_reg.get(&arg_reg) {
                    for &outer in bucket {
                        req_ref(
                            in_id == Some(outer) && next_id == Some(arg_id),
                            arg_id,
                            CLOBBER_MSG,
                        )?;
                    }
                }
            }
            if let Some(moves) = reg_map.loop_back_edges.get(&region_id) {
                let bad_mv = moves.iter().any(|mv| {
                    mv.dst != mv.src && (p_reg.contains_key(&mv.dst) || live_lens.contains(&mv.dst))
                });
                req_ref(!bad_mv, theta_node, CLOBBER_MSG)?;
            }
        }
    }

    Ok(())
}

fn check_cross_region_clobbers(
    func: &Function,
    rm: &RegMap,
    blocks: &[BlockLoweringWitness],
    outer: &BTreeMap<RegionId, BTreeSet<NodeId>>,
    imm_lens: &BTreeSet<PhysReg>,
    root_lu: &BTreeMap<PhysReg, usize>,
) -> Result<(), DangerSignal> {
    let mut em = BTreeSet::new();
    for blk in blocks {
        for instr in &blk.instrs {
            if let Some(nid) = instr.source_node
                && instr_dst(&instr.op).is_some()
            {
                em.insert(nid);
            }
        }
    }
    let mut projs = vec![Vec::new(); func.nodes.len()];
    for node in &func.nodes {
        if let Op::Project { owner, .. } = node.op
            && let Some(bucket) = projs.get_mut(owner)
        {
            bucket.push(node.id);
        }
    }
    let e_nodes = BTreeSet::new();
    let ctx = CrossLiveCtx {
        func,
        reg_map: rm,
        emitted: &em,
        projs: &projs,
        outer,
        imm_lens,
        root_lu,
    };
    check_region_cross_liveness(&ctx, func.root_region, None, &e_nodes, imm_lens)
}

fn compute_regions_in_theta(func: &Function) -> Vec<bool> {
    fn visit(func: &Function, r: RegionId, memo: &mut [Option<bool>], depth: usize) -> bool {
        if let Some(Some(cached)) = memo.get(r) {
            return *cached;
        }
        let res = if depth >= func.regions.len() {
            false
        } else {
            match func.regions.get(r).map(|reg| &reg.kind) {
                Some(RegionKind::ThetaBody { .. }) => true,
                Some(RegionKind::GammaBranch { gamma_node, .. }) => func
                    .nodes
                    .get(*gamma_node)
                    .is_some_and(|n| visit(func, n.region, memo, depth + 1)),
                _ => false,
            }
        };
        if let Some(slot) = memo.get_mut(r) {
            *slot = Some(res);
        }
        res
    }
    let mut memo = vec![None; func.regions.len()];
    for r in 0..func.regions.len() {
        visit(func, r, &mut memo, 0);
    }
    memo.into_iter().map(|v| v.unwrap_or(false)).collect()
}

fn check_slot_bounds(slot: u16, frame_bytes: u32, node: NodeId) -> Result<(), DangerSignal> {
    req_ref(
        frame_bytes != 0 && frame_bytes.is_multiple_of(16),
        node,
        "frame_bytes % 16 != 0",
    )?;
    let end = u32::from(slot) * 8 + 8;
    req_ref(
        end <= frame_bytes,
        node,
        format!("slot {slot} end {end} > {frame_bytes}"),
    )
}

fn check_stack_slot_cross_liveness(
    func: &Function,
    slots: &BTreeMap<NodeId, u16>,
    region_id: RegionId,
    enclosing_live: &BTreeSet<NodeId>,
    outer_memo: &BTreeMap<RegionId, BTreeSet<NodeId>>,
) -> Result<(), DangerSignal> {
    let region = &func.regions[region_id];
    let (mut live, mut by_slot, mut ops) = (BTreeSet::new(), BTreeMap::new(), Vec::new());
    for &u in enclosing_live {
        insert_live(slots, &mut live, &mut by_slot, u);
    }
    for &res_id in &region.results {
        if slots.contains_key(&res_id) {
            insert_live(slots, &mut live, &mut by_slot, res_id);
        }
    }
    for &nid in region.nodes.iter().rev() {
        if let Some(&s) = slots.get(&nid)
            && by_slot.get(&s).is_some_and(|b| {
                b.iter()
                    .any(|&id| id != nid && func.nodes[id].region != region_id)
            })
        {
            return Err(fail_ref(
                nid,
                format!("cross-region stack slot collision on slot {s}"),
            ));
        }
        remove_live(slots, &mut live, &mut by_slot, nid);
        let sub: &[RegionId] = match &func.nodes[nid].op {
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    check_stack_slot_cross_liveness(func, slots, br, &live, outer_memo)?;
                }
                branches
            }
            Op::Theta { body, .. } => std::slice::from_ref(body),
            _ => &[],
        };
        insert_outer_live(outer_memo, sub, slots, &mut live, &mut by_slot, |u| {
            slots.contains_key(&u)
        });
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        for &op_id in &ops {
            if slots.contains_key(&op_id) {
                insert_live(slots, &mut live, &mut by_slot, op_id);
            }
        }
    }
    Ok(())
}

impl RegionLivenessIndex {
    fn check_map<K: Ord + Copy + std::fmt::Debug>(
        &self,
        func: &Function,
        map: &BTreeMap<NodeId, K>,
        extra_root: &BTreeMap<K, (usize, NodeId)>,
        skip_root: &BTreeSet<NodeId>,
        pfx: &str,
    ) -> Result<(), DangerSignal> {
        let mut active: BTreeMap<_, Vec<NodeId>> = BTreeMap::new();
        for (&nid, &key) in map {
            if let Some(node) = func.nodes.get(nid)
                && !(node.region == func.root_region && skip_root.contains(&nid))
            {
                active.entry((node.region, key)).or_default().push(nid);
            }
        }
        for ((rid, key), peers) in &active {
            let ex = (*rid == func.root_region)
                .then(|| extra_root.get(key).copied())
                .flatten();
            self.check_disjoint_group(*rid, peers, ex, &format!("{pfx} {key:?}"))?;
        }
        Ok(())
    }
}

fn partition_buf_len_regs(
    func: &Function,
    rm: &RegMap,
    om: &BTreeMap<RegionId, BTreeSet<NodeId>>,
) -> (BTreeSet<PhysReg>, BTreeMap<PhysReg, usize>) {
    let root_id = func.root_region;
    let root = &func.regions[root_id];
    let (mut ib, mut rs, mut ops) = (BTreeSet::new(), BTreeMap::new(), Vec::new());
    for n in &func.nodes {
        if let Op::SliceLen(b) = n.op {
            if n.region != root_id
                || root.results.contains(&n.id)
                || om.iter().any(|(&r, u)| r != root_id && u.contains(&n.id))
            {
                ib.insert(b);
            } else if let Some(&r) = rm.buf_len_regs.get(&b) {
                rs.insert(n.id, (b, r));
            }
        }
    }
    let imm_regs = rm
        .buf_len_regs
        .iter()
        .filter(|(b, _)| ib.contains(b))
        .map(|(_, &r)| r)
        .collect();
    let mut last_use = BTreeMap::new();
    let mut bump = |r, k: usize| {
        let e = last_use.entry(r).or_insert(k);
        *e = (*e).max(k);
    };
    for (k, &nid) in root.nodes.iter().enumerate() {
        if let Some(&(b, r)) = rs.get(&nid)
            && !ib.contains(&b)
            && rm.assignments.contains_key(&nid)
        {
            bump(r, k);
        }
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        for &op in &ops {
            if let Some(&(b, r)) = rs.get(&op)
                && !ib.contains(&b)
                && rm.assignments.get(&op).is_none_or(|&a| a == r)
            {
                bump(r, k);
            }
        }
    }
    (imm_regs, last_use)
}

pub(super) fn check_reg_map(
    func: &Function,
    p: ArchProfile,
    rm: &RegMap,
    blks: &[BlockLoweringWitness],
) -> Result<(), DangerSignal> {
    let budget = p.budget();
    let spill_err = || DangerSignal::RegisterSpill {
        profile: p,
        peak_gprs: rm.peak_gprs,
        max_gprs: budget.max_gprs,
        peak_vecs: rm.peak_vecs,
        max_vecs: budget.max_vecs,
    };
    req_ref(rm.profile == p, 0, "RegMap profile mismatch")?;
    if rm.hot_spills > 0
        || rm.spills != rm.stack_slots.len()
        || rm.peak_gprs > budget.max_gprs
        || rm.peak_vecs > budget.max_vecs
    {
        return Err(spill_err());
    }
    if !rm.stack_slots.is_empty() || rm.frame_bytes > 0 {
        let fb = rm.frame_bytes;
        req_ref(fb != 0 && fb.is_multiple_of(16), 0, "frame_bytes % 16 != 0")?;
    }
    let sb = super::scratch_frame::has_scratch_buf_in_blocks(blks);
    if sb {
        req_ref(
            func.bufs.len() < usize::from(u8::MAX),
            0,
            "sentinel >= 255 bufs",
        )?;
        req_ref(rm.stack_slots.is_empty(), 0, "sentinel requires no spills")?;
    }
    let chk_rbp = |r, nid| {
        check_reg_in_budget(p, r, nid)?;
        req_ref(!(sb && r == PhysReg::gpr(9)), nid, "RBP")
    };
    let in_t = compute_regions_in_theta(func);
    for (&nid, &slot) in &rm.stack_slots {
        check_slot_bounds(slot, rm.frame_bytes, nid)?;
        if func
            .nodes
            .get(nid)
            .is_some_and(|n| in_t.get(n.region).copied().unwrap_or(false))
        {
            return Err(spill_err());
        }
    }

    let cs_set: BTreeSet<PhysReg> = rm.callee_saved.iter().copied().collect();
    for &cs in &rm.callee_saved {
        check_reg_in_budget(p, cs, 0)?;
    }
    for (&nid, &reg) in &rm.assignments {
        chk_rbp(reg, nid)?;
        req_ref(
            !is_callee_saved(p, reg) || cs_set.contains(&reg),
            nid,
            "unsaved cs",
        )?;
    }

    let (mut abi_bufs, mut syn_bufs) = (BTreeSet::new(), BTreeSet::new());
    for (&buf, &reg) in &rm.buf_regs {
        let bn = usize::from(buf);
        chk_rbp(reg, bn)?;
        let dup = abi_bufs.contains(&reg) || syn_bufs.contains(&reg);
        req_ref(!dup, bn, "dup buf_regs")?;
        if bn < func.bufs.len() {
            abi_bufs.insert(reg);
        } else {
            syn_bufs.insert(reg);
        }
    }
    let has_buf = |r: &PhysReg| abi_bufs.contains(r) || syn_bufs.contains(r);
    let mut lens = BTreeSet::new();
    for (&buf, &reg) in &rm.buf_len_regs {
        let bn = usize::from(buf);
        req_ref(reg.class == RegClass::Gpr, bn, "buf_len not Gpr")?;
        chk_rbp(reg, bn)?;
        req_ref(!has_buf(&reg), bn, "buf_len aliases buf_regs")?;
        req_ref(lens.insert(reg), bn, "dup buf_len_regs")?;
    }
    for (i, &arg_id) in func.regions[func.root_region].arguments.iter().enumerate() {
        let is_buf = func.params.get(i).and_then(|p| p.buf).is_some()
            || func.nodes[arg_id].ty.is_mem_token();
        if !is_buf && let Some(&reg) = rm.assignments.get(&arg_id) {
            let alias = has_buf(&reg) || lens.contains(&reg);
            req_ref(!alias, arg_id, "root arg aliases buf/len")?;
        }
    }
    if let Some(sg) = rm.scratch_gpr {
        chk_rbp(sg, 0)?;
    }
    if let Some(sv) = rm.scratch_vec {
        check_reg_in_budget(p, sv, 0)?;
    }
    for &(nid, _, reg) in &rm.hoisted_consts {
        chk_rbp(reg, nid)?;
    }

    let mut outer = BTreeMap::new();
    for r in 0..func.regions.len() {
        collect_region_used_outer(func, r, &mut outer);
    }
    let (imm, rlu) = partition_buf_len_regs(func, rm, &outer);

    for reg in &func.regions {
        if let RegionKind::ThetaBody { .. } = reg.kind
            && let Some(moves) = rm.loop_back_edges.get(&reg.id)
        {
            for mv in moves {
                chk_rbp(mv.dst, reg.id)?;
                chk_rbp(mv.src, reg.id)?;
                let bad = has_buf(&mv.dst) || imm.contains(&mv.dst);
                req_ref(!bad, reg.id, "Theta back-edge clobbers buf/len")?;
            }
        }
    }

    let is_mv = |op: &_| matches!(op, MachineOp::Mov { .. } | MachineOp::StackArgLoad { .. });
    let is_pro =
        |op: &_, sn: Option<_>| sn.is_none() && (is_mv(op) || matches!(op, MachineOp::NopMarker));
    let mut lr = BTreeMap::new();
    let mut ops = Vec::new();
    for (bi, blk) in blks.iter().enumerate() {
        if blk.region != func.root_region {
            continue;
        }
        let mut pro = bi == 0;
        for (ii, ins) in blk.instrs.iter().enumerate() {
            if pro && !is_pro(&ins.op, ins.source_node) {
                pro = false;
            }
            let srcs = instr_src_regs(&ins.op);
            let cont = ii > 0 && ins.source_node.is_some() && {
                let p = &blk.instrs[ii - 1];
                p.source_node == ins.source_node && p.op == ins.op
            };
            let mut mark = |b, op_id: Option<NodeId>| {
                if !cont
                    && let Some(&r) = rm.buf_len_regs.get(&b)
                    && !imm.contains(&r)
                    && op_id.is_none_or(|id| {
                        srcs.contains(&r) && rm.assignments.get(&id).is_none_or(|&a| a == r)
                    })
                {
                    lr.insert(r, (bi, ii));
                }
            };
            if let Some(sn) = ins.source_node
                && let Some(node) = func.nodes.get(sn)
            {
                if let Op::SliceLen(b) = node.op {
                    mark(b, None);
                }
                ops.clear();
                node.op.operands(&mut ops);
                for &op in &ops {
                    if let Some(on) = func.nodes.get(op)
                        && on.region == func.root_region
                        && let Op::SliceLen(b) = on.op
                    {
                        mark(b, Some(op));
                    }
                }
            } else if bi == 0 && !pro && !matches!(ins.op, MachineOp::Ret { .. }) {
                for r in srcs {
                    if lens.contains(&r) && !imm.contains(&r) {
                        lr.insert(r, (bi, ii));
                    }
                }
            }
        }
    }

    let mut syn_w = BTreeSet::new();
    for (bi, blk) in blks.iter().enumerate() {
        let in_th = in_t.get(blk.region).copied().unwrap_or(false);
        let mut pro = bi == 0;
        for (ii, instr) in blk.instrs.iter().enumerate() {
            let nid = instr.source_node.unwrap_or(0);
            let ok = |c, msg| req_ref(c, nid, msg);
            let mv_load = is_mv(&instr.op);
            if pro && !is_pro(&instr.op, instr.source_node) {
                pro = false;
            }
            let is_vec = |r: &PhysReg| r.class == RegClass::Vec;
            match &instr.op {
                MachineOp::SimdFma { dst, a, b, c, .. } => {
                    ok([dst, a, b, c].into_iter().all(is_vec), "SimdFma Vec")?;
                }
                MachineOp::StackArgLoad { dst, arg_index } => {
                    ok(
                        dst.class == RegClass::Gpr && *arg_index >= 6,
                        "StackArgLoad",
                    )?;
                }
                MachineOp::SimdConstMask {
                    dst, lhs, lanes, ..
                } => {
                    ok(
                        is_vec(dst) && is_vec(lhs) && matches!(*lanes, 16 | 32),
                        "SimdMask",
                    )?;
                }
                _ => {}
            }
            let slots = instr_stack_slots(&instr.op);
            if !slots.is_empty() && in_th {
                return Err(spill_err());
            }
            for (slot, _) in slots {
                check_slot_bounds(slot, rm.frame_bytes, nid)?;
                if let Some(sn) = instr.source_node
                    && let Some(&exp) = rm.stack_slots.get(&sn)
                {
                    req_ref(slot == exp, sn, "spill slot mismatch")?;
                }
            }
            let srcs = instr_src_regs(&instr.op);
            for &r in &srcs {
                check_reg_in_budget(p, r, nid)?;
            }
            if let Some(dst) = instr_dst(&instr.op) {
                chk_rbp(dst, nid)?;
                ok(
                    !is_callee_saved(p, dst) || cs_set.contains(&dst),
                    "unsaved cs",
                )?;
                if abi_bufs.contains(&dst) || imm.contains(&dst) {
                    ok(mv_load && pro, "overwrites buf/len")?;
                } else if syn_bufs.contains(&dst) {
                    ok(mv_load && !in_th && syn_w.insert(dst), "overwrites syn buf")?;
                }
                if blk.region == func.root_region
                    && !pro
                    && let Some(&lp) = lr.get(&dst)
                {
                    let bad = (bi, ii) < lp || ((bi, ii) == lp && !srcs.contains(&dst));
                    ok(!bad, "root clobbers buf_len")?;
                }
                if let Some(sn) = instr.source_node
                    && let Some(&exp) = rm.assignments.get(&sn)
                {
                    req_ref(dst == exp, sn, "lowered dst != RegMap")?;
                }
            }
            if let MachineOp::Ret { vals } = &instr.op {
                ok(vals.len() == func.return_tys.len(), "Ret arity")?;
            }
        }
    }

    let (mut extra_root, mut skip_root) = (BTreeMap::new(), BTreeSet::new());
    if !rlu.is_empty() {
        for &nid in &func.regions[func.root_region].nodes {
            if let Op::SliceLen(b) = func.nodes[nid].op
                && let Some(&reg) = rm.buf_len_regs.get(&b)
                && let Some(&lu) = rlu.get(&reg)
            {
                extra_root.entry(reg).or_insert((lu + 1, nid));
                if rm.assignments.get(&nid) == Some(&reg) {
                    skip_root.insert(nid);
                }
            }
        }
    }

    let lv = RegionLivenessIndex::build(func);
    lv.check_map(func, &rm.assignments, &extra_root, &skip_root, "reg")?;
    check_cross_region_clobbers(func, rm, blks, &outer, &imm, &rlu)?;

    if !rm.stack_slots.is_empty() {
        let (em, es) = (BTreeMap::new(), BTreeSet::new());
        lv.check_map(func, &rm.stack_slots, &em, &es, "slot")?;
        check_stack_slot_cross_liveness(func, &rm.stack_slots, func.root_region, &es, &outer)?;
    }
    Ok(())
}
