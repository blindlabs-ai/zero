//! Liveness cache, cross-region clobber checks, and TCB-parity verification for Wizard-SPC.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    ArchProfile, Function, NodeId, Op, PhysReg, RegClass, RegMap, RegionId, RegionKind,
};
use crate::opt::chordal_ra::classify_buf_len_liveness;

use super::spc_alias::{compute_region_written_masks, gpr_bit, node_writes_gpr, resolve_node_gpr};
use super::types::GeneralLowerCtx;

pub(in super::super) struct LivenessCache {
    intervals: Vec<Option<(RegionId, usize, usize)>>,
    pub outer_memo: Vec<Vec<NodeId>>,
    pub in_theta: Vec<bool>,
    pub region_post_order: Vec<RegionId>,
    pub immortal_bufs: BTreeSet<u8>,
    pub root_only_bufs: BTreeSet<u8>,
}

impl LivenessCache {
    pub(super) fn build(func: &Function) -> Self {
        let (outer_memo, in_theta, region_post_order) = compute_outer_and_in_theta(func);
        let (immortal_bufs, root_only_bufs) = classify_buf_len_liveness(func);
        let mut intervals: Vec<Option<(RegionId, usize, usize)>> = vec![None; func.nodes.len()];
        let mut ops = Vec::new();
        for reg in &func.regions {
            for &arg_id in &reg.arguments {
                intervals[arg_id] = Some((reg.id, 0, 1));
            }
            for (k, &nid) in reg.nodes.iter().enumerate() {
                let step = k + 2;
                intervals[nid] = Some((reg.id, step, step));
                ops.clear();
                func.nodes[nid].op.operands(&mut ops);
                for &op_id in &ops {
                    if func.nodes[op_id].region != reg.id {
                        continue;
                    }
                    if let Some((r, s, e)) = intervals[op_id] {
                        intervals[op_id] = Some((r, s, e.max(step)));
                    }
                }
                let child_regs: &[RegionId] = match &func.nodes[nid].op {
                    Op::Gamma { branches, .. } => branches.as_slice(),
                    Op::Theta { body, .. } => std::slice::from_ref(body),
                    _ => &[],
                };
                for &child_reg in child_regs {
                    for &outer_id in &outer_memo[child_reg] {
                        if func.nodes[outer_id].region == reg.id
                            && let Some((r, s, e)) = intervals[outer_id]
                        {
                            intervals[outer_id] = Some((r, s, e.max(step)));
                        }
                    }
                }
            }
            for &res_id in &reg.results {
                if func.nodes[res_id].region != reg.id {
                    continue;
                }
                if let Some((r, s, _)) = intervals[res_id] {
                    intervals[res_id] = Some((r, s, usize::MAX));
                }
            }
        }
        Self {
            intervals,
            outer_memo,
            in_theta,
            region_post_order,
            immortal_bufs,
            root_only_bufs,
        }
    }

    pub(super) fn partition_buf_lens(
        &self,
        func: &Function,
        map: &RegMap,
    ) -> (
        BTreeSet<PhysReg>,
        BTreeMap<PhysReg, usize>,
        BTreeMap<PhysReg, NodeId>,
    ) {
        if self.immortal_bufs.is_empty()
            && self.root_only_bufs.is_empty()
            && map.buf_len_regs.is_empty()
        {
            return (BTreeSet::new(), BTreeMap::new(), BTreeMap::new());
        }
        let immortal_regs: BTreeSet<PhysReg> = map
            .buf_len_regs
            .iter()
            .filter(|(b, _)| self.immortal_bufs.contains(b))
            .map(|(_, &r)| r)
            .collect();
        if self.root_only_bufs.is_empty() || map.buf_len_regs.is_empty() {
            return (immortal_regs, BTreeMap::new(), BTreeMap::new());
        }
        let mut last_use: BTreeMap<PhysReg, usize> = BTreeMap::new();
        let mut rep_by_reg: BTreeMap<PhysReg, NodeId> = BTreeMap::new();
        let mut bump = |r: PhysReg, k: usize| {
            last_use
                .entry(r)
                .and_modify(|m| *m = (*m).max(k))
                .or_insert(k);
        };
        let mut ops = Vec::new();
        for (k, &nid) in func.regions[func.root_region].nodes.iter().enumerate() {
            if let Op::SliceLen(b) = func.nodes[nid].op
                && self.root_only_bufs.contains(&b)
                && let Some(&r) = map.buf_len_regs.get(&b)
            {
                rep_by_reg.entry(r).or_insert(nid);
                if map.assignments.contains_key(&nid) {
                    bump(r, k);
                }
            }
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            for &op in &ops {
                if let Op::SliceLen(b) = func.nodes[op].op
                    && self.root_only_bufs.contains(&b)
                    && let Some(&r) = map.buf_len_regs.get(&b)
                    && map.assignments.get(&op).is_none_or(|&a| a == r)
                {
                    bump(r, k);
                }
            }
        }
        (immortal_regs, last_use, rep_by_reg)
    }

    pub(super) fn interval_of(&self, nid: NodeId) -> Option<(RegionId, usize, usize)> {
        self.intervals.get(nid).copied().flatten()
    }

    #[inline]
    pub(super) fn outer_contains(&self, rid: RegionId, nid: NodeId) -> bool {
        self.outer_memo
            .get(rid)
            .is_some_and(|v| v.binary_search(&nid).is_ok())
    }

    pub(super) fn arg_last_use_step_in(
        &self,
        region_id: RegionId,
        arg_id: NodeId,
    ) -> Option<usize> {
        self.arg_last_use_step(region_id, arg_id)
    }

    fn arg_last_use_step(&self, region_id: RegionId, arg_id: NodeId) -> Option<usize> {
        let (r, _, end) = self.intervals.get(arg_id).copied().flatten()?;
        if r != region_id || end <= 1 {
            return None;
        }
        Some(if end == usize::MAX {
            usize::MAX
        } else {
            end - 2
        })
    }

    pub(super) fn check_disjoint_group(
        &self,
        region_id: RegionId,
        nodes: &[NodeId],
        extra_entry: Option<(usize, NodeId)>,
    ) -> bool {
        if nodes.len() + usize::from(extra_entry.is_some()) <= 1 {
            return true;
        }
        let mut spans: Vec<(usize, usize, NodeId)> =
            Vec::with_capacity(nodes.len() + usize::from(extra_entry.is_some()));
        if let Some((end, rep_nid)) = extra_entry {
            spans.push((0, end, rep_nid));
        }
        for &nid in nodes {
            if let Some((r, s, e)) = self.intervals.get(nid).copied().flatten()
                && r == region_id
            {
                spans.push((s, e, nid));
            }
        }
        spans.sort_unstable_by_key(|&(start, _, nid)| (start, nid));
        let mut active_end = 0usize;
        let mut has_active = false;
        for (start, end, _) in spans {
            if has_active && start < active_end {
                return false;
            }
            if !has_active || end > active_end {
                active_end = end;
                has_active = true;
            }
        }
        true
    }
}

pub(in super::super) fn compute_outer_and_in_theta(
    func: &Function,
) -> (Vec<Vec<NodeId>>, Vec<bool>, Vec<RegionId>) {
    let n = func.regions.len();
    let mut in_theta = vec![false; n];
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut stack = vec![(func.root_region, false)];
    while let Some((rid, inside_theta)) = stack.pop() {
        if visited[rid] {
            continue;
        }
        visited[rid] = true;
        in_theta[rid] = inside_theta;
        order.push(rid);
        for &nid in &func.regions[rid].nodes {
            match &func.nodes[nid].op {
                Op::Gamma { branches, .. } => {
                    for &br in branches {
                        if !visited[br] {
                            stack.push((br, inside_theta));
                        }
                    }
                }
                Op::Theta { body, .. } => {
                    if !visited[*body] {
                        stack.push((*body, true));
                    }
                }
                _ => {}
            }
        }
    }
    for (r, &vis) in visited.iter().enumerate() {
        if !vis {
            let mut cur = Some(r);
            let mut steps = 0usize;
            while let Some(rid) = cur
                && steps < n
            {
                if matches!(func.regions[rid].kind, RegionKind::ThetaBody { .. }) {
                    in_theta[r] = true;
                    break;
                }
                cur = func.regions[rid].parent;
                steps += 1;
            }
            order.push(r);
        }
    }
    order.reverse();
    let mut outer_memo: Vec<Vec<NodeId>> = vec![Vec::new(); n];
    let mut ops = Vec::new();
    let mut seen = vec![0u32; func.nodes.len()];
    let mut stamp = 0u32;
    for &rid in &order {
        let reg = &func.regions[rid];
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            seen.fill(0);
            stamp = 1;
        }
        let mut used = Vec::new();
        let mut push_outer = |id: NodeId| {
            if func.nodes[id].region != rid && id < seen.len() && seen[id] != stamp {
                seen[id] = stamp;
                used.push(id);
            }
        };
        for &nid in &reg.nodes {
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            for &op_id in &ops {
                push_outer(op_id);
            }
            match &func.nodes[nid].op {
                Op::Gamma { branches, .. } => {
                    for &br in branches {
                        for &u in &outer_memo[br] {
                            push_outer(u);
                        }
                    }
                }
                Op::Theta { body, .. } => {
                    for &u in &outer_memo[*body] {
                        push_outer(u);
                    }
                }
                _ => {}
            }
        }
        for &res in &reg.results {
            push_outer(res);
        }
        if used.len() > 1 {
            used.sort_unstable();
        }
        outer_memo[rid] = used;
    }
    (outer_memo, in_theta, order)
}

pub(in super::super) fn is_root_arg(func: &Function, nid: NodeId) -> bool {
    let node = &func.nodes[nid];
    node.region == func.root_region && matches!(node.op, Op::RegionArg { .. })
}

pub(super) fn collect_conflicting_project_owners(
    map: &RegMap,
    projects_by_owner: &[Vec<(usize, NodeId)>],
) -> BTreeSet<NodeId> {
    let mut bad = BTreeSet::new();
    for (owner, projs) in projects_by_owner.iter().enumerate() {
        if projs.len() <= 1 {
            continue;
        }
        let mut seen = BTreeSet::new();
        for &(_, proj_id) in projs {
            if let Some(&r) = map.assignments.get(&proj_id)
                && !seen.insert(r)
            {
                bad.insert(owner);
                break;
            }
        }
    }
    bad
}

fn reg_slot(r: PhysReg) -> usize {
    let idx = usize::from(r.index).min(31);
    if r.class == RegClass::Gpr {
        idx
    } else {
        32 + idx
    }
}

fn check_cross_liveness_region(
    func: &Function,
    map: &RegMap,
    liveness: &LivenessCache,
    projects_by_owner: &[Vec<(usize, NodeId)>],
    root_len_last_use: &BTreeMap<PhysReg, usize>,
    root_rid: RegionId,
) -> bool {
    let n_nodes = func.nodes.len();
    let mut in_live = vec![0u32; n_nodes];
    let mut stamp: u32 = 0;
    let mut ops = Vec::new();
    let mut by_reg: [Vec<NodeId>; 64] = std::array::from_fn(|_| Vec::new());
    let mut active_slots: u64 = 0;
    let mut live: Vec<NodeId> = Vec::new();
    let mut stack: Vec<(
        RegionId,
        Option<&[NodeId]>,
        Option<&[NodeId]>,
        Vec<NodeId>,
        u64,
    )> = vec![(root_rid, None, None, Vec::new(), 0)];
    while let Some((
        region_id,
        parent_gamma_inputs,
        parent_theta_inputs,
        enclosing_live,
        live_root_slots,
    )) = stack.pop()
    {
        let region = &func.regions[region_id];
        let is_theta = parent_theta_inputs.is_some();
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            in_live.fill(0);
            stamp = 1;
        }
        while active_slots != 0 {
            let s = active_slots.trailing_zeros() as usize;
            by_reg[s].clear();
            active_slots &= active_slots - 1;
        }
        live.clear();
        let insert_lv = |lv: &mut Vec<NodeId>,
                         by: &mut [Vec<NodeId>; 64],
                         slots_mask: &mut u64,
                         marks: &mut [u32],
                         st: u32,
                         id: NodeId| {
            if id < marks.len() && marks[id] != st {
                marks[id] = st;
                lv.push(id);
                if let Some(&r) = map.assignments.get(&id) {
                    let sl = reg_slot(r);
                    *slots_mask |= 1u64 << sl;
                    by[sl].push(id);
                }
            }
        };
        let remove_lv = |by: &mut [Vec<NodeId>; 64], marks: &mut [u32], id: NodeId| {
            if id < marks.len() && marks[id] != 0 {
                marks[id] = 0;
                if let Some(&r) = map.assignments.get(&id) {
                    by[reg_slot(r)].retain(|&x| x != id);
                }
            }
        };
        let mut persistent_outer = enclosing_live;
        if is_theta {
            for &u in &liveness.outer_memo[region_id] {
                if map.assignments.contains_key(&u) && !persistent_outer.contains(&u) {
                    persistent_outer.push(u);
                }
            }
        }
        for &u in &persistent_outer {
            insert_lv(
                &mut live,
                &mut by_reg,
                &mut active_slots,
                &mut in_live,
                stamp,
                u,
            );
        }
        for &res_id in &region.results {
            if map.assignments.contains_key(&res_id) {
                insert_lv(
                    &mut live,
                    &mut by_reg,
                    &mut active_slots,
                    &mut in_live,
                    stamp,
                    res_id,
                );
            }
        }
        for (idx, &nid) in region.nodes.iter().enumerate().rev() {
            if let Some(&nid_reg) = map.assignments.get(&nid)
                && ((live_root_slots & (1u64 << reg_slot(nid_reg))) != 0
                    || by_reg[reg_slot(nid_reg)]
                        .iter()
                        .any(|&live_id| live_id != nid && func.nodes[live_id].region != region_id))
            {
                return false;
            }
            remove_lv(&mut by_reg, &mut in_live, nid);
            let (child_regs, child_gamma_inputs, child_theta_inputs): (
                &[RegionId],
                Option<&[NodeId]>,
                Option<&[NodeId]>,
            ) = match &func.nodes[nid].op {
                Op::Gamma {
                    inputs, branches, ..
                } => (branches.as_slice(), Some(inputs.as_slice()), None),
                Op::Theta { inputs, body, .. } => {
                    (std::slice::from_ref(body), None, Some(inputs.as_slice()))
                }
                _ => (&[], None, None),
            };
            if !child_regs.is_empty() {
                let child_root_slots = if region_id == root_rid && !root_len_last_use.is_empty() {
                    root_len_last_use
                        .iter()
                        .filter(|&(_, &lp)| lp > idx)
                        .fold(0u64, |m, (&r, _)| m | (1u64 << reg_slot(r)))
                } else {
                    live_root_slots
                };
                for &(_, proj_id) in &projects_by_owner[nid] {
                    if let Some(&pr) = map.assignments.get(&proj_id)
                        && ((child_root_slots & (1u64 << reg_slot(pr))) != 0
                            || by_reg[reg_slot(pr)]
                                .iter()
                                .any(|&live_id| live_id != proj_id))
                    {
                        return false;
                    }
                }
                live.retain(|&id| in_live[id] == stamp);
                for &cr in child_regs {
                    stack.push((
                        cr,
                        child_gamma_inputs,
                        child_theta_inputs,
                        live.clone(),
                        child_root_slots,
                    ));
                }
                for &cr in child_regs {
                    for &u in &liveness.outer_memo[cr] {
                        if map.assignments.contains_key(&u) {
                            insert_lv(
                                &mut live,
                                &mut by_reg,
                                &mut active_slots,
                                &mut in_live,
                                stamp,
                                u,
                            );
                        }
                    }
                }
            }
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            for &op_id in &ops {
                if map.assignments.contains_key(&op_id) {
                    insert_lv(
                        &mut live,
                        &mut by_reg,
                        &mut active_slots,
                        &mut in_live,
                        stamp,
                        op_id,
                    );
                }
            }
        }
        if let Some(inputs) = parent_gamma_inputs {
            for (slot, &arg_id) in region.arguments.iter().enumerate() {
                let Some(&arg_reg) = map.assignments.get(&arg_id) else {
                    continue;
                };
                let in_id = inputs.get(slot).copied();
                let bad_root_len = (live_root_slots & (1u64 << reg_slot(arg_reg))) != 0
                    && !in_id.is_some_and(|id| {
                        matches!(
                            func.nodes.get(id).map(|n| &n.op),
                            Some(Op::SliceLen(b)) if map.buf_len_regs.get(b) == Some(&arg_reg)
                        )
                    });
                if bad_root_len
                    || by_reg[reg_slot(arg_reg)].iter().any(|&live_id| {
                        func.nodes[live_id].region != region_id && in_id != Some(live_id)
                    })
                {
                    return false;
                }
            }
        } else if let Some(inputs) = parent_theta_inputs {
            let mut persistent_mask = 0u64;
            let mut persistent_by_reg: [Vec<NodeId>; 64] = std::array::from_fn(|_| Vec::new());
            for &outer in &persistent_outer {
                if let Some(&r) = map.assignments.get(&outer) {
                    let sl = reg_slot(r);
                    persistent_mask |= 1u64 << sl;
                    persistent_by_reg[sl].push(outer);
                }
            }
            for (slot, &arg_id) in region.arguments.iter().enumerate() {
                let Some(&arg_reg) = map.assignments.get(&arg_id) else {
                    continue;
                };
                if (live_root_slots & (1u64 << reg_slot(arg_reg))) != 0 {
                    return false;
                }
                let in_id = inputs.get(slot).copied();
                let next_id = region.results.get(slot + 1).copied();
                for &outer in &persistent_by_reg[reg_slot(arg_reg)] {
                    if !(in_id == Some(outer) && next_id == Some(arg_id)) {
                        return false;
                    }
                }
            }
            if let Some(moves) = map.loop_back_edges.get(&region_id) {
                for mv in moves {
                    if mv.dst != mv.src
                        && ((persistent_mask | live_root_slots) & (1u64 << reg_slot(mv.dst))) != 0
                    {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn region_entry_writes_reg(
    func: &Function,
    map: &RegMap,
    aliases: &BTreeMap<NodeId, PhysReg>,
    target_region: RegionId,
    inputs: &[NodeId],
    target: PhysReg,
) -> bool {
    func.regions[target_region]
        .arguments
        .iter()
        .enumerate()
        .any(|(slot, &arg_id)| {
            !func.nodes[arg_id].ty.is_mem_token()
                && resolve_node_gpr(func, map, aliases, arg_id) == Some(target)
                && inputs
                    .get(slot)
                    .copied()
                    .and_then(|in_id| resolve_node_gpr(func, map, aliases, in_id))
                    != Some(target)
        })
}

fn child_writes_reg_only_at_exit_project(
    func: &Function,
    map: &RegMap,
    aliases: &BTreeMap<NodeId, PhysReg>,
    written_masks: &[u32],
    child_op: &Op,
    target: PhysReg,
) -> bool {
    let (inputs, regs, is_theta) = match child_op {
        Op::Gamma {
            inputs, branches, ..
        } => (inputs.as_slice(), branches.as_slice(), false),
        Op::Theta { inputs, body, .. } => (inputs.as_slice(), std::slice::from_ref(body), true),
        _ => return false,
    };
    let tbit = gpr_bit(target);
    regs.iter().all(|&rid| {
        !region_entry_writes_reg(func, map, aliases, rid, inputs, target)
            && (written_masks[rid] & tbit) == 0
            && (!is_theta
                || map
                    .loop_back_edges
                    .get(&rid)
                    .is_none_or(|mvs| mvs.iter().all(|m| m.dst == m.src || m.dst != target)))
    })
}

fn region_subtree_captures(outer_memo: &[Vec<NodeId>], op: &Op, target_id: NodeId) -> bool {
    match op {
        Op::Gamma { branches, .. } => branches.iter().any(|&br| {
            outer_memo
                .get(br)
                .is_some_and(|s| s.binary_search(&target_id).is_ok())
        }),
        Op::Theta { body, .. } => outer_memo
            .get(*body)
            .is_some_and(|s| s.binary_search(&target_id).is_ok()),
        _ => false,
    }
}

fn check_aliases_sound(
    func: &Function,
    map: &RegMap,
    aliases: &BTreeMap<NodeId, PhysReg>,
    liveness: &LivenessCache,
    projects_by_owner: &[Vec<(usize, NodeId)>],
    written_masks: &[u32],
    root_len_last_use: &BTreeMap<PhysReg, usize>,
    root_region_id: RegionId,
) -> bool {
    if aliases.is_empty() {
        return true;
    }
    let mut in_live = vec![0u32; func.nodes.len()];
    let mut stamp: u32 = 0;
    let mut live_ids: Vec<NodeId> = Vec::new();
    let mut ops: Vec<NodeId> = Vec::new();
    let mut live_after_node: Vec<u32> = Vec::new();
    let mut stack: Vec<(RegionId, u32)> = vec![(root_region_id, 0)];

    while let Some((region_id, enclosing_live_mask)) = stack.pop() {
        let region = &func.regions[region_id];
        let mut outer_mask = enclosing_live_mask;
        if matches!(region.kind, RegionKind::ThetaBody { .. }) {
            for &u in &liveness.outer_memo[region_id] {
                if let Some(&r) = map.assignments.get(&u).or_else(|| aliases.get(&u)) {
                    outer_mask |= gpr_bit(r);
                }
            }
        }
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            in_live.fill(0);
            stamp = 1;
        }
        live_ids.clear();
        let mut live_gpr_counts = [0u32; 32];
        let mut live_mask = outer_mask;
        let insert_live = |id: NodeId,
                           live_vec: &mut Vec<NodeId>,
                           marks: &mut [u32],
                           st: u32,
                           counts: &mut [u32; 32],
                           mask: &mut u32| {
            if id < marks.len() && marks[id] != st {
                marks[id] = st;
                live_vec.push(id);
                if let Some(r) = resolve_node_gpr(func, map, aliases, id) {
                    let idx = usize::from(r.index);
                    if idx < 32 {
                        counts[idx] += 1;
                        *mask |= 1u32 << idx;
                    }
                }
            }
        };
        let remove_live =
            |id: NodeId, marks: &mut [u32], st: u32, counts: &mut [u32; 32], mask: &mut u32| {
                if id < marks.len() && marks[id] == st {
                    marks[id] = 0;
                    if let Some(r) = resolve_node_gpr(func, map, aliases, id) {
                        let idx = usize::from(r.index);
                        if idx < 32 && counts[idx] > 0 {
                            counts[idx] -= 1;
                            if counts[idx] == 0 && (outer_mask & (1u32 << idx)) == 0 {
                                *mask &= !(1u32 << idx);
                            }
                        }
                    }
                }
            };
        for &res_id in &region.results {
            insert_live(
                res_id,
                &mut live_ids,
                &mut in_live,
                stamp,
                &mut live_gpr_counts,
                &mut live_mask,
            );
        }
        live_after_node.clear();
        live_after_node.resize(region.nodes.len(), 0);
        for (idx, &nid) in region.nodes.iter().enumerate().rev() {
            let mut root_len_mask = 0u32;
            if region_id == root_region_id && !root_len_last_use.is_empty() {
                for (&r, &lp) in root_len_last_use {
                    if lp > idx {
                        root_len_mask |= gpr_bit(r);
                    }
                }
            }
            live_after_node[idx] = live_mask | root_len_mask;
            remove_live(
                nid,
                &mut in_live,
                stamp,
                &mut live_gpr_counts,
                &mut live_mask,
            );
            match &func.nodes[nid].op {
                Op::Gamma { branches, .. } => {
                    for &br in branches {
                        for &u in &liveness.outer_memo[br] {
                            insert_live(
                                u,
                                &mut live_ids,
                                &mut in_live,
                                stamp,
                                &mut live_gpr_counts,
                                &mut live_mask,
                            );
                        }
                    }
                }
                Op::Theta { body, .. } => {
                    for &u in &liveness.outer_memo[*body] {
                        insert_live(
                            u,
                            &mut live_ids,
                            &mut in_live,
                            stamp,
                            &mut live_gpr_counts,
                            &mut live_mask,
                        );
                    }
                }
                _ => {}
            }
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            for &op_id in &ops {
                if func.nodes[op_id].region == region_id {
                    insert_live(
                        op_id,
                        &mut live_ids,
                        &mut in_live,
                        stamp,
                        &mut live_gpr_counts,
                        &mut live_mask,
                    );
                }
            }
        }

        for (slot, &arg_id) in region.arguments.iter().enumerate() {
            let Some(&alias_r) = aliases.get(&arg_id) else {
                continue;
            };
            if region.arguments.iter().any(|&other| {
                other != arg_id && resolve_node_gpr(func, map, aliases, other) == Some(alias_r)
            }) {
                return false;
            }
            let parent_inputs: Option<&[NodeId]> = match region.kind {
                RegionKind::GammaBranch { gamma_node, .. } => match &func.nodes[gamma_node].op {
                    Op::Gamma { inputs, .. } => Some(inputs.as_slice()),
                    _ => None,
                },
                RegionKind::ThetaBody { theta_node } => match &func.nodes[theta_node].op {
                    Op::Theta { inputs, .. } => Some(inputs.as_slice()),
                    _ => None,
                },
                RegionKind::Root => None,
            };
            let alias_bit = gpr_bit(alias_r);
            if (enclosing_live_mask & alias_bit) != 0
                && parent_inputs.is_some_and(|inputs| {
                    inputs
                        .get(slot)
                        .copied()
                        .and_then(|in_id| resolve_node_gpr(func, map, aliases, in_id))
                        != Some(alias_r)
                })
            {
                return false;
            }
            if let RegionKind::ThetaBody { .. } = region.kind {
                if (written_masks[region_id] & alias_bit) != 0 {
                    return false;
                }
            } else if let RegionKind::GammaBranch { gamma_node, .. } = region.kind
                && (written_masks[region_id] & alias_bit) != 0
                && let Some(w_step) = earliest_reg_write_in_region(
                    func,
                    map,
                    aliases,
                    projects_by_owner,
                    Some(written_masks),
                    region_id,
                    alias_r,
                )
            {
                if (enclosing_live_mask & alias_bit) != 0 {
                    return false;
                }
                let lu = liveness.arg_last_use_step(region_id, arg_id);
                match lu {
                    None => {}
                    Some(usize::MAX) => return false,
                    Some(k) => {
                        let child_op = &func.nodes[region.nodes[w_step]].op;
                        let is_child = matches!(child_op, Op::Gamma { .. } | Op::Theta { .. });
                        let allow_exit_proj = w_step == k
                            && is_child
                            && child_writes_reg_only_at_exit_project(
                                func,
                                map,
                                aliases,
                                written_masks,
                                child_op,
                                alias_r,
                            )
                            && !region.nodes[k..].iter().any(|&later_nid| {
                                region_subtree_captures(
                                    &liveness.outer_memo,
                                    &func.nodes[later_nid].op,
                                    arg_id,
                                )
                            });
                        if !allow_exit_proj
                            && ((is_child && w_step <= k) || (!is_child && w_step < k))
                        {
                            return false;
                        }
                    }
                }
                if let Some(projs) = projects_by_owner.get(gamma_node) {
                    for &(slot, proj_id) in projs {
                        if map.assignments.get(&proj_id) == Some(&alias_r)
                            && region.results.get(slot).copied() != Some(arg_id)
                            && lu == Some(usize::MAX)
                        {
                            return false;
                        }
                    }
                }
            }
        }

        for (idx, &nid) in region.nodes.iter().enumerate() {
            match &func.nodes[nid].op {
                Op::Gamma { branches, .. } => {
                    for &br in branches {
                        stack.push((br, live_after_node[idx]));
                    }
                }
                Op::Theta { body, .. } => {
                    stack.push((*body, live_after_node[idx]));
                }
                _ => {}
            }
        }
    }
    true
}

pub(super) fn earliest_reg_write_in_region(
    func: &Function,
    map: &RegMap,
    aliases: &BTreeMap<NodeId, PhysReg>,
    projects_by_owner: &[Vec<(usize, NodeId)>],
    written_masks: Option<&[u32]>,
    region_id: RegionId,
    target: PhysReg,
) -> Option<usize> {
    let region = &func.regions[region_id];
    let tbit = gpr_bit(target);
    for (step, &nid) in region.nodes.iter().enumerate() {
        let node = &func.nodes[nid];
        if node_writes_gpr(node) && map.assignments.get(&nid) == Some(&target) {
            return Some(step);
        }
        let (inputs, regs, is_theta) = match &node.op {
            Op::Gamma {
                inputs, branches, ..
            } => (inputs.as_slice(), branches.as_slice(), false),
            Op::Theta { inputs, body, .. } => (inputs.as_slice(), std::slice::from_ref(body), true),
            _ => continue,
        };
        if projects_by_owner[nid]
            .iter()
            .any(|&(_, pid)| map.assignments.get(&pid) == Some(&target))
        {
            return Some(step);
        }
        if regs.iter().any(|&rid| {
            region_entry_writes_reg(func, map, aliases, rid, inputs, target)
                || (is_theta
                    && map
                        .loop_back_edges
                        .get(&rid)
                        .is_some_and(|mvs| mvs.iter().any(|m| m.dst != m.src && m.dst == target)))
                || written_masks.map_or_else(
                    || {
                        earliest_reg_write_in_region(
                            func,
                            map,
                            aliases,
                            projects_by_owner,
                            None,
                            rid,
                            target,
                        )
                        .is_some()
                    },
                    |masks| (masks[rid] & tbit) != 0,
                )
        }) {
            return Some(step);
        }
    }
    None
}

pub(super) fn is_map_tcb_valid(
    func: &Function,
    profile: ArchProfile,
    map: &RegMap,
    aliases: &BTreeMap<NodeId, PhysReg>,
    liveness: &LivenessCache,
    projects_by_owner: &[Vec<(usize, NodeId)>],
    require_scratches: (bool, bool),
) -> bool {
    let budget = profile.budget();
    let reserved = GeneralLowerCtx::reserved_abi_gpr_mask(func, profile, map);
    let has_alloc = func.nodes.iter().any(|n| matches!(n.op, Op::Alloc { .. }));
    let forbid_rbp = has_alloc || (reserved & (1u32 << 9)) != 0;

    let mut seen_buf_mask = 0u64;
    for r in map.all_buf_regs() {
        let bit = 1u64 << reg_slot(r);
        if r.class != RegClass::Gpr
            || usize::from(r.index) >= budget.max_gprs
            || (forbid_rbp && r == PhysReg::gpr(9))
            || (seen_buf_mask & bit) != 0
        {
            return false;
        }
        seen_buf_mask |= bit;
    }
    for (i, &arg_id) in func.regions[func.root_region].arguments.iter().enumerate() {
        let is_buf = func.params.get(i).and_then(|p| p.buf).is_some()
            || func.nodes[arg_id].ty.is_mem_token();
        if !is_buf
            && let Some(&reg) = map.assignments.get(&arg_id)
            && (seen_buf_mask & (1u64 << reg_slot(reg))) != 0
        {
            return false;
        }
    }

    let (immortal_buf_len_regs, root_len_last_use, root_len_rep) =
        liveness.partition_buf_lens(func, map);
    let mut fixed_slot_mask = 0u64;
    for r in map
        .buf_regs
        .values()
        .chain(immortal_buf_len_regs.iter())
        .copied()
        .chain(map.hoisted_consts.iter().map(|&(_, _, r)| r))
    {
        fixed_slot_mask |= 1u64 << reg_slot(r);
    }

    for (&nid, &reg) in &map.assignments {
        let max = if reg.class == RegClass::Gpr {
            budget.max_gprs
        } else {
            budget.max_vecs
        };
        if usize::from(reg.index) >= max {
            return false;
        }
        if forbid_rbp && reg == PhysReg::gpr(9) {
            return false;
        }
        let node = &func.nodes[nid];
        if !matches!(node.op, Op::RegionArg { .. })
            && (fixed_slot_mask & (1u64 << reg_slot(reg))) != 0
        {
            return false;
        }
    }
    for (rid, moves) in &map.loop_back_edges {
        for mv in moves {
            if (fixed_slot_mask & (1u64 << reg_slot(mv.dst))) != 0 {
                return false;
            }
            if forbid_rbp && (mv.dst == PhysReg::gpr(9) || mv.src == PhysReg::gpr(9)) {
                return false;
            }
            if liveness.in_theta.get(*rid).copied() != Some(true) {
                return false;
            }
        }
    }
    let mut extra_root: BTreeMap<u8, (usize, NodeId)> = BTreeMap::new();
    for (&r, &lu) in &root_len_last_use {
        if let Some(&rep_nid) = root_len_rep.get(&r) {
            extra_root.insert(reg_slot(r) as u8, (lu + 2, rep_nid));
        }
    }
    let mut grouped: Vec<(RegionId, u8, NodeId)> = Vec::with_capacity(map.assignments.len());
    for (&nid, &reg) in &map.assignments {
        if !root_len_last_use.is_empty()
            && func.nodes[nid].region == func.root_region
            && let Op::SliceLen(b) = func.nodes[nid].op
            && map.buf_len_regs.get(&b) == Some(&reg)
            && root_len_last_use.contains_key(&reg)
        {
            continue;
        }
        grouped.push((func.nodes[nid].region, reg_slot(reg) as u8, nid));
    }
    grouped.sort_unstable();
    let mut peers: Vec<NodeId> = Vec::new();
    let mut i = 0usize;
    while i < grouped.len() {
        let (rid, slot, _) = grouped[i];
        peers.clear();
        while i < grouped.len() && grouped[i].0 == rid && grouped[i].1 == slot {
            peers.push(grouped[i].2);
            i += 1;
        }
        let extra = (rid == func.root_region)
            .then(|| extra_root.get(&slot).copied())
            .flatten();
        if !liveness.check_disjoint_group(rid, &peers, extra) {
            return false;
        }
    }
    if !check_cross_liveness_region(
        func,
        map,
        liveness,
        projects_by_owner,
        &root_len_last_use,
        func.root_region,
    ) {
        return false;
    }
    let written_masks = compute_region_written_masks(
        func,
        map,
        aliases,
        &liveness.region_post_order,
        projects_by_owner,
    );
    if !check_aliases_sound(
        func,
        map,
        aliases,
        liveness,
        projects_by_owner,
        &written_masks,
        &root_len_last_use,
        func.root_region,
    ) {
        return false;
    }
    if require_scratches.0 || require_scratches.1 {
        let (s0, s1) = GeneralLowerCtx::compute_spill_scratches(func, profile, map, aliases);
        if (require_scratches.0 && s0.is_none()) || (require_scratches.1 && s1.is_none()) {
            return false;
        }
    }
    true
}
