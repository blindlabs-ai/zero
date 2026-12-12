//! Non-interfering `SpillSet` stack-slot coalescing and disjointness verification.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{DangerSignal, Function, NodeId, Op, RegMap, RegionId};
use crate::opt::ir_util::collect_region_outer_used_sparse;

use super::super::types::LivenessGraph;

/// One shared stack slot and the non-interfering spilled virtual nodes coalesced onto it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpillSet {
    pub slot: u16,
    pub members: Vec<NodeId>,
}

/// Complete `SpillSet` coalescing plan and frame savings summary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpillSetPlan {
    pub sets: Vec<SpillSet>,
    pub node_to_slot: BTreeMap<NodeId, u16>,
    pub slots_naive: usize,
    pub slots_coalesced: usize,
    pub frame_bytes_naive: u32,
    pub frame_bytes_coalesced: u32,
}

#[inline]
pub(crate) fn aligned_frame_bytes_for_slots(slot_count: usize) -> u32 {
    if slot_count == 0 {
        0
    } else {
        (((slot_count as u32) * 8 + 15) / 16) * 16
    }
}

struct NodeSpanTable {
    pos: Vec<Option<(RegionId, bool, usize)>>,
    last_use: Vec<Option<usize>>,
    outer_memo: Vec<Vec<NodeId>>,
}

impl NodeSpanTable {
    fn build(func: &Function) -> Self {
        let n = func.nodes.len();
        let mut pos = vec![None; n];
        for reg in &func.regions {
            for (is_arg, list) in [(true, &reg.arguments), (false, &reg.nodes)] {
                for (idx, &id) in list.iter().enumerate() {
                    if let Some(entry) = pos.get_mut(id) {
                        *entry = Some((reg.id, is_arg, idx));
                    }
                }
            }
        }
        let outer_memo = collect_region_outer_used_sparse(func, false, None);
        let mut last_use = vec![None; n];
        let mut ops = Vec::new();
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
                let child_regs: &[RegionId] = match &func.nodes[nid].op {
                    Op::Gamma { branches, .. } => branches,
                    Op::Theta { body, .. } => std::slice::from_ref(body),
                    _ => &[],
                };
                for &cr in child_regs {
                    for &outer in &outer_memo[cr] {
                        if pos
                            .get(outer)
                            .copied()
                            .flatten()
                            .is_some_and(|(r, _, _)| r == reg.id)
                        {
                            last_use[outer] = Some(last_use[outer].map_or(k, |prev| prev.max(k)));
                        }
                    }
                }
            }
            for &g_id in reg.proof_guards.values() {
                if pos
                    .get(g_id)
                    .copied()
                    .flatten()
                    .is_some_and(|(r, _, _)| r == reg.id)
                {
                    last_use[g_id] = Some(usize::MAX);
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
        Self {
            pos,
            last_use,
            outer_memo,
        }
    }

    fn interval_in_region(&self, region_id: RegionId, nid: NodeId) -> Option<(usize, usize)> {
        let (nid_reg, is_arg, p) = self.pos.get(nid).copied().flatten()?;
        if nid_reg != region_id {
            return None;
        }
        let lu = self.last_use.get(nid).copied().flatten();
        if is_arg {
            let lu_pos = lu?;
            Some((0, lu_pos.saturating_add(1)))
        } else {
            let start = p + 1;
            let end = lu.filter(|&k| k > p).map_or(start, |k| k.saturating_add(1));
            Some((start, end))
        }
    }

    fn check_region_group(
        &self,
        region_id: RegionId,
        peers: &[NodeId],
    ) -> Result<(), DangerSignal> {
        if peers.len() <= 1 {
            return Ok(());
        }
        let mut ivals: Vec<(usize, usize, NodeId)> = Vec::with_capacity(peers.len());
        for &nid in peers {
            if let Some((start, end)) = self.interval_in_region(region_id, nid) {
                ivals.push((start, end, nid));
            }
        }
        ivals.sort_unstable_by_key(|&(start, _, nid)| (start, nid));
        let mut active: Option<(usize, NodeId)> = None;
        for (start, end, nid) in ivals {
            if let Some((prev_end, prev_nid)) = active
                && start < prev_end
            {
                return Err(DangerSignal::TcbRefinementFailure {
                    node: nid.max(prev_nid),
                    detail: format!(
                        "interfering SpillSet slot merge between nodes {} and {}",
                        prev_nid.min(nid),
                        prev_nid.max(nid)
                    ),
                });
            }
            if active.is_none_or(|(pe, _)| end > pe) {
                active = Some((end, nid));
            }
        }
        Ok(())
    }
}

struct CrossRegionFrame {
    region_id: RegionId,
    rev_pos: usize,
    entered: bool,
    resumed_from_children: bool,
    added_here: Vec<(NodeId, u16)>,
}

fn add_cross_region_node(
    id: NodeId,
    slots: &BTreeMap<NodeId, u16>,
    live: &mut BTreeSet<NodeId>,
    slot_counts: &mut [usize],
    added_here: &mut Vec<(NodeId, u16)>,
) {
    if let Some(&s) = slots.get(&id)
        && live.insert(id)
    {
        slot_counts[usize::from(s)] += 1;
        added_here.push((id, s));
    }
}

fn check_cross_region_slots(
    func: &Function,
    spans: &NodeSpanTable,
    slots: &BTreeMap<NodeId, u16>,
    root_region_id: RegionId,
    live: &mut BTreeSet<NodeId>,
    slot_counts: &mut [usize],
) -> Result<(), DangerSignal> {
    let mut ops = Vec::new();
    let mut stack = vec![CrossRegionFrame {
        region_id: root_region_id,
        rev_pos: 0,
        entered: false,
        resumed_from_children: false,
        added_here: Vec::new(),
    }];
    while let Some(frame) = stack.last_mut() {
        let region = &func.regions[frame.region_id];
        if !frame.entered {
            frame.entered = true;
            for &res_id in &region.results {
                add_cross_region_node(res_id, slots, live, slot_counts, &mut frame.added_here);
            }
        }
        if frame.rev_pos < region.nodes.len() {
            let nid = region.nodes[region.nodes.len() - 1 - frame.rev_pos];
            if !frame.resumed_from_children {
                if let Some(&s) = slots.get(&nid) {
                    if live.remove(&nid) {
                        slot_counts[usize::from(s)] -= 1;
                    }
                    if slot_counts[usize::from(s)] > 0 {
                        return Err(DangerSignal::TcbRefinementFailure {
                            node: nid,
                            detail: format!("cross-region SpillSet collision on slot {s}"),
                        });
                    }
                }
                if let Op::Gamma { branches, .. } = &func.nodes[nid].op
                    && !branches.is_empty()
                {
                    frame.resumed_from_children = true;
                    for &br in branches.iter().rev() {
                        stack.push(CrossRegionFrame {
                            region_id: br,
                            rev_pos: 0,
                            entered: false,
                            resumed_from_children: false,
                            added_here: Vec::new(),
                        });
                    }
                    continue;
                }
            }
            let child_regs: &[RegionId] = match &func.nodes[nid].op {
                Op::Gamma { branches, .. } => branches,
                Op::Theta { body, .. } => std::slice::from_ref(body),
                _ => &[],
            };
            for &cr in child_regs {
                for &outer in &spans.outer_memo[cr] {
                    add_cross_region_node(outer, slots, live, slot_counts, &mut frame.added_here);
                }
            }
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            for &op_id in &ops {
                add_cross_region_node(op_id, slots, live, slot_counts, &mut frame.added_here);
            }
            frame.resumed_from_children = false;
            frame.rev_pos += 1;
            continue;
        }
        for &arg_id in &region.arguments {
            if let Some(&s) = slots.get(&arg_id) {
                if live.remove(&arg_id) {
                    slot_counts[usize::from(s)] -= 1;
                }
                if slot_counts[usize::from(s)] > 0 {
                    return Err(DangerSignal::TcbRefinementFailure {
                        node: arg_id,
                        detail: format!("cross-region SpillSet collision on slot {s}"),
                    });
                }
            }
        }
        let popped = stack.pop().expect("active region frame");
        for (id, s) in popped.added_here {
            if live.remove(&id) {
                slot_counts[usize::from(s)] -= 1;
            }
        }
    }
    Ok(())
}

/// Verifies that every shared `SpillSet` stack slot in `stack_slots` has strictly
/// disjoint liveness intervals and zero cross-region overlaps in O(V).
pub fn verify_spill_sets_disjoint(
    func: &Function,
    stack_slots: &BTreeMap<NodeId, u16>,
) -> Result<(), DangerSignal> {
    if stack_slots.is_empty() {
        return Ok(());
    }
    let spans = NodeSpanTable::build(func);
    let mut grouped: BTreeMap<(RegionId, u16), Vec<NodeId>> = BTreeMap::new();
    let mut max_slot = 0u16;
    for (&nid, &slot) in stack_slots {
        let Some(node) = func.nodes.get(nid) else {
            return Err(DangerSignal::MalformedBinary {
                detail: format!("stack slot references missing node {nid}"),
            });
        };
        max_slot = max_slot.max(slot);
        grouped.entry((node.region, slot)).or_default().push(nid);
    }
    for ((rid, _), peers) in &grouped {
        spans.check_region_group(*rid, peers)?;
    }
    let mut live = BTreeSet::new();
    let mut slot_counts = vec![0usize; usize::from(max_slot) + 1];
    check_cross_region_slots(
        func,
        &spans,
        stack_slots,
        func.root_region,
        &mut live,
        &mut slot_counts,
    )
}

fn collect_spill_interference(
    func: &Function,
    liveness: &LivenessGraph,
    spans: &NodeSpanTable,
    spilled: &BTreeSet<NodeId>,
) -> BTreeMap<NodeId, BTreeSet<NodeId>> {
    let mut interf: BTreeMap<NodeId, BTreeSet<NodeId>> =
        spilled.iter().map(|&n| (n, BTreeSet::new())).collect();
    for &u in spilled {
        if let Some(adj) = liveness.adj.get(u) {
            for &v in adj {
                if v != u && spilled.contains(&v) {
                    if let Some(s) = interf.get_mut(&u) {
                        s.insert(v);
                    }
                    if let Some(s) = interf.get_mut(&v) {
                        s.insert(u);
                    }
                }
            }
        }
    }
    let spilled_vec: Vec<NodeId> = spilled.iter().copied().collect();
    for (i, &u) in spilled_vec.iter().enumerate() {
        let ru = func.nodes[u].region;
        let iu = spans.interval_in_region(ru, u);
        for &v in &spilled_vec[i + 1..] {
            let rv = func.nodes[v].region;
            let overlap = if ru == rv {
                match (iu, spans.interval_in_region(rv, v)) {
                    (Some((sa, ea)), Some((sb, eb))) => sa < eb && sb < ea,
                    _ => true,
                }
            } else {
                false
            };
            if overlap {
                if let Some(s) = interf.get_mut(&u) {
                    s.insert(v);
                }
                if let Some(s) = interf.get_mut(&v) {
                    s.insert(u);
                }
            }
        }
    }
    interf
}

/// Coalesces non-interfering spilled nodes into shared `SpillSet` stack slots.
pub(crate) fn coalesce_spill_sets(
    func: &Function,
    liveness: &LivenessGraph,
    spilled: &BTreeSet<NodeId>,
) -> SpillSetPlan {
    if spilled.is_empty() {
        return SpillSetPlan {
            sets: Vec::new(),
            node_to_slot: BTreeMap::new(),
            slots_naive: 0,
            slots_coalesced: 0,
            frame_bytes_naive: 0,
            frame_bytes_coalesced: 0,
        };
    }
    let spans = NodeSpanTable::build(func);
    let interf = collect_spill_interference(func, liveness, &spans, spilled);

    let mut order: Vec<NodeId> = spilled.iter().copied().collect();
    order.sort_by_key(|&nid| {
        let (rid, is_arg, pos) = spans.pos[nid].unwrap_or((func.nodes[nid].region, false, nid));
        (rid, !is_arg, pos, nid)
    });

    let mut sets: Vec<SpillSet> = Vec::new();
    let mut node_to_slot: BTreeMap<NodeId, u16> = BTreeMap::new();

    for nid in order {
        let conflicts = &interf[&nid];
        let mut chosen: Option<u16> = None;

        if let Some(prefs) = liveness.coalesce_prefs.get(nid) {
            for &peer in prefs {
                if let Some(&slot) = node_to_slot.get(&peer)
                    && sets[usize::from(slot)]
                        .members
                        .iter()
                        .all(|m| !conflicts.contains(m))
                {
                    chosen = Some(slot);
                    break;
                }
            }
        }
        if chosen.is_none() {
            for set in &sets {
                if set.members.iter().all(|m| !conflicts.contains(m)) {
                    chosen = Some(set.slot);
                    break;
                }
            }
        }
        match chosen {
            Some(slot) => {
                sets[usize::from(slot)].members.push(nid);
                node_to_slot.insert(nid, slot);
            }
            None => {
                let slot = sets.len() as u16;
                sets.push(SpillSet {
                    slot,
                    members: vec![nid],
                });
                node_to_slot.insert(nid, slot);
            }
        }
    }

    if verify_spill_sets_disjoint(func, &node_to_slot).is_err() {
        sets.clear();
        node_to_slot.clear();
        for (idx, &nid) in spilled.iter().enumerate() {
            let slot = idx as u16;
            sets.push(SpillSet {
                slot,
                members: vec![nid],
            });
            node_to_slot.insert(nid, slot);
        }
    }

    let slots_naive = spilled.len();
    let slots_coalesced = sets.len();
    SpillSetPlan {
        sets,
        node_to_slot,
        slots_naive,
        slots_coalesced,
        frame_bytes_naive: aligned_frame_bytes_for_slots(slots_naive),
        frame_bytes_coalesced: aligned_frame_bytes_for_slots(slots_coalesced),
    }
}

pub(crate) fn apply_spill_set_coalescing(
    func: &Function,
    liveness: &LivenessGraph,
    spilled: &BTreeSet<NodeId>,
    reg_map: &mut RegMap,
) -> SpillSetPlan {
    let plan = coalesce_spill_sets(func, liveness, spilled);
    reg_map.stack_slots = plan.node_to_slot.clone();
    reg_map.spills = reg_map.stack_slots.len();
    reg_map.hot_spills = 0;
    reg_map.frame_bytes = plan.frame_bytes_coalesced;
    plan
}
