//! Unified monotone weighted-coloring solver over the 4-tier storage lattice:
//! `Imm(0) < Gpr(1) < Xmm(2) < Stack(10)`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{Function, NodeId};
use crate::opt::chordal_ra::LivenessGraph;
use crate::opt::cold_spill::{is_clique, maximum_cardinality_peo};

use super::lattice::{
    LatticeErr, NodeEligibility, StorageCaps, StorageLoc, StoragePlan, StorageTier,
    build_unified_liveness, clique_floor_for_nodes, compute_node_eligibility,
};

fn node_priority_bucket(elig: NodeEligibility) -> u8 {
    match (elig.is_hot, elig.can_gpr, elig.can_xmm) {
        (true, true, false) => 0,
        (true, false, true) => 1,
        (true, true, true) => 2,
        (false, true, false) => 3,
        (false, false, true) => 4,
        (false, true, true) => 5,
        _ => 6,
    }
}

fn find_peak_clique(
    graph: &LivenessGraph,
    peo: &[NodeId],
    elig: &[NodeEligibility],
    caps: StorageCaps,
) -> (Vec<NodeId>, u64) {
    let mut pos = vec![usize::MAX; graph.num_nodes];
    for (idx, &v) in peo.iter().enumerate() {
        pos[v] = idx;
    }
    let mut best_clique = Vec::new();
    let mut best_floor = 0u64;
    let mut cand = Vec::new();
    for (idx, &v) in peo.iter().enumerate() {
        cand.clear();
        cand.push(v);
        for &u in &graph.adj[v] {
            if pos[u] < idx {
                cand.push(u);
            }
        }
        if is_clique(graph, &cand) {
            let floor = clique_floor_for_nodes(&cand, elig, caps);
            if floor > best_floor || (floor == best_floor && cand.len() > best_clique.len()) {
                best_floor = floor;
                best_clique = cand.clone();
            }
        }
    }
    (best_clique, best_floor)
}

fn pick_preferred_reg(
    prefs: &[NodeId],
    locs: &[Option<StorageLoc>],
    used: &[bool],
    want_gpr: bool,
) -> Option<u8> {
    for &peer in prefs {
        let cand = match locs.get(peer).copied().flatten() {
            Some(StorageLoc::Gpr(r)) if want_gpr => Some(r),
            Some(StorageLoc::Xmm(x)) if !want_gpr => Some(x),
            _ => None,
        };
        if let Some(idx) = cand
            && used.get(usize::from(idx)) == Some(&false)
        {
            return Some(idx);
        }
    }
    used.iter()
        .position(|&busy| !busy)
        .and_then(|idx| u8::try_from(idx).ok())
}

fn pick_stack_slot(
    prefs: &[NodeId],
    locs: &[Option<StorageLoc>],
    used_stack: &BTreeSet<u16>,
) -> u16 {
    for &peer in prefs {
        if let Some(StorageLoc::Stack(slot)) = locs.get(peer).copied().flatten()
            && !used_stack.contains(&slot)
        {
            return slot;
        }
    }
    let mut slot = 0u16;
    while used_stack.contains(&slot) {
        slot = slot.saturating_add(1);
    }
    slot
}

/// Colors all active RVSDG nodes across `Imm(0) < Gpr(1) < Xmm(2) < Stack(10)`
/// in a single monotone sweep, preserving `hot_spills == 0` fail-closed.
pub fn color_storage_lattice(
    func: &Function,
    caps: StorageCaps,
) -> Result<StoragePlan, LatticeErr> {
    func.validate().map_err(LatticeErr::InvalidFunction)?;
    let num_nodes = func.nodes.len();
    let elig = compute_node_eligibility(func);
    let graph = build_unified_liveness(func, &elig);

    let all_active: Vec<NodeId> = (0..num_nodes).filter(|&i| elig[i].active).collect();
    let peo = maximum_cardinality_peo(num_nodes, &all_active, &graph.adj);
    let (peak_clique_nodes, peak_clique_floor) = find_peak_clique(&graph, &peo, &elig, caps);

    let mut loc_vec: Vec<Option<StorageLoc>> = vec![None; num_nodes];
    let mut non_imm = Vec::with_capacity(peo.len());
    for &v in &peo {
        if caps.allow_imm && elig[v].can_imm {
            loc_vec[v] = Some(StorageLoc::Imm);
        } else {
            non_imm.push(v);
        }
    }

    let mut peo_rank = vec![0usize; num_nodes];
    for (rank, &v) in peo.iter().enumerate() {
        peo_rank[v] = rank;
    }
    non_imm.sort_by_key(|&v| (node_priority_bucket(elig[v]), peo_rank[v], v));

    let gpr_cap = caps.k_gpr.min(usize::from(u8::MAX) + 1);
    let xmm_cap = caps.k_xmm.min(usize::from(u8::MAX) + 1);
    let mut used_gpr = vec![false; gpr_cap];
    let mut used_xmm = vec![false; xmm_cap];
    let mut used_stack = BTreeSet::new();

    for &v in &non_imm {
        used_gpr.fill(false);
        used_xmm.fill(false);
        used_stack.clear();
        for &u in &graph.adj[v] {
            match loc_vec[u] {
                Some(StorageLoc::Gpr(r)) => {
                    if let Some(slot) = used_gpr.get_mut(usize::from(r)) {
                        *slot = true;
                    }
                }
                Some(StorageLoc::Xmm(x)) => {
                    if let Some(slot) = used_xmm.get_mut(usize::from(x)) {
                        *slot = true;
                    }
                }
                Some(StorageLoc::Stack(s)) => {
                    used_stack.insert(s);
                }
                Some(StorageLoc::Imm) | None => {}
            }
        }

        let e = elig[v];
        let prefs = &graph.coalesce_prefs[v];
        let chosen = if e.can_gpr
            && let Some(r) = pick_preferred_reg(prefs, &loc_vec, &used_gpr, true)
        {
            StorageLoc::Gpr(r)
        } else if e.can_xmm
            && let Some(x) = pick_preferred_reg(prefs, &loc_vec, &used_xmm, false)
        {
            StorageLoc::Xmm(x)
        } else if e.is_hot {
            return Err(LatticeErr::HotLoopOverCapacity {
                node: v,
                k_gpr: caps.k_gpr,
                k_xmm: caps.k_xmm,
            });
        } else {
            StorageLoc::Stack(pick_stack_slot(prefs, &loc_vec, &used_stack))
        };
        loc_vec[v] = Some(chosen);
    }

    let mut locs = BTreeMap::new();
    let mut stack_slots = BTreeSet::new();
    let (mut imm_count, mut gpr_count, mut xmm_count, mut stack_spills) = (0, 0, 0, 0);
    let mut total_cost = 0u64;
    for (nid, loc_opt) in loc_vec.into_iter().enumerate() {
        if let Some(loc) = loc_opt {
            locs.insert(nid, loc);
            total_cost += u64::from(loc.cost());
            match loc.tier() {
                StorageTier::Imm => imm_count += 1,
                StorageTier::Gpr => gpr_count += 1,
                StorageTier::Xmm => xmm_count += 1,
                StorageTier::Stack => {
                    stack_spills += 1;
                    if let StorageLoc::Stack(s) = loc {
                        stack_slots.insert(s);
                    }
                }
            }
        }
    }

    Ok(StoragePlan {
        caps,
        active: elig.iter().map(|e| e.active).collect(),
        eligibility: elig,
        locs,
        imm_count,
        gpr_count,
        xmm_count,
        stack_spills,
        stack_slots_coalesced: stack_slots.len(),
        hot_spills: 0,
        total_cost,
        peak_clique_nodes,
        peak_clique_floor,
    })
}
