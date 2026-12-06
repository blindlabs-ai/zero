//! Whole-function SSA liveness computation and incremental node exclusion.

use crate::ir::{Function, NodeId, Op, RegClass};
use crate::opt::ir_util::collect_region_outer_used_sparse;

use super::super::types::{LivenessCtx, LivenessGraph};
use super::abi::{classify_buf_len_liveness, root_slice_len_reps};
use super::region_liveness::compute_region_liveness;

pub(crate) fn build_cmp_lhs_fallbacks(func: &Function) -> Vec<Vec<(NodeId, NodeId)>> {
    let mut out = vec![Vec::new(); func.nodes.len()];
    for node in &func.nodes {
        if let Op::Cmp(_, a, b) = node.op
            && a != b
        {
            out[a].push((node.id, b));
        }
    }
    out
}

fn apply_cmp_lhs_fallbacks(
    liveness: &mut LivenessGraph,
    cand: NodeId,
    node_class: &[Option<RegClass>],
    static_active: &[bool],
    excluded: &[bool],
    cmp_lhs_fallbacks: &[Vec<(NodeId, NodeId)>],
) {
    for &(cmp_id, rhs) in &cmp_lhs_fallbacks[cand] {
        if static_active[cmp_id]
            && !excluded[cmp_id]
            && static_active[rhs]
            && !excluded[rhs]
            && node_class[rhs] == node_class[cmp_id]
        {
            liveness.add_coalesce_pref(cmp_id, rhs);
        }
    }
}

#[cfg(test)]
fn apply_cmp_lhs_fallbacks_eager(
    liveness: &mut LivenessGraph,
    cand: NodeId,
    node_class: &[Option<RegClass>],
    static_active: &[bool],
    excluded: &[bool],
    cmp_lhs_fallbacks: &[Vec<(NodeId, NodeId)>],
) {
    apply_cmp_lhs_fallbacks(
        liveness,
        cand,
        node_class,
        static_active,
        excluded,
        cmp_lhs_fallbacks,
    );
}

#[cfg(test)]
pub(crate) fn exclude_node_from_liveness(
    liveness: &mut LivenessGraph,
    cand: NodeId,
    node_class: &[Option<RegClass>],
    static_active: &[bool],
    excluded: &[bool],
    cmp_lhs_fallbacks: &[Vec<(NodeId, NodeId)>],
) {
    if let Some(cls) = node_class[cand] {
        liveness.nodes_by_class[LivenessGraph::class_idx(cls)].retain(|&x| x != cand);
    }
    liveness.active_deg[cand] = 0;
    for u in std::mem::take(&mut liveness.adj[cand]) {
        if let Ok(pos) = liveness.adj[u].binary_search(&cand) {
            liveness.adj[u].remove(pos);
            liveness.active_deg[u] = liveness.active_deg[u].saturating_sub(1);
        }
    }
    for u in std::mem::take(&mut liveness.coalesce_prefs[cand]) {
        liveness.coalesce_prefs[u].retain(|&x| x != cand);
    }
    apply_cmp_lhs_fallbacks_eager(
        liveness,
        cand,
        node_class,
        static_active,
        excluded,
        cmp_lhs_fallbacks,
    );
}

/// O(deg(cand)) tombstone exclusion that decrements `active_deg` without mutating `adj` or `nodes_by_class`.
pub(crate) fn exclude_node_lazy(
    liveness: &mut LivenessGraph,
    cand: NodeId,
    node_class: &[Option<RegClass>],
    static_active: &[bool],
    excluded: &[bool],
    cmp_lhs_fallbacks: &[Vec<(NodeId, NodeId)>],
) {
    liveness.active_deg[cand] = 0;
    for &u in &liveness.adj[cand] {
        if !excluded[u] {
            liveness.active_deg[u] = liveness.active_deg[u].saturating_sub(1);
        }
    }
    apply_cmp_lhs_fallbacks(
        liveness,
        cand,
        node_class,
        static_active,
        excluded,
        cmp_lhs_fallbacks,
    );
}

pub(crate) fn compute_liveness(
    func: &Function,
    static_active: &[bool],
    excluded: &[bool],
    node_class: &[Option<RegClass>],
) -> LivenessGraph {
    let n = func.nodes.len();
    let active: Vec<bool> = (0..n).map(|i| static_active[i] && !excluded[i]).collect();
    let mut graph = LivenessGraph {
        num_nodes: n,
        nodes_by_class: [Vec::new(), Vec::new()],
        adj: vec![Vec::new(); n],
        active_deg: vec![0u32; n],
        coalesce_prefs: vec![Vec::new(); n],
        peak_gprs: 0,
        peak_vecs: 0,
    };
    for nid in 0..n {
        if active[nid]
            && let Some(cls) = node_class[nid]
        {
            graph.nodes_by_class[LivenessGraph::class_idx(cls)].push(nid);
        }
    }
    let outer_memo: Vec<Option<Vec<NodeId>>> = collect_region_outer_used_sparse(func, false, None)
        .into_iter()
        .map(Some)
        .collect();
    let (_, root_only) = classify_buf_len_liveness(func);
    let (rep_by_buf, slice_len_rep) = root_slice_len_reps(func, &root_only);
    let root_reps: Vec<NodeId> = rep_by_buf.values().copied().collect();
    let mut visited = vec![false; func.regions.len()];
    let mut in_live = vec![false; n];
    let mut enclosing_mask = vec![false; n];
    let mut mark_stamp = vec![0u32; n];
    let mut stamp = 0u32;
    let mut ctx = LivenessCtx {
        func,
        active: &active,
        node_class,
        outer_memo: &outer_memo,
        visited: &mut visited,
        in_live: &mut in_live,
        enclosing_mask: &mut enclosing_mask,
        mark_stamp: &mut mark_stamp,
        stamp: &mut stamp,
        slice_len_rep: &slice_len_rep,
        root_reps: &root_reps,
        graph: &mut graph,
    };
    compute_region_liveness(&mut ctx, func.root_region, &[], 0, 0, None);
    for rid in 0..func.regions.len() {
        if !ctx.visited[rid] {
            compute_region_liveness(&mut ctx, rid, &[], 0, 0, None);
        }
    }
    for (nid, adj) in graph.adj.iter_mut().enumerate() {
        if adj.len() > 1 {
            adj.sort_unstable();
            adj.dedup();
        }
        graph.active_deg[nid] = adj.len() as u32;
    }
    graph
}
