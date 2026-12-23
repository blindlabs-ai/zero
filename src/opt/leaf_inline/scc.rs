//! Bottom-up SCC pure-leaf inlining drivers with module-wide marginal-utility
//! budgeting and full-barrier-dissolution priority.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::host_effect::fnv1a_u16;
use crate::ir::{Function, NodeId, Op, SccGroup};

use super::elig::{
    CallCandidate, build_tag_resolver, collect_caller_candidates, is_eligible_pure_leaf,
    short_name, strip_dedup_suffix,
};
use super::splice::{apply_selected_rewrites, inline_pure_leaf_calls_inner};
use super::{
    LeafInlineStats, MAX_CALLER_INLINED_NODES, MAX_LEAF_NODES, UTILITY_BARRIER_DISSOLVE_BONUS,
    UTILITY_BASE_DELTA_C, UTILITY_LAMBDA_SIMD,
};

fn collect_ambiguous_module_tags(functions: &[Function]) -> (BTreeSet<u16>, BTreeSet<u16>) {
    let mut exact_counts: BTreeMap<u16, usize> = BTreeMap::new();
    let mut short_counts: BTreeMap<u16, usize> = BTreeMap::new();
    for func in functions {
        let base = strip_dedup_suffix(&func.name);
        let sh = short_name(base);
        *exact_counts.entry(fnv1a_u16(base)).or_insert(0) += 1;
        *short_counts.entry(fnv1a_u16(sh)).or_insert(0) += 1;
    }
    let blocked_exact = exact_counts
        .into_iter()
        .filter_map(|(tag, c)| (c > 1).then_some(tag))
        .collect();
    let blocked_short = short_counts
        .into_iter()
        .filter_map(|(tag, c)| (c > 1).then_some(tag))
        .collect();
    (blocked_exact, blocked_short)
}

/// Applies bottom-up SCC pure-leaf inlining strictly within one module `functions`
/// (preserving intra-crate isolation, `inline_depth <= 2`, and `scc.is_recursive` safety).
pub fn inline_module_pure_leaves_scc(
    functions: &mut [Function],
    sccs: &[SccGroup],
    max_caller_nodes: usize,
) -> LeafInlineStats {
    let mut total = LeafInlineStats::default();
    if functions.is_empty() || sccs.is_empty() {
        return total;
    }
    let (blocked_exact, blocked_short) = collect_ambiguous_module_tags(functions);
    let mut leaves: BTreeMap<String, Function> = BTreeMap::new();
    let mut leaf_depths: BTreeMap<String, usize> = BTreeMap::new();

    for scc in sccs {
        if scc.is_recursive {
            continue;
        }
        for &fid in &scc.func_ids {
            let Some(orig) = functions.get(fid) else {
                continue;
            };
            let (updated, stats, max_used_depth) = inline_pure_leaf_calls_inner(
                orig,
                &leaves,
                Some(&leaf_depths),
                &blocked_exact,
                &blocked_short,
                max_caller_nodes,
            );
            total.accumulate_from(stats);
            if stats.calls_inlined > 0 {
                functions[fid] = updated;
            }
            let cur = &functions[fid];
            if is_eligible_pure_leaf(cur) {
                let depth = if stats.calls_inlined > 0 {
                    max_used_depth + 1
                } else {
                    0
                };
                leaves.insert(cur.name.clone(), cur.clone());
                leaf_depths.insert(cur.name.clone(), depth);
            }
        }
    }
    total
}

fn global_utility_cmp(
    a: &(usize, u32, usize, CallCandidate),
    b: &(usize, u32, usize, CallCandidate),
) -> std::cmp::Ordering {
    let utility = |w: u32, caller_nodes: usize, c: &CallCandidate| -> (u128, u128) {
        let barrier_bonus = if c.dissolves_last_effect {
            UTILITY_BARRIER_DISSOLVE_BONUS
        } else if c.purifiable_cand_count > 1 {
            UTILITY_BARRIER_DISSOLVE_BONUS / (c.purifiable_cand_count as u64)
        } else {
            0
        };
        let base = UTILITY_BASE_DELTA_C
            + if c.in_theta { UTILITY_LAMBDA_SIMD } else { 0 }
            + barrier_bonus;
        let u = u128::from(w.max(1)) * u128::from(base);
        let bloat = if !c.in_theta && w <= 1 && caller_nodes > MAX_LEAF_NODES {
            (caller_nodes / MAX_LEAF_NODES).max(1) as u64
        } else {
            1
        };
        let d = u128::from(c.cost_nodes.max(1) as u64) * u128::from(bloat);
        (u, d)
    };
    let (ua, da) = utility(a.1, a.2, &a.3);
    let (ub, db) = utility(b.1, b.2, &b.3);
    (ub * da)
        .cmp(&(ua * db))
        .then_with(|| b.3.theta_depth.cmp(&a.3.theta_depth))
        .then_with(|| b.3.dissolves_last_effect.cmp(&a.3.dissolves_last_effect))
        .then_with(|| a.2.cmp(&b.2))
        .then_with(|| a.0.cmp(&b.0))
        .then_with(|| a.3.region_id.cmp(&b.3.region_id))
        .then_with(|| a.3.node_id.cmp(&b.3.node_id))
}

/// Applies module-wide marginal-utility budgeted bottom-up SCC pure-leaf inlining,
/// prioritizing hot/loop callers and full-barrier-dissolving callers up to `max_module_nodes`.
pub fn inline_module_pure_leaves_scc_budgeted(
    functions: &mut [Function],
    sccs: &[SccGroup],
    max_caller_nodes: usize,
    max_module_nodes: usize,
    caller_weights: Option<&[u32]>,
) -> LeafInlineStats {
    let mut total = LeafInlineStats::default();
    if functions.is_empty() || sccs.is_empty() {
        return total;
    }
    let (blocked_exact, blocked_short) = collect_ambiguous_module_tags(functions);
    let mut leaves: BTreeMap<String, Function> = BTreeMap::new();
    let mut leaf_depths: BTreeMap<String, usize> = BTreeMap::new();
    let mut non_rec_fids: Vec<usize> = Vec::new();

    for scc in sccs {
        if scc.is_recursive {
            continue;
        }
        for &fid in &scc.func_ids {
            let Some(orig) = functions.get(fid) else {
                continue;
            };
            non_rec_fids.push(fid);
            if orig.nodes.len() <= MAX_LEAF_NODES + 8 {
                if leaves.is_empty() {
                    if is_eligible_pure_leaf(orig) {
                        leaves.insert(orig.name.clone(), orig.clone());
                        leaf_depths.insert(orig.name.clone(), 0);
                    }
                    continue;
                }
                let (updated, stats, max_used_depth) = inline_pure_leaf_calls_inner(
                    orig,
                    &leaves,
                    Some(&leaf_depths),
                    &blocked_exact,
                    &blocked_short,
                    max_caller_nodes,
                );
                if is_eligible_pure_leaf(&updated) {
                    let depth = if stats.calls_inlined > 0 {
                        max_used_depth + 1
                    } else {
                        0
                    };
                    leaves.insert(updated.name.clone(), updated);
                    leaf_depths.insert(functions[fid].name.clone(), depth);
                }
            }
        }
    }
    if leaves.is_empty() {
        return total;
    }

    let resolver = build_tag_resolver(&leaves, &blocked_exact, &blocked_short);
    let mut per_fn_stats = vec![LeafInlineStats::default(); functions.len()];
    let mut global_cands: Vec<(usize, u32, usize, CallCandidate)> = Vec::new();
    for &fid in &non_rec_fids {
        let orig = &functions[fid];
        if orig.validate().is_err() {
            continue;
        }
        let weight = caller_weights
            .and_then(|ws| ws.get(fid).copied())
            .unwrap_or(1)
            .max(1);
        let mut local_cands = Vec::new();
        collect_caller_candidates(
            orig,
            &resolver,
            Some(&leaf_depths),
            &mut per_fn_stats[fid],
            &mut local_cands,
        );
        for cand in local_cands {
            global_cands.push((fid, weight, orig.nodes.len(), cand));
        }
    }

    global_cands.sort_by(global_utility_cmp);
    let base_cap = max_caller_nodes.min(MAX_CALLER_INLINED_NODES);
    let mut caller_caps = vec![base_cap; functions.len()];
    for &fid in &non_rec_fids {
        let f = &functions[fid];
        let w = caller_weights
            .and_then(|ws| ws.get(fid).copied())
            .unwrap_or(1);
        let has_theta = f.nodes.iter().any(|nd| matches!(nd.op, Op::Theta { .. }));
        if !has_theta && w <= 1 && f.nodes.len() > 256 {
            caller_caps[fid] = base_cap.min(32);
        }
    }

    let mut caller_used = vec![0usize; functions.len()];
    let mut module_used = 0usize;
    let mut selected_by_fn: Vec<BTreeMap<NodeId, CallCandidate>> =
        vec![BTreeMap::new(); functions.len()];
    for (fid, _, _, cand) in global_cands {
        if caller_used[fid] + cand.cost_nodes <= caller_caps[fid]
            && module_used + cand.cost_nodes <= max_module_nodes
        {
            caller_used[fid] += cand.cost_nodes;
            module_used += cand.cost_nodes;
            selected_by_fn[fid].insert(cand.node_id, cand);
        } else {
            per_fn_stats[fid].skipped_budget += 1;
        }
    }

    for &fid in &non_rec_fids {
        if !selected_by_fn[fid].is_empty()
            && let Some((out, _)) = apply_selected_rewrites(
                &functions[fid],
                &selected_by_fn[fid],
                &leaves,
                &mut per_fn_stats[fid],
            )
        {
            functions[fid] = out;
        }
        total.accumulate_from(per_fn_stats[fid]);
    }
    total
}
