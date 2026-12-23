//! Pure scalar leaf eligibility checks, FNV-1a tag resolution, candidate collection,
//! barrier-dissolution tracking, and per-caller L1I utility ordering.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::host_effect::{EffectClass, MIR_DROP, classify_host_effect_tag, fnv1a_u16};
use crate::ir::{ElemTy, Function, NodeId, Op, RegionId};

use super::{LeafInlineStats, MAX_INLINE_DEPTH, MAX_LEAF_NODES, UTILITY_BASE_DELTA_C, UTILITY_LAMBDA_SIMD};

#[derive(Clone)]
pub(super) struct CallCandidate {
    pub(super) node_id: NodeId,
    pub(super) region_id: RegionId,
    pub(super) in_theta: bool,
    pub(super) theta_depth: usize,
    pub(super) cost_nodes: usize,
    pub(super) leaf_key: String,
    pub(super) leaf_depth: usize,
    pub(super) dissolves_last_effect: bool,
    pub(super) purifiable_cand_count: usize,
}

#[derive(Clone, Copy)]
enum TagEntry<'a> {
    Unique(&'a String, &'a Function),
    Ambiguous,
}

pub(super) struct TagResolver<'a> {
    exact: BTreeMap<u16, TagEntry<'a>>,
    short: BTreeMap<u16, TagEntry<'a>>,
    blocked_exact: &'a BTreeSet<u16>,
    blocked_short: &'a BTreeSet<u16>,
}

/// Strips the `@<digits>` deduplication suffix added by crate-level lowering.
#[must_use]
pub fn strip_dedup_suffix(name: &str) -> &str {
    if let Some((base, suffix)) = name.rsplit_once('@')
        && !suffix.is_empty()
        && suffix.bytes().all(|b| b.is_ascii_digit())
    {
        return base;
    }
    name
}

pub(super) fn short_name(name: &str) -> &str {
    name.rsplit("::").next().unwrap_or(name)
}

const fn is_pure_leaf_op_allowed(op: &Op) -> bool {
    (op.is_pure() || matches!(op, Op::Gamma { .. }))
        && !matches!(op, Op::BoundsCheck { .. } | Op::BufPtr(_) | Op::SliceLen(_))
}

/// Returns `true` iff `func` is a pure, acyclic, buffer-free scalar leaf helper
/// with `<= MAX_LEAF_NODES` nodes and no `Op::HostEffect` or `Op::Theta`.
#[must_use]
pub fn is_eligible_pure_leaf(func: &Function) -> bool {
    if func.name.is_empty()
        || !func.bufs.is_empty()
        || func.nodes.len() > MAX_LEAF_NODES
        || func.return_tys.len() != 1
    {
        return false;
    }
    let ret_ty = func.return_tys[0];
    if ret_ty.is_mem_token() || ret_ty == ElemTy::Ptr {
        return false;
    }
    if func
        .params
        .iter()
        .any(|p| p.buf.is_some() || p.ty.is_mem_token() || p.ty == ElemTy::Ptr)
    {
        return false;
    }
    let Some(root) = func.regions.get(func.root_region) else {
        return false;
    };
    if root.arguments.len() != func.params.len() || root.results.len() != 1 {
        return false;
    }
    let Some(ret_node) = func.nodes.get(root.results[0]) else {
        return false;
    };
    if ret_node.ty != ret_ty {
        return false;
    }
    if !func.nodes.iter().all(|n| is_pure_leaf_op_allowed(&n.op)) {
        return false;
    }
    func.validate().is_ok()
}

fn cloned_node_cost(leaf: &Function) -> usize {
    leaf.nodes
        .iter()
        .filter(|n| {
            !(n.region == leaf.root_region && matches!(n.op, Op::RegionArg { .. }))
                && !matches!(n.op, Op::MemInit)
        })
        .count()
}

fn insert_tag_entry<'a>(
    map: &mut BTreeMap<u16, TagEntry<'a>>,
    tag: u16,
    key: &'a String,
    func: &'a Function,
) {
    match map.get(&tag).copied() {
        None => {
            map.insert(tag, TagEntry::Unique(key, func));
        }
        Some(TagEntry::Unique(prev_k, _)) if prev_k == key => {}
        Some(_) => {
            map.insert(tag, TagEntry::Ambiguous);
        }
    }
}

pub(super) fn build_tag_resolver<'a>(
    leaves: &'a BTreeMap<String, Function>,
    blocked_exact: &'a BTreeSet<u16>,
    blocked_short: &'a BTreeSet<u16>,
) -> TagResolver<'a> {
    let mut exact = BTreeMap::new();
    let mut short = BTreeMap::new();
    for (key, leaf) in leaves {
        let base = strip_dedup_suffix(key);
        let sh = short_name(base);
        insert_tag_entry(&mut exact, fnv1a_u16(base), key, leaf);
        insert_tag_entry(&mut short, fnv1a_u16(sh), key, leaf);
    }
    TagResolver {
        exact,
        short,
        blocked_exact,
        blocked_short,
    }
}

enum ResolveOutcome<'a> {
    Match(&'a String, &'a Function),
    Ambiguous,
    NotFound,
}

impl<'a> TagResolver<'a> {
    fn resolve(&self, op_tag: u16, caller_name: &str) -> ResolveOutcome<'a> {
        let caller_base = strip_dedup_suffix(caller_name);
        if let Some(entry) = self.exact.get(&op_tag).copied() {
            return match entry {
                TagEntry::Ambiguous => ResolveOutcome::Ambiguous,
                TagEntry::Unique(key, leaf) => {
                    let leaf_base = strip_dedup_suffix(&leaf.name);
                    let key_base = strip_dedup_suffix(key);
                    if self.blocked_exact.contains(&op_tag) {
                        ResolveOutcome::Ambiguous
                    } else if leaf_base == caller_base || key_base == caller_base {
                        ResolveOutcome::NotFound
                    } else if key_base == short_name(key_base)
                        && (self.blocked_short.contains(&op_tag)
                            || matches!(self.short.get(&op_tag), Some(TagEntry::Ambiguous)))
                    {
                        ResolveOutcome::Ambiguous
                    } else {
                        ResolveOutcome::Match(key, leaf)
                    }
                }
            };
        }
        if let Some(entry) = self.short.get(&op_tag).copied() {
            return match entry {
                TagEntry::Ambiguous => ResolveOutcome::Ambiguous,
                TagEntry::Unique(key, leaf) => {
                    let leaf_base = strip_dedup_suffix(&leaf.name);
                    let key_base = strip_dedup_suffix(key);
                    if self.blocked_short.contains(&op_tag) {
                        ResolveOutcome::Ambiguous
                    } else if leaf_base == caller_base || key_base == caller_base {
                        ResolveOutcome::NotFound
                    } else {
                        ResolveOutcome::Match(key, leaf)
                    }
                }
            };
        }
        ResolveOutcome::NotFound
    }
}

fn collect_candidates_rec(
    func: &Function,
    rid: RegionId,
    theta_depth: usize,
    resolver: &TagResolver<'_>,
    leaf_depths: Option<&BTreeMap<String, usize>>,
    stats: &mut LeafInlineStats,
    out: &mut Vec<CallCandidate>,
) {
    let Some(region) = func.regions.get(rid) else {
        return;
    };
    for &nid in &region.nodes {
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        match &node.op {
            Op::HostEffect { op_tag, args, .. } => {
                if node.ty.is_mem_token()
                    || *op_tag == MIR_DROP
                    || classify_host_effect_tag(*op_tag) != EffectClass::CapabilityCall
                {
                    continue;
                }
                let (key, leaf) = match resolver.resolve(*op_tag, &func.name) {
                    ResolveOutcome::Match(k, l) => (k, l),
                    ResolveOutcome::Ambiguous => {
                        stats.skipped_ambiguous += 1;
                        continue;
                    }
                    ResolveOutcome::NotFound => continue,
                };
                if !is_eligible_pure_leaf(leaf) {
                    stats.skipped_impure_or_theta += 1;
                    continue;
                }
                let depth = leaf_depths.and_then(|d| d.get(key).copied()).unwrap_or(0);
                if depth >= MAX_INLINE_DEPTH {
                    stats.skipped_depth += 1;
                    continue;
                }
                let sig_ok = args.len() == leaf.params.len()
                    && node.ty == leaf.return_tys[0]
                    && args.iter().enumerate().all(|(i, &aid)| {
                        func.nodes
                            .get(aid)
                            .is_some_and(|an| an.ty == leaf.params[i].ty)
                    });
                if !sig_ok {
                    stats.skipped_signature_mismatch += 1;
                    continue;
                }
                out.push(CallCandidate {
                    node_id: nid,
                    region_id: rid,
                    in_theta: theta_depth > 0,
                    theta_depth,
                    cost_nodes: cloned_node_cost(leaf),
                    leaf_key: key.clone(),
                    leaf_depth: depth,
                    dissolves_last_effect: false,
                    purifiable_cand_count: 0,
                });
            }
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    collect_candidates_rec(
                        func,
                        br,
                        theta_depth,
                        resolver,
                        leaf_depths,
                        stats,
                        out,
                    );
                }
            }
            Op::Theta { body, .. } => {
                collect_candidates_rec(
                    func,
                    *body,
                    theta_depth + 1,
                    resolver,
                    leaf_depths,
                    stats,
                    out,
                );
            }
            _ => {}
        }
    }
}

fn count_unresolvable_hfx(func: &Function, cands: &[CallCandidate]) -> usize {
    let cand_ids: BTreeSet<NodeId> = cands.iter().map(|c| c.node_id).collect();
    let mut dissolved_pairs: BTreeSet<(u16, NodeId, NodeId)> = BTreeSet::new();
    for c in cands {
        if let Some(node) = func.nodes.get(c.node_id)
            && let Op::HostEffect { mem, op_tag, .. } = &node.op
        {
            dissolved_pairs.insert((*op_tag, *mem, c.node_id));
        }
    }
    let mut unresolvable = 0usize;
    for node in &func.nodes {
        let Op::HostEffect { mem, op_tag, args } = &node.op else {
            continue;
        };
        if cand_ids.contains(&node.id) {
            continue;
        }
        if node.ty.is_mem_token()
            && args.len() == 1
            && dissolved_pairs.contains(&(*op_tag, *mem, args[0]))
        {
            continue;
        }
        unresolvable += 1;
    }
    unresolvable
}

pub(super) fn collect_caller_candidates(
    func: &Function,
    resolver: &TagResolver<'_>,
    leaf_depths: Option<&BTreeMap<String, usize>>,
    stats: &mut LeafInlineStats,
    out: &mut Vec<CallCandidate>,
) {
    collect_candidates_rec(func, func.root_region, 0, resolver, leaf_depths, stats, out);
    let total_cands = out.len();
    if total_cands > 0 && count_unresolvable_hfx(func, out) == 0 {
        let last_only = total_cands == 1;
        for cand in out.iter_mut() {
            cand.dissolves_last_effect = last_only;
            cand.purifiable_cand_count = total_cands;
        }
    }
}

pub(super) fn utility_cmp(a: &CallCandidate, b: &CallCandidate) -> std::cmp::Ordering {
    let ua = u128::from(UTILITY_BASE_DELTA_C + if a.in_theta { UTILITY_LAMBDA_SIMD } else { 0 });
    let ub = u128::from(UTILITY_BASE_DELTA_C + if b.in_theta { UTILITY_LAMBDA_SIMD } else { 0 });
    let ba = u128::from(a.cost_nodes.max(1) as u64);
    let bb = u128::from(b.cost_nodes.max(1) as u64);
    (ub * ba)
        .cmp(&(ua * bb))
        .then_with(|| b.theta_depth.cmp(&a.theta_depth))
        .then_with(|| a.region_id.cmp(&b.region_id))
        .then_with(|| a.node_id.cmp(&b.node_id))
}
