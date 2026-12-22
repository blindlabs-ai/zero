//! Titzer `makePure` progressive relaxation + `arXiv:2609.40127` L1I utility-per-byte
//! bottom-up SCC pure-leaf RVSDG substitution (`inline_pure_leaf_calls`).
//!
//! Dissolves intra-crate `Op::HostEffect` call barriers to pure acyclic scalar leaf
//! helpers directly inside caller RVSDG regions (including `Op::Theta` bodies) while
//! failing closed on recursion, ambiguity, side-effects, type mismatches, or budgets.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::host_effect::{EffectClass, MIR_DROP, classify_host_effect_tag, fnv1a_u16};
use crate::ir::{DangerSignal, ElemTy, Function, Node, NodeId, Op, RegionId, RegionKind, SccGroup};
use crate::opt::ir_util::{remap_op_ids, resolve_subst_slice, try_clone_op_mapped};

/// Maximum node count for an eligible pure scalar leaf callee.
pub const MAX_LEAF_NODES: usize = 48;

/// Maximum nested inlining depth across bottom-up SCC levels.
pub const MAX_INLINE_DEPTH: usize = 2;

/// Maximum nodes added to a single caller by pure-leaf substitution.
pub const MAX_CALLER_INLINED_NODES: usize = 128;

const UTILITY_BASE_DELTA_C: u64 = 16;
const UTILITY_LAMBDA_SIMD: u64 = 256;

/// Telemetry returned by [`inline_pure_leaf_calls`] and [`inline_module_pure_leaves_scc`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LeafInlineStats {
    pub calls_inlined: usize,
    pub host_effects_dissolved: usize,
    pub nodes_added: usize,
    pub inlined_inside_theta: usize,
    pub skipped_ambiguous: usize,
    pub skipped_impure_or_theta: usize,
    pub skipped_signature_mismatch: usize,
    pub skipped_budget: usize,
    pub skipped_depth: usize,
}

impl LeafInlineStats {
    /// Accumulates all counters from `other` into `self`.
    pub fn accumulate_from(&mut self, other: Self) {
        self.calls_inlined += other.calls_inlined;
        self.host_effects_dissolved += other.host_effects_dissolved;
        self.nodes_added += other.nodes_added;
        self.inlined_inside_theta += other.inlined_inside_theta;
        self.skipped_ambiguous += other.skipped_ambiguous;
        self.skipped_impure_or_theta += other.skipped_impure_or_theta;
        self.skipped_signature_mismatch += other.skipped_signature_mismatch;
        self.skipped_budget += other.skipped_budget;
        self.skipped_depth += other.skipped_depth;
    }
}

#[derive(Clone)]
struct CallCandidate {
    node_id: NodeId,
    region_id: RegionId,
    in_theta: bool,
    theta_depth: usize,
    cost_nodes: usize,
    leaf_key: String,
    leaf_depth: usize,
}

#[derive(Clone, Copy)]
enum TagEntry<'a> {
    Unique(&'a String, &'a Function),
    Ambiguous,
}

struct TagResolver<'a> {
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

fn short_name(name: &str) -> &str {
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

fn build_tag_resolver<'a>(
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

fn utility_cmp(a: &CallCandidate, b: &CallCandidate) -> std::cmp::Ordering {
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

fn push_cloned_node(
    dst: &mut Function,
    region: RegionId,
    ty: ElemTy,
    op: Op,
    checked_overflow: bool,
    domain_hint: Option<crate::ir::ValueDomain>,
) -> NodeId {
    let id = dst.nodes.len();
    if let Op::Gamma { branches, .. } = &op {
        for (idx, &br) in branches.iter().enumerate() {
            if let Some(reg) = dst.regions.get_mut(br) {
                reg.kind = RegionKind::GammaBranch {
                    gamma_node: id,
                    branch_idx: idx,
                };
            }
        }
    }
    dst.nodes.push(Node {
        id,
        region,
        ty,
        op,
        checked_overflow,
        domain_hint,
    });
    id
}

fn clone_callee_region(
    leaf: &Function,
    src_rid: RegionId,
    dst: &mut Function,
    dst_rid: RegionId,
    mapped_mem: NodeId,
    callee_map: &mut [Option<NodeId>],
    root_out_nodes: Option<&mut Vec<NodeId>>,
) -> Result<usize, DangerSignal> {
    let src_reg = leaf
        .regions
        .get(src_rid)
        .ok_or_else(|| DangerSignal::MalformedBinary {
            detail: format!("leaf_inline missing callee region {src_rid}"),
        })?;
    let is_root = src_rid == leaf.root_region;
    if !is_root {
        for &arg_id in &src_reg.arguments {
            let arg_node = &leaf.nodes[arg_id];
            let new_arg = dst.add_region_arg(dst_rid, arg_node.ty, arg_node.domain_hint);
            callee_map[arg_id] = Some(new_arg);
        }
    }

    let mut added = 0usize;
    let mut local_nodes = if is_root { None } else { Some(Vec::new()) };
    for &src_nid in &src_reg.nodes {
        let src_node = &leaf.nodes[src_nid];
        match &src_node.op {
            Op::MemInit => {
                callee_map[src_nid] = Some(mapped_mem);
            }
            Op::Gamma {
                pred,
                inputs,
                branches,
                output_tys,
            } => {
                let new_pred = callee_map[*pred].ok_or_else(|| DangerSignal::MalformedBinary {
                    detail: format!("leaf_inline unmapped gamma pred {pred}"),
                })?;
                let mut new_inputs = Vec::with_capacity(inputs.len());
                for &in_id in inputs {
                    let mapped =
                        callee_map[in_id].ok_or_else(|| DangerSignal::MalformedBinary {
                            detail: format!("leaf_inline unmapped gamma input {in_id}"),
                        })?;
                    new_inputs.push(mapped);
                }
                let mut new_branches = Vec::with_capacity(branches.len());
                for &br in branches {
                    let new_br = dst.new_region(dst_rid, RegionKind::Root);
                    added +=
                        clone_callee_region(leaf, br, dst, new_br, mapped_mem, callee_map, None)?;
                    new_branches.push(new_br);
                }
                let new_op = Op::Gamma {
                    pred: new_pred,
                    inputs: new_inputs,
                    branches: new_branches,
                    output_tys: output_tys.clone(),
                };
                let new_nid = push_cloned_node(
                    dst,
                    dst_rid,
                    src_node.ty,
                    new_op,
                    src_node.checked_overflow,
                    src_node.domain_hint,
                );
                callee_map[src_nid] = Some(new_nid);
                added += 1;
                if let Some(ref mut v) = local_nodes {
                    v.push(new_nid);
                }
            }
            _ => {
                let new_op = try_clone_op_mapped(&src_node.op, |id| {
                    callee_map.get(id).copied().flatten().ok_or_else(|| {
                        DangerSignal::MalformedBinary {
                            detail: format!("leaf_inline unmapped operand {id}"),
                        }
                    })
                })?;
                let new_nid = push_cloned_node(
                    dst,
                    dst_rid,
                    src_node.ty,
                    new_op,
                    src_node.checked_overflow,
                    src_node.domain_hint,
                );
                callee_map[src_nid] = Some(new_nid);
                added += 1;
                if let Some(ref mut v) = local_nodes {
                    v.push(new_nid);
                }
            }
        }
    }

    if let Some(out_vec) = root_out_nodes {
        for &src_nid in &src_reg.nodes {
            if !matches!(leaf.nodes[src_nid].op, Op::MemInit)
                && let Some(new_nid) = callee_map[src_nid]
            {
                out_vec.push(new_nid);
            }
        }
    } else if let Some(nodes) = local_nodes {
        dst.regions[dst_rid].nodes = nodes;
        let mut mapped_results = Vec::with_capacity(src_reg.results.len());
        for &res_id in &src_reg.results {
            let mapped = callee_map[res_id].ok_or_else(|| DangerSignal::MalformedBinary {
                detail: format!("leaf_inline unmapped branch result {res_id}"),
            })?;
            mapped_results.push(mapped);
        }
        dst.set_results(dst_rid, mapped_results);
    }

    for (&op_id, &guard_id) in &src_reg.proof_guards {
        if let (Some(mo), Some(mg)) = (callee_map[op_id], callee_map[guard_id]) {
            dst.regions[dst_rid].proof_guards.insert(mo, mg);
        }
    }
    Ok(added)
}

fn substitute_leaf_at_site(
    dst: &mut Function,
    dst_rid: RegionId,
    leaf: &Function,
    mapped_mem: NodeId,
    mapped_args: &[NodeId],
    out_nodes: &mut Vec<NodeId>,
) -> Result<(NodeId, usize), DangerSignal> {
    let root_args = &leaf.regions[leaf.root_region].arguments;
    if root_args.len() != mapped_args.len() {
        return Err(DangerSignal::MalformedBinary {
            detail: "leaf_inline param arity mismatch".to_owned(),
        });
    }
    let mut callee_map = vec![None; leaf.nodes.len()];
    for (&g_arg, &f_arg) in root_args.iter().zip(mapped_args.iter()) {
        callee_map[g_arg] = Some(f_arg);
    }
    let added = clone_callee_region(
        leaf,
        leaf.root_region,
        dst,
        dst_rid,
        mapped_mem,
        &mut callee_map,
        Some(out_nodes),
    )?;
    let ret_src = leaf.regions[leaf.root_region].results[0];
    let ret_dst = callee_map[ret_src].ok_or_else(|| DangerSignal::MalformedBinary {
        detail: "leaf_inline missing mapped return node".to_owned(),
    })?;
    Ok((ret_dst, added))
}

fn rewrite_region(
    func: &mut Function,
    rid: RegionId,
    selected: &BTreeMap<NodeId, CallCandidate>,
    leaves: &BTreeMap<String, Function>,
    caller_subst: &mut [Option<NodeId>],
    stats: &mut LeafInlineStats,
    max_used_depth: &mut usize,
) -> Result<(), DangerSignal> {
    let old_nodes = std::mem::take(&mut func.regions[rid].nodes);
    let mut new_nodes = Vec::with_capacity(old_nodes.len());
    let mut dissolved_hfx_val: BTreeMap<NodeId, (u16, NodeId)> = BTreeMap::new();

    for nid in old_nodes {
        let orig_op = func.nodes[nid].op.clone();
        let _ = remap_op_ids(&mut func.nodes[nid].op, |id| {
            resolve_subst_slice(caller_subst, id)
        });

        if func.nodes[nid].ty.is_mem_token()
            && let Op::HostEffect {
                mem: orig_mem,
                op_tag,
                args: orig_args,
            } = &orig_op
            && orig_args.len() == 1
            && dissolved_hfx_val.get(&orig_args[0]) == Some(&(*op_tag, *orig_mem))
        {
            let new_mem = resolve_subst_slice(caller_subst, *orig_mem);
            caller_subst[nid] = Some(new_mem);
            stats.host_effects_dissolved += 1;
            continue;
        }

        if let Some(cand) = selected.get(&nid)
            && let Some(leaf) = leaves.get(&cand.leaf_key)
            && let Op::HostEffect {
                mem: orig_mem,
                op_tag,
                ..
            } = orig_op
            && let Op::HostEffect {
                mem: mapped_mem,
                args: mapped_args,
                ..
            } = func.nodes[nid].op.clone()
        {
            let (ret_id, added) =
                substitute_leaf_at_site(func, rid, leaf, mapped_mem, &mapped_args, &mut new_nodes)?;
            caller_subst[nid] = Some(ret_id);
            dissolved_hfx_val.insert(nid, (op_tag, orig_mem));
            stats.calls_inlined += 1;
            stats.host_effects_dissolved += 1;
            stats.nodes_added += added;
            if cand.in_theta {
                stats.inlined_inside_theta += 1;
            }
            *max_used_depth = (*max_used_depth).max(cand.leaf_depth);
            continue;
        }

        new_nodes.push(nid);
        match func.nodes[nid].op.clone() {
            Op::Gamma { branches, .. } => {
                for br in branches {
                    rewrite_region(
                        func,
                        br,
                        selected,
                        leaves,
                        caller_subst,
                        stats,
                        max_used_depth,
                    )?;
                }
            }
            Op::Theta { body, .. } => {
                rewrite_region(
                    func,
                    body,
                    selected,
                    leaves,
                    caller_subst,
                    stats,
                    max_used_depth,
                )?;
            }
            _ => {}
        }
    }

    func.regions[rid].nodes = new_nodes;
    for res in &mut func.regions[rid].results {
        *res = resolve_subst_slice(caller_subst, *res);
    }
    if !func.regions[rid].proof_guards.is_empty() {
        let old_guards = std::mem::take(&mut func.regions[rid].proof_guards);
        for (op_id, guard_id) in old_guards {
            func.regions[rid].proof_guards.insert(
                resolve_subst_slice(caller_subst, op_id),
                resolve_subst_slice(caller_subst, guard_id),
            );
        }
    }
    Ok(())
}

fn collect_live_nodes_preorder(func: &Function, rid: RegionId, live_order: &mut Vec<NodeId>) {
    let Some(region) = func.regions.get(rid) else {
        return;
    };
    live_order.extend(region.arguments.iter().copied());
    for &nid in &region.nodes {
        live_order.push(nid);
        match &func.nodes[nid].op {
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    collect_live_nodes_preorder(func, br, live_order);
                }
            }
            Op::Theta { body, .. } => {
                collect_live_nodes_preorder(func, *body, live_order);
            }
            _ => {}
        }
    }
}

fn remap_slot_slice(slots: &mut [usize], id_map: &[usize]) {
    for slot in slots {
        let old = *slot;
        *slot = id_map[old];
    }
}

fn compact_dead_nodes(func: &mut Function) {
    let mut live_order = Vec::with_capacity(func.nodes.len());
    collect_live_nodes_preorder(func, func.root_region, &mut live_order);
    let mut id_map = vec![usize::MAX; func.nodes.len()];
    let mut new_nodes = Vec::with_capacity(live_order.len());
    for (new_id, &old_id) in live_order.iter().enumerate() {
        id_map[old_id] = new_id;
        let mut node = func.nodes[old_id].clone();
        node.id = new_id;
        new_nodes.push(node);
    }
    for node in &mut new_nodes {
        let _ = remap_op_ids(&mut node.op, |id| id_map[id]);
    }
    func.nodes = new_nodes;
    for reg in &mut func.regions {
        remap_slot_slice(&mut reg.arguments, &id_map);
        remap_slot_slice(&mut reg.nodes, &id_map);
        remap_slot_slice(&mut reg.results, &id_map);
        match &mut reg.kind {
            RegionKind::Root => {}
            RegionKind::GammaBranch { gamma_node, .. } => {
                let old = *gamma_node;
                *gamma_node = id_map[old];
            }
            RegionKind::ThetaBody { theta_node } => {
                let old = *theta_node;
                *theta_node = id_map[old];
            }
        }
        if !reg.proof_guards.is_empty() {
            let old_guards = std::mem::take(&mut reg.proof_guards);
            for (op_id, guard_id) in old_guards {
                let mo = id_map[op_id];
                let mg = id_map[guard_id];
                if mo != usize::MAX && mg != usize::MAX {
                    reg.proof_guards.insert(mo, mg);
                }
            }
        }
    }
}

fn inline_pure_leaf_calls_inner(
    func: &Function,
    leaves: &BTreeMap<String, Function>,
    leaf_depths: Option<&BTreeMap<String, usize>>,
    blocked_exact: &BTreeSet<u16>,
    blocked_short: &BTreeSet<u16>,
    max_budget_nodes: usize,
) -> (Function, LeafInlineStats, usize) {
    let mut stats = LeafInlineStats::default();
    if leaves.is_empty() || func.validate().is_err() {
        return (func.clone(), stats, 0);
    }
    let effective_budget = max_budget_nodes.min(MAX_CALLER_INLINED_NODES);
    let resolver = build_tag_resolver(leaves, blocked_exact, blocked_short);
    let mut candidates = Vec::new();
    collect_candidates_rec(
        func,
        func.root_region,
        0,
        &resolver,
        leaf_depths,
        &mut stats,
        &mut candidates,
    );
    if candidates.is_empty() {
        return (func.clone(), stats, 0);
    }
    candidates.sort_by(utility_cmp);

    let mut used = 0usize;
    let mut selected = BTreeMap::new();
    for cand in candidates {
        if used + cand.cost_nodes <= effective_budget {
            used += cand.cost_nodes;
            selected.insert(cand.node_id, cand);
        } else {
            stats.skipped_budget += 1;
        }
    }
    if selected.is_empty() {
        return (func.clone(), stats, 0);
    }
    match apply_selected_rewrites(func, &selected, leaves, &mut stats) {
        Some((out, max_used_depth)) => (out, stats, max_used_depth),
        None => (func.clone(), stats, 0),
    }
}

fn apply_selected_rewrites(
    func: &Function,
    selected: &BTreeMap<NodeId, CallCandidate>,
    leaves: &BTreeMap<String, Function>,
    stats: &mut LeafInlineStats,
) -> Option<(Function, usize)> {
    let mut out = func.clone();
    let root_region = out.root_region;
    let mut caller_subst = vec![None; out.nodes.len()];
    let mut max_used_depth = 0usize;
    if rewrite_region(
        &mut out,
        root_region,
        selected,
        leaves,
        &mut caller_subst,
        stats,
        &mut max_used_depth,
    )
    .is_err()
    {
        *stats = LeafInlineStats {
            skipped_ambiguous: stats.skipped_ambiguous,
            skipped_impure_or_theta: stats.skipped_impure_or_theta,
            skipped_signature_mismatch: stats.skipped_signature_mismatch,
            skipped_budget: stats.skipped_budget,
            skipped_depth: stats.skipped_depth,
            ..Default::default()
        };
        return None;
    }
    compact_dead_nodes(&mut out);
    if out.validate().is_err() {
        *stats = LeafInlineStats {
            skipped_ambiguous: stats.skipped_ambiguous,
            skipped_impure_or_theta: stats.skipped_impure_or_theta,
            skipped_signature_mismatch: stats.skipped_signature_mismatch,
            skipped_budget: stats.skipped_budget,
            skipped_depth: stats.skipped_depth,
            ..Default::default()
        };
        return None;
    }
    Some((out, max_used_depth))
}

/// Substitutes unambiguous pure intra-crate leaf callees from `leaves` into `func`,
/// ranking candidates by L1I utility-per-byte (prioritizing calls inside `Op::Theta`)
/// and failing closed on validation errors, recursion, impurity, or budget excess.
#[must_use]
pub fn inline_pure_leaf_calls(
    func: &Function,
    leaves: &BTreeMap<String, Function>,
    max_budget_nodes: usize,
) -> (Function, LeafInlineStats) {
    let empty = BTreeSet::new();
    let (out, stats, _) =
        inline_pure_leaf_calls_inner(func, leaves, None, &empty, &empty, max_budget_nodes);
    (out, stats)
}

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
        let base = UTILITY_BASE_DELTA_C + if c.in_theta { UTILITY_LAMBDA_SIMD } else { 0 };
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
        .then_with(|| a.2.cmp(&b.2))
        .then_with(|| a.0.cmp(&b.0))
        .then_with(|| a.3.region_id.cmp(&b.3.region_id))
        .then_with(|| a.3.node_id.cmp(&b.3.node_id))
}

/// Applies module-wide marginal-utility budgeted bottom-up SCC pure-leaf inlining,
/// prioritizing hot/loop callers over cold or bloated callers up to `max_module_nodes`.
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
        collect_candidates_rec(
            orig,
            orig.root_region,
            0,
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
