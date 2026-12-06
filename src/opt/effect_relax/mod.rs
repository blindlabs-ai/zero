//! Affine effect-edge relaxation over RVSDG `MemSliceToken`s.
//!
//! Splits false serializing `MemToken` chains between commuting `alias_group`s
//! while preserving `HostIo` barriers, same-group hazards, and `AliasZoneMap`
//! guard dominance.

use std::collections::BTreeMap;

use crate::ir::rvsdg::{node_mem_buf, node_mem_input, set_node_mem_input};
use crate::ir::{
    AliasZoneMap, AxiomId, BufAccess, CalleeEffectSummary, CommuteVerdict, DangerSignal, Function,
    MemSliceToken, NodeId, Op, RegionId, RewriteStep, RewriteTrace, SideCondition, effects_commute,
    node_slice_token,
};

fn fail_relax(node: NodeId, detail: impl Into<String>) -> DangerSignal {
    DangerSignal::TcbRefinementFailure {
        node,
        detail: detail.into(),
    }
}

fn collect_region_commuting_chain(
    orig: &Function,
    zones: &AliasZoneMap,
    region: RegionId,
    start_nid: NodeId,
    orig_mem: &BTreeMap<NodeId, NodeId>,
    start_tok: MemSliceToken,
) -> Option<(NodeId, Vec<(NodeId, MemSliceToken)>)> {
    let reg = orig.regions.get(region)?;
    let mut cur = *orig_mem.get(&start_nid)?;
    let mut skipped = Vec::new();
    let mut steps = 0usize;
    while steps < reg.nodes.len() {
        steps += 1;
        let cur_node = orig.nodes.get(cur)?;
        if cur_node.region != region {
            break;
        }
        let Some(cur_tok) = node_slice_token(orig, cur) else {
            break;
        };
        if !effects_commute(cur_tok, start_tok) {
            break;
        }
        if !zones
            .can_commute_slice_tokens(orig, region, cur, start_nid)
            .commutes()
        {
            break;
        }
        let Some(&next_mem) = orig_mem.get(&cur) else {
            break;
        };
        skipped.push((cur, cur_tok));
        cur = next_mem;
    }
    if skipped.is_empty() {
        None
    } else {
        Some((cur, skipped))
    }
}

fn relax_single_node(
    orig: &Function,
    func: &mut Function,
    zones: &AliasZoneMap,
    region: RegionId,
    nid: NodeId,
    orig_mem: &BTreeMap<NodeId, NodeId>,
) -> Option<RewriteStep> {
    let cur_tok = node_slice_token(orig, nid)?;
    if matches!(cur_tok.access, crate::ir::EffectAccess::HostIo) {
        return None;
    }
    let (target_mem, skipped) =
        collect_region_commuting_chain(orig, zones, region, nid, orig_mem, cur_tok)?;
    let node = func.nodes.get_mut(nid)?;
    if !set_node_mem_input(&mut node.op, target_mem) {
        return None;
    }
    let side_conditions = skipped
        .into_iter()
        .map(
            |(earlier, earlier_token)| SideCondition::DisjointAliasSlices {
                earlier,
                later: nid,
                earlier_token,
                later_token: cur_tok,
            },
        )
        .collect();
    Some(RewriteStep {
        region,
        before_node: nid,
        after_node: nid,
        axiom: AxiomId::DisjointSliceCommute,
        side_conditions,
    })
}

/// Relaxes false serializing `MemToken` dependencies across disjoint
/// `MemSliceToken` operations within every region of `func`.
pub fn split_alias_mem_chains(
    func: &mut Function,
    zones: &AliasZoneMap,
) -> Result<RewriteTrace, DangerSignal> {
    func.validate()?;
    let orig = func.clone();
    let mut trace = RewriteTrace::default();

    for reg in &orig.regions {
        let mut orig_mem = BTreeMap::new();
        for &nid in &reg.nodes {
            if let Some(node) = orig.nodes.get(nid)
                && let Some(mem) = node_mem_input(&node.op)
            {
                orig_mem.insert(nid, mem);
            }
        }
        for &nid in &reg.nodes {
            if let Some(step) = relax_single_node(&orig, func, zones, reg.id, nid, &orig_mem) {
                trace.steps.push(step);
            }
        }
    }

    func.validate()?;
    Ok(trace)
}

/// Relaxes a `Load` from a `ReadOnly` / `LookupTable` buffer (or read-only alias
/// zone) past commuting writes/reads in the same region, returning a verified
/// [`RewriteStep`] when any serializing dependency was removed.
pub fn make_pure_read(
    func: &mut Function,
    load_nid: NodeId,
    zones: &AliasZoneMap,
) -> Option<RewriteStep> {
    let orig = func.clone();
    let load_node = orig.nodes.get(load_nid)?;
    let Op::Load { buf, .. } = load_node.op else {
        return None;
    };
    let decl = orig.bufs.get(usize::from(buf))?;
    let is_ro = matches!(decl.access, BufAccess::ReadOnly | BufAccess::LookupTable(_))
        || zones.is_read_only_zone(decl.alias_group);
    if !is_ro {
        return None;
    }
    let reg = orig.regions.get(load_node.region)?;
    let mut orig_mem = BTreeMap::new();
    for &nid in &reg.nodes {
        if let Some(n) = orig.nodes.get(nid)
            && let Some(mem) = node_mem_input(&n.op)
        {
            orig_mem.insert(nid, mem);
        }
    }
    relax_single_node(&orig, func, zones, reg.id, load_nid, &orig_mem)
}

/// Reorders `later` ahead of `earlier` inside `region` when both belong to
/// commuting `MemSliceToken` slices with no intervening barrier, hazard, or
/// data dependence, emitting an explicit `DisjointSliceCommute` witness step.
pub fn remove_write_effect_disjoint(
    func: &mut Function,
    region: RegionId,
    earlier: NodeId,
    later: NodeId,
    zones: &AliasZoneMap,
) -> Result<RewriteStep, DangerSignal> {
    func.validate()?;
    let reg = func
        .regions
        .get(region)
        .ok_or_else(|| fail_relax(later, format!("missing region {region}")))?;
    let pos_e = reg
        .nodes
        .iter()
        .position(|&id| id == earlier)
        .ok_or_else(|| fail_relax(earlier, "earlier node missing from region"))?;
    let pos_l = reg
        .nodes
        .iter()
        .position(|&id| id == later)
        .ok_or_else(|| fail_relax(later, "later node missing from region"))?;
    if pos_e >= pos_l {
        return Err(fail_relax(later, "earlier must precede later in region"));
    }

    let tok_e = node_slice_token(func, earlier)
        .ok_or_else(|| fail_relax(earlier, "earlier node has no MemSliceToken"))?;
    let tok_l = node_slice_token(func, later)
        .ok_or_else(|| fail_relax(later, "later node has no MemSliceToken"))?;
    if !effects_commute(tok_e, tok_l) {
        return Err(fail_relax(
            later,
            format!("MemSliceToken {:?} and {:?} do not commute", tok_e, tok_l),
        ));
    }

    let mut slice_ops = Vec::new();
    for &mid in &reg.nodes[pos_e..pos_l] {
        let verdict = zones.can_commute_slice_tokens(func, region, mid, later);
        if verdict != CommuteVerdict::Commutes {
            return Err(fail_relax(
                later,
                format!("cannot commute {later} past {mid}: {verdict:?}"),
            ));
        }
        let mid_node = func
            .nodes
            .get(mid)
            .ok_or_else(|| fail_relax(mid, "intervening node missing"))?;
        if matches!(
            mid_node.op,
            Op::HostEffect { .. } | Op::SafetyAssert { .. } | Op::MemInit
        ) {
            return Err(fail_relax(
                later,
                format!("cannot reorder past barrier node {mid}"),
            ));
        }
        if let (Some(be), Some(bl)) = (
            node_mem_buf(&mid_node.op),
            node_mem_buf(&func.nodes[later].op),
        ) && be == bl
            && (matches!(tok_e.access, crate::ir::EffectAccess::MutNoAlias)
                || matches!(tok_l.access, crate::ir::EffectAccess::MutNoAlias))
        {
            return Err(fail_relax(
                later,
                format!("cannot reorder mutable access past same buf {be}"),
            ));
        }
    }

    let later_node = &func.nodes[later];
    let later_mem = node_mem_input(&later_node.op)
        .ok_or_else(|| fail_relax(later, "later node has no MemToken input"))?;
    later_node.op.operands(&mut slice_ops);
    let in_slice: Vec<NodeId> = reg.nodes[pos_e..pos_l].to_vec();
    for op_id in slice_ops {
        if op_id != later_mem && in_slice.contains(&op_id) {
            return Err(fail_relax(
                later,
                format!("later operand {op_id} is defined inside moved window"),
            ));
        }
    }

    let mut replacement_mem = later_mem;
    let mut hops = 0usize;
    while in_slice.contains(&replacement_mem) && hops < in_slice.len() {
        hops += 1;
        replacement_mem = node_mem_input(&func.nodes[replacement_mem].op)
            .ok_or_else(|| fail_relax(later, "cannot rewind MemToken past earlier slice"))?;
    }
    if in_slice.contains(&replacement_mem) {
        return Err(fail_relax(later, "cyclic MemToken dependence in window"));
    }

    set_node_mem_input(&mut func.nodes[later].op, replacement_mem);
    let reg_mut = &mut func.regions[region];
    let removed = reg_mut.nodes.remove(pos_l);
    reg_mut.nodes.insert(pos_e, removed);
    func.validate()?;

    Ok(RewriteStep {
        region,
        before_node: later,
        after_node: later,
        axiom: AxiomId::DisjointSliceCommute,
        side_conditions: vec![SideCondition::DisjointAliasSlices {
            earlier,
            later,
            earlier_token: tok_e,
            later_token: tok_l,
        }],
    })
}

/// Extracts an interprocedural alias-group effect summary for `func`.
#[must_use]
pub fn extract_callee_effect_summary(func: &Function) -> CalleeEffectSummary {
    CalleeEffectSummary::from_function(func)
}
