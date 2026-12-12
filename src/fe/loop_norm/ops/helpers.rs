//! Shared RVSDG traversal, substitution, pure-scalar folding, and site-walker
//! helpers for `loop_norm`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId};

const MAX_DEPTH: usize = 16;

/// Structural location of a loop `Op::Theta` and its optional `outer_gamma`.
pub(super) struct ThetaSite {
    pub(super) theta_node: NodeId,
    pub(super) theta_body: RegionId,
    pub(super) theta_inputs: Vec<NodeId>,
    pub(super) outer_gamma: Option<NodeId>,
    pub(super) outer_pred: Option<NodeId>,
    pub(super) gamma_inputs: Vec<NodeId>,
    pub(super) br0: Option<RegionId>,
    pub(super) br1: Option<RegionId>,
    pub(super) gamma_args: Vec<NodeId>,
}

/// Locates all `Op::Theta` sites directly in `root_region` or inside `br1` of a
/// 2-branch `Op::Gamma` in `root_region` with a side-effect-free `br0`.
pub(super) fn locate_theta_sites(func: &Function) -> Vec<ThetaSite> {
    let mut out = Vec::new();
    let root = &func.regions[func.root_region];
    for &nid in &root.nodes {
        match &func.nodes[nid].op {
            Op::Theta { inputs, body, .. } => out.push(ThetaSite {
                theta_node: nid,
                theta_body: *body,
                theta_inputs: inputs.clone(),
                outer_gamma: None,
                outer_pred: None,
                gamma_inputs: Vec::new(),
                br0: None,
                br1: None,
                gamma_args: Vec::new(),
            }),
            Op::Gamma {
                pred,
                inputs,
                branches,
                ..
            } if branches.len() == 2 => {
                if region_has_side_effects(func, branches[0]) {
                    continue;
                }
                let br1 = &func.regions[branches[1]];
                let mut thetas = Vec::new();
                let mut bad = false;
                for &bn in &br1.nodes {
                    match func.nodes[bn].op {
                        Op::Theta { .. } => thetas.push(bn),
                        Op::Gamma { .. } | Op::HostEffect { .. } | Op::Store { .. } => bad = true,
                        _ => {}
                    }
                }
                if !bad && thetas.len() == 1 {
                    let tn = thetas[0];
                    if let Op::Theta {
                        inputs: t_in, body, ..
                    } = &func.nodes[tn].op
                    {
                        out.push(ThetaSite {
                            theta_node: tn,
                            theta_body: *body,
                            theta_inputs: t_in.clone(),
                            outer_gamma: Some(nid),
                            outer_pred: Some(*pred),
                            gamma_inputs: inputs.clone(),
                            br0: Some(branches[0]),
                            br1: Some(branches[1]),
                            gamma_args: br1.arguments.clone(),
                        });
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Shared walker across all `ThetaSite`s with optional pre/post dead-pure-node cleanup.
pub(super) fn for_each_theta_site(
    func: &mut Function,
    protected: &BTreeSet<NodeId>,
    prune_before: bool,
    prune_after_always: bool,
    mut pass: impl FnMut(&mut Function, &ThetaSite, &BTreeSet<NodeId>) -> usize,
) -> usize {
    let mut edits = 0usize;
    if prune_before {
        edits += super::prune::prune_dead_pure_nodes(func, protected);
    }
    for site in locate_theta_sites(func) {
        edits += pass(func, &site, protected);
    }
    if prune_after_always || edits > 0 {
        edits += super::prune::prune_dead_pure_nodes(func, protected);
    }
    edits
}

/// Resolves an integer constant through `Op::Cast`.
pub(super) use crate::ir::util::const_i64;

/// Resolves a node inside `theta_body` or `br1` up to `root_region` (or `ConstInt`).
pub(super) fn resolve_to_root(
    func: &Function,
    site: &ThetaSite,
    mut nid: NodeId,
) -> Option<NodeId> {
    for _ in 0..MAX_DEPTH {
        let node = func.nodes.get(nid)?;
        if node.region == func.root_region || matches!(node.op, Op::ConstInt(_)) {
            return Some(nid);
        }
        if let Op::RegionArg { region, index } = node.op {
            if region == site.theta_body {
                nid = *site.theta_inputs.get(index)?;
                continue;
            }
            if site.outer_gamma.is_some() && site.gamma_args.get(index).copied() == Some(nid) {
                nid = *site.gamma_inputs.get(index)?;
                continue;
            }
        }
        return None;
    }
    None
}

/// Collects all leaf conjuncts across `Op::BitAnd` on `ElemTy::Bool`.
pub(super) fn collect_bool_conjuncts(func: &Function, root: NodeId, out: &mut Vec<NodeId>) {
    let mut stack = vec![root];
    let mut seen = BTreeSet::new();
    while let Some(nid) = stack.pop() {
        if !seen.insert(nid) || seen.len() > 16 {
            continue;
        }
        if let Some(n) = func.nodes.get(nid)
            && n.ty == ElemTy::Bool
            && let Op::BitAnd(a, b) = n.op
        {
            stack.push(b);
            stack.push(a);
        } else {
            out.push(nid);
        }
    }
}

/// Returns `true` when `outer` is `target` or a `BitAnd` conjunction containing `target`.
pub(super) fn pred_implies_conjunct(func: &Function, outer: NodeId, target: NodeId) -> bool {
    if outer == target {
        return true;
    }
    let mut conjuncts = Vec::new();
    collect_bool_conjuncts(func, outer, &mut conjuncts);
    conjuncts.contains(&target)
}

/// Resolves a node to an integer constant on entry to `theta_body` (unwrapping
/// `Select(outer_pred, t_val, f_val)` when `outer_pred` holds in `br1`).
pub(super) fn resolve_const_on_theta_entry(
    func: &Function,
    site: &ThetaSite,
    nid: NodeId,
) -> Option<i64> {
    let root_id = resolve_to_root(func, site, nid)?;
    if let Some(c) = const_i64(func, root_id) {
        return Some(c);
    }
    if let Some(opred) = site.outer_pred
        && let Op::Select { cond, t_val, .. } = func.nodes.get(root_id)?.op
        && pred_implies_conjunct(func, opred, cond)
    {
        return eval_pure_const(func, t_val);
    }
    None
}

pub(super) fn eval_pure_const(func: &Function, nid: NodeId) -> Option<i64> {
    if let Some(c) = const_i64(func, nid) {
        return Some(c);
    }
    match func.nodes.get(nid)?.op {
        Op::Add(a, b) => Some(eval_pure_const(func, a)?.wrapping_add(eval_pure_const(func, b)?)),
        Op::Sub(a, b) => Some(eval_pure_const(func, a)?.wrapping_sub(eval_pure_const(func, b)?)),
        _ => None,
    }
}

/// Inserts a new node into `region`, placing it directly before `before` if specified.
pub(super) fn insert_node_before(
    func: &mut Function,
    region: RegionId,
    ty: ElemTy,
    op: Op,
    before: Option<NodeId>,
) -> NodeId {
    let id = func.push_node(region, ty, op);
    if let Some(anchor) = before {
        let nodes = &mut func.regions[region].nodes;
        if let Some(pos) = nodes.iter().position(|&n| n == anchor)
            && let Some(cur) = nodes.pop()
        {
            nodes.insert(pos, cur);
        }
    }
    id
}

pub(super) use crate::opt::ir_util::collect_protected_nodes;

pub(super) fn collect_reachable_regions(func: &Function) -> Vec<RegionId> {
    crate::ir::util::reachable_regions_from(func, func.root_region)
}

pub(super) fn count_uses_reachable(func: &Function) -> Vec<usize> {
    let mut uses = vec![0usize; func.nodes.len()];
    let mut ops = Vec::new();
    for rid in collect_reachable_regions(func) {
        let reg = &func.regions[rid];
        for &nid in &reg.nodes {
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            for &op_id in &ops {
                if let Some(slot) = uses.get_mut(op_id) {
                    *slot += 1;
                }
            }
        }
        for &res in &reg.results {
            if let Some(slot) = uses.get_mut(res) {
                *slot += 1;
            }
        }
    }
    uses
}

pub(super) fn resolve_subst(subst: &BTreeMap<NodeId, NodeId>, mut id: NodeId) -> NodeId {
    for _ in 0..32 {
        if let Some(&next) = subst.get(&id)
            && next != id
        {
            id = next;
        } else {
            break;
        }
    }
    id
}

fn remap_id(slot: &mut NodeId, subst: &BTreeMap<NodeId, NodeId>) -> usize {
    let next = resolve_subst(subst, *slot);
    if next != *slot {
        *slot = next;
        1
    } else {
        0
    }
}

pub(super) fn remap_op_operands(op: &mut Op, subst: &BTreeMap<NodeId, NodeId>) -> usize {
    crate::opt::ir_util::remap_op_ids(op, |id| resolve_subst(subst, id))
}

pub(super) fn apply_subst(func: &mut Function, subst: &BTreeMap<NodeId, NodeId>) -> usize {
    if subst.is_empty() {
        return 0;
    }
    let mut edits = 0usize;
    for node in &mut func.nodes {
        edits += remap_op_operands(&mut node.op, subst);
    }
    for reg in &mut func.regions {
        for r in &mut reg.results {
            edits += remap_id(r, subst);
        }
        let old_guards = std::mem::take(&mut reg.proof_guards);
        for (op_id, guard_id) in old_guards {
            let new_op = resolve_subst(subst, op_id);
            let new_guard = resolve_subst(subst, guard_id);
            if new_op != op_id || new_guard != guard_id {
                edits += 1;
            }
            reg.proof_guards.insert(new_op, new_guard);
        }
    }
    edits
}

pub(super) fn region_has_side_effects(func: &Function, rid: RegionId) -> bool {
    region_has_effects(func, rid, false)
}

pub(super) fn region_has_effects(func: &Function, rid: RegionId, allow_store_safety: bool) -> bool {
    let mut stack = vec![rid];
    let mut seen = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        for &nid in &func.regions[cur].nodes {
            match &func.nodes[nid].op {
                Op::Alloc { .. }
                | Op::Free { .. }
                | Op::Init { .. }
                | Op::HostEffect { .. }
                | Op::CheckGen { .. }
                | Op::Div(..)
                | Op::Rem(..) => return true,
                Op::Store { .. } | Op::SafetyAssert { .. } if !allow_store_safety => return true,
                Op::Theta { body, .. } => {
                    if allow_store_safety {
                        return true;
                    }
                    stack.push(*body);
                }
                Op::Gamma { branches, .. } => {
                    for &br in branches {
                        stack.push(br);
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// Simplifies trivial constant casts, identity selects, and duplicate `ConstInt`/`Add` nodes in-place.
pub(super) fn simplify_pure_scalars(func: &mut Function, protected: &BTreeSet<NodeId>) -> usize {
    let mut subst: BTreeMap<NodeId, NodeId> = BTreeMap::new();
    let mut edits = 0usize;
    for rid in collect_reachable_regions(func) {
        let mut seen_consts: BTreeMap<(ElemTy, i64), NodeId> = BTreeMap::new();
        let mut seen_adds: BTreeMap<(ElemTy, NodeId, NodeId), NodeId> = BTreeMap::new();
        let nodes = func.regions[rid].nodes.clone();
        for nid in nodes {
            if protected.contains(&nid) {
                continue;
            }
            let node = &func.nodes[nid];
            if node.ty.is_float() {
                continue;
            }
            match node.op {
                Op::Cast { val, to, .. } if to.is_int() => {
                    let rv = resolve_subst(&subst, val);
                    if func.nodes[rv].ty == to {
                        subst.insert(nid, rv);
                    } else if let Op::ConstInt(c) = func.nodes[rv].op {
                        func.nodes[nid].op = Op::ConstInt(to.cast_i64(c));
                        func.nodes[nid].ty = to;
                        edits += 1;
                    }
                }
                Op::ConstInt(c) => {
                    if let Some(&prev) = seen_consts.get(&(node.ty, c)) {
                        subst.insert(nid, prev);
                    } else {
                        seen_consts.insert((node.ty, c), nid);
                    }
                }
                Op::Add(a, b) if !node.checked_overflow => {
                    let (ra, rb) = (resolve_subst(&subst, a), resolve_subst(&subst, b));
                    if let Some(&prev) = seen_adds.get(&(node.ty, ra, rb)) {
                        subst.insert(nid, prev);
                    } else {
                        seen_adds.insert((node.ty, ra, rb), nid);
                    }
                }
                Op::Select {
                    cond: _,
                    t_val,
                    f_val,
                } => {
                    let rt = resolve_subst(&subst, t_val);
                    let rf = resolve_subst(&subst, f_val);
                    if rt == rf {
                        subst.insert(nid, rt);
                    }
                }
                Op::BitAnd(a, b) if node.ty == ElemTy::Bool => {
                    let (ra, rb) = (resolve_subst(&subst, a), resolve_subst(&subst, b));
                    if const_i64(func, ra) == Some(1) {
                        subst.insert(nid, rb);
                    } else if const_i64(func, rb) == Some(1) {
                        subst.insert(nid, ra);
                    }
                }
                Op::Cmp(CmpKind::Eq, a, b) => {
                    let (ra, rb) = (resolve_subst(&subst, a), resolve_subst(&subst, b));
                    if ra == rb && !func.nodes[ra].ty.is_float() {
                        func.nodes[nid].op = Op::ConstInt(1);
                        edits += 1;
                    }
                }
                _ => {}
            }
        }
    }
    edits += apply_subst(func, &subst);
    edits
}

/// Neutralizes dead nodes in `func.nodes` and compacts `func.regions` to retain
/// only regions reachable from `func.root_region`, remapping all `RegionId`s.
pub(crate) fn compact_unreachable_regions(func: &mut Function) {
    let reachable = collect_reachable_regions(func);
    let mut live_nodes = vec![false; func.nodes.len()];
    for &rid in &reachable {
        let reg = &func.regions[rid];
        for &id in reg
            .arguments
            .iter()
            .chain(reg.nodes.iter())
            .chain(reg.results.iter())
        {
            if let Some(slot) = live_nodes.get_mut(id) {
                *slot = true;
            }
        }
        for (&op_id, &guard_id) in &reg.proof_guards {
            if let Some(slot) = live_nodes.get_mut(op_id) {
                *slot = true;
            }
            if let Some(slot) = live_nodes.get_mut(guard_id) {
                *slot = true;
            }
        }
    }
    for (nid, &live) in live_nodes.iter().enumerate() {
        if !live
            && matches!(
                func.nodes[nid].op,
                Op::Project { .. }
                    | Op::SliceLen(_)
                    | Op::Gamma { .. }
                    | Op::Theta { .. }
                    | Op::RegionArg { .. }
            )
        {
            func.nodes[nid].op = Op::ConstInt(0);
            func.nodes[nid].ty = ElemTy::I64;
            func.nodes[nid].region = func.root_region;
        }
    }
    if reachable.len() >= func.regions.len() {
        return;
    }
    let mut is_reachable = vec![false; func.regions.len()];
    for rid in reachable {
        if let Some(slot) = is_reachable.get_mut(rid) {
            *slot = true;
        }
    }
    let mut reg_remap: Vec<Option<RegionId>> = vec![None; func.regions.len()];
    let mut next_id = 0usize;
    for (old_id, &keep) in is_reachable.iter().enumerate() {
        if keep {
            reg_remap[old_id] = Some(next_id);
            next_id += 1;
        }
    }

    let old_regions = std::mem::take(&mut func.regions);
    func.regions = old_regions
        .into_iter()
        .enumerate()
        .filter_map(|(old_id, mut reg)| {
            let new_id = reg_remap[old_id]?;
            reg.id = new_id;
            reg.parent = reg.parent.and_then(|p| reg_remap.get(p).copied().flatten());
            Some(reg)
        })
        .collect();
    let new_root = reg_remap
        .get(func.root_region)
        .copied()
        .flatten()
        .unwrap_or(0);
    func.root_region = new_root;

    for node in &mut func.nodes {
        node.region = reg_remap
            .get(node.region)
            .copied()
            .flatten()
            .unwrap_or(new_root);
        match &mut node.op {
            Op::RegionArg { region, .. } => {
                *region = reg_remap
                    .get(*region)
                    .copied()
                    .flatten()
                    .unwrap_or(new_root);
            }
            Op::Gamma { branches, .. } => {
                for br in branches {
                    *br = reg_remap.get(*br).copied().flatten().unwrap_or(new_root);
                }
            }
            Op::Theta { body, .. } => {
                *body = reg_remap.get(*body).copied().flatten().unwrap_or(new_root);
            }
            _ => {}
        }
    }
}
