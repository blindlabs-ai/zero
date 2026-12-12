//! Compound-`Gamma` (`gamma = 2..3`) inner-loop flattening and outer
//! slice-equality bound proofs for [`super::twobuf_scan`].

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind};
use crate::monoid::{
    ThetaLoc, collect_min_bound_leaves, const_eval_i64, const_i64, is_pure_passthrough,
    resolve_to_root, unwrap_cast_only, unwrap_gamma_branch_arg,
};
use crate::opt::ir_util::remap_op_ids;

fn collect_len_terms(
    func: &Function,
    nid: NodeId,
    want_and: bool,
    depth: u8,
    out: &mut Vec<NodeId>,
) {
    if depth >= 16 {
        return;
    }
    match func.nodes.get(nid).map(|n| (&n.op, n.ty)) {
        Some((Op::BitAnd(a, b), ElemTy::Bool)) if want_and => {
            collect_len_terms(func, *a, want_and, depth + 1, out);
            collect_len_terms(func, *b, want_and, depth + 1, out);
        }
        Some((Op::BitOr(a, b), ElemTy::Bool)) if !want_and => {
            collect_len_terms(func, *a, want_and, depth + 1, out);
            collect_len_terms(func, *b, want_and, depth + 1, out);
        }
        Some(_) => out.push(nid),
        None => {}
    }
}

fn unwrap_len_buf(func: &Function, loc: &ThetaLoc, nid: NodeId) -> Option<u8> {
    let mut cur = unwrap_cast_only(func, nid);
    if let Op::SliceLen(b) = func.nodes.get(cur)?.op {
        return Some(b);
    }
    cur = resolve_to_root(func, loc, cur)?;
    cur = unwrap_cast_only(func, cur);
    if let Op::SliceLen(b) = func.nodes.get(cur)?.op {
        Some(b)
    } else {
        None
    }
}

fn collect_outer_buf_relations(func: &Function, loc: &ThetaLoc) -> (Vec<(u8, u8)>, Vec<(u8, u8)>) {
    let mut eq_pairs = Vec::new();
    let mut le_pairs = Vec::new();
    let mut terms = Vec::new();

    for &(gamma_id, cont_br) in &loc.outer_gamma_chain {
        let Some(Op::Gamma { pred, .. }) = func.nodes.get(gamma_id).map(|n| &n.op) else {
            continue;
        };
        terms.clear();
        collect_len_terms(func, *pred, cont_br == 1, 0, &mut terms);
        for &term in &terms {
            let (invert, raw_cmp) = match func.nodes.get(term).map(|n| &n.op) {
                Some(Op::BitNot(inner)) => (true, *inner),
                _ => (false, term),
            };
            let Some(Op::Cmp(ck, l, r)) = func.nodes.get(raw_cmp).map(|n| &n.op) else {
                continue;
            };
            let truth = (cont_br == 1) ^ invert;
            let (Some(ba), Some(bb)) =
                (unwrap_len_buf(func, loc, *l), unwrap_len_buf(func, loc, *r))
            else {
                continue;
            };
            match (ck, truth) {
                (CmpKind::Eq, true) | (CmpKind::Ne, false) => {
                    eq_pairs.push((ba, bb));
                    eq_pairs.push((bb, ba));
                }
                (CmpKind::Ule | CmpKind::Ult | CmpKind::Le | CmpKind::Lt, true)
                | (CmpKind::Ugt | CmpKind::Uge | CmpKind::Gt | CmpKind::Ge, false) => {
                    le_pairs.push((ba, bb));
                }
                (CmpKind::Uge | CmpKind::Ugt | CmpKind::Ge | CmpKind::Gt, true)
                | (CmpKind::Ult | CmpKind::Ule | CmpKind::Lt | CmpKind::Le, false) => {
                    le_pairs.push((bb, ba));
                }
                _ => {}
            }
        }
    }
    (eq_pairs, le_pairs)
}

fn can_reach_buf_le(
    eq_pairs: &[(u8, u8)],
    le_pairs: &[(u8, u8)],
    from_buf: u8,
    to_buf: u8,
) -> bool {
    if from_buf == to_buf {
        return true;
    }
    let mut visited = BTreeSet::new();
    let mut stack = vec![from_buf];
    while let Some(cur) = stack.pop() {
        if cur == to_buf {
            return true;
        }
        if !visited.insert(cur) {
            continue;
        }
        for &(a, b) in eq_pairs.iter().chain(le_pairs.iter()) {
            if a == cur {
                stack.push(b);
            }
        }
    }
    false
}

/// Returns `true` iff `loc.outer_gamma_chain` proves `SliceLen(buf_a) == SliceLen(buf_b)`.
pub(super) fn outer_guards_prove_len_eq(
    func: &Function,
    loc: &ThetaLoc,
    buf_a: u8,
    buf_b: u8,
) -> bool {
    if buf_a == buf_b {
        return true;
    }
    let (eq_pairs, _) = collect_outer_buf_relations(func, loc);
    can_reach_buf_le(&eq_pairs, &[], buf_a, buf_b)
}

/// Returns `true` iff `bound_nodes` and `loc.outer_gamma_chain` prove `bound <= SliceLen(buf_id)`
/// even when `BoundsOracle` is `None`.
pub(super) fn outer_guards_prove_buf_bound(
    func: &Function,
    loc: &ThetaLoc,
    bound_nodes: &[NodeId],
    buf_id: u8,
) -> bool {
    let (eq_pairs, le_pairs) = collect_outer_buf_relations(func, loc);
    let mut leaves = Vec::new();
    for &bn in bound_nodes {
        collect_min_bound_leaves(func, bn, &mut leaves);
    }
    let known_len = func
        .bufs
        .get(usize::from(buf_id))
        .and_then(|d| d.known_len());
    for lb in leaves {
        let u = unwrap_cast_only(func, lb);
        if let Some(b_other) = unwrap_len_buf(func, loc, u)
            && can_reach_buf_le(&eq_pairs, &le_pairs, b_other, buf_id)
        {
            return true;
        }
        if let Some(kl) = known_len
            && let Some(c) = const_eval_i64(func, u)
            && c >= 0
            && usize::try_from(c).is_ok_and(|cu| cu <= kl)
        {
            return true;
        }
    }
    false
}

fn count_inner_gammas(func: &Function, rid: RegionId, depth: u8) -> Option<usize> {
    if depth > 4 {
        return None;
    }
    let mut count = 0usize;
    for &nid in &func.regions[rid].nodes {
        match &func.nodes[nid].op {
            Op::Store { .. }
            | Op::Init { .. }
            | Op::Alloc { .. }
            | Op::Free { .. }
            | Op::CheckGen { .. }
            | Op::HostEffect { .. }
            | Op::Theta { .. }
            | Op::SafetyAssert { .. } => return None,
            Op::Gamma { branches, .. } => {
                if branches.len() != 2 {
                    return None;
                }
                count += 1;
                for &br in branches {
                    count += count_inner_gammas(func, br, depth + 1)?;
                }
            }
            _ => {}
        }
    }
    Some(count)
}

fn region_is_pure_no_ctrl(func: &Function, rid: RegionId) -> bool {
    is_pure_passthrough(func, &func.regions[rid])
        && !func.regions[rid].nodes.iter().any(|&nid| {
            matches!(
                func.nodes[nid].op,
                Op::Init { .. } | Op::CheckGen { .. } | Op::SafetyAssert { .. }
            )
        })
}

fn resolve_gamma_project_bool(
    func: &Function,
    body: RegionId,
    g1: NodeId,
    pred: NodeId,
) -> Option<(usize, bool)> {
    let (invert, core) = match func.nodes.get(pred)?.op {
        Op::BitNot(inner) if func.nodes[pred].region == body => (true, inner),
        _ => (false, pred),
    };
    let Op::Project { owner, index } = func.nodes.get(core)?.op else {
        return None;
    };
    if owner == g1 && func.nodes[core].ty == ElemTy::Bool {
        Some((index, invert))
    } else {
        None
    }
}

fn try_fuse_sequential_pair(
    func: &mut Function,
    body: RegionId,
    g1: NodeId,
    g2: NodeId,
    dirty: &mut Option<&mut Vec<bool>>,
) -> bool {
    let (g1_branches, g1_inputs_len) = match &func.nodes[g1].op {
        Op::Gamma {
            branches, inputs, ..
        } if branches.len() == 2 => (branches.clone(), inputs.len()),
        _ => return false,
    };
    let (g2_pred, g2_inputs, g2_branches, g2_out_tys) = match &func.nodes[g2].op {
        Op::Gamma {
            pred,
            inputs,
            branches,
            output_tys,
        } if branches.len() == 2 => (*pred, inputs.clone(), branches.clone(), output_tys.clone()),
        _ => return false,
    };
    if !region_is_pure_no_ctrl(func, g2_branches[0])
        || !region_is_pure_no_ctrl(func, g2_branches[1])
    {
        return false;
    }
    let Some((flag_idx, invert)) = resolve_gamma_project_bool(func, body, g1, g2_pred) else {
        return false;
    };

    let mut branch_taken = [0usize; 2];
    for (bi, &br) in g1_branches.iter().enumerate() {
        let Some(&res) = func.regions[br].results.get(flag_idx) else {
            return false;
        };
        let u = unwrap_gamma_branch_arg(func, g1, br, res);
        let Some(c) = const_i64(func, u) else {
            return false;
        };
        if c != 0 && c != 1 {
            return false;
        }
        let flag_true = (c != 0) ^ invert;
        branch_taken[bi] = usize::from(flag_true);
    }

    // Ensure g2 does not depend on any node produced between g1 and g2 unless it is a Project(g1, _).
    let mut extra_inputs = Vec::new();
    let mut g2_inp_map: Vec<Result<usize, usize>> = Vec::with_capacity(g2_inputs.len());
    for &inp in &g2_inputs {
        if let Op::Project { owner, index } = func.nodes[inp].op
            && owner == g1
        {
            g2_inp_map.push(Ok(index));
        } else {
            let slot = g1_inputs_len + extra_inputs.len();
            extra_inputs.push(inp);
            g2_inp_map.push(Err(slot));
        }
    }

    for &inp in &extra_inputs {
        let ty = func.nodes[inp].ty;
        for &br in &g1_branches {
            let idx = func.regions[br].arguments.len();
            let arg = func.push_node(
                br,
                ty,
                Op::RegionArg {
                    region: br,
                    index: idx,
                },
            );
            // push_node adds to func.regions[br].nodes; region arguments must not be in nodes.
            func.regions[br].nodes.pop();
            func.regions[br].arguments.push(arg);
        }
    }
    if let Op::Gamma {
        inputs, output_tys, ..
    } = &mut func.nodes[g1].op
    {
        inputs.extend_from_slice(&extra_inputs);
        output_tys.extend_from_slice(&g2_out_tys);
    }

    let base_out = func.regions[g1_branches[0]].results.len();
    for (bi, &g1_br) in g1_branches.iter().enumerate() {
        let g2_br = g2_branches[branch_taken[bi]];
        let mut node_map = BTreeMap::new();
        for (i, mapping) in g2_inp_map.iter().enumerate() {
            let g2_arg = func.regions[g2_br].arguments[i];
            let mapped = match mapping {
                Ok(g1_res_idx) => func.regions[g1_br].results[*g1_res_idx],
                Err(slot) => func.regions[g1_br].arguments[*slot],
            };
            node_map.insert(g2_arg, mapped);
        }
        let g2_nodes = func.regions[g2_br].nodes.clone();
        for nid in g2_nodes {
            let mut op = func.nodes[nid].op.clone();
            let ty = func.nodes[nid].ty;
            remap_op_ids(&mut op, |id| node_map.get(&id).copied().unwrap_or(id));
            let new_id = func.push_node(g1_br, ty, op);
            node_map.insert(nid, new_id);
        }
        let g2_res = func.regions[g2_br].results.clone();
        for r in g2_res {
            let mapped = node_map.get(&r).copied().unwrap_or(r);
            func.regions[g1_br].results.push(mapped);
        }
    }

    let mut proj_repl = BTreeMap::new();
    let body_nodes = func.regions[body].nodes.clone();
    for nid in body_nodes {
        if let Op::Project { owner, index } = func.nodes[nid].op
            && owner == g2
        {
            func.nodes[nid].op = Op::Project {
                owner: g1,
                index: base_out + index,
            };
            proj_repl.insert(nid, nid);
        }
    }
    let _ = proj_repl;
    func.regions[body].nodes.retain(|&id| id != g2);
    if let Some(d) = dirty.as_deref_mut() {
        if g1 < d.len() {
            d[g1] = true;
        }
        if g2 < d.len() {
            d[g2] = true;
        }
    }
    true
}

fn try_inline_invariant_outer_inner_gamma(
    func: &mut Function,
    theta_inputs: &[NodeId],
    body: RegionId,
    g1: NodeId,
    dirty: &mut Option<&mut Vec<bool>>,
) -> bool {
    let Op::Gamma {
        pred,
        inputs,
        branches,
        ..
    } = &func.nodes[g1].op
    else {
        return false;
    };
    if branches.len() != 2 {
        return false;
    }
    let (pred, inputs, branches) = (*pred, inputs.clone(), branches.clone());

    // Check if `pred` is a ThetaBody bool `RegionArg` initialized to `ConstInt(1)` and
    // whose backedge is required by the Theta continuation condition.
    let taken_br = if let Op::RegionArg { region, index } = func.nodes[pred].op
        && region == body
        && func.nodes[pred].ty == ElemTy::Bool
        && theta_inputs
            .get(index)
            .and_then(|&inp| const_i64(func, inp))
            == Some(1)
        && func.regions[body].results.first() == Some(&func.regions[body].results[index + 1])
    {
        1usize
    } else if let Op::RegionArg { region, index } = func.nodes[pred].op
        && region == body
        && func.nodes[pred].ty == ElemTy::Bool
        && theta_inputs
            .get(index)
            .and_then(|&inp| const_i64(func, inp))
            == Some(1)
        && let Op::BitAnd(a, b) = func.nodes[func.regions[body].results[0]].op
        && (a == func.regions[body].results[index + 1]
            || b == func.regions[body].results[index + 1])
    {
        1usize
    } else {
        return false;
    };

    let taken_reg = branches[taken_br];
    let mut node_map = BTreeMap::new();
    for (i, &inp) in inputs.iter().enumerate() {
        node_map.insert(func.regions[taken_reg].arguments[i], inp);
    }

    let pos = func.regions[body]
        .nodes
        .iter()
        .position(|&id| id == g1)
        .unwrap_or(func.regions[body].nodes.len());
    let mut inlined = Vec::new();
    let src_nodes = func.regions[taken_reg].nodes.clone();
    for nid in src_nodes {
        let mut op = func.nodes[nid].op.clone();
        let ty = func.nodes[nid].ty;
        if let Op::Gamma {
            inputs: g_in,
            branches: g_brs,
            ..
        } = &mut op
        {
            for inp in g_in.iter_mut() {
                *inp = node_map.get(inp).copied().unwrap_or(*inp);
            }
            let new_g = func.push_node(
                body,
                ty,
                Op::Gamma {
                    pred: node_map
                        .get(match &func.nodes[nid].op {
                            Op::Gamma { pred, .. } => pred,
                            _ => unreachable!(),
                        })
                        .copied()
                        .unwrap_or_else(|| match &func.nodes[nid].op {
                            Op::Gamma { pred, .. } => *pred,
                            _ => unreachable!(),
                        }),
                    inputs: g_in.clone(),
                    branches: g_brs.clone(),
                    output_tys: match &func.nodes[nid].op {
                        Op::Gamma { output_tys, .. } => output_tys.clone(),
                        _ => unreachable!(),
                    },
                },
            );
            for &sub_br in g_brs.iter() {
                if let RegionKind::GammaBranch { gamma_node, .. } = &mut func.regions[sub_br].kind {
                    *gamma_node = new_g;
                }
            }
            func.regions[body].nodes.pop();
            node_map.insert(nid, new_g);
            inlined.push(new_g);
        } else {
            remap_op_ids(&mut op, |id| node_map.get(&id).copied().unwrap_or(id));
            let new_id = func.push_node(body, ty, op);
            func.regions[body].nodes.pop();
            node_map.insert(nid, new_id);
            inlined.push(new_id);
        }
    }

    let mut proj_map = BTreeMap::new();
    let taken_res = func.regions[taken_reg].results.clone();
    for &nid in &func.regions[body].nodes {
        if let Op::Project { owner, index } = func.nodes[nid].op
            && owner == g1
            && let Some(&res_id) = taken_res.get(index)
        {
            let mapped = node_map.get(&res_id).copied().unwrap_or(res_id);
            proj_map.insert(nid, mapped);
        }
    }

    let body_nodes = &mut func.regions[body].nodes;
    body_nodes.retain(|&id| id != g1 && !proj_map.contains_key(&id));
    let ins_pos = pos.min(body_nodes.len());
    body_nodes.splice(ins_pos..ins_pos, inlined);

    let all_body_nodes = func.regions[body].nodes.clone();
    for nid in all_body_nodes {
        remap_op_ids(&mut func.nodes[nid].op, |id| {
            proj_map.get(&id).copied().unwrap_or(id)
        });
    }
    for res in &mut func.regions[body].results {
        *res = proj_map.get(res).copied().unwrap_or(*res);
    }
    if let Some(d) = dirty.as_deref_mut()
        && g1 < d.len()
    {
        d[g1] = true;
    }
    true
}

/// Shared helper flattening `gamma = 2..3` compound inner `Op::Gamma` patterns
/// inside a store-free byte-scan `Op::Theta` body.
pub(crate) fn flatten_scan_theta_inner_gammas(
    func: &mut Function,
    theta_inputs: &[NodeId],
    body: RegionId,
    mut dirty: Option<&mut Vec<bool>>,
) -> bool {
    let Some(gamma_cnt) = count_inner_gammas(func, body, 0) else {
        return false;
    };
    if !(2..=3).contains(&gamma_cnt) {
        return false;
    }
    let mut changed = false;
    for _ in 0..4 {
        let top_gammas: Vec<NodeId> = func.regions[body]
            .nodes
            .iter()
            .copied()
            .filter(|&nid| matches!(func.nodes[nid].op, Op::Gamma { .. }))
            .collect();
        let mut round = false;
        for &g1 in &top_gammas {
            if try_inline_invariant_outer_inner_gamma(func, theta_inputs, body, g1, &mut dirty) {
                round = true;
                changed = true;
                break;
            }
        }
        if round {
            continue;
        }
        for pair in top_gammas.windows(2) {
            if try_fuse_sequential_pair(func, body, pair[0], pair[1], &mut dirty) {
                round = true;
                changed = true;
                break;
            }
        }
        if !round {
            break;
        }
    }
    changed
}

/// Produces a locally normalized clone of `func` when `loc.theta_body` contains
/// `gamma = 2..3` compound inner `Gamma`s (keeping all outer/root `NodeId`s stable).
pub(super) fn normalize_twobuf_compound_clone(func: &Function, loc: &ThetaLoc) -> Option<Function> {
    let gamma_cnt = count_inner_gammas(func, loc.theta_body, 0)?;
    if !(2..=3).contains(&gamma_cnt) {
        return None;
    }
    let mut clone = func.clone();
    if flatten_scan_theta_inner_gammas(&mut clone, &loc.theta_inputs, loc.theta_body, None)
        && clone.validate().is_ok()
    {
        Some(clone)
    } else {
        None
    }
}
