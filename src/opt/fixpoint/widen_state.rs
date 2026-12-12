//! State compaction, DBM pruning/projection, and back-edge transport helpers.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{ElemTy, Function, NodeId, Op, PackedDbm, ReducedState, RegionId, TOP_HI, TOP_LO};
use crate::opt::ir_util::NodeBitSet;

use super::audit_fast::{prune_dbm_to_keep, slice_contains};

pub(crate) use crate::ir::util::{is_dbm_int_var, is_valid_guard_node};

pub(crate) fn is_tracked_in_dbm(dbm: &PackedDbm, id: NodeId) -> bool {
    !dbm.is_bottom() && dbm.unary_bounds(id).is_some()
}

pub(super) fn header_keep_set(vars: &[NodeId]) -> Vec<NodeId> {
    let mut keep = vars.to_vec();
    keep.sort_unstable();
    keep.dedup();
    keep
}

pub(super) fn rebuild_dbm_subset(dbm: &PackedDbm, vars: &[NodeId]) -> PackedDbm {
    prune_dbm_to_keep(dbm, &header_keep_set(vars))
}

pub(crate) fn strip_non_int_dbm(func: &Function, state: &mut ReducedState) {
    if state.is_bottom() || state.dbm.pack_count() == 0 {
        return;
    }
    let vars = state.dbm.tracked_vars();
    if !vars.iter().any(|&id| !is_dbm_int_var(func, id)) {
        return;
    }
    let keep: Vec<NodeId> = vars
        .into_iter()
        .filter(|&id| is_dbm_int_var(func, id))
        .collect();
    state.dbm = rebuild_dbm_subset(&state.dbm, &keep);
}

pub(crate) fn reduce_state_ints(func: &Function, state: &mut ReducedState) {
    if state.is_bottom() {
        state.reachable = false;
        return;
    }
    if state.dbm.pack_count() == 0 {
        return;
    }
    let mut vars = state.dbm.tracked_vars();
    if vars.iter().any(|&id| !is_dbm_int_var(func, id)) {
        vars.retain(|&id| is_dbm_int_var(func, id));
        let keep: BTreeSet<NodeId> = vars.iter().copied().collect();
        state.dbm.prune_vars(&keep);
    }
    if !state.dbm.close() {
        state.reachable = false;
        return;
    }
    for node in vars {
        state.reduce_node(node);
        if !state.reachable {
            return;
        }
    }
}

/// Closes `state.dbm` and reduces only variables sharing a relational pack with `seeds`.
pub(crate) fn reduce_pack_vars(func: &Function, state: &mut ReducedState, seeds: &[NodeId]) {
    if state.is_bottom() {
        state.reachable = false;
        return;
    }
    if state.dbm.pack_count() == 0 {
        return;
    }
    if !state.dbm.close() {
        state.reachable = false;
        return;
    }
    let mut seen_packs = [usize::MAX; 4];
    let mut pack_n = 0usize;
    let mut buf = [0usize; 32];
    let mut overflow: Option<Vec<NodeId>> = None;
    let mut len = 0usize;
    for &seed in seeds {
        let Some(p) = state.dbm.pack_of(seed) else {
            continue;
        };
        if seen_packs[..pack_n].contains(&p) {
            continue;
        }
        if pack_n < seen_packs.len() {
            seen_packs[pack_n] = p;
            pack_n += 1;
        }
        let vars = state.dbm.same_pack_vars(seed);
        if let Some(vec) = overflow.as_mut() {
            vec.extend_from_slice(vars);
        } else if len + vars.len() <= buf.len() {
            buf[len..len + vars.len()].copy_from_slice(vars);
            len += vars.len();
        } else {
            let mut vec = Vec::with_capacity(len + vars.len());
            vec.extend_from_slice(&buf[..len]);
            vec.extend_from_slice(vars);
            overflow = Some(vec);
        }
    }
    let slice = overflow.as_deref().unwrap_or(&buf[..len]);
    for &node in slice {
        if is_dbm_int_var(func, node) {
            state.reduce_node(node);
            if !state.reachable {
                return;
            }
        }
    }
}

pub(super) fn collect_visible_nodes(
    func: &Function,
    region_id: RegionId,
    extra: &[Option<NodeId>],
) -> Vec<NodeId> {
    let mut out = Vec::new();
    let mut cur = Some(region_id);
    while let Some(rid) = cur {
        let reg = &func.regions[rid];
        out.extend_from_slice(&reg.arguments);
        out.extend_from_slice(&reg.nodes);
        cur = reg.parent;
    }
    out.extend(extra.iter().flatten().copied());
    out.sort_unstable();
    out.dedup();
    out
}

fn compact_state_core(
    func: Option<&Function>,
    state: &ReducedState,
    keep_set: &[NodeId],
) -> ReducedState {
    if state.is_bottom() {
        return ReducedState::bottom();
    }
    let values = state
        .values
        .iter()
        .filter(|&(&k, _)| slice_contains(keep_set, k))
        .map(|(&k, &v)| (k, v))
        .collect();
    let vars = state.dbm.tracked_vars();
    let keep_var =
        |v: NodeId| slice_contains(keep_set, v) && func.is_none_or(|f| is_dbm_int_var(f, v));
    let dbm = if vars.iter().all(|&v| keep_var(v)) {
        state.dbm.clone()
    } else {
        let keep_dbm: BTreeSet<NodeId> = vars.into_iter().filter(|&v| keep_var(v)).collect();
        let mut out = state.dbm.clone();
        out.prune_vars(&keep_dbm);
        out
    };
    let mut out = ReducedState {
        values,
        dbm,
        memory: state.memory.clone(),
        reachable: true,
    };
    if let Some(f) = func {
        reduce_state_ints(f, &mut out);
    }
    out
}

pub(super) fn compact_state_raw(state: &ReducedState, keep: &[NodeId]) -> ReducedState {
    compact_state_core(None, state, &header_keep_set(keep))
}

pub(super) fn compact_gamma_state<F, G, H>(
    func: &Function,
    mut state: ReducedState,
    mut val_pred: F,
    mut dbm_pred: G,
    mut pack_ext_pred: H,
    dbm_relevant: &NodeBitSet,
) -> ReducedState
where
    F: FnMut(NodeId) -> bool,
    G: FnMut(NodeId) -> bool,
    H: FnMut(NodeId) -> bool,
{
    if state.is_bottom() || !state.dbm.close() {
        return ReducedState::bottom();
    }
    state.values.retain(|&id, _| val_pred(id));
    if state.dbm.pack_count() == 0 {
        return state;
    }
    let vars = state.dbm.tracked_vars();
    if !vars.is_empty() {
        let mut keep_dbm: Option<BTreeSet<NodeId>> = None;
        for (idx, &v) in vars.iter().enumerate() {
            let mut keep_v = is_dbm_int_var(func, v) && dbm_relevant.contains(v) && dbm_pred(v);
            if keep_v {
                if let Some(set) = keep_dbm.as_mut() {
                    set.insert(v);
                }
                for &ext in state.dbm.same_pack_vars(v) {
                    if is_dbm_int_var(func, ext) && dbm_relevant.contains(ext) && pack_ext_pred(ext)
                    {
                        if let Some(set) = keep_dbm.as_mut() {
                            set.insert(ext);
                        }
                    }
                }
            } else if keep_dbm.is_none() {
                let mut set: BTreeSet<NodeId> = vars[..idx].iter().copied().collect();
                for &prev_v in &vars[..idx] {
                    for &ext in state.dbm.same_pack_vars(prev_v) {
                        if is_dbm_int_var(func, ext)
                            && dbm_relevant.contains(ext)
                            && pack_ext_pred(ext)
                        {
                            set.insert(ext);
                        }
                    }
                }
                keep_dbm = Some(set);
            }
            let _ = &mut keep_v;
        }
        if let Some(keep_set) = keep_dbm {
            state.dbm.prune_vars(&keep_set);
            reduce_state_ints(func, &mut state);
        }
    }
    state
}

pub(super) fn compact_state_set(
    func: &Function,
    state: &ReducedState,
    keep_set: &[NodeId],
) -> ReducedState {
    compact_state_core(Some(func), state, keep_set)
}

pub(super) fn compact_state(
    func: &Function,
    state: &ReducedState,
    keep: &[NodeId],
) -> ReducedState {
    compact_state_set(func, state, &header_keep_set(keep))
}

fn unwrap_identity_int(func: &Function, mut id: NodeId) -> NodeId {
    let is_zero = |nid: NodeId| matches!(func.nodes.get(nid).map(|n| &n.op), Some(Op::ConstInt(0)));
    for _ in 0..8 {
        let Some(node) = func.nodes.get(id) else {
            break;
        };
        match node.op {
            Op::Cast { val, to, .. }
                if func.nodes.get(val).is_some_and(|v| {
                    v.ty != ElemTy::Bool
                        && v.ty.is_int()
                        && (v.ty == to
                            || (v.ty.is_unsigned() && to.is_unsigned() && v.ty.bits() <= to.bits()))
                }) =>
            {
                id = val;
            }
            Op::Add(a, b) => {
                let next = if is_zero(a) {
                    Some(b)
                } else if is_zero(b) {
                    Some(a)
                } else {
                    None
                };
                if let Some(n) =
                    next.filter(|&n| func.nodes.get(n).is_some_and(|nd| nd.ty == node.ty))
                {
                    id = n;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    id
}

pub(super) fn transport_back_edge(
    func: &Function,
    back_st: &ReducedState,
    outer_scope: &[NodeId],
    body_args: &[NodeId],
    next_states: &[NodeId],
) -> ReducedState {
    if back_st.is_bottom() {
        return ReducedState::bottom();
    }
    let mut pairs: Vec<(NodeId, NodeId)> = Vec::with_capacity(outer_scope.len() + body_args.len());
    for &v in outer_scope {
        pairs.push((v, v));
    }
    for (&arg, &raw) in body_args.iter().zip(next_states) {
        let un = unwrap_identity_int(func, raw);
        let src = if is_tracked_in_dbm(&back_st.dbm, raw) {
            raw
        } else if un != raw && is_tracked_in_dbm(&back_st.dbm, un) {
            un
        } else {
            raw
        };
        if let Some(pos) = pairs.iter().position(|&(d, _)| d == arg) {
            pairs[pos].1 = src;
        } else {
            pairs.push((arg, src));
        }
    }
    let mut values = BTreeMap::new();
    let mut dbm = PackedDbm::top();
    let pack_n = back_st.dbm.pack_count();
    let mut by_pack: Vec<Vec<(NodeId, NodeId)>> = if pack_n > 0 {
        vec![Vec::new(); pack_n]
    } else {
        Vec::new()
    };
    let mut dbm_nodes = Vec::new();
    for &(dst, src) in &pairs {
        let mut dom = back_st.domain(src);
        let un = unwrap_identity_int(func, src);
        if un != src {
            dom = dom.meet(back_st.domain(un));
        }
        values.insert(dst, dom);
        if pack_n > 0 && is_dbm_int_var(func, dst) && is_tracked_in_dbm(&back_st.dbm, src) {
            if let Some(iv) = back_st.dbm.unary_bounds(src) {
                if iv.lo > TOP_LO {
                    let _ = dbm.add_lower(dst, iv.lo);
                }
                if iv.hi < TOP_HI {
                    let _ = dbm.add_upper(dst, iv.hi);
                }
            }
            if let Some(pack) = back_st.dbm.pack_of(src) {
                by_pack[pack].push((dst, src));
            }
            dbm_nodes.push(dst);
        }
    }
    for group in &by_pack {
        if group.len() < 2 {
            continue;
        }
        for &(du, su) in group {
            for &(dv, sv) in group {
                if du != dv
                    && let Some(c) = back_st.dbm.same_pack_diff_bound(su, sv)
                {
                    let _ = dbm.add_constraint(du, dv, c);
                }
            }
        }
    }
    let mut out = ReducedState {
        values,
        dbm,
        memory: back_st.memory.clone(),
        reachable: true,
    };
    if out.dbm.pack_count() > 0 {
        if !out.dbm.close() {
            out.reachable = false;
            return out;
        }
        for node in dbm_nodes {
            out.reduce_node(node);
            if !out.reachable {
                return out;
            }
        }
    }
    out
}

pub(super) fn collect_theta_cmp_pairs(
    func: &Function,
    cont_pred: NodeId,
    outer_scope: &[NodeId],
    body_args: &[NodeId],
    next_states: &[NodeId],
) -> Vec<(NodeId, NodeId)> {
    let mut dst_by_src: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
    let mut add_map = |src: NodeId, dst: NodeId| {
        dst_by_src.entry(src).or_default().push(dst);
        let base = unwrap_identity_int(func, src);
        if base != src {
            dst_by_src.entry(base).or_default().push(dst);
        }
    };
    for &v in outer_scope {
        add_map(v, v);
    }
    for (&arg, &next) in body_args.iter().zip(next_states) {
        add_map(next, arg);
    }
    let (mut raw_pairs, mut stack, mut seen) = (Vec::new(), vec![cont_pred], BTreeSet::new());
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(node) = func.nodes.get(id) else {
            continue;
        };
        match node.op {
            Op::Cmp(_, a, b) => raw_pairs.push((a, b)),
            Op::BitNot(x) | Op::Cast { val: x, .. } => stack.push(x),
            Op::BitAnd(a, b) | Op::BitOr(a, b) => stack.extend([a, b]),
            Op::Select { cond, t_val, f_val } => stack.extend([cond, t_val, f_val]),
            _ => {}
        }
    }
    let mut out = Vec::new();
    for (a, b) in raw_pairs {
        let (ua, ub) = (unwrap_identity_int(func, a), unwrap_identity_int(func, b));
        let (Some(da), Some(db)) = (
            dst_by_src.get(&a).or_else(|| dst_by_src.get(&ua)),
            dst_by_src.get(&b).or_else(|| dst_by_src.get(&ub)),
        ) else {
            continue;
        };
        for &du in da {
            for &dv in db {
                if du != dv && is_dbm_int_var(func, du) && is_dbm_int_var(func, dv) {
                    out.extend([(du, dv), (dv, du)]);
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

pub(super) fn preserve_theta_cmp_diffs(
    prev: &ReducedState,
    back: &ReducedState,
    cmp_pairs: &[(NodeId, NodeId)],
    cand: &mut ReducedState,
) {
    if cand.is_bottom() || prev.is_bottom() || back.is_bottom() {
        return;
    }
    for &(du, dv) in cmp_pairs {
        if cand.dbm.pack_of(du).is_some() && cand.dbm.pack_of(du) == cand.dbm.pack_of(dv) {
            continue;
        }
        if let (Some(d1), Some(d2)) = (prev.dbm.diff_bound(du, dv), back.dbm.diff_bound(du, dv)) {
            let _ = cand.dbm.add_constraint(du, dv, d1.max(d2));
        }
    }
}

pub(super) fn project_onto_parent(
    func: &Function,
    src_state: &ReducedState,
    sources: &[NodeId],
    targets: &[Option<NodeId>],
    base: &ReducedState,
) -> ReducedState {
    if src_state.is_bottom() {
        return ReducedState::bottom();
    }
    let mut out = base.clone();
    out.memory = src_state.memory.clone();
    let count = sources.len().min(targets.len());
    let mut target_set = Vec::with_capacity(count);
    let mut is_int_tgt = vec![false; count];
    let out_has_dbm = out.dbm.pack_count() > 0;
    let mut dbm_dirty = false;
    for i in 0..count {
        if let Some(tgt) = targets[i] {
            if out_has_dbm && is_tracked_in_dbm(&out.dbm, tgt) {
                out.dbm.forget(tgt);
                dbm_dirty = true;
            }
            out.values.remove(&tgt);
            target_set.push(tgt);
            is_int_tgt[i] = is_dbm_int_var(func, tgt);
        }
    }
    target_set.sort_unstable();
    target_set.dedup();
    let src_has_dbm = src_state.dbm.pack_count() > 0;
    for i in 0..count {
        let Some(tgt) = targets[i] else {
            continue;
        };
        out.values.insert(tgt, src_state.domain(sources[i]));
        let src_tracked = src_has_dbm && is_tracked_in_dbm(&src_state.dbm, sources[i]);
        if tgt != sources[i] && src_tracked && is_tracked_in_dbm(&out.dbm, sources[i]) {
            let _ = out.dbm.assign_offset(tgt, sources[i], 0);
            dbm_dirty = true;
        }
        if src_tracked {
            out.reduce_node(tgt);
        }
        if out.is_bottom() {
            return out;
        }
    }
    if src_has_dbm && is_int_tgt.iter().any(|&b| b) {
        let src_packs: Vec<Option<usize>> = (0..count)
            .map(|i| {
                is_int_tgt[i]
                    .then(|| src_state.dbm.pack_of(sources[i]))
                    .flatten()
            })
            .collect();
        for i in 0..count {
            let Some(tgt_i) = targets[i].filter(|_| is_int_tgt[i]) else {
                continue;
            };
            for j in 0..count {
                let Some(tgt_j) = targets[j].filter(|_| i != j && is_int_tgt[j]) else {
                    continue;
                };
                if (sources[i] == sources[j]
                    || (src_packs[i].is_some() && src_packs[i] == src_packs[j]))
                    && let Some(c) = src_state.dbm.same_pack_diff_bound(sources[i], sources[j])
                {
                    let _ = out.dbm.add_constraint(tgt_i, tgt_j, c);
                    dbm_dirty = true;
                }
            }
            for &ext in src_state.dbm.same_pack_vars(sources[i]) {
                if target_set.binary_search(&ext).is_ok() || !is_tracked_in_dbm(&out.dbm, ext) {
                    continue;
                }
                if let Some(c) = src_state.dbm.same_pack_diff_bound(sources[i], ext) {
                    let _ = out.dbm.add_constraint(tgt_i, ext, c);
                    dbm_dirty = true;
                }
                if let Some(c) = src_state.dbm.same_pack_diff_bound(ext, sources[i]) {
                    let _ = out.dbm.add_constraint(ext, tgt_i, c);
                    dbm_dirty = true;
                }
            }
        }
    }
    if dbm_dirty {
        reduce_state_ints(func, &mut out);
    }
    out
}
