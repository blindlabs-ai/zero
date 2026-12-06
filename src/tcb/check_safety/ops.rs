use std::collections::BTreeMap;

use crate::ir::{
    AllocState, BufAccess, DangerSignal, Function, Node, NodeId, Op, PackedDbm, ReducedState,
    RegionId, RegionKind,
};

pub(super) struct SafetyCtx {
    pub(super) slice_len_by_buf: Vec<Option<NodeId>>,
    pub(super) slice_len_nodes: Vec<NodeId>,
    pub(super) proj_targets: BTreeMap<NodeId, Vec<Option<NodeId>>>,
    pub(super) node_pos: Vec<Option<(RegionId, bool, usize)>>,
}

impl SafetyCtx {
    pub(super) fn build(func: &Function) -> Self {
        let mut slice_len_by_buf = Vec::with_capacity(func.bufs.len());
        let mut slice_len_nodes = Vec::new();
        let mut proj_targets: BTreeMap<NodeId, Vec<Option<NodeId>>> = BTreeMap::new();
        for node in &func.nodes {
            match node.op {
                Op::SliceLen(b) => {
                    let bi = usize::from(b);
                    if bi >= slice_len_by_buf.len() {
                        slice_len_by_buf.resize(bi + 1, None);
                    }
                    if slice_len_by_buf[bi].is_none() {
                        slice_len_by_buf[bi] = Some(node.id);
                    }
                    slice_len_nodes.push(node.id);
                }
                Op::Project { owner, index } => {
                    let entry = proj_targets.entry(owner).or_default();
                    if index >= entry.len() {
                        entry.resize(index + 1, None);
                    }
                    if entry[index].is_none() {
                        entry[index] = Some(node.id);
                    }
                }
                _ => {}
            }
        }
        let mut node_pos = vec![None; func.nodes.len()];
        for reg in &func.regions {
            for (idx, &arg_id) in reg.arguments.iter().enumerate() {
                if let Some(slot) = node_pos.get_mut(arg_id) {
                    *slot = Some((reg.id, true, idx));
                }
            }
            for (idx, &nid) in reg.nodes.iter().enumerate() {
                if let Some(slot) = node_pos.get_mut(nid) {
                    *slot = Some((reg.id, false, idx));
                }
            }
        }
        Self {
            slice_len_by_buf,
            slice_len_nodes,
            proj_targets,
            node_pos,
        }
    }

    pub(super) fn slice_len_node(&self, buf: u8) -> Option<NodeId> {
        self.slice_len_by_buf
            .get(usize::from(buf))
            .copied()
            .flatten()
    }

    pub(super) fn proj_targets_for(&self, owner: NodeId) -> &[Option<NodeId>] {
        self.proj_targets
            .get(&owner)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub(super) fn guard_dominates(
        &self,
        func: &Function,
        region_id: RegionId,
        guard_id: NodeId,
        op_id: NodeId,
    ) -> bool {
        let Some((op_reg, false, op_pos)) = self.node_pos.get(op_id).copied().flatten() else {
            return false;
        };
        if op_reg != region_id {
            return false;
        }
        let Some((guard_reg, guard_is_arg, guard_pos)) =
            self.node_pos.get(guard_id).copied().flatten()
        else {
            return false;
        };
        if guard_reg == region_id {
            return guard_is_arg || guard_pos < op_pos;
        }
        let mut cur_rid = region_id;
        let mut steps = 0usize;
        while steps < func.regions.len() {
            let Some(reg) = func.regions.get(cur_rid) else {
                return false;
            };
            let Some(parent_id) = reg.parent else {
                return false;
            };
            let owner_node = match reg.kind {
                RegionKind::GammaBranch { gamma_node, .. } => gamma_node,
                RegionKind::ThetaBody { theta_node } => theta_node,
                RegionKind::Root => return false,
            };
            let Some((owner_reg, false, owner_pos)) =
                self.node_pos.get(owner_node).copied().flatten()
            else {
                return false;
            };
            if owner_reg != parent_id {
                return false;
            }
            if guard_reg == parent_id {
                return guard_is_arg || guard_pos < owner_pos;
            }
            cur_rid = parent_id;
            steps += 1;
        }
        false
    }
}

pub(super) fn fail_tcb(node: NodeId, detail: impl Into<String>) -> DangerSignal {
    DangerSignal::TcbRefinementFailure {
        node,
        detail: detail.into(),
    }
}

/// Verifies `sub <= sup` via `zero_ir::ReducedState::subsumes`, falling back to
/// `sub.domain(u)` interval entailment for `sup.dbm` entries whose variables are
/// non-relational temporaries kept solely in `sub.values` to respect `MAX_DBM_VARS`.
pub(super) fn ensure_subsumes(
    sub: &ReducedState,
    sup: &ReducedState,
    node: NodeId,
    ctx: &str,
) -> Result<(), DangerSignal> {
    if sub.subsumes(sup) {
        return Ok(());
    }
    if sub.is_bottom() {
        return Ok(());
    }
    if sup.is_bottom() {
        return Err(fail_tcb(
            node,
            format!("{ctx}: state does not subsume invariant"),
        ));
    }
    for (&u, &dom_other) in &sup.values {
        if !sub.domain(u).is_subset_of(dom_other) {
            return Err(fail_tcb(
                node,
                format!("{ctx}: state does not subsume invariant"),
            ));
        }
    }
    for (&buf, &alloc_other) in &sup.memory.allocs {
        let Some(&alloc_self) = sub.memory.allocs.get(&buf) else {
            return Err(fail_tcb(
                node,
                format!("{ctx}: state does not subsume invariant"),
            ));
        };
        if (alloc_other.alive && !alloc_self.alive)
            || alloc_self.len < alloc_other.len
            || (alloc_other.all_init && !alloc_self.all_init)
            || (!alloc_self.all_init
                && (alloc_self.init_mask & alloc_other.init_mask) != alloc_other.init_mask)
        {
            return Err(fail_tcb(
                node,
                format!("{ctx}: state does not subsume invariant"),
            ));
        }
    }
    let tracked = sup.dbm.tracked_vars();
    for &u in &tracked {
        if let Some(iv_other) = sup.dbm.unary_bounds(u) {
            let du = sub.domain(u);
            if du.is_empty() || du.lo < iv_other.lo || du.hi > iv_other.hi {
                return Err(fail_tcb(
                    node,
                    format!("{ctx}: state does not subsume invariant"),
                ));
            }
        }
        for &v in &tracked {
            if u == v {
                continue;
            }
            if let Some(c_other) = sup.dbm.diff_bound(u, v) {
                let dbm_ok = sub.dbm.diff_bound(u, v).is_some_and(|c| c <= c_other);
                let iv_ok = {
                    let du = sub.domain(u);
                    let dv = sub.domain(v);
                    !du.is_empty()
                        && !dv.is_empty()
                        && du.hi.checked_sub(dv.lo).is_some_and(|diff| diff <= c_other)
                };
                if !dbm_ok && !iv_ok {
                    return Err(fail_tcb(
                        node,
                        format!("{ctx}: state does not subsume invariant"),
                    ));
                }
            }
        }
    }
    Ok(())
}

pub(super) use crate::ir::util::{euclidean_rem_range, is_dbm_int_var, is_valid_guard_node};

pub(super) fn is_tracked_in_dbm(dbm: &PackedDbm, id: NodeId) -> bool {
    dbm.tracked_vars().contains(&id)
}

pub(super) fn strip_non_int_dbm(func: &Function, state: &mut ReducedState) {
    if state.is_bottom() {
        return;
    }
    let drop_vars: Vec<NodeId> = state
        .dbm
        .tracked_vars()
        .iter()
        .copied()
        .filter(|&id| !is_dbm_int_var(func, id))
        .collect();
    for v in drop_vars {
        state.dbm.forget(v);
    }
}

pub(super) fn strip_region_locals(state: &ReducedState, locals: &[NodeId]) -> ReducedState {
    if state.is_bottom() {
        return ReducedState::bottom();
    }
    let mut out = state.clone();
    for &nid in locals {
        out.values.remove(&nid);
        out.dbm.forget(nid);
    }
    out
}

pub(super) fn check_buf_access(
    func: &Function,
    ctx: &SafetyCtx,
    state: &ReducedState,
    node: NodeId,
    buf: u8,
    idx: NodeId,
    is_write: bool,
) -> Result<(), DangerSignal> {
    if state.is_bottom() {
        return Ok(());
    }
    let Some(decl) = func.bufs.get(usize::from(buf)) else {
        return Err(fail_tcb(node, format!("unknown buffer {buf}")));
    };
    if is_write && matches!(decl.access, BufAccess::ReadOnly | BufAccess::LookupTable(_)) {
        return Err(DangerSignal::FaultAlias {
            node,
            buf_a: buf,
            buf_b: buf,
            alias_group: decl.alias_group,
        });
    }
    let alloc = state
        .memory
        .allocs
        .get(&buf)
        .copied()
        .unwrap_or_else(|| AllocState::initial(decl.known_len().unwrap_or(0), decl.pre_init));
    if !alloc.alive {
        return Err(DangerSignal::FaultUaf {
            node,
            buf,
            generation: alloc.generation,
        });
    }
    let idx_dom = state.domain(idx);
    if idx_dom.is_empty() {
        return Ok(());
    }
    let mut bounds_ok = false;
    if let Some(static_len) = decl.known_len() {
        let limit = static_len as i128;
        if idx_dom.lo >= 0 && idx_dom.hi < limit {
            bounds_ok = true;
        }
    }
    if !bounds_ok {
        if let Some(len_node) = ctx.slice_len_node(buf) {
            if idx_dom.lo >= 0 && state.dbm.discharge_oob(idx, 1, len_node) {
                bounds_ok = true;
            } else {
                let len_dom = state.domain(len_node);
                if idx_dom.lo >= 0 && idx_dom.hi < len_dom.lo {
                    bounds_ok = true;
                }
            }
        }
    }
    if !bounds_ok {
        let limit = decl.known_len().map(|l| l as i128).unwrap_or(0);
        return Err(DangerSignal::FaultOob {
            node,
            buf,
            idx_lo: idx_dom.lo,
            idx_hi: idx_dom.hi,
            limit,
        });
    }
    if !is_write
        && !decl.pre_init
        && !alloc.all_init
        && !alloc.is_range_init(idx_dom.lo, idx_dom.hi)
    {
        return Err(DangerSignal::FaultUninit {
            node,
            buf,
            idx_lo: idx_dom.lo,
            idx_hi: idx_dom.hi,
        });
    }
    Ok(())
}

pub(super) fn check_div_rem(
    state: &ReducedState,
    node: &Node,
    lhs: NodeId,
    rhs: NodeId,
) -> Result<(), DangerSignal> {
    if state.is_bottom() || node.ty.is_float() {
        return Ok(());
    }
    let dl = state.domain(lhs);
    let dr = state.domain(rhs);
    if dr.contains(0) {
        return Err(DangerSignal::FaultDiv0 { node: node.id });
    }
    if node.ty.is_signed() {
        let min_val = node.ty.natural_domain().lo;
        if dl.contains(min_val) && dr.contains(-1) {
            return Err(DangerSignal::FaultDiv0 { node: node.id });
        }
    }
    Ok(())
}

pub(super) fn check_shift(
    state: &ReducedState,
    node: &Node,
    rhs: NodeId,
) -> Result<(), DangerSignal> {
    if state.is_bottom() {
        return Ok(());
    }
    let width = node.ty.bits().max(1);
    let ds = state.domain(rhs);
    if ds.lo < 0 || ds.hi >= i128::from(width) {
        return Err(DangerSignal::FaultShift {
            node: node.id,
            shift_lo: ds.lo,
            shift_hi: ds.hi,
            width,
        });
    }
    Ok(())
}

pub(super) fn check_checked_overflow(
    func: &Function,
    ctx: &SafetyCtx,
    state: &ReducedState,
    node: &Node,
) -> Result<(), DangerSignal> {
    if !node.checked_overflow || !node.ty.is_int() || state.is_bottom() {
        return Ok(());
    }
    let nat = node.ty.natural_domain();
    match &node.op {
        Op::Add(a, b) => {
            let (da, db) = (state.domain(*a), state.domain(*b));
            let dbm_len_ok = db.is_const() == Some(1)
                && da.lo >= 0
                && ctx
                    .slice_len_nodes
                    .iter()
                    .any(|&len_id| state.dbm.diff_bound(*a, len_id).is_some_and(|c| c <= -1));
            if !dbm_len_ok {
                let Some(lo128) = da.lo.checked_add(db.lo) else {
                    return Err(DangerSignal::FaultOverflow { node: node.id });
                };
                let Some(hi128) = da.hi.checked_add(db.hi) else {
                    return Err(DangerSignal::FaultOverflow { node: node.id });
                };
                if lo128 < nat.lo || hi128 > nat.hi {
                    return Err(DangerSignal::FaultOverflow { node: node.id });
                }
            }
        }
        Op::Sub(a, b) => {
            let (da, db) = (state.domain(*a), state.domain(*b));
            let dbm_sub_ok = !da.is_empty()
                && !db.is_empty()
                && da.lo >= 0
                && db.lo >= 0
                && da.hi <= nat.hi
                && state.dbm.diff_bound(*b, *a).is_some_and(|k| k <= 0);
            let euclid_ok = euclidean_rem_range(func, state, node).is_some();
            if !dbm_sub_ok && !euclid_ok {
                let Some(lo128) = da.lo.checked_sub(db.hi) else {
                    return Err(DangerSignal::FaultOverflow { node: node.id });
                };
                let Some(hi128) = da.hi.checked_sub(db.lo) else {
                    return Err(DangerSignal::FaultOverflow { node: node.id });
                };
                if lo128 < nat.lo || hi128 > nat.hi {
                    return Err(DangerSignal::FaultOverflow { node: node.id });
                }
            }
        }
        Op::Mul(a, b) => {
            let (da, db) = (state.domain(*a), state.domain(*b));
            let mut lo128 = i128::MAX;
            let mut hi128 = i128::MIN;
            for lhs in [da.lo, da.hi] {
                for rhs in [db.lo, db.hi] {
                    let Some(prod) = lhs.checked_mul(rhs) else {
                        return Err(DangerSignal::FaultOverflow { node: node.id });
                    };
                    lo128 = lo128.min(prod);
                    hi128 = hi128.max(prod);
                }
            }
            if lo128 < nat.lo || hi128 > nat.hi {
                return Err(DangerSignal::FaultOverflow { node: node.id });
            }
        }
        Op::Neg(a) | Op::Abs(a) => {
            if node.ty.is_signed() && state.domain(*a).contains(nat.lo) {
                return Err(DangerSignal::FaultOverflow { node: node.id });
            }
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn clobber_host_effect_memory(func: &Function, state: &mut ReducedState) {
    for decl in &func.bufs {
        if decl.access == BufAccess::MutNoAlias
            && !decl.pre_init
            && let Some(alloc) = state.memory.allocs.get_mut(&decl.id)
        {
            alloc.all_init = false;
            alloc.init_mask = 0;
        }
    }
}
