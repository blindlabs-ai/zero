mod ops;

use std::collections::BTreeMap;

use crate::ir::{
    AllocState, CmpKind, DangerSignal, ElemTy, Function, Node, NodeId, ObligationKind, Op,
    ProofHint, ReducedState, RegionId, RegionInvariant, RvsdgModule, SafetyWitness, ValueDomain,
    eval_op_domain_with_nodes, wrap_domain_to_ty,
};

use ops::{
    SafetyCtx, check_buf_access, check_checked_overflow, check_div_rem, check_shift,
    clobber_host_effect_memory, ensure_subsumes, euclidean_rem_range, fail_tcb, is_dbm_int_var,
    is_tracked_in_dbm, is_valid_guard_node, strip_non_int_dbm, strip_region_locals,
};

/// Transfers `inputs` domains and pairwise DBM relations onto `targets` while keeping outer bounds.
fn map_inputs(
    func: &Function,
    parent: &ReducedState,
    inputs: &[NodeId],
    targets: &[NodeId],
) -> ReducedState {
    if parent.is_bottom() {
        return ReducedState::bottom();
    }
    let mut out = parent.clone();
    strip_non_int_dbm(func, &mut out);
    let count = inputs.len().min(targets.len());
    for i in 0..count {
        if targets[i] != inputs[i] {
            out.dbm.forget(targets[i]);
            out.values.remove(&targets[i]);
        }
    }
    for i in 0..count {
        let dom = parent.domain(inputs[i]);
        out.values.insert(targets[i], dom);
        let is_int = is_dbm_int_var(func, targets[i]);
        if is_int
            && targets[i] != inputs[i]
            && (is_dbm_int_var(func, inputs[i]) || is_tracked_in_dbm(&parent.dbm, inputs[i]))
        {
            if !out.dbm.assign_offset(targets[i], inputs[i], 0) {
                out.reachable = false;
                return out;
            }
        }
        if is_int {
            out.reduce_node(targets[i]);
        }
        if out.is_bottom() {
            return out;
        }
    }
    for i in 0..count {
        if !is_dbm_int_var(func, targets[i]) {
            continue;
        }
        for j in 0..count {
            if i != j && is_dbm_int_var(func, targets[j]) {
                if let Some(c) = parent.dbm.diff_bound(inputs[i], inputs[j]) {
                    if !out.dbm.add_constraint(targets[i], targets[j], c) {
                        out.reachable = false;
                        return out;
                    }
                }
            }
        }
    }
    if !out.dbm.close() {
        out.reachable = false;
        return out;
    }
    let tracked = out.dbm.tracked_vars().to_vec();
    for v in tracked {
        out.reduce_node(v);
        if out.is_bottom() {
            return out;
        }
    }
    out
}

/// Maps `sources` domains and DBM bounds onto `targets`, keeping existing bindings in `base`.
fn project_onto_opt(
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
    for i in 0..count {
        if let Some(tgt) = targets[i] {
            out.dbm.forget(tgt);
            out.values.remove(&tgt);
        }
    }
    for i in 0..count {
        let Some(tgt) = targets[i] else {
            continue;
        };
        let dom = src_state.domain(sources[i]);
        out.values.insert(tgt, dom);
        let src_tracked = is_tracked_in_dbm(&src_state.dbm, sources[i]);
        if tgt != sources[i] && src_tracked && is_tracked_in_dbm(&out.dbm, sources[i]) {
            if !out.dbm.assign_offset(tgt, sources[i], 0) {
                out.reachable = false;
                return out;
            }
        }
        if src_tracked {
            out.reduce_node(tgt);
        }
        if out.is_bottom() {
            return out;
        }
    }
    for i in 0..count {
        let Some(tgt_i) = targets[i] else {
            continue;
        };
        for j in 0..count {
            let Some(tgt_j) = targets[j] else {
                continue;
            };
            if i != j {
                if let Some(c) = src_state.dbm.diff_bound(sources[i], sources[j]) {
                    if !out.dbm.add_constraint(tgt_i, tgt_j, c) {
                        out.reachable = false;
                        return out;
                    }
                }
            }
        }
        // Preserve difference bounds against invariant outer nodes (e.g. SliceLen).
        for &ext in &src_state.dbm.tracked_vars() {
            if targets.contains(&Some(ext)) || !is_tracked_in_dbm(&out.dbm, ext) {
                continue;
            }
            if let Some(c) = src_state.dbm.diff_bound(sources[i], ext) {
                if !out.dbm.add_constraint(tgt_i, ext, c) {
                    out.reachable = false;
                    return out;
                }
            }
            if let Some(c) = src_state.dbm.diff_bound(ext, sources[i]) {
                if !out.dbm.add_constraint(ext, tgt_i, c) {
                    out.reachable = false;
                    return out;
                }
            }
        }
    }
    if !out.dbm.close() {
        out.reachable = false;
        return out;
    }
    let tracked = out.dbm.tracked_vars().to_vec();
    for v in tracked {
        out.reduce_node(v);
        if out.is_bottom() {
            return out;
        }
    }
    out
}

fn eval_region_body_from(
    func: &Function,
    ctx: &SafetyCtx,
    region_id: RegionId,
    start: &ReducedState,
    invariants: &BTreeMap<RegionId, RegionInvariant>,
    obligations_checked: &mut usize,
) -> Result<ReducedState, DangerSignal> {
    let mut cur = start.clone();
    let region = &func.regions[region_id];
    for (&op_id, &guard_id) in &region.proof_guards {
        if !is_valid_guard_node(func, guard_id)
            || !ctx.guard_dominates(func, region_id, guard_id, op_id)
        {
            return Err(DangerSignal::HoistedPastGuard {
                node: op_id,
                guard: guard_id,
                region: region_id,
            });
        }
        *obligations_checked += 1;
    }
    for &nid in &region.nodes {
        transfer_node(
            func,
            ctx,
            &func.nodes[nid],
            &mut cur,
            invariants,
            obligations_checked,
        )?;
    }
    Ok(cur)
}

/// Linearly propagates the verified invariant for `region_id` across its body nodes
/// so `check_rewrites` can query `SideCondition`s on intermediate SSA nodes.
pub(crate) fn eval_region_state(
    func: &Function,
    region_id: RegionId,
    invariants: &BTreeMap<RegionId, RegionInvariant>,
) -> Result<ReducedState, DangerSignal> {
    let reg_inv = invariants.get(&region_id).ok_or_else(|| {
        fail_tcb(
            region_id,
            format!("missing RegionInvariant for region {region_id}"),
        )
    })?;
    let start = reg_inv
        .loop_invariant
        .as_ref()
        .unwrap_or(&reg_inv.entry_state);
    let ctx = SafetyCtx::build(func);
    let mut ignored = 0usize;
    eval_region_body_from(func, &ctx, region_id, start, invariants, &mut ignored)
}

fn transfer_node(
    func: &Function,
    ctx: &SafetyCtx,
    node: &Node,
    state: &mut ReducedState,
    invariants: &BTreeMap<RegionId, RegionInvariant>,
    obligations_checked: &mut usize,
) -> Result<(), DangerSignal> {
    if state.is_bottom() {
        return Ok(());
    }
    match &node.op {
        Op::Gamma {
            pred,
            inputs,
            branches,
            ..
        } => {
            let mut joined_out = ReducedState::bottom();
            let proj_targets = ctx.proj_targets_for(node.id);
            for (b_idx, &br_id) in branches.iter().enumerate() {
                let br_reg = &func.regions[br_id];
                let mut refined_parent = state.clone();
                if branches.len() == 2 {
                    func.refine_pred_state(&mut refined_parent, *pred, b_idx == 1);
                    strip_non_int_dbm(func, &mut refined_parent);
                } else if b_idx + 1 < branches.len() {
                    let b_val = b_idx as i128;
                    refined_parent
                        .values
                        .insert(*pred, ValueDomain::exact(b_val));
                    if is_dbm_int_var(func, *pred) {
                        refined_parent.meet_domain(*pred, ValueDomain::exact(b_val));
                    }
                }
                if refined_parent.is_bottom() {
                    continue;
                }
                let br_in = map_inputs(func, &refined_parent, inputs, &br_reg.arguments);
                if br_in.is_bottom() {
                    continue;
                }
                let reg_inv = invariants.get(&br_id).ok_or_else(|| {
                    fail_tcb(br_id, format!("missing RegionInvariant for region {br_id}"))
                })?;
                ensure_subsumes(&br_in, &reg_inv.entry_state, br_id, "Gamma branch entry")?;
                let br_cur = eval_region_body_from(
                    func,
                    ctx,
                    br_id,
                    &reg_inv.entry_state,
                    invariants,
                    obligations_checked,
                )?;
                let with_projs = project_onto_opt(&br_cur, &br_reg.results, proj_targets, &br_cur);
                ensure_subsumes(&with_projs, &reg_inv.exit_state, br_id, "Gamma branch exit")?;
                if !reg_inv.exit_state.is_bottom() {
                    let mapped =
                        project_onto_opt(&reg_inv.exit_state, &br_reg.results, proj_targets, state);
                    joined_out = if joined_out.is_bottom() {
                        mapped
                    } else {
                        joined_out.join(&mapped)
                    };
                }
            }
            *state = joined_out;
            return Ok(());
        }
        Op::Theta { inputs, body, .. } => {
            let body_reg = &func.regions[*body];
            let body_inv = invariants.get(body).ok_or_else(|| {
                fail_tcb(
                    node.id,
                    format!("missing RegionInvariant for Theta body {body}"),
                )
            })?;
            let loop_inv = body_inv
                .loop_invariant
                .as_ref()
                .unwrap_or(&body_inv.entry_state);
            let init_state = map_inputs(func, state, inputs, &body_reg.arguments);
            ensure_subsumes(&init_state, loop_inv, node.id, "Theta initiation")?;
            if body_inv.loop_invariant.is_some() {
                ensure_subsumes(
                    loop_inv,
                    &body_inv.entry_state,
                    node.id,
                    "Theta loop invariant vs entry_state",
                )?;
            }
            let step_state =
                eval_region_body_from(func, ctx, *body, loop_inv, invariants, obligations_checked)?;
            ensure_subsumes(
                &step_state,
                &body_inv.exit_state,
                node.id,
                "Theta body exit",
            )?;

            let pred =
                body_reg.results.first().copied().ok_or_else(|| {
                    fail_tcb(node.id, "Theta body missing continuation predicate")
                })?;
            let back_results = &body_reg.results[1..];
            let mut cont_state = step_state.clone();
            func.refine_pred_state(&mut cont_state, pred, true);
            strip_non_int_dbm(func, &mut cont_state);
            if !cont_state.is_bottom() {
                let back_targets: Vec<Option<NodeId>> =
                    body_reg.arguments.iter().copied().map(Some).collect();
                let back_base = strip_region_locals(&cont_state, &body_reg.nodes);
                let back_mapped =
                    project_onto_opt(&cont_state, back_results, &back_targets, &back_base);
                ensure_subsumes(&back_mapped, loop_inv, node.id, "Theta preservation")?;
            }
            let mut exit_state = step_state;
            func.refine_pred_state(&mut exit_state, pred, false);
            strip_non_int_dbm(func, &mut exit_state);
            if exit_state.is_bottom() {
                *state = ReducedState::bottom();
            } else {
                let proj_targets = ctx.proj_targets_for(node.id);
                *state = project_onto_opt(&exit_state, back_results, proj_targets, state);
            }
            return Ok(());
        }
        Op::Project { .. } | Op::RegionArg { .. } => return Ok(()),
        Op::HostEffect { .. } => {
            clobber_host_effect_memory(func, state);
        }
        Op::Div(a, b) | Op::Rem(a, b) => {
            check_div_rem(state, node, *a, *b)?;
            *obligations_checked += 1;
        }
        Op::Shl(_, b) | Op::Shr(_, b) | Op::Ushr(_, b) => {
            check_shift(state, node, *b)?;
            *obligations_checked += 1;
        }
        Op::Load { buf, idx, .. } => {
            check_buf_access(func, ctx, state, node.id, *buf, *idx, false)?;
            *obligations_checked += 1;
        }
        Op::Store { buf, idx, .. } | Op::Init { buf, idx, .. } => {
            check_buf_access(func, ctx, state, node.id, *buf, *idx, true)?;
            let d_idx = state.domain(*idx);
            if let Some(c) = d_idx.is_const()
                && c >= 0
                && let Some(alloc) = state.memory.allocs.get_mut(buf)
            {
                alloc.mark_init(c as usize);
            }
            *obligations_checked += 1;
        }
        Op::Alloc { buf, len, .. } => {
            let len_val = state.domain(*len).hi.max(0) as usize;
            state.memory.alloc(*buf, len_val);
        }
        Op::Free { buf, .. } => {
            if let Err(gen_id) = state.memory.free(*buf) {
                return Err(DangerSignal::FaultDoubleFree {
                    node: node.id,
                    buf: *buf,
                    generation: gen_id,
                });
            }
            *obligations_checked += 1;
        }
        Op::CheckGen {
            buf, expected_gen, ..
        } => {
            let ok = state
                .memory
                .allocs
                .get(buf)
                .map(|a| a.alive && a.generation == *expected_gen)
                .unwrap_or(false);
            if !ok {
                return Err(DangerSignal::FaultUaf {
                    node: node.id,
                    buf: *buf,
                    generation: *expected_gen,
                });
            }
            *obligations_checked += 1;
        }
        Op::BoundsCheck { idx, len } => {
            let di = state.domain(*idx);
            let dl = state.domain(*len);
            let dbm_ok = di.lo >= 0 && state.dbm.discharge_oob(*idx, 1, *len);
            let iv_ok = di.lo >= 0 && di.hi < dl.lo;
            if !dbm_ok && !iv_ok {
                return Err(DangerSignal::FaultOob {
                    node: node.id,
                    buf: 0,
                    idx_lo: di.lo,
                    idx_hi: di.hi,
                    limit: dl.hi,
                });
            }
            *obligations_checked += 1;
        }
        Op::SafetyAssert { cond, kind, .. } => {
            let dc = state.domain(*cond);
            if dc.contains(0) && func.eval_rel_bool(state, *cond) != Some(true) {
                return Err(match kind {
                    ObligationKind::DivZero => DangerSignal::FaultDiv0 { node: node.id },
                    ObligationKind::ShiftBounds { width } => DangerSignal::FaultShift {
                        node: node.id,
                        shift_lo: dc.lo,
                        shift_hi: dc.hi,
                        width: *width,
                    },
                    ObligationKind::BufferBounds { buf, .. } => DangerSignal::FaultOob {
                        node: node.id,
                        buf: *buf,
                        idx_lo: dc.lo,
                        idx_hi: dc.hi,
                        limit: 0,
                    },
                    ObligationKind::IntegerOverflow { .. } => {
                        DangerSignal::FaultOverflow { node: node.id }
                    }
                    _ => fail_tcb(node.id, format!("safety assert failed for {kind:?}")),
                });
            }
            func.refine_pred_state(state, *cond, true);
            strip_non_int_dbm(func, state);
            if !state.dbm.close() {
                state.reachable = false;
            }
            *obligations_checked += 1;
        }
        _ => {}
    }

    check_checked_overflow(func, ctx, state, node)?;
    let mut out_dom = if matches!(node.op, Op::HostEffect { .. }) {
        // Opaque HostEffect scalar outputs stay strictly at natural_domain().
        node.ty.natural_domain()
    } else {
        eval_op_domain_with_nodes(&node.op, node.ty, state, &func.bufs, Some(&func.nodes))
    };
    if let Some(rem_dom) = euclidean_rem_range(func, state, node) {
        out_dom = out_dom.meet(rem_dom);
    }
    if let Op::Select { cond, t_val, f_val } = node.op {
        if let Some(truth) = func.eval_rel_bool(state, cond) {
            let chosen = if truth { t_val } else { f_val };
            if is_dbm_int_var(func, node.id) && is_tracked_in_dbm(&state.dbm, chosen) {
                let _ = state.dbm.assign_offset(node.id, chosen, 0);
            }
            out_dom = wrap_domain_to_ty(state.domain(chosen), node.ty);
        } else {
            let t_dom = state.domain(t_val);
            let f_dom = state.domain(f_val);
            if t_dom.is_const().is_some() && f_dom.is_const().is_some() {
                out_dom = wrap_domain_to_ty(t_dom.join(f_dom), node.ty);
            } else {
                let mut t_state = state.clone();
                func.refine_pred_state(&mut t_state, cond, true);
                let mut f_state = state.clone();
                func.refine_pred_state(&mut f_state, cond, false);
                let joined = match (t_state.is_bottom(), f_state.is_bottom()) {
                    (false, false) => t_state.domain(t_val).join(f_state.domain(f_val)),
                    (false, true) => t_state.domain(t_val),
                    (true, false) => f_state.domain(f_val),
                    (true, true) => ValueDomain::empty(),
                };
                out_dom = wrap_domain_to_ty(joined, node.ty);
                if is_dbm_int_var(func, node.id)
                    && let Some(&Op::Cmp(k, a, b)) = func.nodes.get(cond).map(|n| &n.op)
                {
                    let is_min =
                        (matches!(k, CmpKind::Lt | CmpKind::Le | CmpKind::Ult | CmpKind::Ule)
                            && t_val == a
                            && f_val == b)
                            || (matches!(
                                k,
                                CmpKind::Gt | CmpKind::Ge | CmpKind::Ugt | CmpKind::Uge
                            ) && t_val == b
                                && f_val == a);
                    let is_max =
                        (matches!(k, CmpKind::Gt | CmpKind::Ge | CmpKind::Ugt | CmpKind::Uge)
                            && t_val == a
                            && f_val == b)
                            || (matches!(
                                k,
                                CmpKind::Lt | CmpKind::Le | CmpKind::Ult | CmpKind::Ule
                            ) && t_val == b
                                && f_val == a);
                    if is_min {
                        let _ = state.dbm.add_constraint(node.id, a, 0);
                        let _ = state.dbm.add_constraint(node.id, b, 0);
                    } else if is_max {
                        let _ = state.dbm.add_constraint(a, node.id, 0);
                        let _ = state.dbm.add_constraint(b, node.id, 0);
                    }
                }
            }
        }
    }
    if let Some(hint) = node.domain_hint
        && !matches!(node.op, Op::HostEffect { .. })
    {
        out_dom = out_dom.meet(hint);
    }
    state.values.insert(node.id, out_dom);

    let nat = node.ty.natural_domain();
    match &node.op {
        Op::SliceLen(buf) => {
            let _ = state.dbm.track(node.id);
            if let Some(len) = func.bufs.get(usize::from(*buf)).and_then(|b| b.known_len()) {
                let lv = len as i128;
                let _ = state.dbm.add_lower(node.id, lv);
                let _ = state.dbm.add_upper(node.id, lv);
            } else if let Some(existing) = ctx.slice_len_node(*buf).filter(|&id| id != node.id) {
                if is_tracked_in_dbm(&state.dbm, existing) {
                    let _ = state.dbm.assign_offset(node.id, existing, 0);
                } else {
                    let _ = state.dbm.add_lower(node.id, 0);
                    let _ = state.dbm.add_upper(node.id, i128::from(i64::MAX));
                }
            } else {
                let _ = state.dbm.add_lower(node.id, 0);
                let _ = state.dbm.add_upper(node.id, i128::from(i64::MAX));
            }
        }
        Op::Add(a, b) if is_dbm_int_var(func, node.id) => {
            let (da, db) = (state.domain(*a), state.domain(*b));
            if let Some(c) = db.is_const()
                && let (Some(lo128), Some(hi128)) = (da.lo.checked_add(c), da.hi.checked_add(c))
                && lo128 >= nat.lo
                && hi128 <= nat.hi
            {
                let _ = state.dbm.assign_offset(node.id, *a, c);
            } else if let Some(c) = da.is_const()
                && let (Some(lo128), Some(hi128)) = (db.lo.checked_add(c), db.hi.checked_add(c))
                && lo128 >= nat.lo
                && hi128 <= nat.hi
            {
                let _ = state.dbm.assign_offset(node.id, *b, c);
            }
        }
        Op::Sub(a, b) if is_dbm_int_var(func, node.id) => {
            let da = state.domain(*a);
            if let Some(c) = state.domain(*b).is_const()
                && let (Some(lo128), Some(hi128), Some(neg_c)) =
                    (da.lo.checked_sub(c), da.hi.checked_sub(c), c.checked_neg())
                && lo128 >= nat.lo
                && hi128 <= nat.hi
            {
                let _ = state.dbm.assign_offset(node.id, *a, neg_c);
            }
        }
        Op::Cast { val, to, .. } if is_dbm_int_var(func, node.id) => {
            let dv = state.domain(*val);
            if dv.is_subset_of(to.natural_domain()) && is_tracked_in_dbm(&state.dbm, *val) {
                let _ = state.dbm.assign_offset(node.id, *val, 0);
            }
        }
        Op::Min(a, b) if is_dbm_int_var(func, node.id) => {
            let _ = state.dbm.add_constraint(node.id, *a, 0);
            let _ = state.dbm.add_constraint(node.id, *b, 0);
        }
        Op::Max(a, b) if is_dbm_int_var(func, node.id) => {
            let _ = state.dbm.add_constraint(*a, node.id, 0);
            let _ = state.dbm.add_constraint(*b, node.id, 0);
        }
        Op::BoundsCheck { idx, len } => {
            let _ = state.dbm.add_lower(*idx, 0);
            let _ = state.dbm.add_constraint(*idx, *len, -1);
            let _ = state.dbm.assign_offset(node.id, *idx, 0);
            if state.dbm.close() {
                state.reduce_node(*idx);
                state.reduce_node(*len);
            } else {
                state.reachable = false;
            }
        }
        _ => {}
    }
    if is_dbm_int_var(func, node.id) && is_tracked_in_dbm(&state.dbm, node.id) {
        state.reduce_node(node.id);
    }
    Ok(())
}

fn verify_region(
    func: &Function,
    ctx: &SafetyCtx,
    region_id: RegionId,
    incoming: &ReducedState,
    invariants: &BTreeMap<RegionId, RegionInvariant>,
    obligations_checked: &mut usize,
) -> Result<ReducedState, DangerSignal> {
    let reg_inv = invariants.get(&region_id).ok_or_else(|| {
        fail_tcb(
            region_id,
            format!("missing RegionInvariant for region {region_id}"),
        )
    })?;
    ensure_subsumes(
        incoming,
        &reg_inv.entry_state,
        region_id,
        &format!("region {region_id} entry invariant"),
    )?;
    let cur = eval_region_body_from(
        func,
        ctx,
        region_id,
        &reg_inv.entry_state,
        invariants,
        obligations_checked,
    )?;
    ensure_subsumes(
        &cur,
        &reg_inv.exit_state,
        region_id,
        &format!("region {region_id} exit invariant"),
    )?;
    Ok(reg_inv.exit_state.clone())
}

/// Polynomial-time inductive safety witness verifier over `RvsdgModule` + `SafetyWitness`.
pub fn check_safety(module: &RvsdgModule, witness: &SafetyWitness) -> Result<usize, DangerSignal> {
    module.validate()?;
    let func = module
        .functions
        .iter()
        .find(|f| f.name == witness.function_name)
        .ok_or_else(|| {
            fail_tcb(
                0,
                format!(
                    "SafetyWitness function '{}' not found",
                    witness.function_name
                ),
            )
        })?;

    for reg in &func.regions {
        if !witness.regions.contains_key(&reg.id) {
            return Err(fail_tcb(
                reg.id,
                format!("missing RegionInvariant for region {}", reg.id),
            ));
        }
    }

    let mut entry = ReducedState::top();
    let root = &func.regions[func.root_region];
    for (idx, param) in func.params.iter().enumerate() {
        let Some(&arg_id) = root.arguments.get(idx) else {
            return Err(fail_tcb(idx, "missing root region argument"));
        };
        let dom = param.domain.meet(param.ty.natural_domain());
        if param.ty.is_int() && param.ty != ElemTy::Bool {
            entry.meet_domain(arg_id, dom);
        } else {
            entry.values.insert(arg_id, dom);
        }
    }
    let ctx = SafetyCtx::build(func);
    for decl in &func.bufs {
        let len = decl.known_len().unwrap_or(0);
        entry
            .memory
            .allocs
            .insert(decl.id, AllocState::initial(len, decl.pre_init));
        entry.memory.alias_groups.insert(decl.id, decl.alias_group);
        if let Some(len_node) = ctx.slice_len_node(decl.id) {
            let len_dom = if let Some(known) = decl.known_len() {
                ValueDomain::exact(known as i128)
            } else {
                ValueDomain::range(0, i128::from(i64::MAX))
            };
            entry.meet_domain(len_node, len_dom);
        }
    }

    let mut obligations_checked = 0usize;
    let _exit = verify_region(
        func,
        &ctx,
        func.root_region,
        &entry,
        &witness.regions,
        &mut obligations_checked,
    )?;

    for ob in &witness.obligations {
        let Some(inv) = witness.regions.get(&ob.region) else {
            return Err(fail_tcb(
                ob.node,
                format!("obligation region {} missing", ob.region),
            ));
        };
        if ob.node >= func.nodes.len() {
            return Err(fail_tcb(ob.node, "obligation node out of range"));
        }
        match &ob.proof_hint {
            ProofHint::DbmDiff { lhs, rhs, max_diff } => {
                let st = inv.loop_invariant.as_ref().unwrap_or(&inv.entry_state);
                match st.dbm.diff_bound(*lhs, *rhs) {
                    Some(c) if c <= *max_diff => {}
                    other => {
                        return Err(fail_tcb(
                            ob.node,
                            format!(
                                "DbmDiff hint failed: ({lhs} - {rhs}) = {other:?} > {max_diff}"
                            ),
                        ));
                    }
                }
            }
            ProofHint::ShadowEpochInit { buf } => {
                let ok = inv
                    .entry_state
                    .memory
                    .allocs
                    .get(buf)
                    .map(|a| a.alive && (a.all_init || a.init_mask != 0))
                    .unwrap_or(false);
                if !ok {
                    return Err(DangerSignal::FaultUninit {
                        node: ob.node,
                        buf: *buf,
                        idx_lo: 0,
                        idx_hi: 0,
                    });
                }
            }
            ProofHint::UnreachableRegion => {
                if !inv.entry_state.is_bottom() {
                    return Err(fail_tcb(
                        ob.node,
                        "UnreachableRegion hint claimed on reachable region",
                    ));
                }
            }
            ProofHint::IntervalBounds => {}
        }
        obligations_checked += 1;
    }

    Ok(obligations_checked)
}
