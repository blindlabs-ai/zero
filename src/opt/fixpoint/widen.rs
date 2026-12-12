//! Control-flow (`Op::Theta`) fixpoint evaluation and threshold widening.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use crate::ir::{
    DangerSignal, ElemTy, Function, NodeId, Op, ReducedState, RegionId, RegionInvariant, TOP_HI,
    TOP_LO, ValueDomain,
};

use super::audit_fast::{
    is_visible_in_region, prune_dbm_to_keep, prune_state_to_keep, prune_state_to_keep_fast,
    prune_state_to_keep_relevant,
};
use super::widen_state::{
    collect_theta_cmp_pairs, collect_visible_nodes, compact_state, compact_state_raw,
    compact_state_set, header_keep_set, preserve_theta_cmp_diffs, project_onto_parent,
    rebuild_dbm_subset, transport_back_edge,
};
pub(crate) use super::widen_state::{
    is_dbm_int_var, is_tracked_in_dbm, is_valid_guard_node, reduce_pack_vars, reduce_state_ints,
    strip_non_int_dbm,
};
use super::{FixpointCtx, ThetaEvalReq};

const MAX_WIDEN_STEPS: usize = 32;
const MAX_NARROW_STEPS: usize = 4;
const NESTED_THETA_STEP_BUDGET: u32 = 256;

fn has_depth3_theta(func: &Function, root: RegionId) -> bool {
    let mut stack = vec![root];
    while let Some(rid) = stack.pop() {
        for &nid in &func.regions[rid].nodes {
            match &func.nodes[nid].op {
                Op::Theta { body, .. }
                    if crate::opt::unroll::contains_nested_theta(func, *body, 0) =>
                {
                    return true;
                }
                Op::Gamma { branches, .. } => stack.extend_from_slice(branches),
                _ => {}
            }
        }
    }
    false
}

impl<'a> FixpointCtx<'a> {
    pub(super) fn bind_region_inputs(
        &mut self,
        st: &mut ReducedState,
        args: &[NodeId],
        inputs: &[NodeId],
        track_consts: bool,
    ) {
        for (i, &arg_id) in args.iter().enumerate() {
            if self
                .liveness
                .as_ref()
                .is_some_and(|lv| !lv.live_args.contains(arg_id))
            {
                continue;
            }
            let in_id = inputs[i];
            st.values.insert(arg_id, st.domain(in_id));
            self.propagate_buf_len_alias(arg_id, in_id);
            if !is_dbm_int_var(self.func, arg_id)
                || self
                    .liveness
                    .as_ref()
                    .is_some_and(|lv| !lv.dbm_relevant.contains(arg_id))
            {
                continue;
            }
            if track_consts && matches!(self.func.nodes[in_id].op, Op::ConstInt(_)) {
                let _ = st.dbm.track(arg_id);
            } else if (is_dbm_int_var(self.func, in_id) || is_tracked_in_dbm(&st.dbm, in_id))
                && self
                    .liveness
                    .as_ref()
                    .is_none_or(|lv| lv.dbm_relevant.contains(in_id))
            {
                let _ = st.dbm.assign_offset(arg_id, in_id, 0);
                st.reduce_node(arg_id);
                st.reduce_node(in_id);
            }
        }
    }

    pub(super) fn eval_theta(
        &mut self,
        req: ThetaEvalReq<'_>,
        state: &ReducedState,
    ) -> Result<ReducedState, DangerSignal> {
        let is_nested = self.theta_depth > 0;
        self.theta_depth += 1;
        let res = self.eval_theta_inner(req, state, is_nested);
        self.theta_depth -= 1;
        res
    }

    fn bump_nested_theta_step(
        &mut self,
        is_nested: bool,
        node: NodeId,
    ) -> Result<(), DangerSignal> {
        if is_nested && self.liveness.is_some() {
            self.nested_theta_steps += 1;
            if self.nested_theta_steps > NESTED_THETA_STEP_BUDGET {
                return Err(DangerSignal::TcbRefinementFailure {
                    node,
                    detail: format!(
                        "nested Theta abstract step budget ({NESTED_THETA_STEP_BUDGET}) exceeded"
                    ),
                });
            }
        }
        Ok(())
    }

    fn compact_theta_state(
        &self,
        body: RegionId,
        mut st: ReducedState,
        keep: &[NodeId],
    ) -> ReducedState {
        if let Some(lv) = self.liveness.as_ref() {
            prune_state_to_keep_fast(self.func, body, &mut st, keep, lv);
            reduce_state_ints(self.func, &mut st);
            st
        } else {
            compact_state_set(self.func, &st, keep)
        }
    }

    fn eval_theta_inner(
        &mut self,
        ThetaEvalReq(parent_reg, theta_node, inputs, body, output_tys, check_obs): ThetaEvalReq<'_>,
        state: &ReducedState,
        is_nested: bool,
    ) -> Result<ReducedState, DangerSignal> {
        let body_args = &self.func.regions[body].arguments;
        let body_res = &self.func.regions[body].results;
        let (cont_pred, next_states) = (body_res[0], &body_res[1..]);
        let mut h0 = state.clone();
        self.bind_region_inputs(&mut h0, body_args, inputs, true);
        let (outer_scope, header_keep, slow_header_scope) = if let Some(lv) = self.liveness.as_ref()
        {
            let base_outer =
                if let Some(cached) = self.theta_outer_scope.get(body).and_then(|c| c.as_ref()) {
                    Rc::clone(cached)
                } else {
                    let mut o: Vec<NodeId> = lv
                        .slice_lens
                        .iter()
                        .copied()
                        .filter(|&s| is_visible_in_region(self.func, s, body))
                        .collect();
                    o.extend(
                        lv.region_used[body]
                            .iter()
                            .copied()
                            .filter(|&u| self.func.nodes[u].region != body),
                    );
                    if let Some(after) = lv.live_after(theta_node) {
                        o.extend(after.iter().copied().filter(|&u| {
                            self.func.nodes[u].region != body
                                && is_visible_in_region(self.func, u, body)
                        }));
                    }
                    o.sort_unstable();
                    o.dedup();
                    let built = Rc::new(o);
                    if let Some(slot) = self.theta_outer_scope.get_mut(body) {
                        *slot = Some(Rc::clone(&built));
                    }
                    built
                };
            let mut outer = (*base_outer).clone();
            let prev_len = outer.len();
            outer.extend(state.values.keys().copied().filter(|&id| {
                matches!(self.func.nodes[id].op, Op::ConstInt(_))
                    && is_visible_in_region(self.func, id, body)
            }));
            if outer.len() > prev_len {
                outer.sort_unstable();
                outer.dedup();
            }
            let keep =
                if let Some(cached) = self.theta_header_keep.get(body).and_then(|c| c.as_ref()) {
                    Rc::clone(cached)
                } else {
                    let extra = lv.region_used[body]
                        .iter()
                        .filter(|&&u| self.func.nodes[u].region != body);
                    let built = Rc::new(lv.theta_boundary_keep(self.func, body, theta_node, extra));
                    if let Some(slot) = self.theta_header_keep.get_mut(body) {
                        *slot = Some(Rc::clone(&built));
                    }
                    built
                };
            (outer, keep, Vec::new())
        } else {
            let outer = collect_visible_nodes(self.func, parent_reg, &[]);
            let mut hdr = outer.clone();
            hdr.extend_from_slice(body_args);
            let keep = Rc::new(header_keep_set(&hdr));
            (outer, keep, hdr)
        };
        h0 = self.compact_theta_state(body, h0, &header_keep);
        let cmp_pairs =
            if let Some(cached) = self.theta_cmp_pairs.get(body).and_then(|c| c.as_ref()) {
                Rc::clone(cached)
            } else {
                let built = Rc::new(collect_theta_cmp_pairs(
                    self.func,
                    cont_pred,
                    &outer_scope,
                    body_args,
                    next_states,
                ));
                if let Some(slot) = self.theta_cmp_pairs.get_mut(body) {
                    *slot = Some(Rc::clone(&built));
                }
                built
            };
        let fast = self.liveness.is_some();
        let mut pre_h0_exit: Option<ReducedState> = None;
        if check_obs && fast && !is_nested && !h0.is_bottom() {
            let (wr, prev_rec, prev_wit) = (
                self.written_nodes.clone(),
                std::mem::replace(&mut self.record_doms, false),
                std::mem::replace(&mut self.record_witness, false),
            );
            let mut pre = h0.clone();
            let eval_res = self.eval_region(body, &mut pre, true);
            (self.written_nodes, self.record_doms, self.record_witness) = (wr, prev_rec, prev_wit);
            eval_res?;
            pre_h0_exit = Some(pre);
        }
        let theta_ts =
            if let Some(cached) = self.theta_thresholds.get(body).and_then(|c| c.as_ref()) {
                Rc::clone(cached)
            } else {
                let built = Rc::new(collect_theta_thresholds(self.func, body));
                if let Some(slot) = self.theta_thresholds.get_mut(body) {
                    *slot = Some(Rc::clone(&built));
                }
                built
            };
        let use_t = theta_ts.len() > 1;
        let t_len = if use_t {
            theta_ts.len()
        } else {
            self.widen_thresholds.len()
        };
        let has_nested = if !is_nested && fast {
            if let Some(cached) = self.theta_depth3.get(body).copied().flatten() {
                cached
            } else {
                let d3 = has_depth3_theta(self.func, body);
                if let Some(slot) = self.theta_depth3.get_mut(body) {
                    *slot = Some(d3);
                }
                d3
            }
        } else {
            false
        };
        let has_depth2 = !is_nested
            && fast
            && !has_nested
            && self.func.regions.len() >= 16
            && crate::opt::unroll::contains_nested_theta(self.func, body, 0);
        let stratified = fast && (is_nested || has_nested || has_depth2);
        let (t_lim, narrow_steps) = if is_nested && fast {
            if self.theta_depth >= 3 || self.func.regions.len() >= 16 {
                (1, usize::from(check_obs))
            } else {
                (2, 1)
            }
        } else if has_depth2 {
            (1, 1)
        } else if has_nested {
            (3, 1)
        } else {
            (t_len.max(6).min(12), MAX_NARROW_STEPS)
        };
        let mut h = h0.clone();
        let mut cached_h_back: Option<ReducedState> = None;
        let mut step_none = false;
        for iter in 0..MAX_WIDEN_STEPS {
            self.bump_nested_theta_step(is_nested, theta_node)?;
            let Some(h_back) = (if iter == 0
                && let Some(pre) = pre_h0_exit.take()
            {
                self.back_edge_from_exit(cont_pred, pre, &outer_scope, body_args, next_states)
            } else {
                self.theta_step_back(body, cont_pred, &h, &outer_scope, body_args, next_states)?
            }) else {
                step_none = true;
                break;
            };
            let mut h_cand = h.join(&h_back);
            preserve_theta_cmp_diffs(&h, &h_back, &cmp_pairs, &mut h_cand);
            let h_next = if iter == 0 {
                h_cand
            } else if iter < t_lim {
                let stride = if t_len > t_lim && ((stratified && iter >= 2) || iter >= 4) {
                    if iter + 1 == t_lim {
                        t_len
                    } else {
                        1usize << iter.saturating_sub(if stratified { 1 } else { 3 }).min(8)
                    }
                } else {
                    1
                };
                let src: &[i128] = if use_t {
                    &theta_ts
                } else {
                    &self.widen_thresholds
                };
                widen_with_thresholds(self.func, &h, &h_cand, src, stride)
            } else {
                widen_with_thresholds(self.func, &h, &h_cand, &[], 1)
            };
            let h_next = self.compact_theta_state(body, h_next, &header_keep);
            if h_next == h || (h_next.subsumes(&h) && h.subsumes(&h_next)) {
                if stratified {
                    cached_h_back = Some(h_back);
                }
                break;
            }
            h = h_next;
        }
        let h_widened = h.clone();
        if !(stratified && step_none) {
            for n_iter in 0..narrow_steps {
                self.bump_nested_theta_step(is_nested, theta_node)?;
                let Some(h_back) = (if n_iter == 0
                    && let Some(hb) = cached_h_back.take()
                {
                    Some(hb)
                } else {
                    self.theta_step_back(body, cont_pred, &h, &outer_scope, body_args, next_states)?
                }) else {
                    break;
                };
                let h_cand = h0.join(&h_back);
                let h_next = if h_cand.subsumes(&h) {
                    self.compact_theta_state(body, h_cand, &header_keep)
                } else {
                    self.compact_theta_state(body, h.narrow(&h_cand), &header_keep)
                };
                if h_next == h || (h_next.subsumes(&h) && h.subsumes(&h_next)) {
                    break;
                }
                h = h_next;
            }
        }
        let mut fix_iter = 0usize;
        let (body_inv, mut body_exit) = loop {
            let cand_inv = h.clone();
            let snap = (check_obs || h != h_widened).then(|| {
                (
                    self.witness.obligations.len(),
                    (check_obs && self.record_witness)
                        .then(|| std::mem::take(&mut self.witness.regions)),
                    self.written_nodes.clone(),
                    (check_obs && self.record_doms).then(|| self.begin_dom_snap()),
                )
            });
            let mut final_st = cand_inv.clone();
            if let Err(e) = self.eval_region(body, &mut final_st, check_obs) {
                if let Some((_, regs, _, dom_mark)) = snap {
                    if let Some(regs) = regs {
                        self.witness.regions = regs;
                    }
                    if let Some(mark) = dom_mark {
                        self.rollback_dom_snap(mark);
                    }
                }
                return Err(e);
            }
            let cand_exit = final_st;
            let Some((obs_len, regs, wr, dom_mark)) = snap else {
                break (cand_inv, cand_exit);
            };
            let commit_regs =
                |w: &mut crate::ir::SafetyWitness,
                 saved: Option<BTreeMap<RegionId, RegionInvariant>>| {
                    if let Some(mut prev) = saved {
                        prev.extend(std::mem::take(&mut w.regions));
                        w.regions = prev;
                    }
                };
            let mut cont_st = cand_exit.clone();
            self.func.refine_pred_state(&mut cont_st, cont_pred, true);
            reduce_state_ints(self.func, &mut cont_st);
            if cont_st.is_bottom() || fix_iter >= 3 {
                commit_regs(&mut self.witness, regs);
                if dom_mark.is_some() {
                    self.commit_dom_snap();
                }
                break (cand_inv, cand_exit);
            }
            let back =
                transport_back_edge(self.func, &cont_st, &outer_scope, body_args, next_states);
            if back.subsumes(&cand_inv) {
                commit_regs(&mut self.witness, regs);
                if dom_mark.is_some() {
                    self.commit_dom_snap();
                }
                break (cand_inv, cand_exit);
            }
            self.witness.obligations.truncate(obs_len);
            if let Some(r) = regs {
                self.witness.regions = r;
            }
            self.written_nodes = wr;
            if let Some(mark) = dom_mark {
                self.rollback_dom_snap(mark);
            }
            h = if fix_iter == 0 && h != h_widened {
                h_widened.clone()
            } else {
                self.compact_theta_state(body, h.join(&back), &header_keep)
            };
            fix_iter += 1;
        };
        let (exit_inv, mut exit_refined) = if check_obs && self.record_witness {
            let ei = if let Some(lv) = self.liveness.as_ref() {
                let keep = lv.theta_boundary_keep(
                    self.func,
                    body,
                    theta_node,
                    &self.func.regions[body].results,
                );
                prune_state_to_keep(self.func, body, &mut body_exit, &keep);
                body_exit.dbm = prune_dbm_to_keep(&body_exit.dbm, &header_keep);
                body_exit
            } else {
                let mut s = slow_header_scope;
                s.extend_from_slice(&self.func.regions[body].nodes);
                let mut ei = compact_state_raw(&body_exit, &s);
                ei.dbm = rebuild_dbm_subset(&ei.dbm, &s);
                ei
            };
            let er = ei.clone();
            (Some(ei), er)
        } else {
            (None, body_exit)
        };
        self.func
            .refine_pred_state(&mut exit_refined, cont_pred, false);
        strip_non_int_dbm(self.func, &mut exit_refined);
        let proj_ids: Vec<Option<NodeId>> = (0..output_tys.len())
            .map(|i| self.proj_node(theta_node, i))
            .collect();
        let mut loop_exit = if exit_refined.is_bottom() {
            ReducedState::bottom()
        } else {
            project_onto_parent(self.func, &exit_refined, next_states, &proj_ids, state)
        };
        if let Some(ei) = exit_inv {
            self.witness.regions.insert(
                body,
                RegionInvariant {
                    region: body,
                    entry_state: body_inv.clone(),
                    exit_state: ei,
                    loop_invariant: Some(body_inv),
                },
            );
        }
        if let Some(lv) = self.liveness.as_ref()
            && let Some(after) = lv.live_after(theta_node)
        {
            let mut scoped = after.to_vec();
            scoped.extend(proj_ids.iter().flatten().copied());
            scoped.extend(
                lv.slice_lens
                    .iter()
                    .copied()
                    .filter(|&s| is_visible_in_region(self.func, s, parent_reg)),
            );
            scoped.sort_unstable();
            scoped.dedup();
            prune_state_to_keep_relevant(
                self.func,
                parent_reg,
                &mut loop_exit,
                &scoped,
                &lv.dbm_relevant,
            );
            return Ok(loop_exit);
        }
        let parent_scoped = collect_visible_nodes(self.func, parent_reg, &proj_ids);
        Ok(compact_state(self.func, &loop_exit, &parent_scoped))
    }

    fn back_edge_from_exit(
        &self,
        cont_pred: NodeId,
        mut body_st: ReducedState,
        outer_scope: &[NodeId],
        body_args: &[NodeId],
        next_states: &[NodeId],
    ) -> Option<ReducedState> {
        self.func.refine_pred_state(&mut body_st, cont_pred, true);
        reduce_state_ints(self.func, &mut body_st);
        if body_st.is_bottom() {
            return None;
        }
        Some(transport_back_edge(
            self.func,
            &body_st,
            outer_scope,
            body_args,
            next_states,
        ))
    }

    fn theta_step_back(
        &mut self,
        body: RegionId,
        cont_pred: NodeId,
        h: &ReducedState,
        outer_scope: &[NodeId],
        body_args: &[NodeId],
        next_states: &[NodeId],
    ) -> Result<Option<ReducedState>, DangerSignal> {
        let mut body_st = h.clone();
        self.eval_region(body, &mut body_st, false)?;
        let res = self.back_edge_from_exit(cont_pred, body_st, outer_scope, body_args, next_states);
        Ok(res)
    }
}

pub(super) fn collect_widen_thresholds(func: &Function) -> Vec<i128> {
    let mut ts = vec![0i128];
    for node in &func.nodes {
        if let Op::ConstInt(c) = node.op {
            let cv = node.ty.cast_i128(i128::from(c));
            if (0..=65_536).contains(&cv) {
                ts.push(cv);
                if cv > 0 {
                    ts.push(cv - 1);
                }
            }
        }
    }
    for buf in &func.bufs {
        if let Some(len) = buf.known_len()
            && let Ok(li) = i128::try_from(len)
            && li <= TOP_HI
        {
            ts.push(li);
            if li > 0 {
                ts.push(li - 1);
            }
        }
    }
    ts.sort_unstable();
    ts.dedup();
    ts
}

fn push_const_threshold(func: &Function, nid: NodeId, ts: &mut Vec<i128>) {
    if let Some(node) = func.nodes.get(nid)
        && let Op::ConstInt(c) = node.op
    {
        let cv = node.ty.cast_i128(i128::from(c));
        if (TOP_LO + 1..TOP_HI).contains(&cv) {
            ts.extend([cv, cv - 1, cv + 1]);
        }
    }
}

fn collect_theta_thresholds(func: &Function, body: RegionId) -> Vec<i128> {
    let (mut ts, mut stack, mut seen) = (vec![0i128], vec![body], BTreeSet::new());
    while let Some(rid) = stack.pop() {
        if !seen.insert(rid) {
            continue;
        }
        let Some(reg) = func.regions.get(rid) else {
            continue;
        };
        for &nid in &reg.nodes {
            match &func.nodes[nid].op {
                Op::Cmp(_, a, b) => {
                    push_const_threshold(func, *a, &mut ts);
                    push_const_threshold(func, *b, &mut ts);
                }
                Op::BoundsCheck { len, .. } => push_const_threshold(func, *len, &mut ts),
                Op::Load { buf, .. }
                | Op::Store { buf, .. }
                | Op::Init { buf, .. }
                | Op::SliceLen(buf) => {
                    if let Some(len) = func.bufs.get(usize::from(*buf)).and_then(|b| b.known_len())
                        && let Ok(li) = i128::try_from(len)
                        && li <= TOP_HI
                    {
                        ts.push(li);
                        if li > 0 {
                            ts.push(li - 1);
                        }
                    }
                }
                Op::Gamma { branches, .. } => stack.extend(branches.iter().copied()),
                Op::Theta { body: sub, .. } => stack.push(*sub),
                _ => {}
            }
        }
    }
    ts.sort_unstable();
    ts.dedup();
    ts
}

fn widen_domain_with_thresholds(
    prev: ValueDomain,
    next: ValueDomain,
    thresholds: &[i128],
    stride: usize,
    nat: Option<ValueDomain>,
) -> ValueDomain {
    if prev.is_empty() {
        return next;
    }
    if next.is_empty() {
        return prev;
    }
    let nat_lo = match nat {
        Some(n) if prev.lo >= n.lo.max(TOP_LO) && next.lo >= n.lo.max(TOP_LO) => n.lo.max(TOP_LO),
        _ => TOP_LO,
    };
    let nat_hi = match nat {
        Some(n) if prev.hi <= n.hi.min(TOP_HI) && next.hi <= n.hi.min(TOP_HI) => n.hi.min(TOP_HI),
        _ => TOP_HI,
    };
    let step = stride.max(1);
    let mut lo = if next.lo < prev.lo {
        let idx = thresholds.partition_point(|&t| t <= next.lo);
        let cand = idx
            .checked_sub(1)
            .filter(|&i| thresholds[i] >= nat_lo)
            .map(|i| thresholds[i.saturating_sub(step - 1)])
            .unwrap_or(nat_lo);
        if nat_lo < nat_hi && next.lo > nat_lo && cand <= nat_lo && prev.lo > nat_lo + 1 {
            nat_lo + 1
        } else {
            cand.max(nat_lo)
        }
    } else {
        prev.lo
    };
    let mut hi = if next.hi > prev.hi {
        let idx = thresholds.partition_point(|&t| t < next.hi);
        let cand = thresholds
            .get(idx)
            .filter(|&&t| t <= nat_hi)
            .map(|_| thresholds[(idx + step - 1).min(thresholds.len() - 1)])
            .unwrap_or(nat_hi);
        if nat_hi > nat_lo && next.hi < nat_hi && cand >= nat_hi && prev.hi < nat_hi - 1 {
            nat_hi - 1
        } else {
            cand.min(nat_hi)
        }
    } else {
        prev.hi
    };
    (lo, hi) = (lo.max(nat_lo), hi.min(nat_hi));
    let j = prev.join(next);
    if lo > hi {
        ValueDomain::congruent(j.lo, j.hi, j.modulus, j.rem)
    } else {
        ValueDomain::congruent(lo, hi, j.modulus, j.rem)
    }
}

fn widen_with_thresholds(
    func: &Function,
    prev: &ReducedState,
    next: &ReducedState,
    thresholds: &[i128],
    stride: usize,
) -> ReducedState {
    if prev.is_bottom() {
        return next.clone();
    }
    if next.is_bottom() {
        return prev.clone();
    }
    let values = prev
        .values
        .iter()
        .filter_map(|(&node, &a)| {
            let b = *next.values.get(&node)?;
            let nat = func
                .nodes
                .get(node)
                .filter(|n| n.ty.is_int() && n.ty != ElemTy::Bool)
                .map(|n| n.ty.natural_domain());
            Some((
                node,
                widen_domain_with_thresholds(a, b, thresholds, stride, nat),
            ))
        })
        .collect();
    ReducedState {
        values,
        dbm: prev.dbm.widen(&next.dbm),
        memory: prev.memory.join(&next.memory),
        reachable: true,
    }
}
