//! `Op::Gamma` branch evaluation, DBM/memory bypass, and join projection.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    DangerSignal, Function, NodeId, ObligationKind, Op, PackedDbm, ProofHint, ReducedState,
    RegionId, RegionInvariant, SafetyObligation, ShadowEpoch, TOP_HI, ValueDomain,
};

use super::audit_fast::{FastLiveness, PredCone, prune_dbm_to_keep, slice_contains};
use super::widen_state::{
    collect_visible_nodes, compact_gamma_state, compact_state, is_dbm_int_var, is_tracked_in_dbm,
    project_onto_parent, reduce_state_ints, strip_non_int_dbm,
};
use super::{FixpointCtx, GammaEvalReq};

struct GammaJoinReq<'a, 'b> {
    lv: &'a FastLiveness,
    parent_reg: RegionId,
    gamma_node: NodeId,
    branches: &'a [RegionId],
    proj_ids: &'a [Option<NodeId>],
    rec_wit: bool,
    tracked_state_dbm: &'b mut Option<Vec<NodeId>>,
    outs: Vec<BranchOut>,
}

struct GammaBranchEntryReq<'a, 'b> {
    lv: &'a FastLiveness,
    state: &'a ReducedState,
    tracked: &'b mut Option<Vec<NodeId>>,
    br_id: RegionId,
    pred: NodeId,
    pred_cone: &'a PredCone,
    inputs: &'a [NodeId],
    after: Option<&'a [NodeId]>,
    use_pred_node_only: bool,
    check_obs: bool,
    rec_wit: bool,
}

enum BranchOut {
    Fast {
        b_idx: usize,
        proj_doms: Vec<ValueDomain>,
        memory: Option<ShadowEpoch>,
        single_dbm: Option<ReducedState>,
    },
    Full(usize, ReducedState),
}

fn branch_exports_dbm(
    func: &Function,
    lv: &FastLiveness,
    br_results: &[NodeId],
    proj_ids: &[Option<NodeId>],
    st: &ReducedState,
) -> bool {
    st.dbm.pack_count() > 0
        && br_results.iter().zip(proj_ids).any(|(&r, p)| {
            p.is_some()
                && is_dbm_int_var(func, r)
                && lv.dbm_relevant.contains(r)
                && is_tracked_in_dbm(&st.dbm, r)
        })
}

fn collect_proj_doms(
    br_results: &[NodeId],
    proj_ids: &[Option<NodeId>],
    st: &ReducedState,
) -> Vec<ValueDomain> {
    let count = br_results.len().min(proj_ids.len());
    (0..count)
        .map(|i| {
            if proj_ids[i].is_some() {
                st.domain(br_results[i])
            } else {
                ValueDomain::top()
            }
        })
        .collect()
}

impl<'a> FixpointCtx<'a> {
    fn build_gamma_branch_entry_state(&self, req: GammaBranchEntryReq<'_, '_>) -> ReducedState {
        let GammaBranchEntryReq {
            lv,
            state,
            tracked,
            br_id,
            pred,
            pred_cone,
            inputs,
            after,
            use_pred_node_only,
            check_obs,
            rec_wit,
        } = req;
        let include_slice_lens = rec_wit || lv.region_has_slice_op(br_id);
        let include_mem =
            rec_wit || lv.region_has_mem_mut(br_id) || (check_obs && lv.region_has_slice_op(br_id));
        let br_args = &self.func.regions[br_id].arguments;
        let mut values = BTreeMap::new();
        let mut copy_val = |id: NodeId| {
            if let Some(&dom) = state.values.get(&id) {
                values.insert(id, dom);
            }
        };
        if include_slice_lens {
            for &s in &lv.slice_lens {
                if lv.is_visible(self.func, s, br_id) {
                    copy_val(s);
                }
            }
        }
        if use_pred_node_only {
            copy_val(pred);
        } else {
            match pred_cone {
                PredCone::Empty => {}
                PredCone::Inline(buf, len) => {
                    for &id in &buf[..usize::from(*len)] {
                        copy_val(id);
                    }
                }
                PredCone::Shared(set) => {
                    for &id in set.iter() {
                        copy_val(id);
                    }
                }
            }
        }
        for (i, &inp) in inputs.iter().enumerate() {
            if rec_wit || br_args.get(i).is_some_and(|&a| lv.live_args.contains(a)) {
                copy_val(inp);
            }
        }
        for &u in &lv.region_used[br_id] {
            copy_val(u);
        }
        if rec_wit && let Some(after_set) = after {
            for &id in after_set {
                if lv.is_visible(self.func, id, br_id) {
                    copy_val(id);
                }
            }
        }
        let dbm = if state.dbm.is_bottom() {
            PackedDbm::bottom()
        } else if state.dbm.pack_count() > 0
            && (rec_wit || lv.region_uses_dbm(br_id) || {
                if use_pred_node_only {
                    is_tracked_in_dbm(&state.dbm, pred)
                } else {
                    match pred_cone {
                        PredCone::Empty => false,
                        PredCone::Inline(buf, len) => buf[..usize::from(*len)]
                            .iter()
                            .any(|&v| is_tracked_in_dbm(&state.dbm, v)),
                        PredCone::Shared(set) => {
                            set.iter().any(|&v| is_tracked_in_dbm(&state.dbm, v))
                        }
                    }
                }
            })
        {
            let tracked = tracked.get_or_insert_with(|| state.dbm.tracked_vars());
            let mut keep_dbm = Vec::with_capacity(tracked.len());
            for &v in tracked.iter() {
                let pred_hit = if use_pred_node_only {
                    v == pred
                } else {
                    pred_cone.contains(v)
                };
                let inp_hit = inputs.iter().enumerate().any(|(i, &inp)| {
                    inp == v
                        && (rec_wit
                            || br_args.get(i).is_some_and(|&a| {
                                lv.live_args.contains(a)
                                    && is_dbm_int_var(self.func, a)
                                    && lv.dbm_relevant.contains(a)
                            }))
                });
                if is_dbm_int_var(self.func, v)
                    && lv.dbm_relevant.contains(v)
                    && ((include_slice_lens && lv.has_slice_len(v))
                        || slice_contains(&lv.region_used[br_id], v)
                        || pred_hit
                        || inp_hit)
                {
                    keep_dbm.push(v);
                }
            }
            if keep_dbm.is_empty() {
                PackedDbm::top()
            } else if keep_dbm.len() == tracked.len() {
                state.dbm.clone()
            } else {
                prune_dbm_to_keep(&state.dbm, &keep_dbm)
            }
        } else {
            PackedDbm::top()
        };
        ReducedState {
            values,
            dbm,
            memory: if include_mem {
                state.memory.clone()
            } else {
                ShadowEpoch::default()
            },
            reachable: state.reachable,
        }
    }

    fn build_gamma_base_proj(
        &self,
        lv: &FastLiveness,
        parent_reg: RegionId,
        gamma_node: NodeId,
        branches: &[RegionId],
        state: &ReducedState,
    ) -> ReducedState {
        let dbm = if state.dbm.is_bottom() {
            PackedDbm::bottom()
        } else if state.dbm.pack_count() == 0 {
            PackedDbm::top()
        } else if let Some(after) = lv.live_after(gamma_node) {
            let tracked = state.dbm.tracked_vars();
            let mut keep_dbm = Vec::with_capacity(tracked.len());
            for &v in &tracked {
                let keep_after = slice_contains(after, v)
                    || (lv.has_slice_len(v) && lv.is_visible(self.func, v, parent_reg));
                if lv.dbm_relevant.contains(v)
                    && (keep_after
                        || branches
                            .iter()
                            .any(|&br| self.func.regions[br].results.contains(&v)))
                {
                    keep_dbm.push(v);
                }
            }
            if keep_dbm.is_empty() {
                PackedDbm::top()
            } else if keep_dbm.len() == tracked.len() {
                state.dbm.clone()
            } else {
                prune_dbm_to_keep(&state.dbm, &keep_dbm)
            }
        } else {
            state.dbm.clone()
        };
        let mut proj_vals = BTreeMap::new();
        if dbm.pack_count() > 0 {
            for &v in &dbm.tracked_vars() {
                if let Some(&dom) = state.values.get(&v) {
                    proj_vals.insert(v, dom);
                }
            }
        }
        ReducedState {
            values: proj_vals,
            dbm,
            memory: ShadowEpoch::default(),
            reachable: state.reachable,
        }
    }

    fn compact_gamma_exit_state(
        &self,
        lv: &FastLiveness,
        gamma_node: NodeId,
        br_id: RegionId,
        pred_cone: &PredCone,
        proj_ids: &[Option<NodeId>],
        br_exit: ReducedState,
    ) -> ReducedState {
        let after_set = lv.live_after(gamma_node);
        let br_results = &self.func.regions[br_id].results;
        let in_exit_extra = |id: NodeId| br_results.contains(&id) || proj_ids.contains(&Some(id));
        compact_gamma_state(
            self.func,
            br_exit,
            |id| {
                (lv.has_slice_len(id) && lv.is_visible(self.func, id, br_id))
                    || after_set.is_some_and(|a| slice_contains(a, id))
                    || in_exit_extra(id)
            },
            |id| {
                (lv.has_slice_len(id) && lv.is_visible(self.func, id, br_id))
                    || in_exit_extra(id)
                    || (self.func.nodes[id].region != br_id
                        && lv.is_visible(self.func, id, br_id)
                        && pred_cone.contains(id))
            },
            |ext| {
                self.func.nodes[ext].region != br_id
                    && lv.is_visible(self.func, ext, br_id)
                    && slice_contains(&lv.region_used[br_id], ext)
            },
            &lv.dbm_relevant,
        )
    }

    fn eval_gamma_noliveness(
        &mut self,
        GammaEvalReq(parent_reg, gamma_node, pred, inputs, branches, output_tys, check_obs): GammaEvalReq<'_>,
        state: &ReducedState,
    ) -> Result<ReducedState, DangerSignal> {
        let proj_ids: Vec<Option<NodeId>> = (0..output_tys.len())
            .map(|i| self.proj_node(gamma_node, i))
            .collect();
        let mut live_outs = Vec::with_capacity(branches.len());
        for (b_idx, &br_id) in branches.iter().enumerate() {
            let mut br_st = state.clone();
            if branches.len() == 2 {
                self.func.refine_pred_state(&mut br_st, pred, b_idx == 1);
                strip_non_int_dbm(self.func, &mut br_st);
            } else if b_idx + 1 < branches.len() {
                let b_val = i128::try_from(b_idx).unwrap_or(TOP_HI);
                br_st.values.insert(pred, ValueDomain::exact(b_val));
                if is_dbm_int_var(self.func, pred) {
                    br_st.meet_domain(pred, ValueDomain::exact(b_val));
                }
            }
            if br_st.is_bottom() {
                if check_obs && self.record_witness {
                    self.witness.regions.insert(
                        br_id,
                        RegionInvariant {
                            region: br_id,
                            entry_state: ReducedState::bottom(),
                            exit_state: ReducedState::bottom(),
                            loop_invariant: None,
                        },
                    );
                    self.witness.obligations.push(SafetyObligation {
                        region: br_id,
                        node: gamma_node,
                        kind: ObligationKind::ExplicitAssert,
                        proof_hint: ProofHint::UnreachableRegion,
                    });
                }
                continue;
            }
            let br_args = &self.func.regions[br_id].arguments;
            self.bind_region_inputs(&mut br_st, br_args, inputs, false);
            reduce_state_ints(self.func, &mut br_st);
            let mut scope = collect_visible_nodes(self.func, parent_reg, &[]);
            scope.extend_from_slice(br_args);
            let mut br_run = compact_state(self.func, &br_st, &scope);
            let br_entry = if check_obs {
                br_run.clone()
            } else {
                ReducedState::bottom()
            };
            self.eval_region(br_id, &mut br_run, check_obs)?;
            let mut s = collect_visible_nodes(self.func, parent_reg, &[]);
            s.extend_from_slice(br_args);
            s.extend_from_slice(&self.func.regions[br_id].nodes);
            let br_exit_w = compact_state(self.func, &br_run, &s);
            let br_results = &self.func.regions[br_id].results;
            if !br_exit_w.is_bottom() {
                live_outs.push(project_onto_parent(
                    self.func, &br_exit_w, br_results, &proj_ids, state,
                ));
            }
            if check_obs {
                self.witness.regions.insert(
                    br_id,
                    RegionInvariant {
                        region: br_id,
                        entry_state: br_entry,
                        exit_state: br_exit_w,
                        loop_invariant: None,
                    },
                );
            }
        }
        let mut out_iter = live_outs.into_iter();
        let Some(mut joined) = out_iter.next() else {
            return Ok(ReducedState::bottom());
        };
        for other in out_iter {
            joined = joined.join(&other);
        }
        Ok(joined)
    }

    pub(super) fn eval_gamma(
        &mut self,
        req: GammaEvalReq<'_>,
        state: &mut ReducedState,
    ) -> Result<(), DangerSignal> {
        let GammaEvalReq(parent_reg, gamma_node, pred, inputs, branches, output_tys, check_obs) =
            req;
        if self.liveness.is_none() {
            *state = self.eval_gamma_noliveness(req, state)?;
            return Ok(());
        }
        if state.is_bottom() {
            *state = ReducedState::bottom();
            return Ok(());
        }
        let rec_wit = check_obs && self.record_witness;
        let mut tracked_state_dbm: Option<Vec<NodeId>> = None;
        let proj_ids: Vec<Option<NodeId>> = (0..output_tys.len())
            .map(|i| self.proj_node(gamma_node, i))
            .collect();
        let skip_b_idx = if !rec_wit && branches.len() == 2 {
            let d = state.domain(pred);
            if d == ValueDomain::exact(0) {
                Some(1usize)
            } else if !d.contains(0) {
                Some(0usize)
            } else {
                self.func
                    .eval_rel_bool(state, pred)
                    .map(|b| usize::from(!b))
            }
        } else {
            None
        };
        let pred_cone = self
            .liveness
            .as_ref()
            .expect("liveness checked")
            .gamma_pred_cone(self.func, pred);
        let mut outs: Vec<BranchOut> = Vec::with_capacity(branches.len());

        for (b_idx, &br_id) in branches.iter().enumerate() {
            if skip_b_idx == Some(b_idx) {
                continue;
            }
            let use_pred_node = branches.len() != 2 && b_idx + 1 < branches.len();
            let (include_slice, include_mem, mut br_st) = {
                let lv = self.liveness.as_ref().expect("liveness checked");
                let after_opt = lv.live_after(gamma_node);
                let br_st = self.build_gamma_branch_entry_state(GammaBranchEntryReq {
                    lv,
                    state,
                    tracked: &mut tracked_state_dbm,
                    br_id,
                    pred,
                    pred_cone: &pred_cone,
                    inputs,
                    after: after_opt,
                    use_pred_node_only: use_pred_node,
                    check_obs,
                    rec_wit,
                });
                (
                    rec_wit || lv.region_has_slice_op(br_id),
                    rec_wit || lv.region_has_mem_mut(br_id),
                    br_st,
                )
            };
            if branches.len() == 2 {
                self.func.refine_pred_state(&mut br_st, pred, b_idx == 1);
                if br_st.dbm.pack_count() > 0 {
                    reduce_state_ints(self.func, &mut br_st);
                }
            } else if b_idx + 1 < branches.len() {
                let b_val = i128::try_from(b_idx).unwrap_or(TOP_HI);
                br_st.values.insert(pred, ValueDomain::exact(b_val));
                if is_dbm_int_var(self.func, pred) {
                    br_st.meet_domain(pred, ValueDomain::exact(b_val));
                }
            }
            if br_st.is_bottom() {
                if rec_wit {
                    self.witness.regions.insert(
                        br_id,
                        RegionInvariant {
                            region: br_id,
                            entry_state: ReducedState::bottom(),
                            exit_state: ReducedState::bottom(),
                            loop_invariant: None,
                        },
                    );
                    self.witness.obligations.push(SafetyObligation {
                        region: br_id,
                        node: gamma_node,
                        kind: ObligationKind::ExplicitAssert,
                        proof_hint: ProofHint::UnreachableRegion,
                    });
                }
                continue;
            }
            let br_args = &self.func.regions[br_id].arguments;
            self.bind_region_inputs(&mut br_st, br_args, inputs, false);

            let (mut br_run, br_entry) = if rec_wit {
                let lv = self.liveness.as_ref().expect("liveness checked");
                let after_opt = lv.live_after(gamma_node);
                let compacted = compact_gamma_state(
                    self.func,
                    br_st,
                    |id| {
                        lv.has_slice_len(id)
                            || after_opt.is_some_and(|a| slice_contains(a, id))
                            || (matches!(
                                self.func.nodes[id].op,
                                Op::RegionArg { region, .. } if region == br_id
                            ) && lv.live_args.contains(id))
                            || (self.func.nodes[id].region != br_id
                                && lv.is_visible(self.func, id, br_id)
                                && slice_contains(&lv.region_used[br_id], id))
                    },
                    |id| {
                        lv.has_slice_len(id)
                            || (matches!(
                                self.func.nodes[id].op,
                                Op::RegionArg { region, .. } if region == br_id
                            ) && lv.live_args.contains(id))
                            || (self.func.nodes[id].region != br_id
                                && lv.is_visible(self.func, id, br_id)
                                && (slice_contains(&lv.region_used[br_id], id)
                                    || pred_cone.contains(id)))
                    },
                    |_| false,
                    &lv.dbm_relevant,
                );
                let entry = compacted.clone();
                (compacted, entry)
            } else {
                if br_st.dbm.pack_count() > 0 {
                    let lv = self.liveness.as_ref().expect("liveness checked");
                    for &inp in inputs {
                        let pred_hit = if use_pred_node {
                            inp == pred
                        } else {
                            pred_cone.contains(inp)
                        };
                        let keep_inp = (include_slice && lv.has_slice_len(inp))
                            || slice_contains(&lv.region_used[br_id], inp)
                            || pred_hit;
                        if !keep_inp && is_tracked_in_dbm(&br_st.dbm, inp) {
                            br_st.dbm.forget(inp);
                        }
                    }
                    if !br_st.dbm.close() {
                        continue;
                    }
                }
                (br_st, ReducedState::bottom())
            };

            self.eval_region(br_id, &mut br_run, check_obs)?;
            let br_results = &self.func.regions[br_id].results;
            if rec_wit {
                let lv = self.liveness.as_ref().expect("liveness checked");
                let br_exit_w = self
                    .compact_gamma_exit_state(lv, gamma_node, br_id, &pred_cone, &proj_ids, br_run);
                if !br_exit_w.is_bottom() {
                    if branch_exports_dbm(self.func, lv, br_results, &proj_ids, &br_exit_w) {
                        outs.push(BranchOut::Full(b_idx, br_exit_w.clone()));
                    } else {
                        let proj_doms = collect_proj_doms(br_results, &proj_ids, &br_exit_w);
                        let memory = lv
                            .region_has_mem_mut(br_id)
                            .then(|| br_exit_w.memory.clone());
                        outs.push(BranchOut::Fast {
                            b_idx,
                            proj_doms,
                            memory,
                            single_dbm: None,
                        });
                    }
                }
                self.witness.regions.insert(
                    br_id,
                    RegionInvariant {
                        region: br_id,
                        entry_state: br_entry,
                        exit_state: br_exit_w,
                        loop_invariant: None,
                    },
                );
                continue;
            }

            if br_run.is_bottom() {
                continue;
            }
            let lv = self.liveness.as_ref().expect("liveness checked");
            let exports_dbm = branch_exports_dbm(self.func, lv, br_results, &proj_ids, &br_run);
            if exports_dbm {
                reduce_state_ints(self.func, &mut br_run);
                if br_run.is_bottom() {
                    continue;
                }
                let br_exit_w = self
                    .compact_gamma_exit_state(lv, gamma_node, br_id, &pred_cone, &proj_ids, br_run);
                if !br_exit_w.is_bottom() {
                    outs.push(BranchOut::Full(b_idx, br_exit_w));
                }
            } else {
                if br_run.dbm.pack_count() > 0 && !br_run.dbm.close() {
                    continue;
                }
                let proj_doms = collect_proj_doms(br_results, &proj_ids, &br_run);
                let single_dbm = (br_run.dbm.pack_count() > 0 && br_run.dbm != state.dbm)
                    .then(|| std::mem::replace(&mut br_run, ReducedState::bottom()));
                let memory = if include_mem {
                    Some(
                        single_dbm
                            .as_ref()
                            .map_or(br_run.memory, |s| s.memory.clone()),
                    )
                } else {
                    None
                };
                outs.push(BranchOut::Fast {
                    b_idx,
                    proj_doms,
                    memory,
                    single_dbm,
                });
            }
        }

        if outs.is_empty() {
            *state = ReducedState::bottom();
            return Ok(());
        }
        let lv = self.liveness.as_ref().expect("liveness checked");
        if outs.len() == 1
            && let Some(BranchOut::Fast {
                b_idx, single_dbm, ..
            }) = outs.first_mut()
        {
            let b_idx = *b_idx;
            let br_id = branches[b_idx];
            if let Some(br_run) = single_dbm.take() {
                let br_exit_w = self
                    .compact_gamma_exit_state(lv, gamma_node, br_id, &pred_cone, &proj_ids, br_run);
                outs.clear();
                if br_exit_w.is_bottom() {
                    *state = ReducedState::bottom();
                    return Ok(());
                }
                outs.push(BranchOut::Full(b_idx, br_exit_w));
            } else if rec_wit
                && let Some(inv) = self.witness.regions.get(&br_id)
                && inv.exit_state.dbm.pack_count() > 0
                && inv.exit_state.dbm != state.dbm
            {
                outs.clear();
                outs.push(BranchOut::Full(b_idx, inv.exit_state.clone()));
            }
        }
        self.finish_gamma_join(
            GammaJoinReq {
                lv,
                parent_reg,
                gamma_node,
                branches,
                proj_ids: &proj_ids,
                rec_wit,
                tracked_state_dbm: &mut tracked_state_dbm,
                outs,
            },
            state,
        );
        Ok(())
    }

    #[inline(never)]
    fn finish_gamma_join(&self, req: GammaJoinReq<'_, '_>, state: &mut ReducedState) {
        let GammaJoinReq {
            lv,
            parent_reg,
            gamma_node,
            branches,
            proj_ids,
            rec_wit,
            tracked_state_dbm,
            outs,
        } = req;
        let after_opt = lv.live_after(gamma_node);
        let is_kept_after = |id: NodeId| {
            after_opt.is_none_or(|a| {
                slice_contains(a, id)
                    || (lv.has_slice_len(id) && lv.is_visible(self.func, id, parent_reg))
            })
        };
        let is_kept_val = |id: NodeId| {
            is_kept_after(id)
                || self.func.nodes.get(id).is_some_and(|n| {
                    matches!(n.op, Op::ConstInt(_)) && lv.is_visible(self.func, id, parent_reg)
                })
        };
        let proj_in_state_dbm = !rec_wit
            && state.dbm.pack_count() > 0
            && proj_ids
                .iter()
                .flatten()
                .any(|&tgt| is_tracked_in_dbm(&state.dbm, tgt));
        let any_full = proj_in_state_dbm || outs.iter().any(|o| matches!(o, BranchOut::Full(..)));

        if !any_full {
            let mut out_iter = outs.into_iter();
            let Some(BranchOut::Fast {
                proj_doms: mut joined_doms,
                memory: first_mem,
                ..
            }) = out_iter.next()
            else {
                *state = ReducedState::bottom();
                return;
            };
            let mut saw_unmut_mem = first_mem.is_none();
            let mut joined_mem = first_mem;
            for other in out_iter {
                let BranchOut::Fast {
                    proj_doms, memory, ..
                } = other
                else {
                    unreachable!();
                };
                for (acc, dom) in joined_doms.iter_mut().zip(proj_doms) {
                    *acc = acc.join(dom);
                }
                match (&mut joined_mem, memory) {
                    (Some(m_acc), Some(m_other)) => *m_acc = m_acc.join(&m_other),
                    (None, Some(m_other)) => joined_mem = Some(m_other),
                    (_, None) => saw_unmut_mem = true,
                }
            }
            match joined_mem {
                None => {}
                Some(m) if saw_unmut_mem => state.memory = m.join(&state.memory),
                Some(m) => state.memory = m,
            }
            if state.dbm.is_bottom() {
                state.dbm = PackedDbm::bottom();
            } else if state.dbm.pack_count() > 0 && after_opt.is_some() {
                let tracked = tracked_state_dbm.get_or_insert_with(|| state.dbm.tracked_vars());
                if !tracked
                    .iter()
                    .all(|&v| lv.dbm_relevant.contains(v) && is_kept_after(v))
                {
                    let keep_dbm: Vec<NodeId> = tracked
                        .iter()
                        .copied()
                        .filter(|&v| lv.dbm_relevant.contains(v) && is_kept_after(v))
                        .collect();
                    state.dbm = if keep_dbm.is_empty() {
                        PackedDbm::top()
                    } else {
                        prune_dbm_to_keep(&state.dbm, &keep_dbm)
                    };
                }
            }
            if after_opt.is_some() {
                state.values.retain(|&k, _| is_kept_val(k));
            }
            for (i, &opt_tgt) in proj_ids.iter().enumerate() {
                if let Some(tgt) = opt_tgt
                    && let Some(&dom) = joined_doms.get(i)
                    && (after_opt.is_none() || is_kept_val(tgt))
                {
                    state.values.insert(tgt, dom);
                }
            }
            state.reachable = true;
            return;
        }

        let base_proj = self.build_gamma_base_proj(lv, parent_reg, gamma_node, branches, state);
        let mut live_outs = Vec::with_capacity(outs.len());
        for out in outs {
            let mapped = match out {
                BranchOut::Full(b_idx, br_exit_w) => {
                    let br_id = branches[b_idx];
                    let br_results = &self.func.regions[br_id].results;
                    let mut out = project_onto_parent(
                        self.func, &br_exit_w, br_results, proj_ids, &base_proj,
                    );
                    if !rec_wit && !lv.region_has_mem_mut(br_id) {
                        out.memory = state.memory.clone();
                    }
                    out
                }
                BranchOut::Fast {
                    proj_doms, memory, ..
                } => {
                    let mut st = base_proj.clone();
                    st.memory = memory.unwrap_or_else(|| state.memory.clone());
                    for (i, &opt_tgt) in proj_ids.iter().enumerate() {
                        if let Some(tgt) = opt_tgt {
                            if st.dbm.pack_count() > 0 && is_tracked_in_dbm(&st.dbm, tgt) {
                                st.dbm.forget(tgt);
                            }
                            if let Some(&dom) = proj_doms.get(i) {
                                st.values.insert(tgt, dom);
                            }
                        }
                    }
                    st
                }
            };
            live_outs.push(mapped);
        }
        let mut out_iter = live_outs.into_iter();
        let Some(mut joined) = out_iter.next() else {
            *state = ReducedState::bottom();
            return;
        };
        for other in out_iter {
            joined = joined.join(&other);
        }
        if after_opt.is_some() {
            joined.values.retain(|&id, _| is_kept_val(id));
            for (&k, &v) in &state.values {
                if !joined.values.contains_key(&k) && is_kept_val(k) {
                    joined.values.insert(k, v);
                }
            }
            if joined.dbm.pack_count() > 0 {
                let vars = joined.dbm.tracked_vars();
                let keep_var = |id: NodeId| is_kept_after(id) && lv.dbm_relevant.contains(id);
                if !vars.is_empty() && !vars.iter().all(|&id| keep_var(id)) {
                    let dbm_keep: BTreeSet<NodeId> =
                        vars.into_iter().filter(|&id| keep_var(id)).collect();
                    joined.dbm.prune_vars(&dbm_keep);
                }
            }
            *state = joined;
        } else {
            state.memory = joined.memory;
            state.dbm = joined.dbm;
            state.reachable = joined.reachable;
            state.values.extend(joined.values);
        }
    }
}
