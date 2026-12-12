//! Sparse per-region reduced-product abstract interpreter over `zero-ir::RvsdgModule`.

pub mod audit_fast;
mod gamma;
mod ops;
pub(crate) mod widen;
mod widen_state;

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use crate::ir::{
    AllocState, BufAccess, DangerSignal, ElemTy, Function, Node, NodeId, ObligationKind, Op,
    ProofHint, ReducedState, RegionId, RegionInvariant, RvsdgModule, SafetyObligation,
    SafetyWitness, TOP_HI, TOP_LO, ValueDomain, eval_op_domain, eval_op_domain_with_nodes,
};

use self::widen::{
    collect_widen_thresholds, is_dbm_int_var, is_tracked_in_dbm, is_valid_guard_node,
    reduce_pack_vars, reduce_state_ints, strip_non_int_dbm,
};

/// Result of running abstract interpretation on a single `Function`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionFixpoint {
    pub witness: SafetyWitness,
    pub node_domains: BTreeMap<NodeId, ValueDomain>,
    pub region_states: BTreeMap<RegionId, ReducedState>,
}

/// Runs sparse reduced-product abstract interpretation over every function in `module`.
pub fn analyze_module(module: &RvsdgModule) -> Result<Vec<SafetyWitness>, DangerSignal> {
    crate::opt::ir_util::map_module_functions(module, |f| Ok(analyze_function(f)?.witness))
}

pub(super) fn collect_node_domains(
    doms: Vec<Option<ValueDomain>>,
) -> BTreeMap<NodeId, ValueDomain> {
    doms.into_iter()
        .enumerate()
        .filter_map(|(id, d)| d.map(|dom| (id, dom)))
        .collect()
}

/// Runs sparse reduced-product abstract interpretation over `func` and produces a
/// complete `SafetyWitness` (or the exact `DangerSignal` on any undischarged check).
pub fn analyze_function(func: &Function) -> Result<FunctionFixpoint, DangerSignal> {
    func.validate()?;
    analyze_function_core(func, None)
}

pub(crate) fn analyze_function_prevalidated(
    func: &Function,
) -> Result<FunctionFixpoint, DangerSignal> {
    analyze_function_core(func, None)
}

pub(crate) fn analyze_function_prevalidated_with_lv(
    func: &Function,
    lv: Rc<audit_fast::FastLiveness>,
) -> Result<FunctionFixpoint, DangerSignal> {
    analyze_function_core(func, Some(lv))
}

fn analyze_function_core(
    func: &Function,
    lv: Option<Rc<audit_fast::FastLiveness>>,
) -> Result<FunctionFixpoint, DangerSignal> {
    let mut ctx = match lv {
        Some(l) => FixpointCtx::new_with_lv(func, l),
        None => FixpointCtx::new(func),
    };
    let init_entry = init_root_state(func);
    let mut entry = init_entry.clone();
    ctx.check_initial_noalias()?;
    ctx.eval_region(func.root_region, &mut entry, true)?;
    let inv = RegionInvariant {
        region: func.root_region,
        entry_state: init_entry,
        exit_state: entry,
        loop_invariant: None,
    };
    ctx.witness.regions.insert(func.root_region, inv);
    Ok(FunctionFixpoint {
        witness: ctx.witness,
        node_domains: collect_node_domains(ctx.node_domains),
        region_states: ctx.region_states,
    })
}

pub(crate) fn init_root_state(func: &Function) -> ReducedState {
    let mut st = ReducedState::top();
    for (idx, &arg_id) in func.regions[func.root_region].arguments.iter().enumerate() {
        let node = &func.nodes[arg_id];
        let p = func
            .params
            .get(idx)
            .map_or_else(ValueDomain::top, |p| p.domain);
        let h = node.domain_hint.unwrap_or_else(ValueDomain::top);
        let dom = p.meet(h).meet(node.ty.natural_domain());
        st.values.insert(arg_id, dom);
        if is_dbm_int_var(func, arg_id) && (dom.lo > TOP_LO || dom.hi < TOP_HI) {
            let _ = st.dbm.add_lower(arg_id, dom.lo);
            let _ = st.dbm.add_upper(arg_id, dom.hi);
        }
    }
    for buf in &func.bufs {
        let init_len = buf.known_len().unwrap_or(0);
        st.memory
            .allocs
            .insert(buf.id, AllocState::initial(init_len, buf.pre_init));
        st.memory.alias_groups.insert(buf.id, buf.alias_group);
    }
    reduce_state_ints(func, &mut st);
    st
}

pub(super) struct GammaEvalReq<'a>(
    pub RegionId,
    pub NodeId,
    pub NodeId,
    pub &'a [NodeId],
    pub &'a [RegionId],
    pub &'a [ElemTy],
    pub bool,
);

pub(super) struct ThetaEvalReq<'a>(
    pub RegionId,
    pub NodeId,
    pub &'a [NodeId],
    pub RegionId,
    pub &'a [ElemTy],
    pub bool,
);

struct FixpointCtx<'a> {
    func: &'a Function,
    witness: SafetyWitness,
    node_domains: Vec<Option<ValueDomain>>,
    region_states: BTreeMap<RegionId, ReducedState>,
    buf_len_nodes: BTreeMap<u8, Vec<NodeId>>,
    written_nodes: BTreeMap<u8, BTreeSet<NodeId>>,
    widen_thresholds: Vec<i128>,
    liveness: Option<Rc<audit_fast::FastLiveness>>,
    theta_depth: u32,
    nested_theta_steps: u32,
    cur_reg: RegionId,
    check_obs: bool,
    record_doms: bool,
    record_witness: bool,
    dom_undo: Vec<(NodeId, Option<ValueDomain>)>,
    dom_undo_depth: u32,
    theta_thresholds: Vec<Option<Rc<Vec<i128>>>>,
    theta_header_keep: Vec<Option<Rc<Vec<NodeId>>>>,
    theta_outer_scope: Vec<Option<Rc<Vec<NodeId>>>>,
    theta_cmp_pairs: Vec<Option<Rc<Vec<(NodeId, NodeId)>>>>,
    theta_depth3: Vec<Option<bool>>,
}

impl<'a> FixpointCtx<'a> {
    fn new(func: &'a Function) -> Self {
        Self::build(func, Some(Rc::new(audit_fast::FastLiveness::compute(func))))
    }

    fn new_with_lv(func: &'a Function, lv: Rc<audit_fast::FastLiveness>) -> Self {
        Self::build(func, Some(lv))
    }

    pub(super) fn new_fast(func: &'a Function, lv: audit_fast::FastLiveness) -> Self {
        Self::build(func, Some(Rc::new(lv)))
    }

    fn build(func: &'a Function, liveness: Option<Rc<audit_fast::FastLiveness>>) -> Self {
        Self {
            func,
            witness: SafetyWitness {
                function_name: func.name.clone(),
                regions: BTreeMap::new(),
                obligations: Vec::new(),
            },
            node_domains: vec![None; func.nodes.len()],
            region_states: BTreeMap::new(),
            buf_len_nodes: BTreeMap::new(),
            written_nodes: BTreeMap::new(),
            widen_thresholds: collect_widen_thresholds(func),
            liveness,
            theta_depth: 0,
            nested_theta_steps: 0,
            cur_reg: func.root_region,
            check_obs: false,
            record_doms: true,
            record_witness: true,
            dom_undo: Vec::new(),
            dom_undo_depth: 0,
            theta_thresholds: vec![None; func.regions.len()],
            theta_header_keep: vec![None; func.regions.len()],
            theta_outer_scope: vec![None; func.regions.len()],
            theta_cmp_pairs: vec![None; func.regions.len()],
            theta_depth3: vec![None; func.regions.len()],
        }
    }

    #[inline]
    pub(super) fn proj_node(&self, owner: NodeId, index: usize) -> Option<NodeId> {
        self.liveness
            .as_ref()
            .and_then(|lv| lv.proj.get(owner, index))
    }

    fn check_initial_noalias(&self) -> Result<(), DangerSignal> {
        for (i, a) in self.func.bufs.iter().enumerate() {
            if a.alias_group == 0 {
                continue;
            }
            for b in &self.func.bufs[i + 1..] {
                if b.alias_group == a.alias_group
                    && (a.access == BufAccess::MutNoAlias || b.access == BufAccess::MutNoAlias)
                {
                    return Err(DangerSignal::FaultAlias {
                        node: 0,
                        buf_a: a.id,
                        buf_b: b.id,
                        alias_group: a.alias_group,
                    });
                }
            }
        }
        Ok(())
    }

    pub(super) fn rec_ob(&mut self, node: NodeId, kind: ObligationKind, proof_hint: ProofHint) {
        if !self.record_witness {
            return;
        }
        self.witness.obligations.push(SafetyObligation {
            region: self.cur_reg,
            node,
            kind,
            proof_hint,
        });
    }

    fn register_buf_len(&mut self, buf: u8, node: NodeId) {
        let list = self.buf_len_nodes.entry(buf).or_default();
        if !list.contains(&node) {
            list.push(node);
        }
    }

    fn propagate_buf_len_alias(&mut self, dst: NodeId, src: NodeId) {
        let matching: Vec<u8> = self
            .buf_len_nodes
            .iter()
            .filter_map(|(&b, ids)| ids.contains(&src).then_some(b))
            .collect();
        for b in matching {
            self.register_buf_len(b, dst);
        }
    }

    fn mark_written(&mut self, buf: u8, idx: NodeId, st: &mut ReducedState) {
        if let Some(c) = st.domain(idx).is_const()
            && let Ok(slot) = usize::try_from(c)
            && let Some(a) = st.memory.allocs.get_mut(&buf)
        {
            a.mark_init(slot);
        }
        self.written_nodes.entry(buf).or_default().insert(idx);
    }

    fn eval_region(
        &mut self,
        region_id: RegionId,
        state: &mut ReducedState,
        check_obs: bool,
    ) -> Result<(), DangerSignal> {
        let (prev_reg, prev_obs, prev_rec) = (self.cur_reg, self.check_obs, self.record_doms);
        (self.cur_reg, self.check_obs, self.record_doms) =
            (region_id, check_obs, prev_rec && check_obs);
        let res = self.eval_region_body(region_id, state, check_obs);
        (self.cur_reg, self.check_obs, self.record_doms) = (prev_reg, prev_obs, prev_rec);
        res
    }

    fn eval_region_body(
        &mut self,
        region_id: RegionId,
        state: &mut ReducedState,
        check_obs: bool,
    ) -> Result<(), DangerSignal> {
        let region = &self.func.regions[region_id];
        if check_obs {
            for (&node, &guard) in &region.proof_guards {
                if !is_valid_guard_node(self.func, guard)
                    || !self.func.guard_dominates(region_id, guard, node)
                {
                    return Err(DangerSignal::HoistedPastGuard {
                        node,
                        guard,
                        region: region_id,
                    });
                }
            }
        }
        for &arg_id in &region.arguments {
            self.record_node_dom(arg_id, state.domain(arg_id));
        }
        if state.is_bottom() {
            *state = ReducedState::bottom();
            return Ok(());
        }
        let is_root = region_id == self.func.root_region;
        let dead_steps = self
            .liveness
            .as_ref()
            .and_then(|lv| lv.dead_after_step.get(region_id).and_then(|d| d.as_ref()))
            .cloned();
        let node_count = self.func.regions[region_id].nodes.len();
        for pos in 0..node_count {
            let node_id = self.func.regions[region_id].nodes[pos];
            let node = &self.func.nodes[node_id];
            match &node.op {
                Op::Gamma {
                    pred,
                    inputs,
                    branches,
                    output_tys,
                } => {
                    let req = GammaEvalReq(
                        region_id, node_id, *pred, inputs, branches, output_tys, check_obs,
                    );
                    self.eval_gamma(req, state)?;
                }
                Op::Theta {
                    inputs,
                    body,
                    output_tys,
                } => {
                    let req =
                        ThetaEvalReq(region_id, node_id, inputs, *body, output_tys, check_obs);
                    *state = self.eval_theta(req, state)?;
                }
                Op::Project { .. } => {
                    if state.domain(node_id) == ValueDomain::top() && node.ty != ElemTy::MemToken {
                        state.values.insert(node_id, node.ty.natural_domain());
                    }
                    self.record_node_dom(node_id, state.domain(node_id));
                }
                _ => self.eval_simple_node(node, state)?,
            }
            if state.is_bottom() {
                break;
            }
            if let Some(dead) = dead_steps.as_ref().and_then(|d| d.get(pos)) {
                let has_dbm = state.dbm.pack_count() > 0;
                let dbm_rel = self.liveness.as_ref().map(|lv| &lv.dbm_relevant);
                for &d in dead {
                    if !is_root {
                        state.values.remove(&d);
                    }
                    if has_dbm && dbm_rel.is_none_or(|rel| rel.contains(d)) {
                        state.dbm.forget(d);
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn begin_dom_snap(&mut self) -> usize {
        let mark = self.dom_undo.len();
        self.dom_undo_depth += 1;
        mark
    }

    pub(super) fn commit_dom_snap(&mut self) {
        self.dom_undo_depth = self.dom_undo_depth.saturating_sub(1);
        if self.dom_undo_depth == 0 {
            self.dom_undo.clear();
        }
    }

    pub(super) fn rollback_dom_snap(&mut self, mark: usize) {
        while self.dom_undo.len() > mark {
            if let Some((id, prev)) = self.dom_undo.pop()
                && let Some(slot) = self.node_domains.get_mut(id)
            {
                *slot = prev;
            }
        }
        self.commit_dom_snap();
    }

    fn record_node_dom(&mut self, id: NodeId, dom: ValueDomain) {
        if !self.record_doms {
            return;
        }
        if let Some(slot) = self.node_domains.get_mut(id) {
            let next = match *slot {
                Some(cur) => cur.join(dom),
                None => dom,
            };
            if *slot != Some(next) {
                if self.dom_undo_depth > 0 {
                    self.dom_undo.push((id, *slot));
                }
                *slot = Some(next);
            }
        }
    }

    fn eval_simple_node(&mut self, node: &Node, st: &mut ReducedState) -> Result<(), DangerSignal> {
        let (id, obs) = (node.id, self.check_obs);
        match &node.op {
            Op::SliceLen(buf) => {
                self.register_buf_len(*buf, id);
                let _ = st.dbm.track(id);
                if let Some(len) = self.func.bufs[usize::from(*buf)].known_len() {
                    let lv = i128::try_from(len).unwrap_or(TOP_HI);
                    let _ = st.dbm.add_lower(id, lv);
                    let _ = st.dbm.add_upper(id, lv);
                } else if let Some(ex) = self.other_buf_len(*buf, id) {
                    let _ = st.dbm.assign_offset(id, ex, 0);
                } else {
                    let _ = st.dbm.add_lower(id, 0);
                    let _ = st.dbm.add_upper(id, i128::from(i64::MAX));
                }
            }
            Op::Alloc { buf, len, .. } => {
                let n = st
                    .domain(*len)
                    .is_const()
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(0);
                let _ = st.memory.alloc(*buf, n);
                self.written_nodes.remove(buf);
                if obs {
                    self.rec_ob(
                        id,
                        ObligationKind::BufferAlive { buf: *buf },
                        ProofHint::IntervalBounds,
                    );
                }
            }
            Op::Free { buf, .. } => {
                if let Err(generation) = st.memory.free(*buf)
                    && obs
                {
                    return Err(DangerSignal::FaultDoubleFree {
                        node: id,
                        buf: *buf,
                        generation,
                    });
                }
                self.written_nodes.remove(buf);
                if obs {
                    self.rec_ob(
                        id,
                        ObligationKind::BufferAlive { buf: *buf },
                        ProofHint::IntervalBounds,
                    );
                }
            }
            Op::Init { buf, idx, .. } => {
                self.check_buf_access(id, *buf, *idx, false, st)?;
                self.mark_written(*buf, *idx, st);
            }
            Op::Load { buf, idx, .. } => self.check_buf_access(id, *buf, *idx, false, st)?,
            Op::Store { buf, idx, .. } => {
                self.check_buf_access(id, *buf, *idx, true, st)?;
                self.mark_written(*buf, *idx, st);
            }
            Op::BoundsCheck { idx, len } => {
                self.check_bounds_pair(id, *idx, *len, st)?;
                if is_dbm_int_var(self.func, *idx) {
                    let _ = st.dbm.add_lower(*idx, 0);
                }
                if is_dbm_int_var(self.func, *idx) && is_dbm_int_var(self.func, *len) {
                    let _ = st.dbm.add_constraint(*idx, *len, -1);
                }
                if is_dbm_int_var(self.func, id) && is_dbm_int_var(self.func, *idx) {
                    let _ = st.dbm.assign_offset(id, *idx, 0);
                }
                reduce_pack_vars(self.func, st, &[*idx, *len, id]);
            }
            Op::SafetyAssert { cond, kind, .. } => {
                if obs {
                    self.check_safety_assert(id, *cond, *kind, st)?;
                }
                self.func.refine_pred_state(st, *cond, true);
                strip_non_int_dbm(self.func, st);
                if !st.dbm.close() {
                    st.reachable = false;
                }
            }
            Op::CheckGen {
                buf, expected_gen, ..
            } if obs => {
                let a = st.memory.allocs.get(buf).copied();
                let generation = a.map_or(0, |s| s.generation);
                if !a.is_some_and(|s| s.alive) || generation != *expected_gen {
                    return Err(DangerSignal::FaultUaf {
                        node: id,
                        buf: *buf,
                        generation,
                    });
                }
                self.rec_ob(
                    id,
                    ObligationKind::BufferAlive { buf: *buf },
                    ProofHint::ShadowEpochInit { buf: *buf },
                );
            }
            Op::HostEffect { .. } => {
                for b in &self.func.bufs {
                    if b.access != BufAccess::ReadOnly {
                        self.written_nodes.remove(&b.id);
                        if !b.pre_init
                            && let Some(a) = st.memory.allocs.get_mut(&b.id)
                        {
                            (a.init_mask, a.all_init) = (0, false);
                        }
                    }
                }
            }
            Op::Add(a, b) => {
                self.check_add_sub_overflow(node, (*a, *b), false, st)?;
                self.record_add_sub_dbm(node, (*a, *b), false, st);
            }
            Op::Sub(a, b) => {
                self.check_add_sub_overflow(node, (*a, *b), true, st)?;
                self.record_add_sub_dbm(node, (*a, *b), true, st);
            }
            Op::Mul(a, b) => self.check_mul_overflow(node, (*a, *b), st)?,
            Op::Div(a, b) | Op::Rem(a, b) => self.check_div_rem(node, (*a, *b), st)?,
            Op::Shl(_, b) | Op::Shr(_, b) | Op::Ushr(_, b) => self.check_shift(node, *b, st)?,
            Op::Neg(a) | Op::Abs(a) => {
                let min_v = node.ty.natural_domain().lo;
                if node.checked_overflow
                    && obs
                    && node.ty.is_signed()
                    && st.domain(*a).contains(min_v)
                {
                    return Err(DangerSignal::FaultOverflow { node: id });
                }
            }
            Op::Cast { val, to, .. } => {
                let (dv, src_ty) = (st.domain(*val), self.func.nodes[*val].ty);
                let in_nat = dv.is_subset_of(to.natural_domain());
                let keep = (src_ty == *to && to.is_int())
                    || (src_ty.is_unsigned() && to.is_unsigned() && src_ty.bits() <= to.bits())
                    || in_nat;
                if keep {
                    if is_dbm_int_var(self.func, id)
                        && is_tracked_in_dbm(&st.dbm, *val)
                        && in_nat
                        && self
                            .liveness
                            .as_ref()
                            .is_none_or(|lv| lv.dbm_relevant.contains(id))
                    {
                        let _ = st.dbm.assign_offset(id, *val, 0);
                    }
                    self.propagate_buf_len_alias(id, *val);
                }
            }
            Op::Min(a, b) => self.add_minmax_dbm(st, id, (*a, *b), true),
            Op::Max(a, b) => self.add_minmax_dbm(st, id, (*a, *b), false),
            _ => {}
        }
        let dom = match &node.op {
            Op::RegionArg { .. } | Op::Gamma { .. } | Op::Theta { .. } | Op::Project { .. } => {
                st.domain(id)
            }
            Op::Select { cond, t_val, f_val } => {
                self.eval_select(node, *cond, (*t_val, *f_val), st)
            }
            Op::SliceLen(buf) => {
                let base = eval_op_domain(&node.op, node.ty, st, &self.func.bufs);
                if self.func.bufs[usize::from(*buf)].known_len().is_none()
                    && let Some(ex) = self.other_buf_len(*buf, id)
                {
                    st.domain(ex).meet(base)
                } else {
                    base
                }
            }
            Op::Sub(..) => {
                let base = eval_op_domain(&node.op, node.ty, st, &self.func.bufs);
                ops::euclidean_rem_range(self.func, st, node).map_or(base, |e| base.meet(e))
            }
            _ => eval_op_domain_with_nodes(
                &node.op,
                node.ty,
                st,
                &self.func.bufs,
                Some(&self.func.nodes),
            ),
        };
        let bounded = if matches!(node.op, Op::HostEffect { .. }) {
            node.ty.natural_domain()
        } else {
            node.domain_hint.map_or(dom, |h| dom.meet(h))
        };
        st.values.insert(id, bounded);
        if is_dbm_int_var(self.func, id) && is_tracked_in_dbm(&st.dbm, id) {
            st.reduce_node(id);
        }
        self.record_node_dom(id, st.domain(id));
        Ok(())
    }

    fn other_buf_len(&self, buf: u8, id: NodeId) -> Option<NodeId> {
        self.buf_len_nodes
            .get(&buf)?
            .iter()
            .copied()
            .find(|&n| n != id)
    }
}
