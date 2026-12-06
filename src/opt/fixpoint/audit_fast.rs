//! Sub-O(N^2) audit-fast 0D proof and register-allocation engine.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use crate::ir::{
    ArchProfile, DangerSignal, ElemTy, Function, NodeId, Op, PackedDbm, ReducedState, RegionId,
    RegionInvariant, RegionKind, TOP_HI, TOP_LO,
};
use crate::opt::chordal_ra::allocate_registers;
use crate::opt::ir_util::{NodeBitSet, collect_region_outer_used_sparse};
use crate::opt::{VerifiedOptResult, finish_trimmed_direct_with};

use super::{FixpointCtx, FunctionFixpoint, init_root_state};

pub type OptResult = VerifiedOptResult;

#[inline]
pub(crate) fn slice_contains(sorted: &[NodeId], id: NodeId) -> bool {
    if sorted.len() <= 16 {
        sorted.contains(&id)
    } else {
        sorted.binary_search(&id).is_ok()
    }
}

pub(super) struct ProjIndex {
    span: Vec<(u32, u32)>,
    pool: Vec<(usize, NodeId)>,
}

impl ProjIndex {
    fn new(node_count: usize, mut entries: Vec<(NodeId, usize, NodeId)>) -> Self {
        entries.sort_unstable();
        let mut span = vec![(0u32, 0u32); node_count];
        let mut pool = Vec::with_capacity(entries.len());
        let mut i = 0;
        while i < entries.len() {
            let owner = entries[i].0;
            let start = pool.len();
            while i < entries.len() && entries[i].0 == owner {
                pool.push((entries[i].1, entries[i].2));
                i += 1;
            }
            if owner < span.len() {
                span[owner] = (start as u32, (pool.len() - start) as u32);
            }
        }
        Self { span, pool }
    }

    #[inline]
    pub(super) fn children(&self, owner: NodeId) -> &[(usize, NodeId)] {
        let Some(&(start, len)) = self.span.get(owner) else {
            return &[];
        };
        let s = start as usize;
        &self.pool[s..s + len as usize]
    }

    #[inline]
    pub(super) fn get(&self, owner: NodeId, index: usize) -> Option<NodeId> {
        let ch = self.children(owner);
        if ch.len() <= 16 {
            ch.iter().find_map(|&(i, id)| (i == index).then_some(id))
        } else {
            ch.binary_search_by_key(&index, |&(i, _)| i)
                .ok()
                .map(|p| ch[p].1)
        }
    }
}

const REG_FLAG_MEM_MUT: u8 = 1 << 0;
const REG_FLAG_SLICE_OP: u8 = 1 << 1;
const REG_FLAG_DBM_OPS: u8 = 1 << 2;

pub(crate) struct FastLiveness {
    pub(super) slice_lens: Vec<NodeId>,
    slice_len_bits: NodeBitSet,
    pub(super) live_args: NodeBitSet,
    pub(super) dbm_relevant: NodeBitSet,
    pub(super) region_used: Vec<Vec<NodeId>>,
    pub(super) proj: ProjIndex,
    live_after_pool: Vec<NodeId>,
    live_after_span: Vec<(u32, u32)>,
    pub(super) gamma_pred_cones: BTreeMap<NodeId, Rc<Vec<NodeId>>>,
    pub(super) dead_after_step: Vec<Option<Rc<Vec<Vec<NodeId>>>>>,
    region_tin: Vec<u32>,
    region_tout: Vec<u32>,
    region_flags: Vec<u8>,
}

pub(crate) enum PredCone {
    Empty,
    Inline([NodeId; 8], u8),
    Shared(Rc<Vec<NodeId>>),
}

impl PredCone {
    #[inline]
    pub(crate) fn contains(&self, id: NodeId) -> bool {
        match self {
            Self::Empty => false,
            Self::Inline(buf, len) => buf[..usize::from(*len)].contains(&id),
            Self::Shared(set) => slice_contains(set, id),
        }
    }
}

fn try_inline_cmp_cone(func: &Function, root: NodeId) -> Option<([NodeId; 8], u8)> {
    let Op::Cmp(_, a, b) = func.nodes.get(root)?.op else {
        return None;
    };
    let mut buf = [0usize; 8];
    buf[0] = root;
    buf[1] = a;
    buf[2] = b;
    let mut len = 3u8;
    for leaf in [a, b] {
        if let Some(sub) = func.nodes.get(leaf)
            && sub.ty.is_int()
            && let Op::Sub(x, y) = sub.op
        {
            buf[usize::from(len)] = x;
            buf[usize::from(len) + 1] = y;
            len += 2;
        }
    }
    Some((buf, len))
}

fn for_each_pred_cone(func: &Function, root: NodeId, mut f: impl FnMut(NodeId)) {
    if let Some((buf, len)) = try_inline_cmp_cone(func, root) {
        for &id in &buf[..usize::from(len)] {
            f(id);
        }
        return;
    }
    for id in collect_pred_cone(func, root) {
        f(id);
    }
}

#[inline]
fn node_pred_root(func: &Function, nid: NodeId) -> Option<NodeId> {
    match func.nodes.get(nid)?.op {
        Op::Gamma { pred, .. } => Some(pred),
        Op::Select { cond, .. } | Op::SafetyAssert { cond, .. } => Some(cond),
        _ => None,
    }
}

fn collect_pred_cone_rec(func: &Function, id: NodeId, depth: u8, seen: &mut Vec<NodeId>) {
    if depth > 12 || seen.contains(&id) {
        return;
    }
    seen.push(id);
    let Some(node) = func.nodes.get(id) else {
        return;
    };
    match node.op {
        Op::Cmp(_, a, b) => {
            for leaf in [a, b] {
                if !seen.contains(&leaf) {
                    seen.push(leaf);
                }
                if let Some(sub) = func.nodes.get(leaf)
                    && sub.ty.is_int()
                    && let Op::Sub(x, y) = sub.op
                {
                    for n in [x, y] {
                        if !seen.contains(&n) {
                            seen.push(n);
                        }
                    }
                }
            }
        }
        Op::BitNot(x) if func.nodes.get(x).is_some_and(|n| n.ty == ElemTy::Bool) => {
            collect_pred_cone_rec(func, x, depth + 1, seen);
        }
        Op::BitAnd(a, b) | Op::BitOr(a, b) => {
            collect_pred_cone_rec(func, a, depth + 1, seen);
            collect_pred_cone_rec(func, b, depth + 1, seen);
        }
        Op::Select { cond, t_val, f_val } => {
            collect_pred_cone_rec(func, cond, depth + 1, seen);
            collect_pred_cone_rec(func, t_val, depth + 1, seen);
            collect_pred_cone_rec(func, f_val, depth + 1, seen);
        }
        Op::Cast { val, .. } if func.nodes.get(val).is_some_and(|n| n.ty == ElemTy::Bool) => {
            collect_pred_cone_rec(func, val, depth + 1, seen);
        }
        _ => {}
    }
}

/// Collects the finite AST cone traversed by `Function::refine_pred_state` and
/// `Function::eval_rel_bool` starting at `root` (depth <= 12).
pub(super) fn collect_pred_cone(func: &Function, root: NodeId) -> Vec<NodeId> {
    let mut seen = Vec::new();
    collect_pred_cone_rec(func, root, 0, &mut seen);
    seen.sort_unstable();
    seen.dedup();
    seen
}

fn propagate_pred_cone_outer(
    func: &Function,
    rid: RegionId,
    pred_root: NodeId,
    region_used: &mut [Vec<NodeId>],
) {
    for_each_pred_cone(func, pred_root, |u| {
        let Some(def_reg) = func.nodes.get(u).map(|n| n.region) else {
            return;
        };
        let mut cur_r = Some(rid);
        while let Some(cr) = cur_r {
            if cr == def_reg {
                break;
            }
            if let Err(pos) = region_used[cr].binary_search(&u) {
                region_used[cr].insert(pos, u);
            }
            cur_r = func.regions[cr].parent;
        }
    });
}

fn link_dbm_group(
    func: &Function,
    adj: &mut [Vec<NodeId>],
    nodes: impl IntoIterator<Item = NodeId>,
) {
    let n = func.nodes.len();
    let mut anchor: Option<NodeId> = None;
    for v in nodes {
        if v >= n || matches!(func.nodes[v].op, Op::ConstInt(_)) {
            continue;
        }
        if let Some(a) = anchor {
            if a != v {
                adj[a].push(v);
                adj[v].push(a);
            }
        } else {
            anchor = Some(v);
        }
    }
}

fn compute_dbm_relevant(func: &Function, proj: &ProjIndex) -> NodeBitSet {
    let n = func.nodes.len();
    let mut rel = NodeBitSet::new(n);
    let mut adj = vec![Vec::new(); n];
    for node in &func.nodes {
        match &node.op {
            Op::SliceLen(_) => rel.insert(node.id),
            Op::BoundsCheck { idx, len } => {
                rel.insert(node.id);
                rel.insert(*idx);
                rel.insert(*len);
            }
            Op::Load { idx, .. } | Op::Store { idx, .. } | Op::Init { idx, .. } => {
                rel.insert(*idx);
            }
            Op::Add(a, b) | Op::Sub(a, b) | Op::Min(a, b) | Op::Max(a, b) => {
                rel.insert(node.id);
                rel.insert(*a);
                rel.insert(*b);
            }
            Op::Cmp(_, a, b) => {
                rel.insert(*a);
                rel.insert(*b);
            }
            Op::Cast { val, .. } => link_dbm_group(func, &mut adj, [node.id, *val]),
            Op::Select { t_val, f_val, .. } => {
                link_dbm_group(func, &mut adj, [node.id, *t_val, *f_val]);
            }
            Op::Gamma {
                inputs,
                branches,
                output_tys,
                ..
            } => {
                for (i, &inp) in inputs.iter().enumerate() {
                    link_dbm_group(
                        func,
                        &mut adj,
                        std::iter::once(inp).chain(
                            branches
                                .iter()
                                .filter_map(|&br| func.regions[br].arguments.get(i).copied()),
                        ),
                    );
                }
                for j in 0..output_tys.len() {
                    link_dbm_group(
                        func,
                        &mut adj,
                        proj.get(node.id, j).into_iter().chain(
                            branches
                                .iter()
                                .filter_map(|&br| func.regions[br].results.get(j).copied()),
                        ),
                    );
                }
            }
            Op::Theta {
                inputs,
                body,
                output_tys,
                ..
            } => {
                let body_reg = &func.regions[*body];
                let next_states = body_reg.results.get(1..).unwrap_or(&[]);
                for i in 0..inputs.len().max(output_tys.len()) {
                    link_dbm_group(
                        func,
                        &mut adj,
                        [
                            inputs.get(i).copied(),
                            body_reg.arguments.get(i).copied(),
                            next_states.get(i).copied(),
                            proj.get(node.id, i),
                        ]
                        .into_iter()
                        .flatten(),
                    );
                }
            }
            _ => {}
        }
        if let Some(p) = node_pred_root(func, node.id) {
            for_each_pred_cone(func, p, |pc| {
                rel.insert(pc);
            });
        }
    }
    for reg in &func.regions {
        if matches!(reg.kind, RegionKind::ThetaBody { .. })
            && let Some(&cont_pred) = reg.results.first()
        {
            for_each_pred_cone(func, cont_pred, |pc| {
                rel.insert(pc);
            });
        }
    }
    let mut stack: Vec<NodeId> = rel.iter().collect();
    while let Some(u) = stack.pop() {
        for &v in &adj[u] {
            if !rel.contains(v) {
                rel.insert(v);
                stack.push(v);
            }
        }
    }
    rel
}

impl FastLiveness {
    pub(crate) fn compute(func: &Function) -> Self {
        let n = func.nodes.len();
        let mut slice_lens = Vec::new();
        let mut slice_len_bits = NodeBitSet::new(n);
        let mut proj_entries: Vec<(NodeId, usize, NodeId)> = Vec::new();
        for node in &func.nodes {
            match node.op {
                Op::SliceLen(_) => {
                    slice_lens.push(node.id);
                    slice_len_bits.insert(node.id);
                }
                Op::Project { owner, index } => {
                    proj_entries.push((owner, index, node.id));
                }
                _ => {}
            }
        }
        let proj = ProjIndex::new(n, proj_entries);
        let dbm_relevant = compute_dbm_relevant(func, &proj);
        let mut region_used = collect_region_outer_used_sparse(func, true, None);
        let mut gamma_pred_cones: BTreeMap<NodeId, Rc<Vec<NodeId>>> = BTreeMap::new();
        for reg in &func.regions {
            for &nid in &reg.nodes {
                if let Some(p) = node_pred_root(func, nid) {
                    propagate_pred_cone_outer(func, reg.id, p, &mut region_used);
                    if matches!(func.nodes[nid].op, Op::Gamma { .. })
                        && try_inline_cmp_cone(func, p).is_none()
                        && !gamma_pred_cones.contains_key(&p)
                    {
                        gamma_pred_cones.insert(p, Rc::new(collect_pred_cone(func, p)));
                    }
                }
            }
            if matches!(reg.kind, RegionKind::ThetaBody { .. })
                && let Some(&cont_pred) = reg.results.first()
            {
                propagate_pred_cone_outer(func, reg.id, cont_pred, &mut region_used);
            }
        }
        let rcount = func.regions.len();
        let mut region_tin = vec![0u32; rcount];
        let mut region_tout = vec![0u32; rcount];
        let mut region_flags = vec![0u8; rcount];
        let mut timer = 0u32;
        let mut dfs_stack: Vec<(RegionId, bool)> = Vec::with_capacity(rcount * 2);
        dfs_stack.push((func.root_region, false));
        while let Some((rid, exiting)) = dfs_stack.pop() {
            if exiting {
                region_tout[rid] = timer;
                let mut flags = 0u8;
                for &nid in &func.regions[rid].nodes {
                    match &func.nodes[nid].op {
                        Op::Alloc { .. } | Op::Free { .. } | Op::HostEffect { .. } => {
                            flags |= REG_FLAG_MEM_MUT;
                        }
                        Op::Init { .. } | Op::Store { .. } => {
                            flags |= REG_FLAG_MEM_MUT | REG_FLAG_SLICE_OP | REG_FLAG_DBM_OPS;
                        }
                        Op::SliceLen(_)
                        | Op::BoundsCheck { .. }
                        | Op::Load { .. }
                        | Op::CheckGen { .. } => {
                            flags |= REG_FLAG_SLICE_OP | REG_FLAG_DBM_OPS;
                        }
                        Op::SafetyAssert { .. }
                        | Op::Add(..)
                        | Op::Sub(..)
                        | Op::Min(..)
                        | Op::Max(..)
                        | Op::Div(..)
                        | Op::Rem(..)
                        | Op::Shl(..)
                        | Op::Shr(..)
                        | Op::Ushr(..)
                        | Op::Cast { .. }
                        | Op::Cmp(..) => {
                            flags |= REG_FLAG_DBM_OPS;
                        }
                        Op::Gamma { branches, .. } => {
                            for &br in branches {
                                flags |= region_flags[br];
                            }
                        }
                        Op::Theta { body, .. } => {
                            flags |= region_flags[*body];
                        }
                        _ => {}
                    }
                }
                region_flags[rid] = flags;
                continue;
            }
            timer += 1;
            region_tin[rid] = timer;
            dfs_stack.push((rid, true));
            for &nid in func.regions[rid].nodes.iter().rev() {
                match &func.nodes[nid].op {
                    Op::Gamma { branches, .. } => {
                        for &br in branches.iter().rev() {
                            dfs_stack.push((br, false));
                        }
                    }
                    Op::Theta { body, .. } => dfs_stack.push((*body, false)),
                    _ => {}
                }
            }
        }
        let mut lv = Self {
            slice_lens,
            slice_len_bits,
            live_args: NodeBitSet::new(n),
            dbm_relevant,
            region_used,
            proj,
            live_after_pool: Vec::new(),
            live_after_span: vec![(u32::MAX, 0); n],
            gamma_pred_cones,
            dead_after_step: vec![None; rcount],
            region_tin,
            region_tout,
            region_flags,
        };
        lv.walk_region(func, func.root_region, &NodeBitSet::new(n));
        lv
    }

    #[inline]
    pub(super) fn region_has_mem_mut(&self, rid: RegionId) -> bool {
        (self.region_flags[rid] & REG_FLAG_MEM_MUT) != 0
    }

    #[inline]
    pub(crate) fn region_has_slice_op(&self, rid: RegionId) -> bool {
        (self.region_flags[rid] & REG_FLAG_SLICE_OP) != 0
    }

    #[inline]
    pub(crate) fn region_uses_dbm(&self, rid: RegionId) -> bool {
        (self.region_flags[rid] & REG_FLAG_DBM_OPS) != 0
    }

    #[inline]
    pub(crate) fn has_slice_len(&self, id: NodeId) -> bool {
        self.slice_len_bits.contains(id)
    }

    #[inline]
    pub(crate) fn is_dbm_relevant(&self, id: NodeId) -> bool {
        self.dbm_relevant.contains(id)
    }

    #[inline]
    pub(crate) fn is_live_arg(&self, id: NodeId) -> bool {
        self.live_args.contains(id)
    }

    #[inline]
    pub(crate) fn dead_after_step_at(&self, rid: RegionId, pos: usize) -> &[NodeId] {
        self.dead_after_step
            .get(rid)
            .and_then(|o| o.as_ref())
            .and_then(|v| v.get(pos))
            .map_or(&[], Vec::as_slice)
    }

    pub(crate) fn prune_dead_after_step(
        &self,
        rid: RegionId,
        pos: usize,
        state: &mut ReducedState,
    ) {
        let dead = self.dead_after_step_at(rid, pos);
        if dead.is_empty() {
            return;
        }
        let has_dbm = state.dbm.pack_count() > 0;
        for &d in dead {
            state.values.remove(&d);
            if has_dbm && self.dbm_relevant.contains(d) {
                state.dbm.forget(d);
            }
        }
    }

    pub(crate) fn project_region_state(
        &self,
        func: &Function,
        state: &ReducedState,
        tracked: &mut Option<Vec<NodeId>>,
        rid: RegionId,
        pred: Option<(NodeId, &PredCone)>,
        inputs: &[NodeId],
        extra_keep: &[NodeId],
    ) -> ReducedState {
        let mut values = BTreeMap::new();
        let mut copy_val = |id: NodeId| {
            if let Some(&dom) = state.values.get(&id) {
                values.insert(id, dom);
            }
        };
        let include_slice = self.region_has_slice_op(rid);
        if include_slice {
            for &s in &self.slice_lens {
                if self.is_visible(func, s, rid) {
                    copy_val(s);
                }
            }
        }
        if let Some((_, cone)) = pred {
            match cone {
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
        let reg_args = &func.regions[rid].arguments;
        for (i, &inp) in inputs.iter().enumerate() {
            if reg_args.get(i).is_some_and(|&a| self.live_args.contains(a)) {
                copy_val(inp);
            }
        }
        for &u in &self.region_used[rid] {
            copy_val(u);
        }
        for &k in extra_keep {
            copy_val(k);
        }
        let pred_has_dbm = pred.is_some_and(|(_, cone)| match cone {
            PredCone::Empty => false,
            PredCone::Inline(buf, len) => buf[..usize::from(*len)]
                .iter()
                .any(|&v| super::widen::is_tracked_in_dbm(&state.dbm, v)),
            PredCone::Shared(set) => set
                .iter()
                .any(|&v| super::widen::is_tracked_in_dbm(&state.dbm, v)),
        });
        let dbm = if state.dbm.is_bottom() {
            PackedDbm::bottom()
        } else if state.dbm.pack_count() > 0 && (self.region_uses_dbm(rid) || pred_has_dbm) {
            let tr = tracked.get_or_insert_with(|| state.dbm.tracked_vars());
            let mut keep_dbm = Vec::with_capacity(tr.len());
            for &v in tr.iter() {
                let in_pred = pred.is_some_and(|(_, cone)| cone.contains(v));
                let in_inp = inputs.iter().enumerate().any(|(i, &inp)| {
                    inp == v
                        && reg_args.get(i).is_some_and(|&a| {
                            self.live_args.contains(a)
                                && super::widen::is_dbm_int_var(func, a)
                                && self.dbm_relevant.contains(a)
                        })
                });
                if super::widen::is_dbm_int_var(func, v)
                    && self.dbm_relevant.contains(v)
                    && ((include_slice && self.has_slice_len(v))
                        || slice_contains(&self.region_used[rid], v)
                        || in_pred
                        || in_inp
                        || extra_keep.contains(&v))
                {
                    keep_dbm.push(v);
                }
            }
            if keep_dbm.is_empty() {
                PackedDbm::top()
            } else if keep_dbm.len() == tr.len() {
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
            memory: crate::ir::ShadowEpoch::default(),
            reachable: state.reachable,
        }
    }

    #[inline]
    pub(super) fn live_after(&self, nid: NodeId) -> Option<&[NodeId]> {
        let &(start, len) = self.live_after_span.get(nid)?;
        if start == u32::MAX {
            None
        } else {
            let s = start as usize;
            Some(&self.live_after_pool[s..s + len as usize])
        }
    }

    #[inline]
    pub(crate) fn is_visible(&self, func: &Function, nid: NodeId, rid: RegionId) -> bool {
        let Some(def_reg) = func.nodes.get(nid).map(|n| n.region) else {
            return false;
        };
        if def_reg == rid {
            return true;
        }
        let tin_def = self.region_tin[def_reg];
        let tin_r = self.region_tin[rid];
        tin_def != 0 && tin_def <= tin_r && self.region_tout[rid] <= self.region_tout[def_reg]
    }

    pub(crate) fn gamma_pred_cone(&self, func: &Function, pred: NodeId) -> PredCone {
        if let Some((buf, len)) = try_inline_cmp_cone(func, pred) {
            PredCone::Inline(buf, len)
        } else if let Some(set) = self.gamma_pred_cones.get(&pred) {
            PredCone::Shared(Rc::clone(set))
        } else {
            PredCone::Empty
        }
    }

    #[inline]
    fn trackable(&self, func: &Function, live: &NodeBitSet, id: NodeId) -> bool {
        !live.contains(id)
            && !self.has_slice_len(id)
            && !matches!(func.nodes[id].op, Op::ConstInt(_))
    }

    fn walk_region(&mut self, func: &Function, rid: RegionId, outer_live: &NodeBitSet) {
        let reg = &func.regions[rid];
        let mut cur = outer_live.clone();
        for &s in &self.slice_lens {
            if self.is_visible(func, s, rid) {
                cur.insert(s);
            }
        }
        for &id in reg.results.iter().chain(reg.proof_guards.values()) {
            cur.insert(id);
        }
        if matches!(reg.kind, RegionKind::ThetaBody { .. }) {
            for &u in &self.region_used[rid] {
                cur.insert(u);
            }
            if let Some(&cont_pred) = reg.results.first() {
                for_each_pred_cone(func, cont_pred, |pc| {
                    cur.insert(pc);
                });
            }
        }

        let mut dead_steps = vec![Vec::new(); reg.nodes.len()];
        let mut ops = Vec::new();
        for pos in (0..reg.nodes.len()).rev() {
            let nid = reg.nodes[pos];
            if self.trackable(func, &cur, nid) {
                dead_steps[pos].push(nid);
            }
            cur.remove(nid);

            let children: &[RegionId] = match &func.nodes[nid].op {
                Op::Gamma { branches, .. } => branches,
                Op::Theta { body, .. } => std::slice::from_ref(body),
                _ => &[],
            };
            if !children.is_empty() {
                let start = self.live_after_pool.len();
                self.live_after_pool.extend(cur.iter());
                let projs = self.proj.children(nid);
                if !projs.is_empty() {
                    let old_end = self.live_after_pool.len();
                    for &(_, p) in projs {
                        if !cur.contains(p) && !self.live_after_pool[old_end..].contains(&p) {
                            self.live_after_pool.push(p);
                        }
                    }
                    if self.live_after_pool.len() > old_end {
                        self.live_after_pool[start..].sort_unstable();
                    }
                }
                self.live_after_span[nid] =
                    (start as u32, (self.live_after_pool.len() - start) as u32);
                for &ch in children {
                    self.walk_region(func, ch, &cur);
                    for i in 0..self.region_used[ch].len() {
                        let u = self.region_used[ch][i];
                        if func.nodes[u].region != ch && self.trackable(func, &cur, u) {
                            dead_steps[pos].push(u);
                            cur.insert(u);
                        }
                    }
                }
            }

            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            if let Some(p) = node_pred_root(func, nid) {
                for_each_pred_cone(func, p, |pc| ops.push(pc));
            }
            for &op_id in &ops {
                if self.trackable(func, &cur, op_id) {
                    dead_steps[pos].push(op_id);
                    cur.insert(op_id);
                }
            }
        }
        for &arg in &reg.arguments {
            if cur.contains(arg) {
                self.live_args.insert(arg);
            }
        }
        self.dead_after_step[rid] = Some(Rc::new(dead_steps));
    }

    pub(super) fn theta_boundary_keep<'a>(
        &self,
        func: &Function,
        body: RegionId,
        theta_node: NodeId,
        extra_nodes: impl IntoIterator<Item = &'a NodeId>,
    ) -> Vec<NodeId> {
        let mut keep: Vec<NodeId> = self
            .slice_lens
            .iter()
            .copied()
            .filter(|&s| self.is_visible(func, s, body))
            .collect();
        for &arg in &func.regions[body].arguments {
            if self.live_args.contains(arg) {
                keep.push(arg);
            }
        }
        keep.extend(extra_nodes.into_iter().copied());
        if let Some(&cont_pred) = func.regions[body].results.first() {
            for pc in collect_pred_cone(func, cont_pred) {
                if self.is_visible(func, pc, body) {
                    keep.push(pc);
                }
            }
        }
        if let Some(after) = self.live_after(theta_node) {
            keep.extend(
                after
                    .iter()
                    .copied()
                    .filter(|&u| func.nodes[u].region != body && self.is_visible(func, u, body)),
            );
        }
        keep.sort_unstable();
        keep.dedup();
        keep
    }
}

fn prune_state_impl(
    func: &Function,
    rid: RegionId,
    state: &mut ReducedState,
    val_keep: &[NodeId],
    dbm_relevant: Option<&NodeBitSet>,
    lv: Option<&FastLiveness>,
) {
    if state.is_bottom() {
        return;
    }
    let vis = |id: NodeId| {
        lv.map_or_else(
            || is_visible_in_region(func, id, rid),
            |l| l.is_visible(func, id, rid),
        )
    };
    state.values.retain(|&id, _| {
        slice_contains(val_keep, id)
            || func
                .nodes
                .get(id)
                .is_some_and(|n| matches!(n.op, Op::ConstInt(_)) && vis(id))
    });
    if state.dbm.pack_count() == 0 {
        return;
    }
    let vars = state.dbm.tracked_vars();
    let keep_var = |id: NodeId| {
        slice_contains(val_keep, id) && dbm_relevant.is_none_or(|rel| rel.contains(id))
    };
    if !vars.is_empty() && !vars.iter().all(|&id| keep_var(id)) {
        let dbm_keep: BTreeSet<NodeId> = vars.into_iter().filter(|&id| keep_var(id)).collect();
        state.dbm.prune_vars(&dbm_keep);
    }
}

pub(super) fn prune_state_to_keep_fast(
    func: &Function,
    rid: RegionId,
    state: &mut ReducedState,
    val_keep: &[NodeId],
    lv: &FastLiveness,
) {
    prune_state_impl(func, rid, state, val_keep, Some(&lv.dbm_relevant), Some(lv));
}

pub(super) fn prune_state_to_keep_relevant(
    func: &Function,
    rid: RegionId,
    state: &mut ReducedState,
    val_keep: &[NodeId],
    dbm_relevant: &NodeBitSet,
) {
    prune_state_impl(func, rid, state, val_keep, Some(dbm_relevant), None);
}

pub(super) fn prune_state_to_keep(
    func: &Function,
    rid: RegionId,
    state: &mut ReducedState,
    keep: &[NodeId],
) {
    prune_state_impl(func, rid, state, keep, None, None);
}

pub(super) fn is_visible_in_region(func: &Function, nid: NodeId, mut rid: RegionId) -> bool {
    let Some(def_reg) = func.nodes.get(nid).map(|n| n.region) else {
        return false;
    };
    loop {
        if rid == def_reg {
            return true;
        }
        let Some(p) = func.regions[rid].parent else {
            return false;
        };
        rid = p;
    }
}

pub(super) fn prune_dbm_to_keep(dbm: &PackedDbm, keep: &[NodeId]) -> PackedDbm {
    if dbm.is_bottom() {
        return PackedDbm::bottom();
    }
    if keep.is_empty() || dbm.pack_count() == 0 {
        return PackedDbm::top();
    }
    let use_direct = if keep.len() <= 4 && dbm.pack_count() >= 3 {
        true
    } else {
        let tracked = dbm.tracked_vars();
        let is_sorted_unique = keep.windows(2).all(|w| w[0] < w[1]);
        if is_sorted_unique && tracked.iter().all(|&v| slice_contains(keep, v)) {
            return dbm.clone();
        }
        keep.len() <= 8 && keep.len() * 2 <= tracked.len()
    };
    if use_direct {
        let mut out = PackedDbm::top();
        for (i, &u) in keep.iter().enumerate() {
            let Some(iv) = dbm.unary_bounds(u) else {
                continue;
            };
            if iv.lo > TOP_LO {
                let _ = out.add_lower(u, iv.lo);
            }
            if iv.hi < TOP_HI {
                let _ = out.add_upper(u, iv.hi);
            }
            let Some(pu) = dbm.pack_of(u) else {
                continue;
            };
            for &v in &keep[i + 1..] {
                if dbm.pack_of(v) == Some(pu) {
                    if let Some(c) = dbm.same_pack_diff_bound(u, v) {
                        let _ = out.add_constraint(u, v, c);
                    }
                    if let Some(c) = dbm.same_pack_diff_bound(v, u) {
                        let _ = out.add_constraint(v, u, c);
                    }
                }
            }
        }
        return out;
    }
    let set: BTreeSet<NodeId> = keep.iter().copied().collect();
    let mut out = dbm.clone();
    out.prune_vars(&set);
    out
}

pub fn analyze_function_fast(func: &Function) -> Result<FunctionFixpoint, DangerSignal> {
    func.validate()?;
    let mut ctx = FixpointCtx::new_fast(func, FastLiveness::compute(func));
    let root_entry = init_root_state(func);
    let mut entry = root_entry.clone();
    ctx.check_initial_noalias()?;
    let root = func.root_region;
    ctx.eval_region(root, &mut entry, true)?;
    let mut exit_state = entry;
    if let Some(lv) = ctx.liveness.as_ref() {
        let mut keep: Vec<NodeId> = lv
            .slice_lens
            .iter()
            .copied()
            .filter(|&s| func.nodes[s].region == root)
            .collect();
        keep.extend(func.regions[root].results.iter().copied());
        keep.sort_unstable();
        keep.dedup();
        prune_state_to_keep(func, root, &mut exit_state, &keep);
    }
    ctx.witness.regions.insert(
        root,
        RegionInvariant {
            region: root,
            entry_state: root_entry,
            exit_state,
            loop_invariant: None,
        },
    );
    for reg in &func.regions {
        ctx.witness
            .regions
            .entry(reg.id)
            .or_insert_with(|| RegionInvariant {
                region: reg.id,
                entry_state: ReducedState::bottom(),
                exit_state: ReducedState::bottom(),
                loop_invariant: None,
            });
    }
    Ok(FunctionFixpoint {
        witness: ctx.witness,
        node_domains: super::collect_node_domains(ctx.node_domains),
        region_states: ctx.region_states,
    })
}

pub fn prove_audit_fast(func: &Function, profile: ArchProfile) -> Result<OptResult, DangerSignal> {
    let pre_fixpoint = analyze_function_fast(func)?;
    finish_trimmed_direct_with(
        func,
        pre_fixpoint,
        profile,
        analyze_function_fast,
        allocate_registers,
    )
}
