//! Shared RVSDG node/op traversal, operand-remapping, bitset liveness, and compact emit helpers.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{DangerSignal, ElemTy, Function, NodeId, Op, RegionId, RvsdgModule, ValueDomain};
use crate::opt::fixpoint::FunctionFixpoint;

const SPARSE_BITSET_LIMIT: usize = 64;

#[derive(Clone)]
enum NodeBitSetRepr {
    Sparse(Vec<NodeId>),
    Dense(Vec<u64>),
}

#[derive(Clone)]
pub(crate) struct NodeBitSet {
    repr: NodeBitSetRepr,
}

impl NodeBitSet {
    pub(crate) fn new(len: usize) -> Self {
        Self {
            repr: NodeBitSetRepr::Dense(vec![0u64; len.div_ceil(64)]),
        }
    }

    #[inline(always)]
    pub(crate) fn contains(&self, id: NodeId) -> bool {
        match &self.repr {
            NodeBitSetRepr::Sparse(v) => v.binary_search(&id).is_ok(),
            NodeBitSetRepr::Dense(words) => {
                let w = id >> 6;
                w < words.len() && ((words[w] >> (id & 63)) & 1) != 0
            }
        }
    }

    #[inline(always)]
    fn set_bit(&mut self, id: NodeId, present: bool) {
        match &mut self.repr {
            NodeBitSetRepr::Sparse(v) => match (present, v.binary_search(&id)) {
                (true, Err(pos)) => v.insert(pos, id),
                (false, Ok(pos)) => {
                    v.remove(pos);
                }
                _ => {}
            },
            NodeBitSetRepr::Dense(words) => {
                if let Some(slot) = words.get_mut(id >> 6) {
                    let bit = 1u64 << (id & 63);
                    if present {
                        *slot |= bit;
                    } else {
                        *slot &= !bit;
                    }
                }
            }
        }
    }

    #[inline(always)]
    pub(crate) fn insert(&mut self, id: NodeId) {
        self.set_bit(id, true);
    }

    #[inline(always)]
    pub(crate) fn remove(&mut self, id: NodeId) {
        self.set_bit(id, false);
    }

    pub(crate) fn iter(&self) -> NodeBitSetIter<'_> {
        match &self.repr {
            NodeBitSetRepr::Sparse(v) => NodeBitSetIter::Sparse { slice: v, idx: 0 },
            NodeBitSetRepr::Dense(words) => NodeBitSetIter::Dense {
                words,
                wi: 0,
                cur: words.first().copied().unwrap_or(0),
            },
        }
    }

    pub(crate) fn to_vec(&self) -> Vec<NodeId> {
        match &self.repr {
            NodeBitSetRepr::Sparse(v) => v.clone(),
            NodeBitSetRepr::Dense(_) => self.iter().collect(),
        }
    }
}

pub(crate) enum NodeBitSetIter<'a> {
    Sparse {
        slice: &'a [NodeId],
        idx: usize,
    },
    Dense {
        words: &'a [u64],
        wi: usize,
        cur: u64,
    },
}

impl Iterator for NodeBitSetIter<'_> {
    type Item = NodeId;

    #[inline]
    fn next(&mut self) -> Option<NodeId> {
        match self {
            NodeBitSetIter::Sparse { slice, idx } => {
                let &id = slice.get(*idx)?;
                *idx += 1;
                Some(id)
            }
            NodeBitSetIter::Dense { words, wi, cur } => {
                while *cur == 0 {
                    *wi += 1;
                    if *wi >= words.len() {
                        return None;
                    }
                    *cur = words[*wi];
                }
                let tz = cur.trailing_zeros() as usize;
                *cur &= *cur - 1;
                Some((*wi << 6) + tz)
            }
        }
    }
}

fn visit_region_outer_used_sparse(
    func: &Function,
    rid: RegionId,
    include_reg_guards: bool,
    extra_guards: Option<&[BTreeMap<NodeId, NodeId>]>,
    out: &mut [Vec<NodeId>],
    done: &mut [bool],
    mark: &mut [u32],
    stamp: &mut u32,
) {
    if done[rid] {
        return;
    }
    done[rid] = true;
    let reg = &func.regions[rid];
    let mut children = Vec::new();
    for &nid in &reg.nodes {
        match &func.nodes[nid].op {
            Op::Gamma { branches, .. } => children.extend_from_slice(branches),
            Op::Theta { body, .. } => children.push(*body),
            _ => {}
        }
    }
    for &ch in &children {
        visit_region_outer_used_sparse(
            func,
            ch,
            include_reg_guards,
            extra_guards,
            out,
            done,
            mark,
            stamp,
        );
    }

    *stamp += 1;
    let s = *stamp;
    let mut used = Vec::new();
    let mut ops = Vec::new();
    let mut push_outer = |id: NodeId| {
        if func.nodes[id].region != rid && mark[id] != s {
            mark[id] = s;
            used.push(id);
        }
    };
    for &nid in &reg.nodes {
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        for &op_id in &ops {
            push_outer(op_id);
        }
    }
    for ch in children {
        for &op_id in &out[ch] {
            push_outer(op_id);
        }
    }
    for &res in &reg.results {
        push_outer(res);
    }
    if include_reg_guards {
        for &gid in reg.proof_guards.values() {
            push_outer(gid);
        }
    }
    if let Some(eg) = extra_guards
        && let Some(guards) = eg.get(rid)
    {
        for &gid in guards.values() {
            push_outer(gid);
        }
    }
    used.sort_unstable();
    out[rid] = used;
}

/// Computes in O(R + N + sum |outer_used(r)|) sparse sorted `Vec<NodeId>` lists of outer `NodeId`s
/// (`def_region != r`) referenced in `r` or its subregions.
pub(crate) fn collect_region_outer_used_sparse(
    func: &Function,
    include_guards: bool,
    extra_guards: Option<&[BTreeMap<NodeId, NodeId>]>,
) -> Vec<Vec<NodeId>> {
    let rcount = func.regions.len();
    let mut out = vec![Vec::new(); rcount];
    let mut done = vec![false; rcount];
    let mut mark = vec![0u32; func.nodes.len()];
    let mut stamp = 0u32;
    for r in 0..rcount {
        visit_region_outer_used_sparse(
            func,
            r,
            include_guards,
            extra_guards,
            &mut out,
            &mut done,
            &mut mark,
            &mut stamp,
        );
    }
    out
}

/// Computes for every region the set of outer `NodeId`s (`def_region != r`) referenced in `r` or its subregions.
pub(crate) fn collect_region_outer_used(func: &Function, include_guards: bool) -> Vec<NodeBitSet> {
    let max_len = func.nodes.len();
    collect_region_outer_used_sparse(func, include_guards, None)
        .into_iter()
        .map(|ids| {
            if ids.len() <= SPARSE_BITSET_LIMIT {
                NodeBitSet {
                    repr: NodeBitSetRepr::Sparse(ids),
                }
            } else {
                let mut bs = NodeBitSet::new(max_len);
                for id in ids {
                    bs.insert(id);
                }
                bs
            }
        })
        .collect()
}

#[inline]
pub(crate) fn resolve_subst(subst: &BTreeMap<NodeId, NodeId>, mut id: NodeId) -> NodeId {
    for _ in 0..64 {
        match subst.get(&id).copied() {
            Some(next) if next != id => id = next,
            _ => break,
        }
    }
    id
}

#[inline]
pub(crate) fn resolve_subst_slice(subst: &[Option<NodeId>], mut id: NodeId) -> NodeId {
    while let Some(Some(next)) = subst.get(id).copied() {
        if next == id {
            break;
        }
        id = next;
    }
    id
}

pub(crate) fn map_module_functions<T>(
    module: &RvsdgModule,
    mut f: impl FnMut(&Function) -> Result<T, DangerSignal>,
) -> Result<Vec<T>, DangerSignal> {
    module.validate()?;
    module.functions.iter().map(&mut f).collect()
}

pub(crate) fn collect_protected_nodes(func: &Function) -> BTreeSet<NodeId> {
    let mut out = BTreeSet::new();
    for reg in &func.regions {
        for (&op_id, &guard_id) in &reg.proof_guards {
            out.insert(op_id);
            out.insert(guard_id);
        }
    }
    out
}

pub(crate) fn count_global_uses(func: &Function) -> Vec<usize> {
    let mut uses = vec![0usize; func.nodes.len()];
    let mut ops = Vec::new();
    let mut bump = |id: NodeId| {
        if let Some(s) = uses.get_mut(id) {
            *s += 1;
        }
    };
    for reg in &func.regions {
        for &nid in &reg.nodes {
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            for &op_id in &ops {
                bump(op_id);
            }
        }
        for &res in &reg.results {
            bump(res);
        }
        for (&op_id, &guard_id) in &reg.proof_guards {
            bump(op_id);
            bump(guard_id);
        }
    }
    uses
}

pub(crate) fn region_node_domain(
    func: &Function,
    orig_len: usize,
    fix: &FunctionFixpoint,
    region_id: RegionId,
    nid: NodeId,
    ty: ElemTy,
) -> ValueDomain {
    if nid < orig_len {
        if let Some(inv) = fix.witness.regions.get(&region_id) {
            let d = inv
                .loop_invariant
                .as_ref()
                .unwrap_or(&inv.exit_state)
                .domain(nid);
            if d != ValueDomain::top() {
                return d;
            }
        }
        if let Some(&d) = fix.node_domains.get(&nid) {
            return d;
        }
    }
    func.nodes
        .get(nid)
        .map_or_else(|| ty.natural_domain(), |n| n.ty.natural_domain())
}

pub(crate) fn try_remap_op_ids(
    op: &mut Op,
    mut f: impl FnMut(NodeId) -> Result<NodeId, DangerSignal>,
) -> Result<usize, DangerSignal> {
    let mut changed = 0usize;
    let mut step = |slot: &mut NodeId| -> Result<(), DangerSignal> {
        let next = f(*slot)?;
        if next != *slot {
            *slot = next;
            changed += 1;
        }
        Ok(())
    };
    match op {
        Op::RegionArg { .. }
        | Op::ConstInt(_)
        | Op::ConstF32(_)
        | Op::ConstF64(_)
        | Op::MemInit
        | Op::BufPtr(_)
        | Op::SliceLen(_) => {}
        Op::Alloc { mem, len, .. } | Op::BoundsCheck { idx: mem, len } => {
            step(mem)?;
            step(len)?;
        }
        Op::Free { mem, .. }
        | Op::CheckGen { mem, .. }
        | Op::Project { owner: mem, .. }
        | Op::BitNot(mem)
        | Op::Neg(mem)
        | Op::Popcnt(mem)
        | Op::Tzcnt(mem)
        | Op::Lzcnt(mem)
        | Op::Abs(mem)
        | Op::FSqrt(mem)
        | Op::Cast { val: mem, .. }
        | Op::Broadcast { val: mem, .. }
        | Op::BarrettDiv { val: mem, .. }
        | Op::MersenneRem { val: mem, .. } => step(mem)?,
        Op::Load { mem, idx, .. }
        | Op::Init { mem, idx, .. }
        | Op::SafetyAssert { mem, cond: idx, .. } => {
            step(mem)?;
            step(idx)?;
        }
        Op::Store { mem, idx, val, .. }
        | Op::Select {
            cond: mem,
            t_val: idx,
            f_val: val,
        }
        | Op::Fma(mem, idx, val) => {
            step(mem)?;
            step(idx)?;
            step(val)?;
        }
        Op::Add(a, b)
        | Op::Sub(a, b)
        | Op::Mul(a, b)
        | Op::Div(a, b)
        | Op::Rem(a, b)
        | Op::Shl(a, b)
        | Op::Shr(a, b)
        | Op::Ushr(a, b)
        | Op::BitAnd(a, b)
        | Op::BitOr(a, b)
        | Op::BitXor(a, b)
        | Op::Cmp(_, a, b)
        | Op::Min(a, b)
        | Op::Max(a, b)
        | Op::Shuffle { lhs: a, rhs: b, .. }
        | Op::NarrowPack { lhs: a, rhs: b, .. } => {
            step(a)?;
            step(b)?;
        }
        Op::HostEffect { mem, args, .. }
        | Op::Gamma {
            pred: mem,
            inputs: args,
            ..
        } => {
            step(mem)?;
            for a in args {
                step(a)?;
            }
        }
        Op::Theta { inputs, .. } => {
            for x in inputs {
                step(x)?;
            }
        }
    }
    Ok(changed)
}

pub(crate) fn remap_op_ids(op: &mut Op, mut map_id: impl FnMut(NodeId) -> NodeId) -> usize {
    try_remap_op_ids(op, |id| Ok(map_id(id))).unwrap_or(0)
}

pub(crate) fn try_clone_op_mapped(
    op: &Op,
    map_id: impl FnMut(NodeId) -> Result<NodeId, DangerSignal>,
) -> Result<Op, DangerSignal> {
    let mut cloned = op.clone();
    let _ = try_remap_op_ids(&mut cloned, map_id)?;
    Ok(cloned)
}

pub(crate) fn is_pure_scalar_alu_op(op: &Op) -> bool {
    matches!(
        op,
        Op::ConstInt(_)
            | Op::SliceLen(_)
            | Op::Add(..)
            | Op::Sub(..)
            | Op::Mul(..)
            | Op::BitAnd(..)
            | Op::BitOr(..)
            | Op::BitXor(..)
            | Op::BitNot(_)
            | Op::Neg(_)
            | Op::Popcnt(_)
            | Op::Tzcnt(_)
            | Op::Lzcnt(_)
            | Op::Cmp(..)
            | Op::Select { .. }
            | Op::Cast { .. }
            | Op::Abs(_)
            | Op::Min(..)
            | Op::Max(..)
    )
}

#[inline]
pub(crate) fn p_proj(
    f: &mut Function,
    r: RegionId,
    ty: ElemTy,
    owner: NodeId,
    index: usize,
) -> NodeId {
    f.push_node(r, ty, Op::Project { owner, index })
}

#[inline]
pub(crate) fn p_gamma(
    f: &mut Function,
    r: RegionId,
    pred: NodeId,
    inputs: Vec<NodeId>,
    branches: Vec<RegionId>,
    output_tys: Vec<ElemTy>,
) -> NodeId {
    f.push_node(
        r,
        ElemTy::MemToken,
        Op::Gamma {
            pred,
            inputs,
            branches,
            output_tys,
        },
    )
}

#[inline]
pub(crate) fn p_theta(
    f: &mut Function,
    r: RegionId,
    inputs: Vec<NodeId>,
    body: RegionId,
    output_tys: Vec<ElemTy>,
) -> NodeId {
    f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs,
            body,
            output_tys,
        },
    )
}

pub(crate) fn bind_project_substs(
    func: &Function,
    nodes: &[NodeId],
    owner: NodeId,
    mut lookup: impl FnMut(usize) -> Option<NodeId>,
    subst: &mut BTreeMap<NodeId, NodeId>,
) {
    for &nid in nodes {
        if let Op::Project { owner: o, index } = func.nodes[nid].op
            && o == owner
            && let Some(rep) = lookup(index)
        {
            subst.insert(nid, rep);
        }
    }
}
