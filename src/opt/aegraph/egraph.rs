//! E-graph core data structures, hash-consing, and RVSDG `Op` canonicalization.

use std::collections::{BTreeMap, HashMap};

use crate::ir::{DangerSignal, ElemTy, NodeId, Op, ValueDomain};
use crate::opt::ir_util::{remap_op_ids, try_clone_op_mapped};

pub(super) type EClassId = usize;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum ENode {
    Outer(NodeId),
    Op(Op),
    Anchored(NodeId),
}

fn op_tie_key(op: &Op) -> (u8, i64) {
    match op {
        Op::RegionArg { index, .. } => (1, *index as i64),
        Op::ConstInt(c) => (2, *c),
        Op::ConstF32(b) => (3, i64::from(*b)),
        Op::ConstF64(b) => (45, *b as i64),
        Op::MemInit => (4, 0),
        Op::BufPtr(b) => (5, i64::from(*b)),
        Op::SliceLen(b) => (6, i64::from(*b)),
        Op::Alloc { buf, .. } => (7, i64::from(*buf)),
        Op::Free { buf, .. } => (8, i64::from(*buf)),
        Op::Init { buf, .. } => (9, i64::from(*buf)),
        Op::Load { buf, .. } => (10, i64::from(*buf)),
        Op::Store { buf, .. } => (11, i64::from(*buf)),
        Op::BoundsCheck { .. } => (12, 0),
        Op::SafetyAssert { .. } => (13, 0),
        Op::HostEffect { op_tag, .. } => (14, i64::from(*op_tag)),
        Op::CheckGen {
            buf, expected_gen, ..
        } => (15, (i64::from(*buf) << 32) | i64::from(*expected_gen)),
        Op::Add(..) => (16, 0),
        Op::Sub(..) => (17, 0),
        Op::Mul(..) => (18, 0),
        Op::Div(..) => (19, 0),
        Op::Rem(..) => (20, 0),
        Op::Shl(..) => (21, 0),
        Op::Shr(..) => (22, 0),
        Op::Ushr(..) => (23, 0),
        Op::BitAnd(..) => (24, 0),
        Op::BitOr(..) => (25, 0),
        Op::BitXor(..) => (26, 0),
        Op::BitNot(_) => (27, 0),
        Op::Neg(_) => (28, 0),
        Op::Popcnt(_) => (29, 0),
        Op::Tzcnt(_) => (30, 0),
        Op::Lzcnt(_) => (31, 0),
        Op::Cmp(k, ..) => (32, *k as i64),
        Op::Select { .. } => (33, 0),
        Op::Cast { to, signed, .. } => (34, ((*to as i64) << 1) | i64::from(*signed)),
        Op::Fma(..) => (35, 0),
        Op::Abs(_) => (36, 0),
        Op::Min(..) => (37, 0),
        Op::Max(..) => (38, 0),
        Op::FSqrt(_) => (39, 0),
        Op::Broadcast { lanes, .. } => (40, i64::from(*lanes)),
        Op::Shuffle { lanes, .. } => (41, i64::from(*lanes)),
        Op::BarrettDiv {
            divisor,
            shift,
            signed,
            ..
        } => (
            42,
            divisor.wrapping_shl(9) ^ (i64::from(*shift) << 1) ^ i64::from(*signed),
        ),
        Op::MersenneRem { k, .. } => (43, i64::from(*k)),
        Op::NarrowPack { saturating, .. } => (44, i64::from(*saturating)),
        Op::Gamma { .. } | Op::Theta { .. } | Op::Project { .. } => (250, 0),
    }
}

fn enode_lt(a: &ENode, b: &ENode) -> bool {
    let key = |n: &ENode| match n {
        ENode::Outer(id) => (0u8, 0i64, vec![*id]),
        ENode::Anchored(id) => (255u8, 0i64, vec![*id]),
        ENode::Op(op) => {
            let (tag, imm) = op_tie_key(op);
            let mut kids = Vec::new();
            op.operands(&mut kids);
            (tag, imm, kids)
        }
    };
    key(a) < key(b)
}

impl ENode {
    fn is_pure(&self) -> bool {
        match self {
            Self::Outer(_) => true,
            Self::Anchored(_) => false,
            Self::Op(op) => op.is_pure(),
        }
    }

    pub(super) fn children(&self) -> Vec<EClassId> {
        let mut out = Vec::new();
        if let Self::Op(op) = self {
            op.operands(&mut out);
        }
        out
    }

    pub(super) fn canonicalize(&self, find: impl Fn(EClassId) -> EClassId) -> Self {
        let Self::Op(op) = self else {
            return self.clone();
        };
        let mut c = op.clone();
        remap_op_ids(&mut c, &find);
        if let Op::RegionArg { region, .. } = &mut c {
            *region = 0;
        }
        match &mut c {
            Op::Add(a, b)
            | Op::Mul(a, b)
            | Op::BitAnd(a, b)
            | Op::BitOr(a, b)
            | Op::BitXor(a, b)
            | Op::Min(a, b)
            | Op::Max(a, b)
                if *a > *b =>
            {
                std::mem::swap(a, b);
            }
            _ => {}
        }
        Self::Op(c)
    }

    fn local_cost(&self) -> u64 {
        let Self::Op(op) = self else {
            return 0;
        };
        match op {
            Op::RegionArg { .. }
            | Op::ConstInt(_)
            | Op::ConstF32(_)
            | Op::ConstF64(_)
            | Op::MemInit
            | Op::BufPtr(_)
            | Op::SliceLen(_) => 0,
            Op::Add(..)
            | Op::Sub(..)
            | Op::Shl(..)
            | Op::Shr(..)
            | Op::Ushr(..)
            | Op::BitAnd(..)
            | Op::BitOr(..)
            | Op::BitXor(..)
            | Op::BitNot(_)
            | Op::Neg(_)
            | Op::Cmp(..)
            | Op::Select { .. }
            | Op::Cast { .. }
            | Op::Abs(_)
            | Op::Min(..)
            | Op::Max(..)
            | Op::NarrowPack { .. } => 1,
            Op::Popcnt(_)
            | Op::Tzcnt(_)
            | Op::Lzcnt(_)
            | Op::Fma(..)
            | Op::MersenneRem { .. }
            | Op::Broadcast { .. }
            | Op::Shuffle { .. } => 2,
            Op::Mul(..) | Op::BarrettDiv { .. } => 3,
            Op::Load { .. }
            | Op::Store { .. }
            | Op::Alloc { .. }
            | Op::Free { .. }
            | Op::Init { .. }
            | Op::FSqrt(_) => 4,
            Op::BoundsCheck { .. }
            | Op::SafetyAssert { .. }
            | Op::HostEffect { .. }
            | Op::CheckGen { .. } => 8,
            Op::Div(..) | Op::Rem(..) => 32,
            Op::Gamma { .. } | Op::Theta { .. } | Op::Project { .. } => 0,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct EClass {
    pub(super) ty: ElemTy,
    pub(super) domain: ValueDomain,
    pub(super) origin_node: Option<NodeId>,
    pub(super) no_hashcons: bool,
    pub(super) nodes: Vec<ENode>,
}

pub(super) struct EGraph {
    pub(super) parents: Vec<usize>,
    pub(super) classes: Vec<Option<EClass>>,
    pub(super) hashcons: HashMap<(ElemTy, ENode), EClassId>,
    pub(super) contradiction: Option<EClassId>,
}

fn meet_class_domain(
    lhs: ValueDomain,
    rhs: ValueDomain,
    cid: EClassId,
    contradiction: &mut Option<EClassId>,
) -> ValueDomain {
    let met = lhs.meet(rhs);
    if !lhs.is_empty() && !rhs.is_empty() && met.is_empty() {
        *contradiction = contradiction.or(Some(cid));
    }
    met
}

impl EGraph {
    pub(super) fn new() -> Self {
        Self {
            parents: Vec::new(),
            classes: Vec::new(),
            hashcons: HashMap::new(),
            contradiction: None,
        }
    }

    pub(super) fn contradiction(&self) -> Option<EClassId> {
        self.contradiction
    }

    pub(super) fn find(&self, mut id: EClassId) -> EClassId {
        while self.parents[id] != id {
            id = self.parents[id];
        }
        id
    }

    pub(super) fn find_mut(&mut self, mut cur: EClassId) -> EClassId {
        let root = self.find(cur);
        while cur != root {
            let next = self.parents[cur];
            self.parents[cur] = root;
            cur = next;
        }
        root
    }

    pub(super) fn domain(&self, id: EClassId) -> ValueDomain {
        self.classes[self.find(id)]
            .as_ref()
            .map_or_else(ValueDomain::top, |c| c.domain)
    }

    pub(super) fn origin(&self, id: EClassId) -> Option<NodeId> {
        self.classes[self.find(id)]
            .as_ref()
            .and_then(|c| c.origin_node)
    }

    pub(super) fn const_of(&self, id: EClassId) -> Option<i128> {
        let cls = self.classes[self.find(id)].as_ref()?;
        if let Some(c) = cls.domain.is_const() {
            return Some(c);
        }
        cls.nodes.iter().find_map(|n| match n {
            ENode::Op(Op::ConstInt(c)) => Some(cls.ty.cast_i128(i128::from(*c))),
            _ => None,
        })
    }

    pub(super) fn add(
        &mut self,
        ty: ElemTy,
        domain: ValueDomain,
        origin: Option<NodeId>,
        node: ENode,
    ) -> EClassId {
        self.add_with_hc(ty, domain, origin, node, true)
    }

    pub(super) fn add_distinct(
        &mut self,
        ty: ElemTy,
        domain: ValueDomain,
        origin: Option<NodeId>,
        node: ENode,
    ) -> EClassId {
        self.add_with_hc(ty, domain, origin, node, false)
    }

    pub(super) fn add_with_hc(
        &mut self,
        ty: ElemTy,
        domain: ValueDomain,
        origin: Option<NodeId>,
        node: ENode,
        allow_hashcons: bool,
    ) -> EClassId {
        let canon = node.canonicalize(|c| self.find(c));
        if allow_hashcons
            && canon.is_pure()
            && let Some(&existing) = self.hashcons.get(&(ty, canon.clone()))
        {
            let root = self.find_mut(existing);
            if let Some(cls) = self.classes[root].as_mut() {
                cls.domain = meet_class_domain(cls.domain, domain, root, &mut self.contradiction);
            }
            return root;
        }
        let id = self.classes.len();
        self.parents.push(id);
        self.classes.push(Some(EClass {
            ty,
            domain,
            origin_node: origin,
            no_hashcons: !allow_hashcons,
            nodes: vec![canon.clone()],
        }));
        if allow_hashcons && canon.is_pure() {
            self.hashcons.insert((ty, canon), id);
        }
        id
    }

    pub(super) fn union(&mut self, a: EClassId, b: EClassId) -> bool {
        let (ra, rb) = (self.find_mut(a), self.find_mut(b));
        if ra == rb {
            return false;
        }
        let (keep, drop) = if ra <= rb { (ra, rb) } else { (rb, ra) };
        self.parents[drop] = keep;
        let dropped = self.classes[drop].take();
        if let (Some(kcls), Some(dcls)) = (self.classes[keep].as_mut(), dropped) {
            kcls.domain = meet_class_domain(
                kcls.domain,
                dcls.domain,
                keep,
                &mut self.contradiction,
            );
            kcls.no_hashcons |= dcls.no_hashcons;
            if kcls.origin_node.is_none() {
                kcls.origin_node = dcls.origin_node;
            }
            for nd in dcls.nodes {
                if !kcls.nodes.contains(&nd) {
                    kcls.nodes.push(nd);
                }
            }
        }
        true
    }

    pub(super) fn rebuild(&mut self) {
        let mut new_hc = HashMap::new();
        for idx in 0..self.classes.len() {
            let root = self.find_mut(idx);
            if root != idx {
                continue;
            }
            let Some(mut cls) = self.classes[idx].take() else {
                continue;
            };
            let mut deduped = Vec::new();
            for nd in cls.nodes {
                let c = nd.canonicalize(|x| self.find(x));
                if !deduped.contains(&c) {
                    if !cls.no_hashcons && c.is_pure() {
                        new_hc.entry((cls.ty, c.clone())).or_insert(root);
                    }
                    deduped.push(c);
                }
            }
            cls.nodes = deduped;
            self.classes[idx] = Some(cls);
        }
        self.hashcons = new_hc;
    }

    pub(super) fn extract_best(&self) -> Vec<Option<ENode>> {
        let n = self.classes.len();
        let mut best_cost: Vec<Option<u64>> = vec![None; n];
        let mut best_node: Vec<Option<ENode>> = vec![None; n];
        for _ in 0..=n {
            let mut changed = false;
            for idx in 0..n {
                let Some(cls) = &self.classes[idx] else {
                    continue;
                };
                for nd in &cls.nodes {
                    if let Some(c) = self.dag_cost(&best_cost, &best_node, idx, nd) {
                        let better = best_cost[idx].is_none_or(|cur| {
                            c < cur
                                || (c == cur
                                    && best_node[idx].as_ref().is_none_or(|b| enode_lt(nd, b)))
                        });
                        if better {
                            best_cost[idx] = Some(c);
                            best_node[idx] = Some(nd.clone());
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        best_node
    }

    fn dag_cost(
        &self,
        best_cost: &[Option<u64>],
        best_node: &[Option<ENode>],
        root: usize,
        nd: &ENode,
    ) -> Option<u64> {
        let mut total = nd.local_cost();
        let kids = nd.children();
        for &kid in &kids {
            let rk = self.find(kid);
            if rk == root {
                return None;
            }
            total = total.saturating_add(best_cost[rk]?);
        }
        if kids.len() == 2 {
            let (fa, fb) = (self.find(kids[0]), self.find(kids[1]));
            let sub = if fa == fb {
                best_cost[fa]
            } else if best_node[fa]
                .as_ref()
                .is_some_and(|b| b.children().iter().any(|k| self.find(*k) == fb))
            {
                best_cost[fb]
            } else if best_node[fb]
                .as_ref()
                .is_some_and(|b| b.children().iter().any(|k| self.find(*k) == fa))
            {
                best_cost[fa]
            } else {
                None
            };
            if let Some(s) = sub {
                total = total.saturating_sub(s);
            }
        }
        Some(total)
    }
}

pub(super) fn op_to_enode(
    op: &Op,
    map: &BTreeMap<NodeId, EClassId>,
) -> Result<ENode, DangerSignal> {
    if matches!(op, Op::Gamma { .. } | Op::Theta { .. } | Op::Project { .. }) {
        return Err(DangerSignal::MalformedBinary {
            detail: "unexpected structured op in op_to_enode".to_owned(),
        });
    }
    let mut mapped = try_clone_op_mapped(op, |id| {
        map.get(&id)
            .copied()
            .ok_or_else(|| DangerSignal::MalformedBinary {
                detail: format!("aegraph missing node mapping for {id}"),
            })
    })?;
    if let Op::RegionArg { region, .. } = &mut mapped {
        *region = 0;
    }
    Ok(ENode::Op(mapped))
}
