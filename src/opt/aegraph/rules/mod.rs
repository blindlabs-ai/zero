//! Equality-saturation rewrite rules conditioned on `FunctionFixpoint` domains.

mod arith;

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AliasZoneMap, AxiomId, CmpKind, CommuteVerdict, ElemTy, Function, NodeId, Op, RegionId,
    SideCondition, ValueDomain,
};
use crate::opt::fixpoint::FunctionFixpoint;
use crate::tv::fuzz_rvsdg::SplitMix64;

use super::egraph::{EClassId, EGraph, ENode};
use super::{MAX_ECLASSES_PER_REGION, MAX_SAT_ROUNDS};

#[derive(Clone)]
pub(super) enum RhsTree {
    EClass(EClassId),
    Const(ElemTy, i64),
    Bin(fn(NodeId, NodeId) -> Op, Box<Self>, Box<Self>),
    Leaf(Op),
    BarrettDiv {
        val: EClassId,
        divisor: i64,
        mul_const: i64,
        shift: u8,
        signed: bool,
    },
}

impl RhsTree {
    #[inline]
    pub(super) fn ec(x: EClassId) -> Box<Self> {
        Box::new(Self::EClass(x))
    }

    #[inline]
    pub(super) fn ci(ty: ElemTy, v: i64) -> Box<Self> {
        Box::new(Self::Const(ty, v))
    }

    #[inline]
    pub(super) fn bin(f: fn(NodeId, NodeId) -> Op, a: Box<Self>, b: Box<Self>) -> Self {
        Self::Bin(f, a, b)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtraRulePattern {
    AddAny,
    SubAny,
    MulConst(i64),
    AddOfMulConst(i64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtraRuleRhs {
    KeepLhs,
    KeepRhs,
    ConstInt(i64),
    ShiftLeftConst(i64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtraAegraphRule {
    pub pattern: ExtraRulePattern,
    pub rhs: ExtraRuleRhs,
    pub subsume: bool,
}

pub(super) struct RewriteAction {
    pub(super) lhs: EClassId,
    pub(super) rhs_tree: Option<(ElemTy, ValueDomain, RhsTree)>,
    pub(super) rhs_alias: Option<EClassId>,
    pub(super) axiom: AxiomId,
    pub(super) before_node: Option<NodeId>,
    pub(super) side_conditions: Vec<SideCondition>,
    pub(super) subsume: bool,
    pub(super) requires_child: Option<EClassId>,
}

pub(super) struct ActionSink<'a> {
    pub(super) cid: EClassId,
    pub(super) ty: ElemTy,
    pub(super) orig: Option<NodeId>,
    pub(super) out: &'a mut Vec<RewriteAction>,
}

impl ActionSink<'_> {
    fn emit(
        &mut self,
        rhs_tree: Option<(ElemTy, ValueDomain, RhsTree)>,
        rhs_alias: Option<EClassId>,
        axiom: AxiomId,
        side_conditions: Vec<SideCondition>,
    ) {
        self.out.push(RewriteAction {
            lhs: self.cid,
            rhs_tree,
            rhs_alias,
            axiom,
            before_node: self.orig,
            side_conditions,
            subsume: false,
            requires_child: None,
        });
    }

    #[inline]
    pub(super) fn alias(&mut self, target: EClassId, axiom: AxiomId, sc: Vec<SideCondition>) {
        self.emit(None, Some(target), axiom, sc);
    }

    #[inline]
    pub(super) fn tree(
        &mut self,
        dom: ValueDomain,
        tree: RhsTree,
        axiom: AxiomId,
        sc: Vec<SideCondition>,
    ) {
        self.emit(Some((self.ty, dom, tree)), None, axiom, sc);
    }

    pub(super) fn const_int(&mut self, val: i128, axiom: AxiomId, sc: Vec<SideCondition>) {
        let v = self.ty.cast_i128(val);
        self.tree(
            ValueDomain::exact(v),
            RhsTree::Const(self.ty, v as i64),
            axiom,
            sc,
        );
    }
}

pub(super) struct PendingRewrite {
    pub(super) before_node: NodeId,
    pub(super) eclass: EClassId,
    pub(super) axiom: AxiomId,
    pub(super) side_conditions: Vec<SideCondition>,
}

struct MatchCtx<'a> {
    eg: &'a EGraph,
    func: &'a Function,
    fix: &'a FunctionFixpoint,
    alias_zones: &'a AliasZoneMap,
    region_id: RegionId,
}

fn materialize_rhs(
    eg: &mut EGraph,
    ty: ElemTy,
    dom: ValueDomain,
    origin: Option<NodeId>,
    tree: &RhsTree,
    hc: bool,
) -> EClassId {
    match tree {
        RhsTree::EClass(ec) => eg.find(*ec),
        RhsTree::Const(cty, c) => eg.add_with_hc(
            *cty,
            ValueDomain::exact(cty.cast_i128(i128::from(*c))),
            None,
            ENode::Op(Op::ConstInt(*c)),
            hc,
        ),
        RhsTree::Bin(ctor, a, b) => {
            let ea = materialize_rhs(eg, ty, ValueDomain::top(), None, a, hc);
            let eb = materialize_rhs(eg, ty, ValueDomain::top(), None, b, hc);
            eg.add_with_hc(ty, dom, origin, ENode::Op(ctor(ea, eb)), hc)
        }
        RhsTree::BarrettDiv {
            val,
            divisor,
            mul_const,
            shift,
            signed,
        } => {
            let bdom = eg
                .domain(*val)
                .eval_div(ValueDomain::exact(i128::from(*divisor)));
            let op = Op::BarrettDiv {
                val: *val,
                divisor: *divisor,
                mul_const: *mul_const,
                shift: *shift,
                signed: *signed,
            };
            eg.add_with_hc(ty, bdom, origin, ENode::Op(op), hc)
        }
        RhsTree::Leaf(op) => eg.add_with_hc(ty, dom, origin, ENode::Op(op.clone()), hc),
    }
}

const MAX_REWRITE_ACTIONS_PER_ROUND: usize = 2048;

fn shuffle_slice<T>(rng: &mut SplitMix64, items: &mut [T]) {
    let len = items.len();
    for i in (1..len).rev() {
        let bound = (i + 1) as u64;
        let j = ((u128::from(rng.next_u64()) * u128::from(bound)) >> 64) as usize;
        items.swap(i, j);
    }
}

fn match_extra_rules(
    ctx: &MatchCtx<'_>,
    cid: EClassId,
    ty: ElemTy,
    nd: &ENode,
    extra_rules: &[ExtraAegraphRule],
    out: &mut Vec<RewriteAction>,
) {
    let ENode::Op(op) = nd else {
        return;
    };
    let orig = ctx.eg.origin(cid);
    for rule in extra_rules {
        let (matched, lhs_ec, rhs_ec, mul_x_ec, req_child) = match (rule.pattern, op) {
            (ExtraRulePattern::AddAny, Op::Add(a, b)) => (true, *a, *b, *a, None),
            (ExtraRulePattern::SubAny, Op::Sub(a, b)) => (true, *a, *b, *a, None),
            (ExtraRulePattern::MulConst(k), Op::Mul(a, b)) => {
                if ctx.eg.const_of(*b) == Some(i128::from(k)) {
                    (true, *a, *b, *a, None)
                } else if ctx.eg.const_of(*a) == Some(i128::from(k)) {
                    (true, *b, *a, *b, None)
                } else {
                    (false, cid, cid, cid, None)
                }
            }
            (ExtraRulePattern::AddOfMulConst(k), Op::Add(a, b)) => {
                let find_mul = |cand: EClassId| -> Option<EClassId> {
                    let cls = ctx.eg.classes[ctx.eg.find(cand)].as_ref()?;
                    cls.nodes.iter().find_map(|n| match n {
                        ENode::Op(Op::Mul(ma, mb))
                            if ctx.eg.const_of(*ma) == Some(i128::from(k))
                                || ctx.eg.const_of(*mb) == Some(i128::from(k)) =>
                        {
                            Some(cand)
                        }
                        _ => None,
                    })
                };
                if let Some(m) = find_mul(*a) {
                    (true, *a, *b, *a, Some(m))
                } else if let Some(m) = find_mul(*b) {
                    (true, *b, *a, *b, Some(m))
                } else {
                    (false, cid, cid, cid, None)
                }
            }
            _ => (false, cid, cid, cid, None),
        };
        if !matched {
            continue;
        }
        let (rhs_tree, rhs_alias) = match rule.rhs {
            ExtraRuleRhs::KeepLhs => (None, Some(lhs_ec)),
            ExtraRuleRhs::KeepRhs => (None, Some(rhs_ec)),
            ExtraRuleRhs::ConstInt(v) => {
                let cv = ty.cast_i128(i128::from(v));
                (
                    Some((ty, ValueDomain::exact(cv), RhsTree::Const(ty, cv as i64))),
                    None,
                )
            }
            ExtraRuleRhs::ShiftLeftConst(sh) => (
                Some((
                    ty,
                    ctx.eg.domain(cid),
                    RhsTree::bin(Op::Shl, RhsTree::ec(mul_x_ec), RhsTree::ci(ElemTy::I64, sh)),
                )),
                None,
            ),
        };
        out.push(RewriteAction {
            lhs: cid,
            rhs_tree,
            rhs_alias,
            axiom: AxiomId::CseIdentical,
            before_node: orig,
            side_conditions: Vec::new(),
            subsume: rule.subsume,
            requires_child: req_child,
        });
    }
}

fn apply_subsume_action(
    eg: &mut EGraph,
    act: &RewriteAction,
    guard_for_lhs: Option<NodeId>,
    subsumed: &mut BTreeSet<EClassId>,
) -> bool {
    let root = eg.find_mut(act.lhs);
    if subsumed.contains(&root) {
        return false;
    }
    let replacement = if let Some(alias) = act.rhs_alias {
        let ar = eg.find_mut(alias);
        eg.classes[ar]
            .as_ref()
            .map(|c| c.nodes.clone())
            .unwrap_or_default()
    } else if let Some((ty, dom, ref tree)) = act.rhs_tree {
        let rhs_ec = materialize_rhs(eg, ty, dom, act.before_node, tree, guard_for_lhs.is_none());
        let rr = eg.find_mut(rhs_ec);
        eg.classes[rr]
            .as_ref()
            .map(|c| c.nodes.clone())
            .unwrap_or_default()
    } else {
        return false;
    };
    if replacement.is_empty() {
        return false;
    }
    if let Some(cls) = eg.classes[root].as_mut() {
        cls.nodes = replacement;
        cls.no_hashcons = true;
        subsumed.insert(root);
        return true;
    }
    false
}

pub(super) fn saturate_region(
    eg: &mut EGraph,
    func: &Function,
    fix: &FunctionFixpoint,
    alias_zones: &AliasZoneMap,
    region_id: RegionId,
    region_guards: &BTreeMap<NodeId, NodeId>,
    all_guard_nodes: &BTreeSet<NodeId>,
    pending: &mut Vec<PendingRewrite>,
) {
    saturate_region_inner(
        eg,
        func,
        fix,
        alias_zones,
        region_id,
        region_guards,
        all_guard_nodes,
        pending,
        None,
        &[],
    );
}

/// Saturates `eg` for `region_id` while permuting e-class, e-node, and rule
/// action application order via deterministic `SplitMix64(seed)`.
pub fn saturate_region_with_seed(
    eg: &mut EGraph,
    func: &Function,
    fix: &FunctionFixpoint,
    alias_zones: &AliasZoneMap,
    region_id: RegionId,
    region_guards: &BTreeMap<NodeId, NodeId>,
    all_guard_nodes: &BTreeSet<NodeId>,
    pending: &mut Vec<PendingRewrite>,
    seed: u64,
) {
    saturate_region_inner(
        eg,
        func,
        fix,
        alias_zones,
        region_id,
        region_guards,
        all_guard_nodes,
        pending,
        Some(seed),
        &[],
    );
}

pub(super) fn saturate_region_with_seed_and_rules(
    eg: &mut EGraph,
    func: &Function,
    fix: &FunctionFixpoint,
    alias_zones: &AliasZoneMap,
    region_id: RegionId,
    region_guards: &BTreeMap<NodeId, NodeId>,
    all_guard_nodes: &BTreeSet<NodeId>,
    pending: &mut Vec<PendingRewrite>,
    seed: Option<u64>,
    extra_rules: &[ExtraAegraphRule],
) {
    if extra_rules.is_empty() {
        if let Some(s) = seed {
            saturate_region_with_seed(
                eg,
                func,
                fix,
                alias_zones,
                region_id,
                region_guards,
                all_guard_nodes,
                pending,
                s,
            );
        } else {
            saturate_region(
                eg,
                func,
                fix,
                alias_zones,
                region_id,
                region_guards,
                all_guard_nodes,
                pending,
            );
        }
        return;
    }
    saturate_region_inner(
        eg,
        func,
        fix,
        alias_zones,
        region_id,
        region_guards,
        all_guard_nodes,
        pending,
        seed,
        extra_rules,
    );
}

fn saturate_region_inner(
    eg: &mut EGraph,
    func: &Function,
    fix: &FunctionFixpoint,
    alias_zones: &AliasZoneMap,
    region_id: RegionId,
    region_guards: &BTreeMap<NodeId, NodeId>,
    all_guard_nodes: &BTreeSet<NodeId>,
    pending: &mut Vec<PendingRewrite>,
    seed: Option<u64>,
    extra_rules: &[ExtraAegraphRule],
) {
    let mut rng = seed.map(|s| SplitMix64::new(s ^ 0x9e37_79b9_7f4a_7c15));
    let mut recorded: BTreeSet<(NodeId, AxiomId)> = BTreeSet::new();
    let mut subsumed: BTreeSet<EClassId> = BTreeSet::new();
    for _ in 0..MAX_SAT_ROUNDS {
        if eg.classes.len() >= MAX_ECLASSES_PER_REGION {
            break;
        }
        let mut actions = Vec::new();
        {
            let mctx = MatchCtx {
                eg,
                func,
                fix,
                alias_zones,
                region_id,
            };
            let mut class_order: Vec<usize> = (0..eg.classes.len()).collect();
            if let Some(r) = rng.as_mut() {
                shuffle_slice(r, &mut class_order);
            }
            for idx in class_order {
                if actions.len() >= MAX_REWRITE_ACTIONS_PER_ROUND {
                    break;
                }
                let Some(cls) = eg.classes[idx].as_ref() else {
                    continue;
                };
                if subsumed.contains(&eg.find(idx))
                    || cls
                        .origin_node
                        .is_some_and(|nid| all_guard_nodes.contains(&nid))
                {
                    continue;
                }
                let mut node_order: Vec<usize> = (0..cls.nodes.len()).collect();
                if let Some(r) = rng.as_mut()
                    && node_order.len() > 1
                {
                    shuffle_slice(r, &mut node_order);
                }
                for n_idx in node_order {
                    if actions.len() >= MAX_REWRITE_ACTIONS_PER_ROUND {
                        break;
                    }
                    let nd = &cls.nodes[n_idx];
                    match_enode(&mctx, idx, cls.ty, nd, &mut actions);
                    if !extra_rules.is_empty() {
                        match_extra_rules(&mctx, idx, cls.ty, nd, extra_rules, &mut actions);
                    }
                }
            }
        }
        if let Some(r) = rng.as_mut()
            && actions.len() > 1
        {
            shuffle_slice(r, &mut actions);
        }
        let mut changed = 0usize;
        for act in actions {
            if subsumed.contains(&eg.find(act.lhs))
                || act
                    .requires_child
                    .is_some_and(|ch| subsumed.contains(&eg.find(ch)))
                || act
                    .before_node
                    .is_some_and(|bn| all_guard_nodes.contains(&bn))
            {
                continue;
            }
            let guard_for_lhs = act
                .before_node
                .and_then(|bn| region_guards.get(&bn).copied());
            if let Some(guard_id) = guard_for_lhs
                && let Some(alias) = act.rhs_alias
                && !eg.origin(alias).is_some_and(|tid| {
                    tid != guard_id && func.guard_dominates(region_id, guard_id, tid)
                })
            {
                continue;
            }
            if let Some(alias) = act.rhs_alias
                && let Some(alias_orig) = eg.origin(alias)
            {
                if all_guard_nodes.contains(&alias_orig) {
                    continue;
                }
                if let Some(&gr) = region_guards.get(&alias_orig)
                    && !act
                        .before_node
                        .is_some_and(|lid| lid != gr && func.guard_dominates(region_id, gr, lid))
                {
                    continue;
                }
            }
            if act.subsume {
                if apply_subsume_action(eg, &act, guard_for_lhs, &mut subsumed) {
                    changed += 1;
                }
                continue;
            }
            let rhs = if let Some(alias) = act.rhs_alias {
                alias
            } else if let Some((ty, dom, ref tree)) = act.rhs_tree {
                materialize_rhs(eg, ty, dom, act.before_node, tree, guard_for_lhs.is_none())
            } else {
                continue;
            };
            if eg.union(act.lhs, rhs) {
                changed += 1;
                if let Some(bn) = act.before_node
                    && recorded.insert((bn, act.axiom))
                {
                    pending.push(PendingRewrite {
                        before_node: bn,
                        eclass: act.lhs,
                        axiom: act.axiom,
                        side_conditions: act.side_conditions,
                    });
                }
            }
        }
        if changed == 0 {
            break;
        }
        eg.rebuild();
    }
}

fn find_u8_in_range_sc(eg: &EGraph, ec: EClassId) -> Option<SideCondition> {
    let (mut stack, mut seen) = (vec![ec], BTreeSet::new());
    while let Some(cur) = stack.pop() {
        let root = eg.find(cur);
        if !seen.insert(root) {
            continue;
        }
        let dom = eg.domain(root);
        if dom.lo >= 0
            && dom.hi <= 255
            && let Some(nid) = eg.origin(root)
        {
            return Some(SideCondition::InRange {
                node: nid,
                lo: 0,
                hi: 255,
            });
        }
        if let Some(cls) = eg.classes[root].as_ref() {
            for nd in &cls.nodes {
                stack.extend(nd.children());
            }
        }
    }
    None
}

fn match_scaled_two(eg: &EGraph, ec: EClassId, err: EClassId) -> bool {
    let er = eg.find(err);
    eg.classes[eg.find(ec)].as_ref().is_some_and(|cls| {
        cls.nodes.iter().any(|nd| match nd {
            ENode::Op(Op::Shl(x, k)) => eg.find(*x) == er && eg.const_of(*k) == Some(1),
            ENode::Op(Op::Mul(a, b)) => {
                (eg.find(*a) == er && eg.const_of(*b) == Some(2))
                    || (eg.find(*b) == er && eg.const_of(*a) == Some(2))
            }
            ENode::Op(Op::Add(a, b)) => eg.find(*a) == er && eg.find(*b) == er,
            _ => false,
        })
    })
}

fn match_neg_zigzag_arm(eg: &EGraph, ec: EClassId, err: EClassId) -> bool {
    let is_neg2 = |cand: EClassId| {
        eg.classes[eg.find(cand)].as_ref().is_some_and(|c| {
            c.nodes
                .iter()
                .any(|n| matches!(n, ENode::Op(Op::Neg(x)) if match_scaled_two(eg, *x, err)))
        })
    };
    eg.classes[eg.find(ec)].as_ref().is_some_and(|cls| {
        cls.nodes.iter().any(|nd| match nd {
            ENode::Op(Op::BitNot(x)) => match_scaled_two(eg, *x, err),
            ENode::Op(Op::BitXor(a, b)) => {
                (match_scaled_two(eg, *a, err) && eg.const_of(*b) == Some(-1))
                    || (match_scaled_two(eg, *b, err) && eg.const_of(*a) == Some(-1))
            }
            ENode::Op(Op::Sub(a, b)) => {
                (eg.const_of(*a) == Some(-1) && match_scaled_two(eg, *b, err))
                    || (is_neg2(*a) && eg.const_of(*b) == Some(1))
            }
            ENode::Op(Op::Add(a, b)) => {
                (is_neg2(*a) && eg.const_of(*b) == Some(-1))
                    || (is_neg2(*b) && eg.const_of(*a) == Some(-1))
            }
            _ => false,
        })
    })
}

fn match_zigzag_cond(eg: &EGraph, cond: EClassId) -> Option<(EClassId, bool)> {
    for nd in &eg.classes[eg.find(cond)].as_ref()?.nodes {
        if let ENode::Op(Op::Cmp(kind, a, b)) = nd {
            match kind {
                CmpKind::Lt if eg.const_of(*b) == Some(0) => return Some((*a, true)),
                CmpKind::Gt if eg.const_of(*a) == Some(0) => return Some((*b, true)),
                CmpKind::Ge if eg.const_of(*b) == Some(0) => return Some((*a, false)),
                CmpKind::Le if eg.const_of(*a) == Some(0) => return Some((*b, false)),
                _ => {}
            }
        }
    }
    None
}

fn bufs_proven_disjoint(func: &Function, a: u8, b: u8) -> bool {
    if a == b {
        return false;
    }
    let Some(ba) = func.bufs.iter().find(|d| d.id == a) else {
        return false;
    };
    let Some(bb) = func.bufs.iter().find(|d| d.id == b) else {
        return false;
    };
    ba.alias_group != bb.alias_group
}

fn has_no_intervening_write(
    func: &Function,
    rid: RegionId,
    mem_before: NodeId,
    mem_after: NodeId,
    buf: u8,
) -> bool {
    if !func.bufs.iter().any(|d| d.id == buf) {
        return false;
    }
    let Some(reg) = func.regions.get(rid) else {
        return false;
    };
    let (Some(ia), Some(ib)) = (
        reg.nodes.iter().position(|&n| n == mem_before),
        reg.nodes.iter().position(|&n| n == mem_after),
    ) else {
        return false;
    };
    ia <= ib
        && reg.nodes[ia + 1..=ib].iter().all(|&nid| {
            nid == mem_before
                || !(matches!(func.nodes[nid].op, Op::HostEffect { .. })
                    || matches!(
                        func.nodes[nid].op,
                        Op::Store { buf: b, .. }
                            | Op::Init { buf: b, .. }
                            | Op::Alloc { buf: b, .. }
                            | Op::Free { buf: b, .. }
                            if !bufs_proven_disjoint(func, b, buf)
                    ))
        })
}

fn match_enode(
    ctx: &MatchCtx<'_>,
    cid: EClassId,
    ty: ElemTy,
    nd: &ENode,
    out: &mut Vec<RewriteAction>,
) {
    let ENode::Op(op) = nd else {
        return;
    };
    let MatchCtx {
        eg,
        func,
        fix,
        alias_zones,
        region_id,
    } = *ctx;
    let orig = eg.origin(cid);
    let mut sink = ActionSink { cid, ty, orig, out };

    match op {
        Op::BoundsCheck { idx, len } => {
            if let (Some(oi), Some(ol)) = (eg.origin(*idx), eg.origin(*len))
                && fix.witness.regions.get(&region_id).is_some_and(|inv| {
                    let st = inv.loop_invariant.as_ref().unwrap_or(&inv.exit_state);
                    let (di, dl) = (st.domain(oi), st.domain(ol));
                    di.lo >= 0 && (di.hi < dl.lo || st.dbm.discharge_oob(oi, 1, ol))
                })
            {
                let sc = vec![
                    SideCondition::NonNeg(oi),
                    SideCondition::DbmDiffLe {
                        lhs: oi,
                        rhs: ol,
                        bound: -1,
                    },
                ];
                sink.alias(*idx, AxiomId::BoundsElim, sc);
            }
        }
        Op::Load { mem, buf, idx } => {
            let (mem_root, idx_root) = (eg.find(*mem), eg.find(*idx));
            let mut anc = vec![mem_root];
            let mut cur = 0usize;
            while cur < anc.len() && anc.len() < 16 {
                let m = anc[cur];
                cur += 1;
                if let Some(mcls) = eg.classes[m].as_ref() {
                    for mnd in &mcls.nodes {
                        let prev_opt = match mnd {
                            ENode::Op(Op::SafetyAssert { mem: prev, .. }) => Some(*prev),
                            ENode::Op(Op::Store {
                                mem: prev, buf: sb, ..
                            }) if sb != buf
                                && bufs_proven_disjoint(func, *sb, *buf)
                                && orig.zip(mcls.origin_node).is_some_and(|(lid, sid)| {
                                    alias_zones.can_commute_ops(func, region_id, lid, sid)
                                        == CommuteVerdict::Commutes
                                }) =>
                            {
                                Some(*prev)
                            }
                            _ => None,
                        };
                        if let Some(prev) = prev_opt {
                            let pr = eg.find(prev);
                            if !anc.contains(&pr) {
                                anc.push(pr);
                            }
                        }
                    }
                }
            }
            let cur_pos =
                orig.and_then(|o| func.regions[region_id].nodes.iter().position(|&n| n == o));
            for prev_idx in 0..cid {
                let Some(pcls) = eg.classes[prev_idx].as_ref() else {
                    continue;
                };
                if eg.find(prev_idx) == eg.find(cid) {
                    continue;
                }
                let same_load = pcls.nodes.iter().any(|pnd| {
                    matches!(
                        pnd,
                        ENode::Op(Op::Load { mem: pm, buf: pb, idx: pi })
                            if *pb == *buf && anc.contains(&eg.find(*pm)) && eg.find(*pi) == idx_root
                    )
                });
                if same_load
                    && let (Some(po), Some(co), Some(cpos)) = (pcls.origin_node, orig, cur_pos)
                    && po != co
                    && func.regions[region_id]
                        .nodes
                        .iter()
                        .position(|&n| n == po)
                        .is_some_and(|ppos| ppos < cpos && cpos - ppos <= 14)
                {
                    sink.alias(prev_idx, AxiomId::CseIdentical, Vec::new());
                    break;
                }
            }
            if let Some(mcls) = eg.classes[mem_root].as_ref() {
                for mnd in &mcls.nodes {
                    if let ENode::Op(Op::Store {
                        mem: prev,
                        buf: sb,
                        idx: sidx,
                        val,
                    }) = mnd
                    {
                        if sb == buf && eg.find(*sidx) == idx_root {
                            if let Some(ma) = eg.origin(*mem)
                                && has_no_intervening_write(func, region_id, ma, ma, *buf)
                            {
                                let sc = vec![SideCondition::NoInterveningStore {
                                    mem_before: ma,
                                    mem_after: ma,
                                    buf: *buf,
                                }];
                                sink.alias(*val, AxiomId::StoreForward, sc);
                            }
                        } else if sb != buf
                            && bufs_proven_disjoint(func, *sb, *buf)
                            && let (Some(lid), Some(sid), Some(ma), Some(mb)) =
                                (orig, mcls.origin_node, eg.origin(*mem), eg.origin(*prev))
                            && alias_zones.can_commute_ops(func, region_id, lid, sid)
                                == CommuteVerdict::Commutes
                            && has_no_intervening_write(func, region_id, mb, ma, *buf)
                        {
                            let sc = vec![SideCondition::NoInterveningStore {
                                mem_before: mb,
                                mem_after: ma,
                                buf: *buf,
                            }];
                            let ld = RhsTree::Leaf(Op::Load {
                                mem: *prev,
                                buf: *buf,
                                idx: *idx,
                            });
                            sink.tree(eg.domain(cid), ld, AxiomId::StoreForward, sc);
                        }
                    }
                }
            }
        }
        Op::Select { cond, t_val, f_val } => {
            let dc = eg.domain(*cond);
            if eg.find(*t_val) == eg.find(*f_val) {
                sink.alias(*t_val, AxiomId::CseIdentical, Vec::new());
            } else if dc.is_const() == Some(0) {
                if let Some(oc) = eg.origin(*cond) {
                    let sc = vec![SideCondition::BranchPredConst {
                        pred: oc,
                        val: false,
                    }];
                    sink.alias(*f_val, AxiomId::SelectConst, sc);
                }
            } else if !dc.is_empty() && !dc.contains(0) {
                if let Some(oc) = eg.origin(*cond) {
                    let sc = vec![SideCondition::BranchPredConst {
                        pred: oc,
                        val: true,
                    }];
                    sink.alias(*t_val, AxiomId::SelectConst, sc);
                }
            } else {
                if let Some((err_ec, neg_true)) = match_zigzag_cond(eg, *cond) {
                    let (neg_br, pos_br) = if neg_true {
                        (*t_val, *f_val)
                    } else {
                        (*f_val, *t_val)
                    };
                    let derr = eg.domain(err_ec);
                    if derr.lo >= -128
                        && derr.hi <= 127
                        && match_scaled_two(eg, pos_br, err_ec)
                        && match_neg_zigzag_arm(eg, neg_br, err_ec)
                        && let Some(oerr) = eg.origin(err_ec)
                    {
                        let sh = i64::from(ty.bits().max(1)) - 1;
                        let lhs =
                            RhsTree::bin(Op::Shl, RhsTree::ec(err_ec), RhsTree::ci(ElemTy::I64, 1));
                        let rhs = RhsTree::bin(
                            Op::Shr,
                            RhsTree::ec(err_ec),
                            RhsTree::ci(ElemTy::I64, sh),
                        );
                        let zz = RhsTree::bin(Op::BitXor, Box::new(lhs), Box::new(rhs));
                        let sc = vec![SideCondition::InRange {
                            node: oerr,
                            lo: -128,
                            hi: 127,
                        }];
                        sink.tree(
                            eg.domain(cid).meet(ValueDomain::range(0, 255)),
                            zz,
                            AxiomId::ZigzagEncode,
                            sc,
                        );
                    }
                }
                if let Some(ccls) = eg.classes[eg.find(*cond)].as_ref() {
                    for cn in &ccls.nodes {
                        if let ENode::Op(Op::Cmp(CmpKind::Lt, d1, z)) = cn
                            && eg.const_of(*z) == Some(0)
                            && eg.classes[eg.find(*t_val)]
                                .as_ref()
                                .is_some_and(|t| t.nodes.contains(&ENode::Op(Op::Neg(*d1))))
                            && eg.find(*f_val) == eg.find(*d1)
                        {
                            let (ax, sc) = find_u8_in_range_sc(eg, *d1)
                                .map_or((AxiomId::CseIdentical, vec![]), |s| {
                                    (AxiomId::PaethAbsDiff, vec![s])
                                });
                            sink.tree(eg.domain(cid), RhsTree::Leaf(Op::Abs(*d1)), ax, sc);
                        }
                    }
                }
            }
        }
        Op::Max(a, b) if ty.is_signed() => {
            for (d_cand, neg_cand) in [(*a, *b), (*b, *a)] {
                if eg.classes[eg.find(neg_cand)]
                    .as_ref()
                    .is_some_and(|n| n.nodes.contains(&ENode::Op(Op::Neg(d_cand))))
                {
                    let (ax, sc) = find_u8_in_range_sc(eg, d_cand)
                        .map_or((AxiomId::CseIdentical, vec![]), |s| {
                            (AxiomId::PaethAbsDiff, vec![s])
                        });
                    sink.tree(eg.domain(cid), RhsTree::Leaf(Op::Abs(d_cand)), ax, sc);
                }
            }
        }
        Op::Cast { val, to, .. } => {
            let dv = eg.domain(*val);
            if let Some(ov) = eg.origin(*val) {
                if *to == ElemTy::U16 && dv.lo >= 0 && dv.hi <= 65_535 {
                    let sc = vec![SideCondition::InRange {
                        node: ov,
                        lo: 0,
                        hi: 65_535,
                    }];
                    sink.alias(*val, AxiomId::VpackusdwSafe, sc);
                } else if *to == ElemTy::U8 && dv.lo >= 0 && dv.hi <= 255 {
                    let sc = vec![SideCondition::InRange {
                        node: ov,
                        lo: 0,
                        hi: 255,
                    }];
                    sink.alias(*val, AxiomId::VpackuswbSafe, sc);
                }
            }
        }
        _ => arith::match_arith_op(eg, op, &mut sink),
    }
}
