//! Fallin single-pass acyclic e-graph (`aegraph_elab`) with immutable `Union`
//! nodes and lexical dominance-scoped `ScopedMap` cost-guided elaboration.

pub mod elab;
pub mod scoped_map;
pub mod union;

pub use elab::{elaborate_function, elaborate_function_with_config};
pub use scoped_map::{ScopedKey, ScopedMap};
pub use union::{
    BestPlan, EValId, EValKind, RegionDominance, UnionDag, eval_to_op_id, op_id_to_eval,
};

use std::collections::BTreeSet;

use crate::ir::{DangerSignal, ElemTy, Function, Node, NodeId, Op};

/// Configuration flags for single-pass `aegraph_elab`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElabConfig {
    pub max_rewrite_depth: u8,
    pub enable_hoisting: bool,
    pub enable_algebraic_unions: bool,
}

impl Default for ElabConfig {
    fn default() -> Self {
        Self {
            max_rewrite_depth: 4,
            enable_hoisting: true,
            enable_algebraic_unions: true,
        }
    }
}

/// Summary and elaborated function produced by [`elaborate_function`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElabReport {
    pub func: Function,
    pub orig_cost: u64,
    pub elab_cost: u64,
    pub pure_hoisted_count: usize,
    pub guarded_hoisted_count: usize,
    pub cse_hits: usize,
    pub unions_created: usize,
    pub dce_eliminated: usize,
}

/// Explicit region-weighted cost model score for `func`.
///
/// Each node contributes `op_self_cost(op) * region_weight(region)`, where each
/// enclosing `Theta` loop multiplies weight by `8`.
#[must_use]
pub fn cost_model(func: &Function) -> u64 {
    let dom = RegionDominance::from_function(func).ok();
    let mut total = 0u64;
    for (rid, reg) in func.regions.iter().enumerate() {
        let w = dom.as_ref().map_or(1, |d| d.region_weight(rid));
        for &nid in &reg.nodes {
            if let Some(node) = func.nodes.get(nid) {
                total = total.saturating_add(op_self_cost(&node.op).saturating_mul(w));
            }
        }
    }
    total
}

/// Explicit per-operation self-cost used by cost-guided elaboration.
#[must_use]
pub const fn op_self_cost(op: &Op) -> u64 {
    if matches!(op, Op::Div(..) | Op::Rem(..)) {
        return 64;
    }
    if !op.is_pure() {
        return match op {
            Op::Gamma { .. } | Op::Theta { .. } => 0,
            Op::SafetyAssert { .. } | Op::HostEffect { .. } | Op::CheckGen { .. } => 16,
            _ => 8,
        };
    }
    if matches!(op, Op::BoundsCheck { .. }) {
        return 16;
    }
    if matches!(op, Op::FSqrt(_)) {
        return 8;
    }
    if matches!(op, Op::Mul(..) | Op::BarrettDiv { .. }) {
        return 6;
    }
    if matches!(
        op,
        Op::Popcnt(_)
            | Op::Tzcnt(_)
            | Op::Lzcnt(_)
            | Op::Fma(..)
            | Op::MersenneRem { .. }
            | Op::Broadcast { .. }
            | Op::Shuffle { .. }
    ) {
        return 4;
    }
    if matches!(
        op,
        Op::RegionArg { .. }
            | Op::ConstInt(_)
            | Op::ConstF32(_)
            | Op::MemInit
            | Op::BufPtr(_)
            | Op::SliceLen(_)
            | Op::Project { .. }
    ) {
        return if matches!(op, Op::RegionArg { .. }) {
            0
        } else {
            1
        };
    }
    2
}

/// Canonicalizes commutative pure integer/float binary ops by sorting operands.
#[must_use]
pub fn canonicalize_pure_op(op: &Op) -> Op {
    let mut cloned = op.clone();
    match &mut cloned {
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
    cloned
}

pub(crate) fn is_cheap_remat_op(op: &Op, is_const_operand: impl Fn(NodeId) -> bool) -> bool {
    match op {
        Op::ConstInt(_) | Op::ConstF32(_) | Op::BufPtr(_) | Op::SliceLen(_) => true,
        Op::Cast { .. } | Op::BitNot(_) | Op::Neg(_) => true,
        Op::Add(a, b)
        | Op::Sub(a, b)
        | Op::BitAnd(a, b)
        | Op::BitOr(a, b)
        | Op::BitXor(a, b)
        | Op::Shl(a, b)
        | Op::Shr(a, b)
        | Op::Ushr(a, b) => is_const_operand(*a) || is_const_operand(*b),
        _ => false,
    }
}

pub(crate) fn is_anchored_node(
    node: &Node,
    operands_have_mem_or_ptr: bool,
    is_guard: bool,
) -> bool {
    !node.op.is_pure()
        || matches!(node.op, Op::RegionArg { .. } | Op::Project { .. })
        || matches!(node.ty, ElemTy::MemToken | ElemTy::Ptr)
        || node.checked_overflow
        || operands_have_mem_or_ptr
        || is_guard
        || matches!(
            node.op,
            Op::Div(..)
                | Op::Rem(..)
                | Op::Shl(..)
                | Op::Shr(..)
                | Op::Ushr(..)
                | Op::BoundsCheck { .. }
                | Op::MemInit
        )
}

pub(crate) fn collect_guard_nodes(func: &Function) -> Result<BTreeSet<NodeId>, DangerSignal> {
    let mut guards = BTreeSet::new();
    for (rid, reg) in func.regions.iter().enumerate() {
        for (&op_id, &gid) in &reg.proof_guards {
            if !func.guard_dominates(rid, gid, op_id) {
                return Err(DangerSignal::HoistedPastGuard {
                    node: op_id,
                    guard: gid,
                    region: rid,
                });
            }
            guards.insert(op_id);
            guards.insert(gid);
        }
    }
    Ok(guards)
}
