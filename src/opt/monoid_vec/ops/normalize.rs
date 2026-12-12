//! Algebraic pre-classification normalizer for RVSDG monoid `Theta` loops.
//!
//! Guarantees `[opt_passes, classify] == 0` via idempotent, semantics-preserving
//! canonicalization:
//! 1. Dead algebraic copy / identity collapsing (`Cast(T -> T)`, `+ 0`, `| 0`, `^ 0`, `* 1`, `<< 0`),
//! 2. Inequality bound normalization (`a > b` -> `b < a`, `a >= b` -> `b <= a`) and
//!    canonical `Eq`/`Ne` operand ordering,
//! 3. Structural commutative operand canonicalization (`Add`, `Mul`, `BitAnd`,
//!    `BitOr`, `BitXor`, `Min`, `Max`),
//! 4. Associative `Theta` accumulator-chain reassociation (`(acc op x) op y` -> `acc op (x op y)`).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, Function, NodeId, Op, RegionId, RegionKind};

use crate::opt::ir_util::{collect_protected_nodes, count_global_uses, remap_op_ids};

use crate::monoid::{WhyNotMonoid, const_i64, dag_references_node};

const MAX_NORM_ROUNDS: usize = 8;

/// Validates `func` and returns an algebraically normalized clone.
pub(super) fn normalized_valid_fn(func: &Function) -> Result<Function, WhyNotMonoid> {
    if func.validate().is_err() {
        return Err(WhyNotMonoid::InvalidFunction);
    }
    let mut norm = func.clone();
    let _ = normalize_monoid_theta_ir(&mut norm);
    Ok(norm)
}

/// Canonicalizes commutative/associative operands, loop-bound comparisons,
/// and redundant identity copies in-place. Returns the total number of
/// discrete normalizations applied (guaranteed `0` on a second call).
pub fn normalize_monoid_theta_ir(func: &mut Function) -> usize {
    if func.validate().is_err() {
        return 0;
    }

    let protected = collect_protected_nodes(func);
    let mut total_edits = 0usize;

    for _ in 0..MAX_NORM_ROUNDS {
        let mut edits = 0usize;
        edits += collapse_identity_copies(func, &protected);
        edits += canonicalize_ops_and_cmps(func);
        edits += reassociate_theta_accumulators(func, &protected);
        total_edits += edits;
        if edits == 0 {
            break;
        }
    }

    total_edits
}

use crate::opt::ir_util::resolve_subst;

fn is_const_val(func: &Function, nid: NodeId, target: i64) -> bool {
    const_i64(func, nid) == Some(target)
}

fn collapse_identity_copies(func: &mut Function, protected: &BTreeSet<NodeId>) -> usize {
    let mut subst: BTreeMap<NodeId, NodeId> = BTreeMap::new();
    for rid in 0..func.regions.len() {
        let node_ids = func.regions[rid].nodes.clone();
        for nid in node_ids {
            if protected.contains(&nid) {
                continue;
            }
            let node = &func.nodes[nid];
            if node.ty.is_float() {
                continue;
            }
            let cand = match node.op {
                Op::Cast { val, to, .. } => {
                    let v = resolve_subst(&subst, val);
                    (func.nodes[v].ty == to).then_some(v)
                }
                Op::Add(a, b) if !node.checked_overflow => {
                    let (ra, rb) = (resolve_subst(&subst, a), resolve_subst(&subst, b));
                    if is_const_val(func, rb, 0) && func.nodes[ra].ty == node.ty {
                        Some(ra)
                    } else if is_const_val(func, ra, 0) && func.nodes[rb].ty == node.ty {
                        Some(rb)
                    } else {
                        None
                    }
                }
                Op::Sub(a, b) if !node.checked_overflow => {
                    let (ra, rb) = (resolve_subst(&subst, a), resolve_subst(&subst, b));
                    (is_const_val(func, rb, 0) && func.nodes[ra].ty == node.ty).then_some(ra)
                }
                Op::Mul(a, b) if !node.checked_overflow => {
                    let (ra, rb) = (resolve_subst(&subst, a), resolve_subst(&subst, b));
                    if is_const_val(func, rb, 1) && func.nodes[ra].ty == node.ty {
                        Some(ra)
                    } else if is_const_val(func, ra, 1) && func.nodes[rb].ty == node.ty {
                        Some(rb)
                    } else {
                        None
                    }
                }
                Op::BitOr(a, b) | Op::BitXor(a, b) => {
                    let (ra, rb) = (resolve_subst(&subst, a), resolve_subst(&subst, b));
                    if is_const_val(func, rb, 0) && func.nodes[ra].ty == node.ty {
                        Some(ra)
                    } else if is_const_val(func, ra, 0) && func.nodes[rb].ty == node.ty {
                        Some(rb)
                    } else {
                        None
                    }
                }
                Op::Shl(a, b) | Op::Shr(a, b) | Op::Ushr(a, b) => {
                    let (ra, rb) = (resolve_subst(&subst, a), resolve_subst(&subst, b));
                    (is_const_val(func, rb, 0) && func.nodes[ra].ty == node.ty).then_some(ra)
                }
                _ => None,
            };
            if let Some(target) = cand
                && target != nid
            {
                subst.insert(nid, target);
            }
        }
    }

    if subst.is_empty() {
        return 0;
    }

    let mut edits = 0usize;
    for node in &mut func.nodes {
        edits += remap_op_ids(&mut node.op, |id| resolve_subst(&subst, id));
    }
    for reg in &mut func.regions {
        for r in &mut reg.results {
            let nr = resolve_subst(&subst, *r);
            if nr != *r {
                *r = nr;
                edits += 1;
            }
        }
    }

    let uses = count_global_uses(func);
    for reg in &mut func.regions {
        let before = reg.nodes.len();
        reg.nodes
            .retain(|&nid| !(subst.contains_key(&nid) && uses[nid] == 0));
        edits += before.saturating_sub(reg.nodes.len());
    }
    edits
}

/// Computes a deterministic, `NodeId`-independent structural ordering key
/// so commutative operands always converge to one canonical order.
fn canon_node_key(func: &Function, nid: NodeId, depth: u8) -> (u8, i64, u64) {
    let Some(node) = func.nodes.get(nid) else {
        return (255, 0, 0);
    };
    let (rank, primary) = match node.op {
        Op::RegionArg { region, index } => (0u8, ((region as i64) << 16) | (index as i64)),
        Op::SliceLen(b) => (1, i64::from(b)),
        Op::BufPtr(b) => (2, i64::from(b)),
        Op::Load { buf, .. } => (3, i64::from(buf)),
        Op::Project { index, .. } => (4, index as i64),
        Op::Cmp(ck, _, _) => (5, ck as i64),
        Op::ConstInt(c) => (7, c),
        Op::ConstF32(bits) => (7, i64::from(bits)),
        _ => (6, op_discriminant_tag(&node.op)),
    };
    if depth >= 3 {
        return (rank, primary, 0);
    }
    let mut ops = Vec::new();
    node.op.operands(&mut ops);
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ u64::from(rank);
    h = h.wrapping_mul(0x0100_0000_01b3) ^ (primary as u64);
    for child in ops {
        let ck = canon_node_key(func, child, depth + 1);
        h = h.wrapping_mul(0x0100_0000_01b3) ^ u64::from(ck.0);
        h = h.wrapping_mul(0x0100_0000_01b3) ^ (ck.1 as u64);
        h = h.wrapping_mul(0x0100_0000_01b3) ^ ck.2;
    }
    (rank, primary, h)
}

const fn op_discriminant_tag(op: &Op) -> i64 {
    match op {
        Op::Add(..) => 10,
        Op::Sub(..) => 11,
        Op::Mul(..) => 12,
        Op::Div(..) => 13,
        Op::Rem(..) => 14,
        Op::Shl(..) => 15,
        Op::Shr(..) => 16,
        Op::Ushr(..) => 17,
        Op::BitAnd(..) => 18,
        Op::BitOr(..) => 19,
        Op::BitXor(..) => 20,
        Op::BitNot(..) => 21,
        Op::Neg(..) => 22,
        Op::Popcnt(..) => 23,
        Op::Tzcnt(..) => 24,
        Op::Lzcnt(..) => 25,
        Op::Select { .. } => 26,
        Op::Cast { to, .. } => 30 + (to.bits() as i64),
        Op::Min(..) => 27,
        Op::Max(..) => 28,
        Op::BoundsCheck { .. } => 29,
        _ => 99,
    }
}

fn canonicalize_ops_and_cmps(func: &mut Function) -> usize {
    let mut edits = 0usize;
    for nid in 0..func.nodes.len() {
        let is_float = func.nodes[nid].ty.is_float();
        let new_op = match func.nodes[nid].op {
            Op::Cmp(CmpKind::Ugt, l, r) => Some(Op::Cmp(CmpKind::Ult, r, l)),
            Op::Cmp(CmpKind::Gt, l, r) => Some(Op::Cmp(CmpKind::Lt, r, l)),
            Op::Cmp(CmpKind::Uge, l, r) => Some(Op::Cmp(CmpKind::Ule, r, l)),
            Op::Cmp(CmpKind::Ge, l, r) => Some(Op::Cmp(CmpKind::Le, r, l)),
            Op::Cmp(ck @ (CmpKind::Eq | CmpKind::Ne), l, r)
                if canon_node_key(func, l, 0) > canon_node_key(func, r, 0) =>
            {
                Some(Op::Cmp(ck, r, l))
            }
            Op::Add(a, b)
                if !is_float && canon_node_key(func, a, 0) > canon_node_key(func, b, 0) =>
            {
                Some(Op::Add(b, a))
            }
            Op::Mul(a, b)
                if !is_float && canon_node_key(func, a, 0) > canon_node_key(func, b, 0) =>
            {
                Some(Op::Mul(b, a))
            }
            Op::BitAnd(a, b)
                if !is_float && canon_node_key(func, a, 0) > canon_node_key(func, b, 0) =>
            {
                Some(Op::BitAnd(b, a))
            }
            Op::BitOr(a, b)
                if !is_float && canon_node_key(func, a, 0) > canon_node_key(func, b, 0) =>
            {
                Some(Op::BitOr(b, a))
            }
            Op::BitXor(a, b)
                if !is_float && canon_node_key(func, a, 0) > canon_node_key(func, b, 0) =>
            {
                Some(Op::BitXor(b, a))
            }
            Op::Min(a, b)
                if !is_float && canon_node_key(func, a, 0) > canon_node_key(func, b, 0) =>
            {
                Some(Op::Min(b, a))
            }
            Op::Max(a, b)
                if !is_float && canon_node_key(func, a, 0) > canon_node_key(func, b, 0) =>
            {
                Some(Op::Max(b, a))
            }
            _ => None,
        };
        if let Some(op) = new_op {
            func.nodes[nid].op = op;
            edits += 1;
        }
    }
    edits
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AssocBinOp {
    Add,
    BitOr,
    BitAnd,
    BitXor,
}

impl AssocBinOp {
    fn from_op(op: &Op) -> Option<(Self, NodeId, NodeId)> {
        match *op {
            Op::Add(a, b) => Some((Self::Add, a, b)),
            Op::BitOr(a, b) => Some((Self::BitOr, a, b)),
            Op::BitAnd(a, b) => Some((Self::BitAnd, a, b)),
            Op::BitXor(a, b) => Some((Self::BitXor, a, b)),
            _ => None,
        }
    }

    fn build(self, a: NodeId, b: NodeId) -> Op {
        match self {
            Self::Add => Op::Add(a, b),
            Self::BitOr => Op::BitOr(a, b),
            Self::BitAnd => Op::BitAnd(a, b),
            Self::BitXor => Op::BitXor(a, b),
        }
    }
}

fn reassociate_theta_accumulators(func: &mut Function, protected: &BTreeSet<NodeId>) -> usize {
    let mut edits = 0usize;
    let uses = count_global_uses(func);

    for rid in 0..func.regions.len() {
        if !matches!(func.regions[rid].kind, RegionKind::ThetaBody { .. }) {
            continue;
        }
        let mut mut_args = Vec::new();
        for (slot, &arg) in func.regions[rid].arguments.iter().enumerate() {
            if !func.nodes[arg].ty.is_mem_token()
                && func.regions[rid].results.get(slot + 1) != Some(&arg)
            {
                mut_args.push(arg);
            }
        }
        if mut_args.is_empty() {
            continue;
        }

        let node_list = func.regions[rid].nodes.clone();
        for outer_id in node_list {
            if protected.contains(&outer_id)
                || func.nodes[outer_id].checked_overflow
                || func.nodes[outer_id].ty.is_float()
            {
                continue;
            }
            if AssocBinOp::from_op(&func.nodes[outer_id].op).is_none() {
                continue;
            }
            for &tb_acc in &mut_args {
                if try_pull_acc_left(func, rid, outer_id, tb_acc, &uses, protected) {
                    edits += 1;
                    break;
                }
            }
        }
    }
    edits
}

fn try_pull_acc_left(
    func: &mut Function,
    rid: RegionId,
    outer_id: NodeId,
    tb_acc: NodeId,
    uses: &[usize],
    protected: &BTreeSet<NodeId>,
) -> bool {
    let Some((kind, a, b)) = AssocBinOp::from_op(&func.nodes[outer_id].op) else {
        return false;
    };
    if a == tb_acc || b == tb_acc {
        return false;
    }
    let outer_ty = func.nodes[outer_id].ty;
    for (inner_id, other_id) in [(a, b), (b, a)] {
        if func.nodes[inner_id].region != rid
            || uses[inner_id] != 1
            || protected.contains(&inner_id)
            || func.nodes[inner_id].checked_overflow
            || func.nodes[inner_id].ty != outer_ty
        {
            continue;
        }
        let Some((ikind, ia, ib)) = AssocBinOp::from_op(&func.nodes[inner_id].op) else {
            continue;
        };
        if ikind != kind || dag_references_node(func, other_id, tb_acc) {
            continue;
        }
        let z = if ia == tb_acc && !dag_references_node(func, ib, tb_acc) {
            ib
        } else if ib == tb_acc && !dag_references_node(func, ia, tb_acc) {
            ia
        } else {
            continue;
        };

        let (lz, rz) = if canon_node_key(func, z, 0) > canon_node_key(func, other_id, 0) {
            (other_id, z)
        } else {
            (z, other_id)
        };
        func.nodes[inner_id].op = kind.build(lz, rz);
        let (la, ra) = if canon_node_key(func, tb_acc, 0) > canon_node_key(func, inner_id, 0) {
            (inner_id, tb_acc)
        } else {
            (tb_acc, inner_id)
        };
        func.nodes[outer_id].op = kind.build(la, ra);
        move_node_before(&mut func.regions[rid].nodes, inner_id, outer_id);
        return true;
    }
    false
}

fn move_node_before(nodes: &mut Vec<NodeId>, target: NodeId, anchor: NodeId) {
    let Some(t_pos) = nodes.iter().position(|&id| id == target) else {
        return;
    };
    let Some(a_pos) = nodes.iter().position(|&id| id == anchor) else {
        return;
    };
    if t_pos < a_pos {
        return;
    }
    let val = nodes.remove(t_pos);
    let new_a_pos = nodes
        .iter()
        .position(|&id| id == anchor)
        .unwrap_or(nodes.len());
    nodes.insert(new_a_pos, val);
}
