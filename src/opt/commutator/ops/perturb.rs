//! Deterministic `SplitMix64` PRNG and semantics-preserving RVSDG IR
//! perturbations (`a op b <-> b op a`, `i < n <-> n > i`, dead identity copies,
//! and associative accumulator reassociation).

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionKind};

use crate::opt::ir_util::count_global_uses;

/// Deterministic SplitMix64 PRNG for audit generation and perturbation.
pub(crate) struct SplitMix64 {
    inner: crate::tv::fuzz_rvsdg::SplitMix64,
}

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            inner: crate::tv::fuzz_rvsdg::SplitMix64::new(seed ^ 0x9e37_79b9_7f4a_7c15),
        }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }

    pub(crate) fn next_bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    pub(crate) fn next_usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }
}

/// Applies semantics-preserving perturbations (operand swaps, bound flips,
/// identity copy injection, and associative accumulator reassociation) to `func`.
pub(crate) fn perturb_monoid_function(func: &Function, rng: &mut SplitMix64) -> Function {
    let mut out = func.clone();

    for nid in 0..out.nodes.len() {
        let is_float = out.nodes[nid].ty.is_float();
        let new_op = match out.nodes[nid].op {
            Op::Cmp(CmpKind::Ult, l, r) if rng.next_bool() => Some(Op::Cmp(CmpKind::Ugt, r, l)),
            Op::Cmp(CmpKind::Lt, l, r) if rng.next_bool() => Some(Op::Cmp(CmpKind::Gt, r, l)),
            Op::Cmp(CmpKind::Ugt, l, r) if rng.next_bool() => Some(Op::Cmp(CmpKind::Ult, r, l)),
            Op::Cmp(CmpKind::Gt, l, r) if rng.next_bool() => Some(Op::Cmp(CmpKind::Lt, r, l)),
            Op::Cmp(ck @ (CmpKind::Eq | CmpKind::Ne), l, r) if rng.next_bool() => {
                Some(Op::Cmp(ck, r, l))
            }
            Op::Add(a, b) if !is_float && rng.next_bool() => Some(Op::Add(b, a)),
            Op::Mul(a, b) if !is_float && rng.next_bool() => Some(Op::Mul(b, a)),
            Op::BitAnd(a, b) if !is_float && rng.next_bool() => Some(Op::BitAnd(b, a)),
            Op::BitOr(a, b) if !is_float && rng.next_bool() => Some(Op::BitOr(b, a)),
            Op::BitXor(a, b) if !is_float && rng.next_bool() => Some(Op::BitXor(b, a)),
            Op::Min(a, b) if !is_float && rng.next_bool() => Some(Op::Min(b, a)),
            Op::Max(a, b) if !is_float && rng.next_bool() => Some(Op::Max(b, a)),
            _ => None,
        };
        if let Some(op) = new_op {
            out.nodes[nid].op = op;
        }
    }

    // Inject identity copy / +0 / |0 on Theta back-edges and associative reassociation.
    for rid in 0..out.regions.len() {
        if !matches!(out.regions[rid].kind, RegionKind::ThetaBody { .. }) {
            continue;
        }
        let res_len = out.regions[rid].results.len();
        for slot_plus_one in 1..res_len {
            let res_id = out.regions[rid].results[slot_plus_one];
            let arg_id = out.regions[rid].arguments[slot_plus_one - 1];
            if res_id == arg_id {
                continue;
            }
            let ty = out.nodes[res_id].ty;
            if !ty.is_int() || ty == ElemTy::Bool {
                continue;
            }
            if rng.next_bool() {
                let c0 = out.push_node(rid, ty, Op::ConstInt(0));
                let wrapped = if rng.next_bool() {
                    out.push_node(rid, ty, Op::Add(c0, res_id))
                } else {
                    out.push_node(
                        rid,
                        ty,
                        Op::Cast {
                            val: res_id,
                            to: ty,
                            signed: !ty.is_unsigned(),
                        },
                    )
                };
                out.regions[rid].results[slot_plus_one] = wrapped;
            }
            if rng.next_bool() {
                maybe_split_assoc_update(&mut out, rid, slot_plus_one, arg_id);
            }
        }
    }

    out
}

fn maybe_split_assoc_update(func: &mut Function, rid: usize, res_slot: usize, tb_acc: NodeId) {
    let res_id = func.regions[rid].results[res_slot];
    if func.nodes[res_id].region != rid || func.nodes[res_id].checked_overflow {
        return;
    }
    let ty = func.nodes[res_id].ty;
    if !ty.is_int() || ty == ElemTy::Bool {
        return;
    }
    let uses = count_global_uses(func);
    match func.nodes[res_id].op {
        Op::Add(a, b) if a == tb_acc => {
            if let Op::Add(x, y) = func.nodes[b].op
                && func.nodes[b].region == rid
                && !func.nodes[b].checked_overflow
                && func.nodes[b].ty == ty
                && uses[b] == 1
            {
                let t = func.push_node(rid, ty, Op::Add(tb_acc, x));
                let r = func.push_node(rid, ty, Op::Add(y, t));
                func.regions[rid].results[res_slot] = r;
            }
        }
        Op::BitXor(a, b) if a == tb_acc => {
            if let Op::BitXor(x, y) = func.nodes[b].op
                && func.nodes[b].region == rid
                && func.nodes[b].ty == ty
                && uses[b] == 1
            {
                let t = func.push_node(rid, ty, Op::BitXor(x, tb_acc));
                let r = func.push_node(rid, ty, Op::BitXor(t, y));
                func.regions[rid].results[res_slot] = r;
            }
        }
        _ => {}
    }
}
