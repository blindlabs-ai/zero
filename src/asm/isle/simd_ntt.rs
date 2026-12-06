//! Montgomery reduction, branchless modulo-Q conditional select, and
//! cross-chunk constant hoisting for `VecI64x4` unrolled SIMD lowering.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{AluKind, CmpKind, ElemTy, Function, MachineOperand, NodeId, Op, PhysReg};

use super::basis::{collect_same_binary, collect_same_select, uniform_const};
use super::patterns::{LoweredOp, SelectedClass};
use super::simd::{PackedOutput, SimdLowerEnv, VecBuildCtx, collect_dag_nodes, infer_expr_domain};
use super::simd_match::{match_vec_group, push_broadcast_imm};

pub(super) fn collect_repeated_consts(
    func: &Function,
    outputs: &[PackedOutput],
    max_hoist: usize,
) -> Vec<i64> {
    if max_hoist == 0 || outputs.is_empty() {
        return Vec::new();
    }
    let mut visited = BTreeSet::new();
    let mut order = Vec::new();
    for out in outputs {
        for &r in &out.lane_roots {
            collect_dag_nodes(func, r, &mut visited, &mut order);
        }
    }
    let mut shift_counts = BTreeSet::new();
    for &nid in &order {
        if let Op::Shl(_, sh) | Op::Shr(_, sh) | Op::Ushr(_, sh) = func.nodes[nid].op {
            shift_counts.insert(sh);
        }
    }
    let mut non_shift_uses: BTreeMap<i64, usize> = BTreeMap::new();
    for &nid in &order {
        if shift_counts.contains(&nid) {
            continue;
        }
        let mut ops = Vec::new();
        func.nodes[nid].op.operands(&mut ops);
        for op in ops {
            if let Op::ConstInt(c) = func.nodes[op].op {
                *non_shift_uses.entry(c).or_insert(0) += 1;
            }
        }
    }
    let mut ranked: Vec<(usize, i64)> = non_shift_uses
        .into_iter()
        .filter(|&(c, cnt)| c != 0 && cnt >= 2)
        .map(|(c, cnt)| (cnt, c))
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked.into_iter().take(max_hoist).map(|(_, c)| c).collect()
}

fn eval_const_i64(func: &Function, nid: NodeId) -> Option<i64> {
    match func.nodes[nid].op {
        Op::ConstInt(c) => Some(c),
        Op::Cast { val, to, .. } => {
            let inner = eval_const_i64(func, val)?;
            Some(to.cast_i64(inner))
        }
        Op::Shr(v, s) => {
            let sh = eval_const_i64(func, s)?;
            let inner = eval_const_i64(func, v)?;
            if sh == 32
                && let Op::Shl(base, s2) = func.nodes[v].op
                && eval_const_i64(func, s2) == Some(32)
            {
                let b = eval_const_i64(func, base)?;
                return Some(i64::from((b << 32) as i32));
            }
            Some(inner >> (sh & 63))
        }
        Op::Shl(v, s) => {
            let inner = eval_const_i64(func, v)?;
            let sh = eval_const_i64(func, s)?;
            Some(inner.wrapping_shl((sh & 63) as u32))
        }
        Op::BitAnd(a, b) => {
            let ca = eval_const_i64(func, a)?;
            let cb = eval_const_i64(func, b)?;
            Some(ca & cb)
        }
        _ => None,
    }
}

fn unwrap_sext32(func: &Function, nid: NodeId) -> NodeId {
    match func.nodes[nid].op {
        Op::Shr(shl_n, sh_n) if eval_const_i64(func, sh_n) == Some(32) => {
            if let Op::Shl(inner, sh2) = func.nodes[shl_n].op
                && eval_const_i64(func, sh2) == Some(32)
            {
                return inner;
            }
            nid
        }
        Op::Cast {
            val,
            to: ElemTy::I64 | ElemTy::U64,
            signed: true,
        } if func.nodes[val].ty == ElemTy::I32 => val,
        _ => nid,
    }
}

fn unwrap_low32(func: &Function, nid: NodeId) -> NodeId {
    let inner = unwrap_sext32(func, nid);
    match func.nodes[inner].op {
        Op::Cast {
            val,
            to: ElemTy::I32 | ElemTy::U32,
            ..
        } => val,
        Op::BitAnd(a, b) => {
            if eval_const_i64(func, b) == Some(0xFFFF_FFFF) {
                a
            } else if eval_const_i64(func, a) == Some(0xFFFF_FFFF) {
                b
            } else {
                inner
            }
        }
        _ => inner,
    }
}

use super::simd_match::push_vec_alu;

fn push_mul_u32_pair(ctx: &mut VecBuildCtx, lhs: PhysReg, rhs: PhysReg) -> Option<PhysReg> {
    let dst = ctx.alloc_vec()?;
    let op = LoweredOp::SimdMulI64Lo32 {
        dst,
        lhs,
        rhs: MachineOperand::Reg(rhs),
        both_u32: true,
    };
    ctx.emit(op, SelectedClass::VecI64x4, None);
    Some(dst)
}

fn match_zero_cmp_lt(func: &Function, cond: NodeId) -> Option<(NodeId, bool)> {
    let Op::Cmp(ck, a, b) = func.nodes[cond].op else {
        return None;
    };
    match (ck, eval_const_i64(func, a), eval_const_i64(func, b)) {
        (CmpKind::Lt, _, Some(0)) => Some((a, true)),
        (CmpKind::Gt, Some(0), _) => Some((b, true)),
        (CmpKind::Ge, _, Some(0)) => Some((a, false)),
        (CmpKind::Le, Some(0), _) => Some((b, false)),
        _ => None,
    }
}

fn match_add_const(func: &Function, nid: NodeId) -> Option<(NodeId, i64)> {
    let Op::Add(a, b) = func.nodes[nid].op else {
        return None;
    };
    if let Some(c) = eval_const_i64(func, b) {
        Some((a, c))
    } else if let Some(c) = eval_const_i64(func, a) {
        Some((b, c))
    } else {
        None
    }
}

fn match_sub_const(func: &Function, nid: NodeId) -> Option<(NodeId, i64)> {
    let Op::Sub(a, b) = func.nodes[nid].op else {
        return None;
    };
    eval_const_i64(func, b).map(|c| (a, c))
}

fn match_ge_q_cmp(func: &Function, cond: NodeId, q: i64) -> Option<(NodeId, bool)> {
    let Op::Cmp(ck, a, b) = func.nodes[cond].op else {
        return None;
    };
    let ca = eval_const_i64(func, a);
    let cb = eval_const_i64(func, b);
    match (ck, ca, cb) {
        (CmpKind::Ge, _, Some(v)) if v == q => Some((a, true)),
        (CmpKind::Le, Some(v), _) if v == q => Some((b, true)),
        (CmpKind::Lt, _, Some(v)) if v == q => Some((a, false)),
        (CmpKind::Gt, Some(v), _) if v == q => Some((b, false)),
        (CmpKind::Gt, _, Some(v)) if v == q - 1 => Some((a, true)),
        (CmpKind::Lt, Some(v), _) if v == q - 1 => Some((b, true)),
        (CmpKind::Le, _, Some(v)) if v == q - 1 => Some((a, false)),
        (CmpKind::Ge, Some(v), _) if v == q - 1 => Some((b, false)),
        _ => None,
    }
}

fn match_montgomery_mr(func: &Function, mr_id: NodeId, expected_q: i64) -> Option<(NodeId, i64)> {
    let Op::Shr(diff_id, sh_id) = func.nodes[mr_id].op else {
        return None;
    };
    if eval_const_i64(func, sh_id) != Some(32) {
        return None;
    }
    let Op::Sub(a_id, prod_q_id) = func.nodes[diff_id].op else {
        return None;
    };
    let Op::Mul(m0, m1) = func.nodes[prod_q_id].op else {
        return None;
    };
    let t_lo_id = if eval_const_i64(func, m1) == Some(expected_q) {
        m0
    } else if eval_const_i64(func, m0) == Some(expected_q) {
        m1
    } else {
        return None;
    };
    let t_lo_inner = unwrap_sext32(func, t_lo_id);
    let Op::Mul(ka, kb) = func.nodes[t_lo_inner].op else {
        return None;
    };
    let (a_cand, k_val) = if let Some(k) = eval_const_i64(func, kb) {
        (ka, k)
    } else if let Some(k) = eval_const_i64(func, ka) {
        (kb, k)
    } else {
        return None;
    };
    if unwrap_low32(func, a_cand) != a_id {
        return None;
    }
    let k_u32 = i64::from(k_val as u32);
    Some((a_id, k_u32))
}

/// Attempts to lower `Select(cond, ...)` in `VecI64x4` as either:
/// 1) Branchless Montgomery reduction `if mr < 0 { mr + Q } else { mr }`, or
/// 2) Branchless modulo-Q normalization (`x < 0 ? x + Q : x` or `sum >= Q ? sum - Q : sum`).
pub(super) fn try_match_i64_mod_select(
    env: SimdLowerEnv<'_>,
    ctx: &mut VecBuildCtx,
    ids: &[NodeId],
    class: SelectedClass,
    lane_base: usize,
) -> Option<PhysReg> {
    if class != SelectedClass::VecI64x4 {
        return None;
    }
    let (func, safety) = (env.func, env.safety);
    let (conds, ts, fs) = collect_same_select(func, ids)?;
    let lanes = ids.len() as u8;

    let mut mr_ids = Vec::with_capacity(ids.len());
    let mut a_ids = Vec::with_capacity(ids.len());
    let mut q_val: Option<i64> = None;
    let mut k_val: Option<i64> = None;
    let mut all_mont = true;
    for i in 0..ids.len() {
        let Some((mr, lt_is_true)) = match_zero_cmp_lt(func, conds[i]) else {
            all_mont = false;
            break;
        };
        let (add_br, direct_br) = if lt_is_true {
            (ts[i], fs[i])
        } else {
            (fs[i], ts[i])
        };
        let Some((add_x, q)) = match_add_const(func, add_br) else {
            all_mont = false;
            break;
        };
        if direct_br != mr || add_x != mr || !(1..=i64::from(i32::MAX)).contains(&q) {
            all_mont = false;
            break;
        }
        if let Some(prev_q) = q_val
            && prev_q != q
        {
            all_mont = false;
            break;
        }
        q_val = Some(q);
        if let Some((a_id, k)) = match_montgomery_mr(func, mr, q) {
            if let Some(prev_k) = k_val
                && prev_k != k
            {
                all_mont = false;
                break;
            }
            k_val = Some(k);
            let da = infer_expr_domain(func, safety, a_id);
            let max_a = (i128::from(i32::MAX) - i128::from(q)) << 32;
            if da.is_empty() || da.lo < 0 || da.hi > max_a {
                all_mont = false;
                break;
            }
            a_ids.push(a_id);
        } else {
            let dm = infer_expr_domain(func, safety, mr);
            if dm.is_empty() || dm.lo < i128::from(i32::MIN) || dm.hi > i128::from(i32::MAX) {
                all_mont = false;
                break;
            }
        }
        mr_ids.push(mr);
    }

    if all_mont && a_ids.len() == ids.len() {
        let q = q_val?;
        let k = k_val?;
        let va = match_vec_group(env, ctx, &a_ids, class, lane_base, false)?;
        let k_reg = push_broadcast_imm(ctx, class, ElemTy::I64, lanes, k, None)?;
        let q_reg = push_broadcast_imm(ctx, class, ElemTy::I64, lanes, q, None)?;
        let u = push_mul_u32_pair(ctx, va, k_reg)?;
        let uq = push_mul_u32_pair(ctx, u, q_reg)?;
        let s_mask = push_vec_alu(
            ctx,
            SelectedClass::VecI32x8,
            ElemTy::I32,
            AluKind::Shr,
            u,
            MachineOperand::Imm(31),
            None,
        )?;
        let sq = push_vec_alu(
            ctx,
            class,
            ElemTy::I64,
            AluKind::And,
            s_mask,
            MachineOperand::Reg(q_reg),
            None,
        )?;
        let diff = push_vec_alu(
            ctx,
            class,
            ElemTy::I64,
            AluKind::Sub,
            va,
            MachineOperand::Reg(uq),
            None,
        )?;
        let hi = push_vec_alu(
            ctx,
            class,
            ElemTy::I64,
            AluKind::Ushr,
            diff,
            MachineOperand::Imm(32),
            None,
        )?;
        let mr = push_vec_alu(
            ctx,
            SelectedClass::VecI32x8,
            ElemTy::I32,
            AluKind::Add,
            hi,
            MachineOperand::Reg(sq),
            None,
        )?;
        let neg_mask = push_vec_alu(
            ctx,
            SelectedClass::VecI32x8,
            ElemTy::I32,
            AluKind::Shr,
            mr,
            MachineOperand::Imm(31),
            None,
        )?;
        let add_q = push_vec_alu(
            ctx,
            class,
            ElemTy::I64,
            AluKind::And,
            neg_mask,
            MachineOperand::Reg(q_reg),
            None,
        )?;
        return push_vec_alu(
            ctx,
            SelectedClass::VecI32x8,
            ElemTy::I32,
            AluKind::Add,
            mr,
            MachineOperand::Reg(add_q),
            Some(ids[0]),
        );
    }

    if all_mont && mr_ids.len() == ids.len() {
        let q = q_val?;
        let vx = match_vec_group(env, ctx, &mr_ids, class, lane_base, false)?;
        let q_reg = push_broadcast_imm(ctx, class, ElemTy::I64, lanes, q, None)?;
        let mask = push_vec_alu(
            ctx,
            SelectedClass::VecI32x8,
            ElemTy::I32,
            AluKind::Shr,
            vx,
            MachineOperand::Imm(31),
            None,
        )?;
        let add_q = push_vec_alu(
            ctx,
            class,
            ElemTy::I64,
            AluKind::And,
            mask,
            MachineOperand::Reg(q_reg),
            None,
        )?;
        return push_vec_alu(
            ctx,
            class,
            ElemTy::I64,
            AluKind::Add,
            vx,
            MachineOperand::Reg(add_q),
            Some(ids[0]),
        );
    }

    // Match `if sum >= Q { sum - Q } else { sum }` where `sum in [0, i32::MAX]`.
    let mut sum_ids = Vec::with_capacity(ids.len());
    let mut sub_q: Option<i64> = None;
    for i in 0..ids.len() {
        let (sum_a, q) = match_sub_const(func, ts[i]).or_else(|| match_sub_const(func, fs[i]))?;
        let _ = sum_a;
        if !(1..=i64::from(i32::MAX)).contains(&q) {
            return None;
        }
        if let Some(prev_q) = sub_q
            && prev_q != q
        {
            return None;
        }
        sub_q = Some(q);
        let (sum_node, ge_is_true) = match_ge_q_cmp(func, conds[i], q)?;
        let (sub_br, direct_br) = if ge_is_true {
            (ts[i], fs[i])
        } else {
            (fs[i], ts[i])
        };
        let (sub_x, sq) = match_sub_const(func, sub_br)?;
        if sq != q || sub_x != sum_node || direct_br != sum_node {
            return None;
        }
        let ds = infer_expr_domain(func, safety, sum_node);
        if ds.is_empty() || ds.lo < 0 || ds.hi > i128::from(i32::MAX) {
            return None;
        }
        sum_ids.push(sum_node);
    }
    let q = sub_q?;
    let vsum = match_vec_group(env, ctx, &sum_ids, class, lane_base, false)?;
    let q_reg = push_broadcast_imm(ctx, class, ElemTy::I64, lanes, q, None)?;
    let s2 = push_vec_alu(
        ctx,
        class,
        ElemTy::I64,
        AluKind::Sub,
        vsum,
        MachineOperand::Reg(q_reg),
        None,
    )?;
    let mask = push_vec_alu(
        ctx,
        SelectedClass::VecI32x8,
        ElemTy::I32,
        AluKind::Shr,
        s2,
        MachineOperand::Imm(31),
        None,
    )?;
    let add_q = push_vec_alu(
        ctx,
        class,
        ElemTy::I64,
        AluKind::And,
        mask,
        MachineOperand::Reg(q_reg),
        None,
    )?;
    push_vec_alu(
        ctx,
        class,
        ElemTy::I64,
        AluKind::Add,
        s2,
        MachineOperand::Reg(add_q),
        Some(ids[0]),
    )
}

pub(super) fn match_bool_sub_zero(
    func: &Function,
    safety: Option<&crate::ir::SafetyWitness>,
    ids: &[NodeId],
) -> Option<Vec<NodeId>> {
    if let Some((AluKind::Sub, lhs, rhs)) = collect_same_binary(func, ids)
        && uniform_const(func, &lhs) == Some(0)
        && rhs
            .iter()
            .all(|&id| super::basis::is_bool_zero_one_node(func, safety, id))
    {
        return Some(rhs);
    }
    if ids
        .iter()
        .all(|&id| matches!(func.nodes[id].op, Op::Neg(x) if super::basis::is_bool_zero_one_node(func, safety, x)))
    {
        return Some(
            ids.iter()
                .filter_map(|&id| match func.nodes[id].op {
                    Op::Neg(x) => Some(x),
                    _ => None,
                })
                .collect(),
        );
    }
    None
}

pub(super) fn hoist_unrolled_consts(
    func: &Function,
    outputs: &[PackedOutput],
    class: SelectedClass,
    lanes: u8,
    max_vecs: u8,
    all_instrs: &mut Vec<super::patterns::LoweredInstr>,
) -> Option<(BTreeMap<i64, PhysReg>, u8)> {
    let mut base_hoisted = BTreeMap::new();
    let mut next_hoist = 0u8;
    if class != SelectedClass::VecF32x16 {
        let max_h = usize::from(max_vecs.saturating_sub(8)).min(4);
        let vec_elem = super::simd_match::class_elem_ty(class)?;
        for c in collect_repeated_consts(func, outputs, max_h) {
            let dst = PhysReg::vec(next_hoist);
            next_hoist += 1;
            base_hoisted.insert(c, dst);
            let op = LoweredOp::Broadcast {
                dst,
                src: MachineOperand::Imm(c),
                elem_ty: vec_elem,
                lanes,
            };
            all_instrs.push(super::patterns::LoweredInstr::from_op(op, class, None));
        }
    }
    Some((base_hoisted, next_hoist))
}

pub(super) fn rewrite_vec_i64_casts(func: &Function, outputs: &[PackedOutput]) -> Option<Function> {
    let mut visited = BTreeSet::new();
    let mut order = Vec::new();
    for out in outputs {
        for &r in &out.lane_roots {
            collect_dag_nodes(func, r, &mut visited, &mut order);
        }
    }
    let needs_rewrite = order.iter().any(|&nid| {
        matches!(
            func.nodes[nid].op,
            Op::Cast { val, to, .. }
                if matches!(to, ElemTy::I32 | ElemTy::U32)
                    || (matches!(to, ElemTy::I64 | ElemTy::U64)
                        && matches!(func.nodes[val].ty, ElemTy::I32 | ElemTy::U32))
        )
    });
    if !needs_rewrite {
        return None;
    }
    let mut f = func.clone();
    let reg = f.root_region;
    let c32 = f.push_node(reg, ElemTy::I64, Op::ConstInt(32));
    let mask32 = f.push_node(reg, ElemTy::I64, Op::ConstInt(0xFFFF_FFFF));
    for nid in order {
        if let Op::Cast { val, to, signed } = f.nodes[nid].op {
            let val_ty = f.nodes[val].ty;
            if to == ElemTy::I32
                || (matches!(to, ElemTy::I64 | ElemTy::U64) && signed && val_ty == ElemTy::I32)
            {
                let shl = f.push_node(reg, ElemTy::I64, Op::Shl(val, c32));
                f.nodes[nid].ty = ElemTy::I64;
                f.nodes[nid].op = Op::Shr(shl, c32);
            } else if to == ElemTy::U32
                || (matches!(to, ElemTy::I64 | ElemTy::U64)
                    && !signed
                    && matches!(val_ty, ElemTy::U32 | ElemTy::I32))
            {
                f.nodes[nid].ty = ElemTy::I64;
                f.nodes[nid].op = Op::BitAnd(val, mask32);
            }
        }
    }
    Some(f)
}
