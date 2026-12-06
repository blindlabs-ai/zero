//! Vector/scalar pure-map DAG lowering, associative horizontal reductions,
//! and root-region epilogue evaluation for OOS `VecAlgebra` monoids.

use std::collections::BTreeMap;

use crate::ir::{
    AluKind, CmpKind, ElemTy, Function, MachineOp, MachineOperand, NodeId, Op, PhysReg, RegMap,
    RegionId,
};

use crate::monoid::{const_i64, find_root_acc_node, resolve_to_root};

use super::super::consts::{TAG_PACK_OR_SADBW, TAG_VPSHUFB};
use super::super::types::{LowerCtx, ThetaLoc};
use super::algebra_classify::AlgebraFoldOp;
use super::ctx::CtxStep::*;
use crate::asm::isle::{LoweredOp, SelectedClass, UnaryKind};

pub(super) fn work_class_for(work_ty: ElemTy) -> Option<(SelectedClass, i64)> {
    match work_ty {
        ElemTy::U8 | ElemTy::I8 => Some((SelectedClass::VecU8x32, 32)),
        ElemTy::U16 | ElemTy::I16 => Some((SelectedClass::VecI16x16, 16)),
        ElemTy::U32 | ElemTy::I32 => Some((SelectedClass::VecI32x8, 8)),
        ElemTy::U64 | ElemTy::I64 => Some((SelectedClass::VecI64x4, 4)),
        _ => None,
    }
}

pub(super) fn fold_op_to_alu(op: AlgebraFoldOp) -> Option<AluKind> {
    const TABLE: [AluKind; 7] = [
        AluKind::Add,
        AluKind::Mul,
        AluKind::Or,
        AluKind::And,
        AluKind::Xor,
        AluKind::Min,
        AluKind::Max,
    ];
    TABLE.get(op as usize).copied()
}

pub(super) fn assoc_identity(op: AlgebraFoldOp, work_ty: ElemTy) -> i64 {
    match (op, work_ty) {
        (AlgebraFoldOp::Add | AlgebraFoldOp::BitOr | AlgebraFoldOp::BitXor, _) => 0,
        (AlgebraFoldOp::BitAnd, _) => -1,
        (AlgebraFoldOp::Mul, _) => 1,
        (AlgebraFoldOp::Min, ElemTy::I8) => i64::from(i8::MAX),
        (AlgebraFoldOp::Min, ElemTy::U8) => i64::from(u8::MAX),
        (AlgebraFoldOp::Min, ElemTy::I16) => i64::from(i16::MAX),
        (AlgebraFoldOp::Min, ElemTy::U16) => i64::from(u16::MAX),
        (AlgebraFoldOp::Min, ElemTy::I32) => i64::from(i32::MAX),
        (AlgebraFoldOp::Min, ElemTy::U32) => i64::from(u32::MAX),
        (AlgebraFoldOp::Min, ElemTy::I64) => i64::MAX,
        (AlgebraFoldOp::Min, ElemTy::U64) => -1,
        (AlgebraFoldOp::Max, ElemTy::I8) => i64::from(i8::MIN),
        (AlgebraFoldOp::Max, ElemTy::I16) => i64::from(i16::MIN),
        (AlgebraFoldOp::Max, ElemTy::I32) => i64::from(i32::MIN),
        (AlgebraFoldOp::Max, ElemTy::I64) => i64::MIN,
        (AlgebraFoldOp::Max, ElemTy::U8 | ElemTy::U16 | ElemTy::U32 | ElemTy::U64) => 0,
        _ => 0,
    }
}

fn collect_root_param_gprs(
    func: &Function,
    start: NodeId,
    map: &RegMap,
    stop_nodes: &[NodeId],
    keep: &mut Vec<PhysReg>,
) {
    let mut stack = vec![start];
    let mut seen = Vec::new();
    let mut ops = Vec::new();
    while let Some(nid) = stack.pop() {
        if stop_nodes.contains(&nid) || seen.contains(&nid) {
            continue;
        }
        seen.push(nid);
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        if let Op::RegionArg { region, index } = node.op
            && region == func.root_region
        {
            let is_buf =
                func.params.get(index).and_then(|p| p.buf).is_some() || node.ty.is_mem_token();
            if !is_buf
                && let Some(&r) = map.assignments.get(&nid)
                && !keep.contains(&r)
            {
                keep.push(r);
            }
        } else if let Op::SliceLen(b) = node.op
            && let Some(&r) = map.buf_len_regs.get(&b)
            && !keep.contains(&r)
        {
            keep.push(r);
        }
        ops.clear();
        node.op.operands(&mut ops);
        stack.extend(ops.iter().copied());
    }
}

pub(super) fn maybe_release_scalar_params(
    ctx: &mut LowerCtx,
    func: &Function,
    loc: &ThetaLoc,
    map: &RegMap,
    map_roots: &[NodeId],
    acc_slots: &[usize],
    delayed: &BTreeMap<NodeId, (u8, ElemTy)>,
) {
    let mut keep = if super::guard_epilogue::any_exit_or_guard_fail_uses_scalar_param(func, loc) {
        super::guard_epilogue::live_scalar_param_gprs(func, loc, map)
    } else {
        Vec::new()
    };
    let mut inv = Vec::new();
    for &r in map_roots {
        if collect_dag_invariants(func, loc.theta_body, r, &mut inv, delayed).is_none() {
            return;
        }
    }
    for nid in inv {
        if matches!(func.nodes[nid].op, Op::ConstInt(_) | Op::BufPtr(_)) {
            continue;
        }
        if let Op::SliceLen(b) = func.nodes[nid].op {
            if let Some(&r) = map.buf_len_regs.get(&b)
                && !keep.contains(&r)
            {
                keep.push(r);
            }
            continue;
        }
        let Some(root_nid) = resolve_to_root(func, loc, nid) else {
            return;
        };
        collect_root_param_gprs(func, root_nid, map, &[], &mut keep);
    }
    let acc_outs: Vec<NodeId> = acc_slots
        .iter()
        .filter_map(|&s| find_root_acc_node(func, loc, s))
        .collect();
    for &res_id in &func.regions[func.root_region].results {
        if !func.nodes[res_id].ty.is_mem_token() {
            collect_root_param_gprs(func, res_id, map, &acc_outs, &mut keep);
        }
    }
    ctx.release_scalar_params_except(&keep);
}

pub(super) fn can_vec_load(buf_ty: ElemTy, work_ty: ElemTy) -> bool {
    if buf_ty.bytes() == work_ty.bytes() {
        return true;
    }
    matches!(
        (buf_ty, work_ty),
        (ElemTy::I8 | ElemTy::U8, ElemTy::I16 | ElemTy::U16)
            | (ElemTy::U16, ElemTy::I32 | ElemTy::U32)
            | (ElemTy::U32, ElemTy::I64 | ElemTy::U64)
    )
}

pub(super) fn collect_dag_invariants(
    func: &Function,
    body: RegionId,
    root: NodeId,
    out: &mut Vec<NodeId>,
    delayed: &BTreeMap<NodeId, (u8, ElemTy)>,
) -> Option<()> {
    let mut stack = vec![root];
    let mut ops = Vec::new();
    while let Some(nid) = stack.pop() {
        if out.contains(&nid) || delayed.contains_key(&nid) {
            continue;
        }
        let node = func.nodes.get(nid)?;
        if node.ty.is_mem_token() {
            continue;
        }
        if node.region != body || matches!(node.op, Op::ConstInt(_) | Op::SliceLen(_)) {
            out.push(nid);
            continue;
        }
        if let Op::RegionArg { index, .. } = node.op
            && func.regions[body].results[index + 1] == nid
        {
            out.push(nid);
            continue;
        }
        ops.clear();
        node.op.operands(&mut ops);
        stack.extend(ops.iter().copied());
    }
    Some(())
}

pub(super) fn can_vec_dag(
    func: &Function,
    body: RegionId,
    root: NodeId,
    work_ty: ElemTy,
    forbidden: &[NodeId],
    delayed: &BTreeMap<NodeId, (u8, ElemTy)>,
) -> bool {
    let is_u8 = work_ty.bytes() == 1;
    let mut stack = vec![root];
    let mut seen = Vec::new();
    while let Some(nid) = stack.pop() {
        if seen.contains(&nid) {
            continue;
        }
        seen.push(nid);
        if forbidden.contains(&nid) {
            return false;
        }
        let Some(node) = func.nodes.get(nid) else {
            return false;
        };
        if node.region != body {
            continue;
        }
        match &node.op {
            Op::RegionArg { .. } => {
                if let Some(&(_buf, buf_ty)) = delayed.get(&nid)
                    && !can_vec_load(buf_ty, work_ty)
                {
                    return false;
                }
            }
            Op::ConstInt(_) | Op::SliceLen(_) | Op::BufPtr(_) => {}
            Op::Load { buf, .. } => {
                let Some(b) = func.bufs.get(usize::from(*buf)) else {
                    return false;
                };
                if !can_vec_load(b.elem_ty, work_ty) {
                    return false;
                }
            }
            Op::Cast { val, to, .. } => {
                if !to.is_int() || (to.bytes() < work_ty.bytes() && to.bytes() < 4) {
                    return false;
                }
                stack.push(*val);
            }
            Op::BitNot(a) | Op::Neg(a) | Op::Abs(a) => stack.push(*a),
            Op::Popcnt(_) => return false,
            Op::Mul(a, b) => {
                if is_u8 {
                    return false;
                }
                stack.push(*a);
                stack.push(*b);
            }
            Op::Shl(a, b) | Op::Shr(a, b) | Op::Ushr(a, b) => {
                if is_u8 || const_i64(func, *b).is_none() {
                    return false;
                }
                stack.push(*a);
            }
            Op::Add(a, b)
            | Op::Sub(a, b)
            | Op::BitOr(a, b)
            | Op::BitAnd(a, b)
            | Op::BitXor(a, b)
            | Op::Min(a, b)
            | Op::Max(a, b)
            | Op::Cmp(_, a, b) => {
                stack.push(*a);
                stack.push(*b);
            }
            Op::Select { cond, t_val, f_val } => {
                stack.push(*cond);
                stack.push(*t_val);
                stack.push(*f_val);
            }
            _ => return false,
        }
    }
    true
}

pub(super) fn emit_vec_assoc_op(
    ctx: &mut LowerCtx,
    blk: usize,
    vclass: SelectedClass,
    work_ty: ElemTy,
    op: AlgebraFoldOp,
    dst: PhysReg,
    lhs: PhysReg,
    rhs: PhysReg,
    v_tmp_mask: PhysReg,
) {
    if matches!(op, AlgebraFoldOp::Min | AlgebraFoldOp::Max) {
        let need_cmp_select = (vclass == SelectedClass::VecU8x32 && !work_ty.is_unsigned())
            || (vclass != SelectedClass::VecU8x32 && work_ty.is_unsigned());
        if need_cmp_select {
            let ck = match (op, work_ty.is_unsigned()) {
                (AlgebraFoldOp::Max, true) => CmpKind::Ugt,
                (AlgebraFoldOp::Min, true) => CmpKind::Ult,
                (AlgebraFoldOp::Max, false) => CmpKind::Gt,
                _ => CmpKind::Lt,
            };
            ctx.cmp(
                blk,
                vclass,
                ck,
                v_tmp_mask,
                lhs,
                MachineOperand::Reg(rhs),
                work_ty,
                true,
            );
            emit_vec_select(ctx, blk, vclass, dst, v_tmp_mask, lhs, rhs, work_ty);
            return;
        }
    }
    let kind = fold_op_to_alu(op).expect("valid assoc alu");
    ctx.alu(
        blk,
        vclass,
        kind,
        dst,
        lhs,
        MachineOperand::Reg(rhs),
        work_ty,
    );
}

pub(super) fn emit_vec_select(
    ctx: &mut LowerCtx,
    blk: usize,
    vclass: SelectedClass,
    dst: PhysReg,
    mask: PhysReg,
    t_val: PhysReg,
    f_val: PhysReg,
    elem_ty: ElemTy,
) {
    ctx.push(
        blk,
        LoweredOp::Select {
            dst,
            cond: mask,
            t_val,
            f_val,
            elem_ty,
            cond_is_mask: true,
        },
        vclass,
        MachineOp::Select {
            dst,
            cond: mask,
            t_val,
            f_val,
        },
    );
}

fn push_tagged_shuffle(
    ctx: &mut LowerCtx,
    blk: usize,
    vclass: SelectedClass,
    head: [u8; 3],
    dst: PhysReg,
    lhs: PhysReg,
    rhs: PhysReg,
    pack_tys: Option<(ElemTy, ElemTy)>,
) {
    let mut mask = [0u8; 32];
    mask[0] = head[0];
    mask[1] = head[1];
    mask[2] = head[2];
    let lanes = vclass.lanes();
    let witness_op = match pack_tys {
        Some((src_ty, dst_ty)) => MachineOp::SimdPack {
            dst,
            lhs,
            rhs,
            src_ty,
            dst_ty,
            saturating: false,
        },
        None => MachineOp::SimdShuffle {
            dst,
            lhs,
            rhs,
            lanes,
        },
    };
    ctx.push(
        blk,
        LoweredOp::Shuffle {
            dst,
            lhs,
            rhs,
            mask,
            lanes,
        },
        vclass,
        witness_op,
    );
}

pub(super) fn emit_vec_shuffle_tag(
    ctx: &mut LowerCtx,
    blk: usize,
    vclass: SelectedClass,
    tag: u8,
    imm8: u8,
    dst: PhysReg,
    lhs: PhysReg,
    rhs: PhysReg,
) {
    push_tagged_shuffle(ctx, blk, vclass, [imm8, tag, 0], dst, lhs, rhs, None);
}

pub(super) fn emit_pack_128_consts(
    ctx: &mut LowerCtx,
    blk: usize,
    v_dst: PhysReg,
    v_tmp: PhysReg,
    lo: i64,
    hi: i64,
) {
    let vi64 = SelectedClass::VecI64x4;
    ctx.bcast_seq(
        blk,
        vi64,
        ElemTy::I64,
        4,
        &[
            (v_dst, MachineOperand::Imm(lo)),
            (v_tmp, MachineOperand::Imm(hi)),
        ],
    );
    ctx.emit_steps(
        blk,
        &[Pack(
            vi64,
            0x6C,
            1,
            v_dst,
            v_dst,
            v_tmp,
            ElemTy::U64,
            ElemTy::U64,
        )],
    );
}

pub(super) fn emit_vec_pshufb(
    ctx: &mut LowerCtx,
    blk: usize,
    vclass: SelectedClass,
    dst: PhysReg,
    lhs: PhysReg,
    mask_vec: PhysReg,
) {
    push_tagged_shuffle(
        ctx,
        blk,
        vclass,
        [0, TAG_VPSHUFB, 1],
        dst,
        lhs,
        mask_vec,
        None,
    );
}

pub(super) fn emit_vec_vpunpck_or_psadbw(
    ctx: &mut LowerCtx,
    blk: usize,
    vclass: SelectedClass,
    opc: u8,
    dst: PhysReg,
    lhs: PhysReg,
    rhs: PhysReg,
    src_ty: ElemTy,
    dst_ty: ElemTy,
) {
    push_tagged_shuffle(
        ctx,
        blk,
        vclass,
        [opc, TAG_PACK_OR_SADBW, 1],
        dst,
        lhs,
        rhs,
        Some((src_ty, dst_ty)),
    );
}

pub(super) fn emit_pre_invariants(
    ctx: &mut LowerCtx,
    func: &Function,
    loc: &ThetaLoc,
    pre_blk: usize,
    map: &RegMap,
    roots: &[NodeId],
    vclass: SelectedClass,
    work_ty: ElemTy,
    delayed: &BTreeMap<NodeId, (u8, ElemTy)>,
) -> Option<BTreeMap<NodeId, PhysReg>> {
    let mut root_cache = BTreeMap::new();
    let mut vmap = BTreeMap::new();
    let mut list = Vec::new();
    for &r in roots {
        collect_dag_invariants(func, loc.theta_body, r, &mut list, delayed)?;
    }
    let lanes = vclass.lanes();
    for nid in list {
        if vmap.contains_key(&nid) {
            continue;
        }
        let vreg = ctx.alloc_vec()?;
        if let Some(c) = const_i64(func, nid) {
            ctx.bcast(
                pre_blk,
                vclass,
                vreg,
                MachineOperand::Imm(c),
                work_ty,
                lanes,
            );
        } else {
            let root_nid = resolve_to_root(func, loc, nid)?;
            let r_gpr = ctx.eval_root_expr(func, root_nid, pre_blk, map, &mut root_cache)?;
            ctx.bcast(
                pre_blk,
                vclass,
                vreg,
                MachineOperand::Reg(r_gpr),
                work_ty,
                lanes,
            );
        }
        vmap.insert(nid, vreg);
    }
    for r in root_cache.into_values() {
        ctx.free_gpr(r);
    }
    Some(vmap)
}

fn emit_vec_load(
    ctx: &mut LowerCtx,
    blk: usize,
    buf: u8,
    buf_ty: ElemTy,
    r_i: PhysReg,
    vclass: SelectedClass,
    work_ty: ElemTy,
) -> Option<PhysReg> {
    let lanes = vclass.lanes();
    let dst = ctx.alloc_vec()?;
    if buf_ty.bytes() == work_ty.bytes() {
        ctx.emit_steps(blk, &[Load(vclass, dst, buf, Some(r_i), 0, buf_ty, lanes)]);
    } else {
        ctx.emit_steps(
            blk,
            &[LoadExtend(
                vclass,
                dst,
                buf,
                Some(r_i),
                0,
                buf_ty,
                work_ty,
                lanes,
            )],
        );
    }
    Some(dst)
}

pub(super) fn emit_vec_map_dag(
    ctx: &mut LowerCtx,
    func: &Function,
    body: RegionId,
    blk: usize,
    nid: NodeId,
    r_i: PhysReg,
    vclass: SelectedClass,
    work_ty: ElemTy,
    inv_vecs: &BTreeMap<NodeId, PhysReg>,
    memo: &mut BTreeMap<NodeId, PhysReg>,
    v_tmp_mask: PhysReg,
    delayed: &BTreeMap<NodeId, (u8, ElemTy)>,
) -> Option<PhysReg> {
    if let Some(&v) = inv_vecs.get(&nid) {
        return Some(v);
    }
    if let Some(&v) = memo.get(&nid) {
        return Some(v);
    }
    let node = func.nodes.get(nid)?;
    if node.region != body {
        return None;
    }
    let res = match &node.op {
        Op::RegionArg { .. } => {
            let &(buf, buf_ty) = delayed.get(&nid)?;
            emit_vec_load(ctx, blk, buf, buf_ty, r_i, vclass, work_ty)?
        }
        Op::Load { buf, .. } => {
            let buf_ty = func.bufs.get(usize::from(*buf))?.elem_ty;
            emit_vec_load(ctx, blk, *buf, buf_ty, r_i, vclass, work_ty)?
        }
        Op::Cast { val, .. } => {
            return emit_vec_map_dag(
                ctx, func, body, blk, *val, r_i, vclass, work_ty, inv_vecs, memo, v_tmp_mask,
                delayed,
            );
        }
        Op::BitNot(a) | Op::Neg(a) | Op::Abs(a) => {
            let src = emit_vec_map_dag(
                ctx, func, body, blk, *a, r_i, vclass, work_ty, inv_vecs, memo, v_tmp_mask, delayed,
            )?;
            let dst = ctx.alloc_vec()?;
            let uk = match node.op {
                Op::BitNot(_) => UnaryKind::BitNot,
                Op::Neg(_) => UnaryKind::Neg,
                _ => UnaryKind::Abs,
            };
            let wop = MachineOp::Alu {
                kind: match uk {
                    UnaryKind::Abs => AluKind::Abs,
                    _ => AluKind::Xor,
                },
                dst,
                lhs: src,
                rhs: MachineOperand::Reg(src),
                width_bits: work_ty.bits().max(8),
            };
            ctx.push(
                blk,
                LoweredOp::Unary {
                    op: uk,
                    dst,
                    src,
                    elem_ty: work_ty,
                },
                vclass,
                wop,
            );
            dst
        }
        Op::Min(a, b) | Op::Max(a, b) => {
            let va = emit_vec_map_dag(
                ctx, func, body, blk, *a, r_i, vclass, work_ty, inv_vecs, memo, v_tmp_mask, delayed,
            )?;
            let vb = emit_vec_map_dag(
                ctx, func, body, blk, *b, r_i, vclass, work_ty, inv_vecs, memo, v_tmp_mask, delayed,
            )?;
            let dst = ctx.alloc_vec()?;
            let aop = if matches!(node.op, Op::Min(..)) {
                AlgebraFoldOp::Min
            } else {
                AlgebraFoldOp::Max
            };
            emit_vec_assoc_op(ctx, blk, vclass, work_ty, aop, dst, va, vb, v_tmp_mask);
            dst
        }
        Op::Add(a, b)
        | Op::Sub(a, b)
        | Op::Mul(a, b)
        | Op::BitOr(a, b)
        | Op::BitAnd(a, b)
        | Op::BitXor(a, b) => {
            let va = emit_vec_map_dag(
                ctx, func, body, blk, *a, r_i, vclass, work_ty, inv_vecs, memo, v_tmp_mask, delayed,
            )?;
            let vb = emit_vec_map_dag(
                ctx, func, body, blk, *b, r_i, vclass, work_ty, inv_vecs, memo, v_tmp_mask, delayed,
            )?;
            let dst = ctx.alloc_vec()?;
            let ak = match node.op {
                Op::Add(..) => AluKind::Add,
                Op::Sub(..) => AluKind::Sub,
                Op::Mul(..) => AluKind::Mul,
                Op::BitOr(..) => AluKind::Or,
                Op::BitAnd(..) => AluKind::And,
                _ => AluKind::Xor,
            };
            ctx.alu(blk, vclass, ak, dst, va, MachineOperand::Reg(vb), work_ty);
            dst
        }
        Op::Shl(a, b) | Op::Shr(a, b) | Op::Ushr(a, b) => {
            let va = emit_vec_map_dag(
                ctx, func, body, blk, *a, r_i, vclass, work_ty, inv_vecs, memo, v_tmp_mask, delayed,
            )?;
            let sh = const_i64(func, *b)?;
            let dst = ctx.alloc_vec()?;
            let ak = match node.op {
                Op::Shl(..) => AluKind::Shl,
                Op::Shr(..) => AluKind::Shr,
                _ => AluKind::Ushr,
            };
            ctx.alu(blk, vclass, ak, dst, va, MachineOperand::Imm(sh), work_ty);
            dst
        }
        Op::Cmp(ck, a, b) => {
            let va = emit_vec_map_dag(
                ctx, func, body, blk, *a, r_i, vclass, work_ty, inv_vecs, memo, v_tmp_mask, delayed,
            )?;
            let vb = emit_vec_map_dag(
                ctx, func, body, blk, *b, r_i, vclass, work_ty, inv_vecs, memo, v_tmp_mask, delayed,
            )?;
            let dst = ctx.alloc_vec()?;
            ctx.cmp(
                blk,
                vclass,
                *ck,
                dst,
                va,
                MachineOperand::Reg(vb),
                work_ty,
                true,
            );
            dst
        }
        Op::Select { cond, t_val, f_val } => {
            let vc = emit_vec_map_dag(
                ctx, func, body, blk, *cond, r_i, vclass, work_ty, inv_vecs, memo, v_tmp_mask,
                delayed,
            )?;
            let vt = emit_vec_map_dag(
                ctx, func, body, blk, *t_val, r_i, vclass, work_ty, inv_vecs, memo, v_tmp_mask,
                delayed,
            )?;
            let vf = emit_vec_map_dag(
                ctx, func, body, blk, *f_val, r_i, vclass, work_ty, inv_vecs, memo, v_tmp_mask,
                delayed,
            )?;
            let dst = ctx.alloc_vec()?;
            emit_vec_select(ctx, blk, vclass, dst, vc, vt, vf, work_ty);
            dst
        }
        _ => return None,
    };
    memo.insert(nid, res);
    Some(res)
}

fn collect_scalar_dag_uses(
    func: &Function,
    body: RegionId,
    root: NodeId,
    uses: &mut BTreeMap<NodeId, usize>,
) {
    let mut stack = vec![root];
    let mut visited = Vec::new();
    let mut ops = Vec::new();
    while let Some(nid) = stack.pop() {
        if visited.contains(&nid) {
            continue;
        }
        visited.push(nid);
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        if node.region != body || matches!(node.op, Op::ConstInt(_) | Op::SliceLen(_)) {
            continue;
        }
        if let Op::RegionArg { index, .. } = node.op
            && func.regions[body].results[index + 1] == nid
        {
            continue;
        }
        ops.clear();
        node.op.operands(&mut ops);
        for &op_id in &ops {
            if func.nodes.get(op_id).is_some_and(|n| {
                !n.ty.is_mem_token()
                    && n.region == body
                    && !matches!(n.op, Op::ConstInt(_) | Op::SliceLen(_))
            }) {
                *uses.entry(op_id).or_insert(0) += 1;
                stack.push(op_id);
            }
        }
    }
}

fn release_consumed_dag_regs(
    ctx: &mut LowerCtx,
    children: &[NodeId],
    uses: &mut BTreeMap<NodeId, usize>,
    memo: &mut BTreeMap<NodeId, PhysReg>,
) {
    for &c in children {
        if let Some(rem) = uses.get_mut(&c) {
            *rem = rem.saturating_sub(1);
            if *rem == 0
                && let Some(r) = memo.remove(&c)
            {
                ctx.free_gpr(r);
            }
        }
    }
}

pub(super) fn emit_scalar_map_dag(
    ctx: &mut LowerCtx,
    func: &Function,
    loc: &ThetaLoc,
    blk: usize,
    nid: NodeId,
    r_i: PhysReg,
    map: &RegMap,
    inv_gprs: &mut BTreeMap<NodeId, PhysReg>,
    memo: &mut BTreeMap<NodeId, PhysReg>,
    delayed: &BTreeMap<NodeId, (u8, ElemTy)>,
) -> Option<PhysReg> {
    let mut uses = BTreeMap::new();
    collect_scalar_dag_uses(func, loc.theta_body, nid, &mut uses);
    emit_scalar_map_dag_rec(
        ctx, func, loc, blk, nid, r_i, map, inv_gprs, memo, &mut uses, delayed,
    )
}

fn emit_scalar_map_dag_rec(
    ctx: &mut LowerCtx,
    func: &Function,
    loc: &ThetaLoc,
    blk: usize,
    nid: NodeId,
    r_i: PhysReg,
    map: &RegMap,
    inv_gprs: &mut BTreeMap<NodeId, PhysReg>,
    memo: &mut BTreeMap<NodeId, PhysReg>,
    uses: &mut BTreeMap<NodeId, usize>,
    delayed: &BTreeMap<NodeId, (u8, ElemTy)>,
) -> Option<PhysReg> {
    if let Some(&r) = memo.get(&nid) {
        return Some(r);
    }
    if let Some(&r) = inv_gprs.get(&nid) {
        return Some(r);
    }
    let node = func.nodes.get(nid)?;
    let sc = if node.ty.bits() <= 32 {
        SelectedClass::Scalar32
    } else {
        SelectedClass::Scalar64
    };
    if let Some(&(buf, buf_ty)) = delayed.get(&nid) {
        let dst = ctx.alloc_gpr()?;
        ctx.emit_steps(blk, &[Load(sc, dst, buf, Some(r_i), 0, buf_ty, 1)]);
        memo.insert(nid, dst);
        return Some(dst);
    }
    if node.region != loc.theta_body || matches!(node.op, Op::ConstInt(_) | Op::SliceLen(_)) {
        let root_nid = resolve_to_root(func, loc, nid)?;
        return ctx.eval_root_expr(func, root_nid, blk, map, inv_gprs);
    }
    if let Op::RegionArg { index, .. } = node.op
        && func.regions[loc.theta_body].results[index + 1] == nid
    {
        let root_nid = resolve_to_root(func, loc, nid)?;
        return ctx.eval_root_expr(func, root_nid, blk, map, inv_gprs);
    }
    let res = match &node.op {
        Op::Load { buf, .. } => {
            let b_ty = func.bufs.get(usize::from(*buf))?.elem_ty;
            let dst = ctx.alloc_gpr()?;
            ctx.emit_steps(blk, &[Load(sc, dst, *buf, Some(r_i), 0, b_ty, 1)]);
            dst
        }
        Op::Cast { val, to, signed } => {
            let src = emit_scalar_map_dag_rec(
                ctx, func, loc, blk, *val, r_i, map, inv_gprs, memo, uses, delayed,
            )?;
            let dst = ctx.alloc_gpr()?;
            ctx.push(
                blk,
                LoweredOp::Cast {
                    dst,
                    src,
                    from: func.nodes[*val].ty,
                    to: *to,
                    signed: *signed,
                },
                sc,
                MachineOp::Mov {
                    dst,
                    src: MachineOperand::Reg(src),
                },
            );
            release_consumed_dag_regs(ctx, &[*val], uses, memo);
            dst
        }
        Op::BitNot(a) | Op::Neg(a) | Op::Abs(a) | Op::Popcnt(a) => {
            let src = emit_scalar_map_dag_rec(
                ctx, func, loc, blk, *a, r_i, map, inv_gprs, memo, uses, delayed,
            )?;
            let dst = ctx.alloc_gpr()?;
            let uk = match node.op {
                Op::BitNot(_) => UnaryKind::BitNot,
                Op::Neg(_) => UnaryKind::Neg,
                Op::Abs(_) => UnaryKind::Abs,
                _ => UnaryKind::Popcnt,
            };
            ctx.emit_steps(blk, &[Unary(uk, dst, src, node.ty)]);
            release_consumed_dag_regs(ctx, &[*a], uses, memo);
            dst
        }
        Op::Add(a, b)
        | Op::Sub(a, b)
        | Op::Mul(a, b)
        | Op::BitOr(a, b)
        | Op::BitAnd(a, b)
        | Op::BitXor(a, b)
        | Op::Min(a, b)
        | Op::Max(a, b)
        | Op::Shl(a, b)
        | Op::Shr(a, b)
        | Op::Ushr(a, b) => {
            let va = emit_scalar_map_dag_rec(
                ctx, func, loc, blk, *a, r_i, map, inv_gprs, memo, uses, delayed,
            )?;
            let vb = emit_scalar_map_dag_rec(
                ctx, func, loc, blk, *b, r_i, map, inv_gprs, memo, uses, delayed,
            )?;
            let dst = ctx.alloc_gpr()?;
            let ak = match node.op {
                Op::Add(..) => AluKind::Add,
                Op::Sub(..) => AluKind::Sub,
                Op::Mul(..) => AluKind::Mul,
                Op::BitOr(..) => AluKind::Or,
                Op::BitAnd(..) => AluKind::And,
                Op::BitXor(..) => AluKind::Xor,
                Op::Min(..) => AluKind::Min,
                Op::Max(..) => AluKind::Max,
                Op::Shl(..) => AluKind::Shl,
                Op::Shr(..) => AluKind::Shr,
                _ => AluKind::Ushr,
            };
            ctx.alu(blk, sc, ak, dst, va, MachineOperand::Reg(vb), node.ty);
            release_consumed_dag_regs(ctx, &[*a, *b], uses, memo);
            dst
        }
        Op::Cmp(ck, a, b) => {
            let va = emit_scalar_map_dag_rec(
                ctx, func, loc, blk, *a, r_i, map, inv_gprs, memo, uses, delayed,
            )?;
            let vb = emit_scalar_map_dag_rec(
                ctx, func, loc, blk, *b, r_i, map, inv_gprs, memo, uses, delayed,
            )?;
            let dst = ctx.alloc_gpr()?;
            ctx.cmp(
                blk,
                sc,
                *ck,
                dst,
                va,
                MachineOperand::Reg(vb),
                func.nodes[*a].ty,
                false,
            );
            release_consumed_dag_regs(ctx, &[*a, *b], uses, memo);
            dst
        }
        Op::Select { cond, t_val, f_val } => {
            let vc = emit_scalar_map_dag_rec(
                ctx, func, loc, blk, *cond, r_i, map, inv_gprs, memo, uses, delayed,
            )?;
            let vt = emit_scalar_map_dag_rec(
                ctx, func, loc, blk, *t_val, r_i, map, inv_gprs, memo, uses, delayed,
            )?;
            let vf = emit_scalar_map_dag_rec(
                ctx, func, loc, blk, *f_val, r_i, map, inv_gprs, memo, uses, delayed,
            )?;
            let dst = ctx.alloc_gpr()?;
            ctx.select(blk, dst, vc, vt, vf, node.ty);
            release_consumed_dag_regs(ctx, &[*cond, *t_val, *f_val], uses, memo);
            dst
        }
        _ => return None,
    };
    memo.insert(nid, res);
    Some(res)
}

pub(super) fn emit_vec_hreduce_assoc(
    ctx: &mut LowerCtx,
    blk: usize,
    vclass: SelectedClass,
    work_ty: ElemTy,
    acc_ty: ElemTy,
    op: AlgebraFoldOp,
    r_acc: PhysReg,
    v_acc: PhysReg,
    v_t0: PhysReg,
    v_t1: PhysReg,
    v_t2: PhysReg,
    r_tmp: PhysReg,
) -> Option<()> {
    let sc = SelectedClass::Scalar64;
    if op == AlgebraFoldOp::Add
        && matches!(
            work_ty,
            ElemTy::I32 | ElemTy::U32 | ElemTy::I64 | ElemTy::U64
        )
    {
        ctx.emit_steps(blk, &[HReduce(vclass, r_tmp, v_acc, v_t0, v_t1, work_ty)]);
        ctx.alu(
            blk,
            sc,
            AluKind::Add,
            r_acc,
            r_acc,
            MachineOperand::Reg(r_tmp),
            acc_ty,
        );
        return Some(());
    }
    emit_vec_shuffle_tag(ctx, blk, vclass, 0xD0, 0x4E, v_t0, v_acc, v_acc);
    emit_vec_assoc_op(ctx, blk, vclass, work_ty, op, v_acc, v_acc, v_t0, v_t2);
    emit_vec_shuffle_tag(ctx, blk, vclass, 0xE0, 0x4E, v_t0, v_acc, v_acc);
    emit_vec_assoc_op(ctx, blk, vclass, work_ty, op, v_acc, v_acc, v_t0, v_t2);
    if vclass != SelectedClass::VecI64x4 {
        emit_vec_shuffle_tag(ctx, blk, vclass, 0xE0, 0xB1, v_t0, v_acc, v_acc);
        emit_vec_assoc_op(ctx, blk, vclass, work_ty, op, v_acc, v_acc, v_t0, v_t2);
    }
    let mov_cls = if work_ty.bits() == 64 {
        SelectedClass::VecI64x4
    } else {
        SelectedClass::VecI32x8
    };
    ctx.mov_op(blk, mov_cls, r_tmp, MachineOperand::Reg(v_acc));

    let fold_ak = fold_op_to_alu(op)?;
    let lane_count = if work_ty.bits() == 16 {
        2
    } else if work_ty.bits() == 8 {
        4
    } else {
        1
    };
    let r_lane = ctx.alloc_gpr()?;
    for l in 0..lane_count {
        if l == 0 {
            ctx.mov_rr(blk, r_lane, r_tmp);
        } else {
            ctx.alu(
                blk,
                SelectedClass::Scalar32,
                AluKind::Ushr,
                r_lane,
                r_tmp,
                MachineOperand::Imm(i64::from(l * work_ty.bits())),
                ElemTy::U32,
            );
        }
        if work_ty.bits() < 64 {
            ctx.push(
                blk,
                LoweredOp::Cast {
                    dst: r_lane,
                    src: r_lane,
                    from: ElemTy::U64,
                    to: work_ty,
                    signed: !work_ty.is_unsigned(),
                },
                sc,
                MachineOp::Mov {
                    dst: r_lane,
                    src: MachineOperand::Reg(r_lane),
                },
            );
        }
        ctx.alu(
            blk,
            sc,
            fold_ak,
            r_acc,
            r_acc,
            MachineOperand::Reg(r_lane),
            acc_ty,
        );
    }
    ctx.free_gpr(r_lane);
    Some(())
}

pub(super) fn eval_root_results(
    ctx: &mut LowerCtx,
    func: &Function,
    loc: &ThetaLoc,
    blk: usize,
    map: &RegMap,
    slot_regs: &[(usize, PhysReg)],
    aliases: &BTreeMap<NodeId, NodeId>,
) -> Option<(usize, Vec<PhysReg>)> {
    super::guard_epilogue::eval_outer_and_root_results(ctx, func, loc, blk, map, slot_regs, aliases)
}
