//! Scalar epilogue and root-prelude evaluation for `simd_loop`.

use std::collections::BTreeMap;

use crate::ir::{
    AluKind, CmpKind, ElemTy, Function, MachineOperand, NodeId, Op, PhysReg, RegClass,
    SafetyWitness,
};
use crate::monoid::is_pure_passthrough;

use super::lower::class_for_elem;
use super::patterns::{LoweredBlock, LoweredOp, SelectedClass, UnaryKind, node_domain, op_to_alu};
use super::simd_loop::{
    ChunkAlloc, CountedLoopSpec, InvariantRef, LoopEmitCtx, LoopKind, LowerPlan, MAX_SAFE_GPR,
    VecChunkState, alloc_free_gpr, emit_f32_cmp_select, match_f32_minmax_select,
};

fn compute_scalar_last_use(
    func: &Function,
    spec: &CountedLoopSpec,
    plan: &LowerPlan,
) -> BTreeMap<NodeId, usize> {
    let mut last_use = BTreeMap::new();
    let mut ops = Vec::new();
    for (step, &nid) in spec.body_eval_order.iter().enumerate() {
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        for &op_id in &ops {
            last_use.insert(op_id, step);
        }
    }
    match &plan.kind {
        LoopKind::Reduction { elem_root, .. } => {
            last_use.insert(*elem_root, usize::MAX);
        }
        LoopKind::Map { stores, .. } => {
            for st in stores {
                last_use.insert(st.val_node, usize::MAX);
            }
        }
    }
    last_use
}

fn alloc_pooled_gpr(reserved_mask: u16, used_tmp_mask: &mut u16) -> Option<PhysReg> {
    let busy = reserved_mask | *used_tmp_mask;
    let g = (0..MAX_SAFE_GPR).find(|&idx| (busy & (1u16 << idx)) == 0)?;
    *used_tmp_mask |= 1u16 << g;
    Some(PhysReg::gpr(g))
}

pub(super) fn emit_scalar_epilogue(
    func: &Function,
    spec: &CountedLoopSpec,
    plan: &LowerPlan,
    blk: &mut LoweredBlock,
) -> Option<()> {
    if plan.elem_ty == ElemTy::F32 {
        return emit_f32_scalar_epilogue(func, spec, plan, blk);
    }
    let last_use = compute_scalar_last_use(func, spec, plan);
    let mut regs: BTreeMap<NodeId, PhysReg> = BTreeMap::new();
    let mut used_tmp_mask = 0u16;
    let resolve_op = |id: NodeId, regs: &BTreeMap<NodeId, PhysReg>| -> Option<MachineOperand> {
        regs.get(&id)
            .or_else(|| plan.inv_gprs.get(&id))
            .copied()
            .map(MachineOperand::Reg)
            .or_else(|| {
                spec.invariants.iter().find_map(|&(k, r)| match r {
                    InvariantRef::Const(c) if k == id => Some(MachineOperand::Imm(c)),
                    _ => None,
                })
            })
    };
    let ensure_g = |op: MachineOperand,
                    blk: &mut LoweredBlock,
                    used_mask: &mut u16,
                    ephem: &mut Vec<PhysReg>|
     -> Option<PhysReg> {
        match op {
            MachineOperand::Reg(r) => Some(r),
            MachineOperand::Imm(c) => {
                let r = alloc_pooled_gpr(plan.tmp_reserved_mask, used_mask)?;
                blk.mov_i(r, c);
                ephem.push(r);
                Some(r)
            }
            _ => None,
        }
    };
    let sc_cls = class_for_elem(plan.elem_ty);
    let eff_load_buf = |load_nid: NodeId, orig_buf: u8| -> u8 {
        spec.load_shift_slots
            .get(&load_nid)
            .and_then(|&slot| plan.shifted_bufs.get(slot))
            .map_or(orig_buf, |x| x.0)
    };

    for (step, &nid) in spec.body_eval_order.iter().enumerate() {
        let node = &func.nodes[nid];
        let dst = alloc_pooled_gpr(plan.tmp_reserved_mask, &mut used_tmp_mask)?;
        let mut ephem_tmps = Vec::new();
        match &node.op {
            Op::Load { buf, .. } => {
                let bty = func
                    .bufs
                    .get(usize::from(*buf))
                    .map_or(plan.elem_ty, |b| b.elem_ty);
                let extra = spec.load_byte_offsets.get(&nid).copied().unwrap_or(0);
                blk.push_load(
                    class_for_elem(bty),
                    dst,
                    eff_load_buf(nid, *buf),
                    Some(plan.r_idx),
                    extra,
                    bty,
                    1,
                    None,
                );
            }
            Op::Add(..)
            | Op::Sub(..)
            | Op::Mul(..)
            | Op::Shl(..)
            | Op::Shr(..)
            | Op::Ushr(..)
            | Op::BitAnd(..)
            | Op::BitOr(..)
            | Op::BitXor(..)
            | Op::Min(..)
            | Op::Max(..) => {
                let (ak, a, b) = op_to_alu(&node.op)?;
                let lhs = match resolve_op(a, &regs)? {
                    MachineOperand::Reg(r) => r,
                    MachineOperand::Imm(c) => {
                        blk.mov_i(dst, c);
                        dst
                    }
                    _ => return None,
                };
                blk.push_alu(
                    class_for_elem(node.ty),
                    ak,
                    dst,
                    lhs,
                    resolve_op(b, &regs)?,
                    node.ty,
                    64,
                );
            }
            Op::Abs(a) | Op::Neg(a) | Op::BitNot(a) => {
                let uk = match node.op {
                    Op::Abs(_) => UnaryKind::Abs,
                    Op::Neg(_) => UnaryKind::Neg,
                    _ => UnaryKind::BitNot,
                };
                let src = match resolve_op(*a, &regs)? {
                    MachineOperand::Reg(r) => r,
                    MachineOperand::Imm(c) => {
                        blk.mov_i(dst, c);
                        dst
                    }
                    _ => return None,
                };
                blk.emit(
                    LoweredOp::Unary {
                        op: uk,
                        dst,
                        src,
                        elem_ty: plan.elem_ty,
                    },
                    sc_cls,
                    None,
                );
            }
            Op::Cmp(ck, a, b) => {
                let lhs = ensure_g(
                    resolve_op(*a, &regs)?,
                    blk,
                    &mut used_tmp_mask,
                    &mut ephem_tmps,
                )?;
                blk.emit(
                    LoweredOp::Cmp {
                        kind: *ck,
                        dst,
                        lhs,
                        rhs: resolve_op(*b, &regs)?,
                        elem_ty: plan.elem_ty,
                        mask_only: false,
                    },
                    SelectedClass::Scalar64,
                    None,
                );
            }
            Op::Select { cond, t_val, f_val } => {
                let vc = ensure_g(
                    resolve_op(*cond, &regs)?,
                    blk,
                    &mut used_tmp_mask,
                    &mut ephem_tmps,
                )?;
                let vt = ensure_g(
                    resolve_op(*t_val, &regs)?,
                    blk,
                    &mut used_tmp_mask,
                    &mut ephem_tmps,
                )?;
                let vf = ensure_g(
                    resolve_op(*f_val, &regs)?,
                    blk,
                    &mut used_tmp_mask,
                    &mut ephem_tmps,
                )?;
                blk.emit(
                    LoweredOp::Select {
                        dst,
                        cond: vc,
                        t_val: vt,
                        f_val: vf,
                        elem_ty: plan.elem_ty,
                        cond_is_mask: false,
                    },
                    sc_cls,
                    None,
                );
            }
            Op::Cast { val, to, signed } => {
                if let Op::Load { buf, .. } = func.nodes[*val].op {
                    let bty = func.bufs.get(usize::from(buf))?.elem_ty;
                    let extra = spec.load_byte_offsets.get(val).copied().unwrap_or(0);
                    blk.push_load(
                        class_for_elem(bty),
                        dst,
                        eff_load_buf(*val, buf),
                        Some(plan.r_idx),
                        extra,
                        bty,
                        1,
                        None,
                    );
                    if bty != *to {
                        blk.emit(
                            LoweredOp::Cast {
                                dst,
                                src: dst,
                                from: bty,
                                to: *to,
                                signed: *signed,
                            },
                            class_for_elem(*to),
                            None,
                        );
                    }
                } else {
                    let src = ensure_g(
                        resolve_op(*val, &regs)?,
                        blk,
                        &mut used_tmp_mask,
                        &mut ephem_tmps,
                    )?;
                    blk.emit(
                        LoweredOp::Cast {
                            dst,
                            src,
                            from: func.nodes[*val].ty,
                            to: *to,
                            signed: *signed,
                        },
                        class_for_elem(*to),
                        None,
                    );
                }
            }
            _ => return None,
        }
        for r in ephem_tmps {
            if (plan.tmp_reserved_mask & (1u16 << r.index)) == 0 {
                used_tmp_mask &= !(1u16 << r.index);
            }
        }
        regs.insert(nid, dst);
        let candidates: Vec<PhysReg> = regs.values().copied().collect();
        for r in candidates {
            if (plan.tmp_reserved_mask & (1u16 << r.index)) == 0
                && !regs
                    .iter()
                    .any(|(&m, &mr)| mr == r && last_use.get(&m).copied().unwrap_or(0) > step)
            {
                used_tmp_mask &= !(1u16 << r.index);
            }
        }
        regs.retain(|&m, _| last_use.get(&m).copied().unwrap_or(0) > step);
    }

    match &plan.kind {
        LoopKind::Reduction { elem_root, .. } => {
            let r_acc = plan.r_acc?;
            blk.push_alu(
                sc_cls,
                AluKind::Add,
                r_acc,
                r_acc,
                resolve_op(*elem_root, &regs)?,
                plan.elem_ty,
                64,
            );
            if matches!(plan.elem_ty, ElemTy::I32 | ElemTy::U32) {
                blk.emit(
                    LoweredOp::Cast {
                        dst: r_acc,
                        src: r_acc,
                        from: ElemTy::I64,
                        to: plan.elem_ty,
                        signed: plan.elem_ty == ElemTy::I32,
                    },
                    SelectedClass::Scalar32,
                    None,
                );
            }
        }
        LoopKind::Map {
            stores,
            store_stride: 1,
        } => {
            for st in stores {
                let mut ephem = Vec::new();
                let src_r = ensure_g(
                    resolve_op(st.val_node, &regs)?,
                    blk,
                    &mut used_tmp_mask,
                    &mut ephem,
                )?;
                let eff_buf = st
                    .shift_slot
                    .and_then(|slot| plan.shifted_bufs.get(slot))
                    .map_or(st.buf, |x| x.0);
                blk.push_store(
                    sc_cls,
                    eff_buf,
                    Some(plan.r_idx),
                    0,
                    src_r,
                    plan.elem_ty,
                    1,
                    None,
                );
                for r in ephem {
                    if (plan.tmp_reserved_mask & (1u16 << r.index)) == 0 {
                        used_tmp_mask &= !(1u16 << r.index);
                    }
                }
            }
        }
        LoopKind::Map {
            stores,
            store_stride: 2,
        } if stores.len() == 2 => {
            let r_idx2 = alloc_pooled_gpr(plan.tmp_reserved_mask, &mut used_tmp_mask)?;
            blk.push_alu(
                SelectedClass::Scalar64,
                AluKind::Shl,
                r_idx2,
                plan.r_idx,
                MachineOperand::Imm(1),
                ElemTy::U64,
                64,
            );
            for (lane, st) in stores.iter().enumerate() {
                let mut ephem = Vec::new();
                let src_r = ensure_g(
                    resolve_op(st.val_node, &regs)?,
                    blk,
                    &mut used_tmp_mask,
                    &mut ephem,
                )?;
                let disp = (lane as i32) * i32::from(plan.elem_ty.bytes());
                blk.push_store(
                    sc_cls,
                    st.buf,
                    Some(r_idx2),
                    disp,
                    src_r,
                    plan.elem_ty,
                    1,
                    None,
                );
                for r in ephem {
                    if (plan.tmp_reserved_mask & (1u16 << r.index)) == 0 {
                        used_tmp_mask &= !(1u16 << r.index);
                    }
                }
            }
        }
        LoopKind::Map { .. } => return None,
    }
    Some(())
}

fn emit_f32_scalar_epilogue(
    func: &Function,
    spec: &CountedLoopSpec,
    plan: &LowerPlan,
    blk: &mut LoweredBlock,
) -> Option<()> {
    if plan.f32_reduce.is_some() || !plan.aos4_loads.is_empty() {
        return super::simd_loop::emit_f32_pooled_scalar_epilogue(func, spec, plan, blk);
    }
    let mut regs = BTreeMap::new();
    let mut vstate = VecChunkState {
        next_v: plan.next_free_vec,
        peak_v: plan.next_free_vec,
    };
    let mut alloc = ChunkAlloc::Linear(&mut vstate);
    let resolve_v = |id: NodeId, regs: &BTreeMap<NodeId, PhysReg>| -> Option<PhysReg> {
        regs.get(&id)
            .or_else(|| plan.inv_vecs.get(&id))
            .copied()
            .or_else(|| {
                spec.invariants.iter().find_map(|&(k, r)| match r {
                    InvariantRef::Const(c) if k == id => plan.const_vecs.get(&c).copied(),
                    _ => None,
                })
            })
    };
    let eff_load_buf = |load_nid: NodeId, orig_buf: u8| -> u8 {
        spec.load_shift_slots
            .get(&load_nid)
            .and_then(|&slot| plan.shifted_bufs.get(slot))
            .map_or(orig_buf, |x| x.0)
    };

    for &nid in &spec.body_eval_order {
        let node = &func.nodes[nid];
        let dst = alloc.alloc()?;
        match &node.op {
            Op::Load { buf, .. } => {
                let extra = spec.load_byte_offsets.get(&nid).copied().unwrap_or(0);
                blk.push_load(
                    SelectedClass::Scalar32,
                    dst,
                    eff_load_buf(nid, *buf),
                    Some(plan.r_idx),
                    extra,
                    ElemTy::F32,
                    1,
                    None,
                );
            }
            Op::Add(..) | Op::Sub(..) | Op::Mul(..) | Op::Div(..) | Op::Min(..) | Op::Max(..) => {
                let (ak, a, b) = op_to_alu(&node.op)?;
                let fk = match ak {
                    AluKind::Add => AluKind::FAdd,
                    AluKind::Sub => AluKind::FSub,
                    AluKind::Mul => AluKind::FMul,
                    AluKind::Div => AluKind::FDiv,
                    other => other,
                };
                let (va, vb) = (resolve_v(a, &regs)?, resolve_v(b, &regs)?);
                blk.push_alu(
                    SelectedClass::Scalar32,
                    fk,
                    dst,
                    va,
                    MachineOperand::Reg(vb),
                    ElemTy::F32,
                    32,
                );
            }
            Op::Fma(a, b, c) => {
                blk.emit(
                    LoweredOp::Fma {
                        dst,
                        a: resolve_v(*a, &regs)?,
                        b: resolve_v(*b, &regs)?,
                        c: resolve_v(*c, &regs)?,
                    },
                    SelectedClass::Scalar32,
                    None,
                );
            }
            Op::Abs(a) | Op::Neg(a) => {
                let uk = if matches!(node.op, Op::Abs(_)) {
                    UnaryKind::Abs
                } else {
                    UnaryKind::Neg
                };
                blk.emit(
                    LoweredOp::Unary {
                        op: uk,
                        dst,
                        src: resolve_v(*a, &regs)?,
                        elem_ty: ElemTy::F32,
                    },
                    SelectedClass::Scalar32,
                    None,
                );
            }
            Op::Select { .. } => {
                if let Some((ak, lhs, rhs)) = match_f32_minmax_select(func, nid) {
                    let (va, vb) = (resolve_v(lhs, &regs)?, resolve_v(rhs, &regs)?);
                    blk.push_alu(
                        SelectedClass::Scalar32,
                        ak,
                        dst,
                        va,
                        MachineOperand::Reg(vb),
                        ElemTy::F32,
                        32,
                    );
                } else {
                    emit_f32_cmp_select(func, spec, plan, blk, dst, nid, true, &regs)?;
                }
            }
            _ => return None,
        }
        regs.insert(nid, dst);
    }

    let LoopKind::Map {
        stores,
        store_stride: 1,
    } = &plan.kind
    else {
        return None;
    };
    for st in stores {
        let src_r = resolve_v(st.val_node, &regs)?;
        let eff_buf = st
            .shift_slot
            .and_then(|slot| plan.shifted_bufs.get(slot))
            .map_or(st.buf, |x| x.0);
        blk.push_store(
            SelectedClass::Scalar32,
            eff_buf,
            Some(plan.r_idx),
            0,
            src_r,
            ElemTy::F32,
            1,
            None,
        );
    }
    Some(())
}

pub(super) fn eval_root_target(
    func: &Function,
    blk: &mut LoweredBlock,
    target: InvariantRef,
    dst: PhysReg,
    cache: &mut BTreeMap<NodeId, PhysReg>,
    aliases: &BTreeMap<NodeId, NodeId>,
    next_tmp: &mut u8,
) -> Option<()> {
    eval_root_target_masked(func, blk, target, dst, cache, aliases, next_tmp, 0)
}

pub(super) fn eval_root_target_masked(
    func: &Function,
    blk: &mut LoweredBlock,
    target: InvariantRef,
    dst: PhysReg,
    cache: &mut BTreeMap<NodeId, PhysReg>,
    aliases: &BTreeMap<NodeId, NodeId>,
    next_tmp: &mut u8,
    reserved_mask: u16,
) -> Option<()> {
    let nid = match target {
        InvariantRef::Const(c) => {
            blk.mov_i(dst, c);
            return Some(());
        }
        InvariantRef::RootNode(nid) => nid,
    };
    if let Some(&r) = cache.get(&nid) {
        if r != dst {
            blk.mov_r(dst, r);
        }
        return Some(());
    }
    let node = &func.nodes[nid];
    match &node.op {
        Op::ConstInt(c) => blk.mov_i(dst, *c),
        Op::SliceLen(buf) => blk.push_slice_len_of(func, dst, *buf, None),
        Op::BoundsCheck { idx, .. } => {
            let r = ensure_root_gpr(func, blk, *idx, cache, aliases, next_tmp, reserved_mask)?;
            if r != dst {
                blk.mov_r(dst, r);
                cache.retain(|_, &mut cr| cr != dst);
            }
            cache.insert(nid, dst);
            return Some(());
        }
        Op::Project { owner, index } => {
            let Op::Gamma {
                pred,
                inputs,
                branches,
                ..
            } = &func.nodes[*owner].op
            else {
                return None;
            };
            if branches.len() != 2
                || !is_pure_passthrough(func, &func.regions[branches[0]])
                || !is_pure_passthrough(func, &func.regions[branches[1]])
            {
                return None;
            }
            let r_pred =
                ensure_root_gpr(func, blk, *pred, cache, aliases, next_tmp, reserved_mask)?;
            let br_val = |br_idx: usize| -> Option<NodeId> {
                let breg = &func.regions[branches[br_idx]];
                let res = *breg.results.get(*index)?;
                let pos = breg.arguments.iter().position(|&a| a == res)?;
                inputs.get(pos).copied()
            };
            let r0 = ensure_root_gpr(
                func,
                blk,
                br_val(0)?,
                cache,
                aliases,
                next_tmp,
                reserved_mask,
            )?;
            let r1 = ensure_root_gpr(
                func,
                blk,
                br_val(1)?,
                cache,
                aliases,
                next_tmp,
                reserved_mask,
            )?;
            blk.emit(
                LoweredOp::Select {
                    dst,
                    cond: r_pred,
                    t_val: r1,
                    f_val: r0,
                    elem_ty: node.ty,
                    cond_is_mask: false,
                },
                class_for_elem(node.ty),
                None,
            );
        }
        Op::RegionArg { .. } => {
            let &aliased = aliases.get(&nid)?;
            let r = ensure_root_gpr(func, blk, aliased, cache, aliases, next_tmp, reserved_mask)?;
            if r != dst {
                blk.mov_r(dst, r);
                cache.retain(|_, &mut cr| cr != dst);
            }
            cache.insert(nid, dst);
            return Some(());
        }
        Op::Add(..)
        | Op::Sub(..)
        | Op::Mul(..)
        | Op::Shl(..)
        | Op::Shr(..)
        | Op::Ushr(..)
        | Op::BitAnd(..)
        | Op::BitOr(..)
        | Op::BitXor(..)
        | Op::Min(..)
        | Op::Max(..) => {
            let (ak, a, b) = op_to_alu(&node.op)?;
            let saved_tmp = *next_tmp;
            let child_mask = if dst.class == RegClass::Gpr && dst.index < 16 {
                reserved_mask | (1u16 << dst.index)
            } else {
                reserved_mask
            };
            let ra = if let Some(&r) = cache.get(&a) {
                r
            } else {
                eval_root_target_masked(
                    func,
                    blk,
                    InvariantRef::RootNode(a),
                    dst,
                    cache,
                    aliases,
                    next_tmp,
                    child_mask,
                )?;
                dst
            };
            let rb = match func.nodes[b].op {
                Op::ConstInt(c) => MachineOperand::Imm(c),
                _ => MachineOperand::Reg(ensure_root_gpr(
                    func, blk, b, cache, aliases, next_tmp, child_mask,
                )?),
            };
            blk.push_alu(class_for_elem(node.ty), ak, dst, ra, rb, node.ty, 64);
            *next_tmp = saved_tmp;
            cache.retain(|_, &mut r| {
                r != dst
                    && (r.class != RegClass::Gpr
                        || r.index < saved_tmp
                        || (r.index < 16 && (reserved_mask & (1u16 << r.index)) != 0))
            });
        }
        Op::BitNot(a) => {
            let src = ensure_root_gpr(func, blk, *a, cache, aliases, next_tmp, reserved_mask)?;
            blk.emit(
                LoweredOp::Unary {
                    op: UnaryKind::BitNot,
                    dst,
                    src,
                    elem_ty: node.ty,
                },
                class_for_elem(node.ty),
                None,
            );
        }
        Op::Cast { val, to, signed } if !to.is_float() => {
            let src = ensure_root_gpr(func, blk, *val, cache, aliases, next_tmp, reserved_mask)?;
            blk.emit(
                LoweredOp::Cast {
                    dst,
                    src,
                    from: func.nodes[*val].ty,
                    to: *to,
                    signed: *signed,
                },
                class_for_elem(*to),
                None,
            );
        }
        _ => return None,
    }
    cache.retain(|_, &mut r| r != dst);
    cache.insert(nid, dst);
    Some(())
}

fn ensure_root_gpr(
    func: &Function,
    blk: &mut LoweredBlock,
    nid: NodeId,
    cache: &mut BTreeMap<NodeId, PhysReg>,
    aliases: &BTreeMap<NodeId, NodeId>,
    next_tmp: &mut u8,
    reserved_mask: u16,
) -> Option<PhysReg> {
    if let Some(&r) = cache.get(&nid) {
        return Some(r);
    }
    let dst = alloc_free_gpr(next_tmp, reserved_mask)?;
    eval_root_target_masked(
        func,
        blk,
        InvariantRef::RootNode(nid),
        dst,
        cache,
        aliases,
        next_tmp,
        reserved_mask,
    )?;
    Some(dst)
}

fn bound_static_hi_le_8(
    func: &Function,
    safety: Option<&SafetyWitness>,
    iref: InvariantRef,
    depth: u8,
) -> bool {
    if depth > 4 {
        return false;
    }
    match iref {
        InvariantRef::Const(c) => (0..=8).contains(&c),
        InvariantRef::RootNode(bn) => match func.nodes[bn].op {
            Op::Min(a, b) => {
                bound_static_hi_le_8(func, safety, InvariantRef::RootNode(a), depth + 1)
                    || bound_static_hi_le_8(func, safety, InvariantRef::RootNode(b), depth + 1)
            }
            Op::Select { cond, t_val, f_val } => {
                let min_match = match func.nodes[cond].op {
                    Op::Cmp(CmpKind::Lt | CmpKind::Ult, l, r) => l == t_val && r == f_val,
                    Op::Cmp(CmpKind::Gt | CmpKind::Ugt, l, r) => l == f_val && r == t_val,
                    _ => false,
                };
                if min_match {
                    bound_static_hi_le_8(func, safety, InvariantRef::RootNode(t_val), depth + 1)
                        || bound_static_hi_le_8(
                            func,
                            safety,
                            InvariantRef::RootNode(f_val),
                            depth + 1,
                        )
                } else {
                    bound_static_hi_le_8(func, safety, InvariantRef::RootNode(t_val), depth + 1)
                        && bound_static_hi_le_8(
                            func,
                            safety,
                            InvariantRef::RootNode(f_val),
                            depth + 1,
                        )
                }
            }
            Op::SliceLen(b) => func
                .bufs
                .get(usize::from(b))
                .and_then(|d| d.static_len)
                .is_some_and(|l| l <= 8),
            _ => {
                let d = node_domain(func, safety, func.root_region, bn);
                !d.is_empty() && d.lo >= 0 && d.hi <= 8
            }
        },
    }
}

pub(super) struct CyclicFastInfo {
    pub(super) load_buf: u8,
    pub(super) acc_init: InvariantRef,
    pub(super) hoisted_add: i64,
    pub(super) hoisted_mul: i64,
    pub(super) static_small8: bool,
}

pub(super) fn match_cyclic_fast_info(
    env: &LoopEmitCtx<'_>,
    normalize_idx: bool,
) -> Option<CyclicFastInfo> {
    let (func, spec, plan) = (env.func, env.spec, env.plan);
    if normalize_idx
        || !plan.shifted_bufs.is_empty()
        || plan.f32_reduce.is_some()
        || !plan.aos4_loads.is_empty()
        || spec.dual_trip.is_some()
        || plan.i_init != InvariantRef::Const(0)
        || plan.cmp_kind != CmpKind::Ult
        || plan.elem_ty.bytes() != 8
    {
        return None;
    }
    let LoopKind::Reduction {
        acc_init,
        vec_elem_root,
        hoisted_add,
        hoisted_mul,
        ..
    } = &plan.kind
    else {
        return None;
    };
    if plan.body_eval_order.as_slice() != [*vec_elem_root]
        || spec.load_shift_slots.contains_key(vec_elem_root)
        || spec
            .load_byte_offsets
            .get(vec_elem_root)
            .copied()
            .unwrap_or(0)
            != 0
    {
        return None;
    }
    let Op::Load { buf, .. } = func.nodes[*vec_elem_root].op else {
        return None;
    };
    if func
        .bufs
        .get(usize::from(buf))
        .is_none_or(|b| b.elem_ty != plan.elem_ty)
    {
        return None;
    }
    let static_small8 = bound_static_hi_le_8(func, env.safety, plan.bound, 0)
        || plan
            .bound2
            .is_some_and(|b2| bound_static_hi_le_8(func, env.safety, b2, 0));
    Some(CyclicFastInfo {
        load_buf: buf,
        acc_init: *acc_init,
        hoisted_add: *hoisted_add,
        hoisted_mul: *hoisted_mul,
        static_small8,
    })
}

pub(super) fn chain_has_static_small8(func: &Function, safety: Option<&SafetyWitness>) -> bool {
    let Some(chain) = super::simd_loop::detect_counted_loop_chain(func) else {
        return false;
    };
    chain.specs.len() == 1
        && matches!(
            chain.specs[0].kind,
            LoopKind::Reduction {
                hoisted_add,
                hoisted_mul,
                ..
            } if chain.specs[0].elem_ty.bytes() == 8 && (hoisted_add != 0 || hoisted_mul != 1)
        )
        && (bound_static_hi_le_8(func, safety, chain.specs[0].bound, 0)
            || chain.specs[0]
                .bound2
                .is_some_and(|b2| bound_static_hi_le_8(func, safety, b2, 0)))
}

pub(super) fn emit_static_small8_loop(
    env: &LoopEmitCtx<'_>,
    outer_blk_region: crate::ir::RegionId,
    blocks: &mut Vec<LoweredBlock>,
    base: usize,
    b_pre: usize,
    root_cache: &mut BTreeMap<NodeId, PhysReg>,
    aliases: &BTreeMap<NodeId, NodeId>,
    prelude_tmp: &mut u8,
) -> Option<(usize, u8)> {
    let (func, spec, plan) = (env.func, env.spec, env.plan);
    let body_id = plan.theta_body;
    blocks.truncate(base);
    let (b_epi_guard, b_epi_hdr, b_exit) = (base, base + 1, base + 2);
    for off in 0..3 {
        blocks.push(LoweredBlock {
            id: base + off,
            region: if off == 1 { body_id } else { outer_blk_region },
            align16: off == 1,
            is_loop_header: off == 1,
            instrs: Vec::new(),
        });
    }
    eval_root_target_masked(
        func,
        &mut blocks[b_pre],
        plan.i_init,
        plan.r_idx,
        root_cache,
        aliases,
        prelude_tmp,
        plan.tmp_reserved_mask,
    )?;
    blocks[b_pre].jmp(b_epi_guard);
    blocks[b_epi_guard].cbr_r(CmpKind::Uge, plan.r_idx, plan.r_lim, b_exit);
    blocks[b_epi_guard].jmp(b_epi_hdr);
    emit_scalar_epilogue(func, spec, plan, &mut blocks[b_epi_hdr])?;
    blocks[b_epi_hdr].alu_i(AluKind::Add, plan.r_idx, plan.r_idx, 1, ElemTy::U64);
    blocks[b_epi_hdr].cbr_r(plan.cmp_kind, plan.r_idx, plan.r_lim, b_epi_hdr);
    blocks[b_epi_hdr].jmp(b_exit);
    Some((b_exit, 0))
}

pub(super) fn emit_cyclic_runtime_small_loop(
    env: &LoopEmitCtx<'_>,
    cf: &CyclicFastInfo,
    blocks: &mut Vec<LoweredBlock>,
    b_epi_guard: usize,
) -> usize {
    let plan = env.plan;
    let fast_free_gprs: Vec<PhysReg> = (0..MAX_SAFE_GPR)
        .filter(|&g| (plan.tmp_reserved_mask & (1u16 << g)) == 0)
        .map(PhysReg::gpr)
        .collect();
    let Some(r_acc) = plan.r_acc else {
        return b_epi_guard;
    };
    let (r_t0, r_t1, r_ld) = if cf.acc_init == InvariantRef::Const(0) && fast_free_gprs.len() >= 2 {
        (r_acc, fast_free_gprs[0], fast_free_gprs[1])
    } else if fast_free_gprs.len() >= 3 {
        (fast_free_gprs[0], fast_free_gprs[1], fast_free_gprs[2])
    } else {
        return b_epi_guard;
    };
    let base_small = blocks.len();
    let (b_small_pre, b_small_4x, b_small_fin) = (base_small, base_small + 1, base_small + 2);
    for off in 0..3 {
        blocks.push(LoweredBlock {
            id: base_small + off,
            region: plan.theta_body,
            align16: off == 1,
            is_loop_header: off == 1,
            instrs: Vec::new(),
        });
    }
    if r_t0 != r_acc {
        blocks[b_small_pre].mov_i(r_t0, 0);
    }
    blocks[b_small_pre].mov_i(r_t1, 0);
    blocks[b_small_pre].alu_i(AluKind::And, plan.r_vec_lim, plan.r_lim, !3i64, ElemTy::U64);
    blocks[b_small_pre].cbr_i(CmpKind::Eq, plan.r_vec_lim, 0, b_epi_guard);
    blocks[b_small_pre].jmp(b_small_4x);

    for c in 0..4i32 {
        let acc_c = if c % 2 == 0 { r_t0 } else { r_t1 };
        blocks[b_small_4x].ld_s(
            SelectedClass::Scalar64,
            r_ld,
            cf.load_buf,
            Some(plan.r_idx),
            c * 8,
            plan.elem_ty,
        );
        blocks[b_small_4x].push_alu(
            SelectedClass::Scalar64,
            AluKind::Add,
            acc_c,
            acc_c,
            MachineOperand::Reg(r_ld),
            plan.elem_ty,
            64,
        );
    }
    blocks[b_small_4x].alu_i(AluKind::Add, plan.r_idx, plan.r_idx, 4, ElemTy::U64);
    blocks[b_small_4x].cbr_r(plan.cmp_kind, plan.r_idx, plan.r_vec_lim, b_small_4x);
    blocks[b_small_4x].jmp(b_small_fin);

    blocks[b_small_fin].push_alu(
        SelectedClass::Scalar64,
        AluKind::Add,
        r_t0,
        r_t0,
        MachineOperand::Reg(r_t1),
        plan.elem_ty,
        64,
    );
    if cf.hoisted_mul != 1 {
        blocks[b_small_fin].push_alu(
            SelectedClass::Scalar64,
            AluKind::Mul,
            r_t0,
            r_t0,
            MachineOperand::Imm(cf.hoisted_mul),
            plan.elem_ty,
            64,
        );
    }
    if r_t0 != r_acc {
        blocks[b_small_fin].push_alu(
            SelectedClass::Scalar64,
            AluKind::Add,
            r_acc,
            r_acc,
            MachineOperand::Reg(r_t0),
            plan.elem_ty,
            64,
        );
    }
    if cf.hoisted_add != 0 {
        if cf.hoisted_add == 1 {
            blocks[b_small_fin].push_alu(
                SelectedClass::Scalar64,
                AluKind::Add,
                r_acc,
                r_acc,
                MachineOperand::Reg(plan.r_vec_lim),
                plan.elem_ty,
                64,
            );
        } else {
            blocks[b_small_fin].push_alu(
                SelectedClass::Scalar64,
                AluKind::Mul,
                r_t1,
                plan.r_vec_lim,
                MachineOperand::Imm(cf.hoisted_add),
                plan.elem_ty,
                64,
            );
            blocks[b_small_fin].push_alu(
                SelectedClass::Scalar64,
                AluKind::Add,
                r_acc,
                r_acc,
                MachineOperand::Reg(r_t1),
                plan.elem_ty,
                64,
            );
        }
    }
    let (b_epi_hdr, b_exit) = (b_epi_guard + 1, b_epi_guard + 2);
    let exit_cmp = if plan.cmp_kind == CmpKind::Lt {
        CmpKind::Ge
    } else {
        CmpKind::Uge
    };
    blocks[b_small_fin].cbr_r(exit_cmp, plan.r_idx, plan.r_lim, b_exit);
    blocks[b_small_fin].jmp(b_epi_hdr);
    b_small_pre
}
