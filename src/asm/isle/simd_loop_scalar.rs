//! Scalar epilogue and root-prelude evaluation for `simd_loop`.

use std::collections::BTreeMap;

use crate::ir::{AluKind, ElemTy, Function, MachineOperand, NodeId, Op, PhysReg};
use crate::monoid::is_pure_passthrough;

use super::lower::class_for_elem;
use super::patterns::{LoweredBlock, LoweredOp, SelectedClass, UnaryKind, op_to_alu};
use super::simd_loop::{
    CountedLoopSpec, InvariantRef, LoopKind, LowerPlan, MAX_SAFE_VEC, alloc_free_gpr,
    match_f32_minmax_select,
};

pub(super) fn emit_scalar_epilogue(
    func: &Function,
    spec: &CountedLoopSpec,
    plan: &LowerPlan,
    blk: &mut LoweredBlock,
) -> Option<()> {
    if plan.elem_ty == ElemTy::F32 {
        return emit_f32_scalar_epilogue(func, spec, plan, blk);
    }
    let (mut regs, mut next_g) = (BTreeMap::new(), 0u8);
    let mut alloc_g = || alloc_free_gpr(&mut next_g, plan.tmp_reserved_mask);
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
                    alloc: &mut dyn FnMut() -> Option<PhysReg>|
     -> Option<PhysReg> {
        match op {
            MachineOperand::Reg(r) => Some(r),
            MachineOperand::Imm(c) => {
                let r = alloc()?;
                blk.mov_i(r, c);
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

    for &nid in &spec.body_eval_order {
        let node = &func.nodes[nid];
        let dst = alloc_g()?;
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
                let lhs = ensure_g(resolve_op(*a, &regs)?, blk, &mut alloc_g)?;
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
                let vc = ensure_g(resolve_op(*cond, &regs)?, blk, &mut alloc_g)?;
                let vt = ensure_g(resolve_op(*t_val, &regs)?, blk, &mut alloc_g)?;
                let vf = ensure_g(resolve_op(*f_val, &regs)?, blk, &mut alloc_g)?;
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
                    let src = ensure_g(resolve_op(*val, &regs)?, blk, &mut alloc_g)?;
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
        regs.insert(nid, dst);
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
                let src_r = ensure_g(resolve_op(st.val_node, &regs)?, blk, &mut alloc_g)?;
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
            }
        }
        LoopKind::Map {
            stores,
            store_stride: 2,
        } if stores.len() == 2 => {
            let r_idx2 = alloc_g()?;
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
                let src_r = ensure_g(resolve_op(st.val_node, &regs)?, blk, &mut alloc_g)?;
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
    let (mut regs, mut next_v) = (BTreeMap::new(), plan.next_free_vec);
    let mut alloc_v = || -> Option<PhysReg> {
        if next_v >= MAX_SAFE_VEC {
            return None;
        }
        let r = PhysReg::vec(next_v);
        next_v += 1;
        Some(r)
    };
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
        let dst = alloc_v()?;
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
                let (ak, lhs, rhs) = match_f32_minmax_select(func, nid)?;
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
            let ra = ensure_root_gpr(func, blk, a, cache, aliases, next_tmp, reserved_mask)?;
            let rb = match func.nodes[b].op {
                Op::ConstInt(c) => MachineOperand::Imm(c),
                _ => MachineOperand::Reg(ensure_root_gpr(
                    func,
                    blk,
                    b,
                    cache,
                    aliases,
                    next_tmp,
                    reserved_mask,
                )?),
            };
            blk.push_alu(class_for_elem(node.ty), ak, dst, ra, rb, node.ty, 64);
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
