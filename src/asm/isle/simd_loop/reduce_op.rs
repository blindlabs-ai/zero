//! Bit-exact integer associative reduction helpers (`BitXor`, `BitOr`) for `simd_loop`.

use std::collections::BTreeMap;

use crate::ir::{AluKind, ElemTy, Function, MachineOp, MachineOperand, NodeId, Op, PhysReg};

use super::super::lower::class_for_elem;
use super::super::patterns::{LoweredBlock, LoweredOp, SelectedClass, op_to_alu};
use super::{
    CountedLoopSpec, InvariantRef, LoopKind, LowerPlan, MAX_SAFE_GPR, REDUCE_TMP0,
    ThetaDagCollectCtx,
};

/// Associative reduction operator supported by `simd_loop::LoopKind::Reduction`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::asm::isle) enum ReductionOp {
    Add,
    BitXor,
    BitOr,
}

impl ReductionOp {
    /// Returns the matching `AluKind` for both vector lanes and scalar epilogue.
    #[must_use]
    pub(in crate::asm::isle) const fn alu_kind(self) -> AluKind {
        match self {
            Self::Add => AluKind::Add,
            Self::BitXor => AluKind::Xor,
            Self::BitOr => AluKind::Or,
        }
    }

    /// Matches `tb_acc OP elem_root` (in either operand order) in `Theta` result `next_acc`.
    #[must_use]
    pub(in crate::asm::isle) fn from_op(op: &Op, tb_acc: NodeId) -> Option<(Self, NodeId)> {
        match *op {
            Op::Add(a, b) if a == tb_acc => Some((Self::Add, b)),
            Op::Add(a, b) if b == tb_acc => Some((Self::Add, a)),
            Op::BitXor(a, b) if a == tb_acc => Some((Self::BitXor, b)),
            Op::BitXor(a, b) if b == tb_acc => Some((Self::BitXor, a)),
            Op::BitOr(a, b) if a == tb_acc => Some((Self::BitOr, b)),
            Op::BitOr(a, b) if b == tb_acc => Some((Self::BitOr, a)),
            _ => None,
        }
    }
}

/// Validates a zero-extended narrow bitwise sub-DAG inside `Op::Cast` (e.g. `(x[i] ^ y[i]) as u32`)
/// where zero-extension commutes bit-exact with `BitXor`/`BitOr`/`BitAnd`, and collects its nodes.
pub(super) fn collect_widened_bitwise_cast(
    d: &mut ThetaDagCollectCtx<'_>,
    nid: NodeId,
    val: NodeId,
    to: ElemTy,
    signed: bool,
) -> bool {
    if signed || !to.is_int() || to.bytes() != d.elem_ty.bytes() {
        return false;
    }
    let src_ty = d.func.nodes[val].ty;
    if !src_ty.is_int() || !src_ty.is_unsigned() || src_ty.bytes() >= d.elem_ty.bytes() {
        return false;
    }
    let mut stack = vec![val];
    let mut sub_nodes = Vec::new();
    while let Some(cur) = stack.pop() {
        if d.visited.contains(&cur) {
            continue;
        }
        let node = &d.func.nodes[cur];
        if node.region != d.body {
            let Some(iref) = (d.resolve)(cur) else {
                return false;
            };
            let InvariantRef::Const(c) = iref else {
                return false;
            };
            let max_c = (1i64 << src_ty.bits()) - 1;
            if !(0..=max_c).contains(&c) {
                return false;
            }
            d.invariants.insert(cur, InvariantRef::Const(c));
            d.visited.insert(cur);
            continue;
        }
        match node.op {
            Op::ConstInt(c) => {
                let max_c = (1i64 << src_ty.bits()) - 1;
                if !(0..=max_c).contains(&c) {
                    return false;
                }
                d.invariants.insert(cur, InvariantRef::Const(c));
                d.visited.insert(cur);
            }
            Op::Load { buf, idx, .. } => {
                let Some(bdecl) = d.func.bufs.get(usize::from(buf)) else {
                    return false;
                };
                if (idx != d.tb_i && d.alt_iv != Some(idx))
                    || bdecl.elem_ty != src_ty
                    || !super::plan::is_supported_widening_load(bdecl.elem_ty, d.elem_ty)
                {
                    return false;
                }
                *d.has_load = true;
                sub_nodes.push(cur);
            }
            Op::BitXor(a, b) | Op::BitOr(a, b) | Op::BitAnd(a, b) if node.ty == src_ty => {
                sub_nodes.push(cur);
                stack.push(a);
                stack.push(b);
            }
            _ => return false,
        }
    }
    for &sn in sub_nodes.iter().rev() {
        if d.visited.insert(sn) {
            d.order.push(sn);
        }
    }
    d.visited.insert(nid);
    d.order.push(nid);
    true
}

/// Emits horizontal `BitXor`/`BitOr` reduction across all `%ymm` lanes of `v_acc`
/// into `hreduce_dst` using existing `vpermq`/`vpshufd`/`vmovd`/`vmovq` encodings.
pub(in crate::asm::isle) fn emit_bitop_hreduce(
    blk: &mut LoweredBlock,
    class: SelectedClass,
    elem_ty: ElemTy,
    op: ReductionOp,
    v_acc: PhysReg,
    hreduce_dst: PhysReg,
    tmp_gpr: Option<PhysReg>,
) -> Option<()> {
    let vt = PhysReg::vec(REDUCE_TMP0);
    let ak = op.alu_kind();
    let lanes = class.lanes();
    let steps = [(0xD0u8, 0x4Eu8), (0xE0, 0x4E), (0xE0, 0xB1)];
    let n_steps = if class == SelectedClass::VecI64x4 {
        2
    } else {
        3
    };
    for &(tag, imm8) in &steps[..n_steps] {
        let mut mask = [0u8; 32];
        mask[0] = imm8;
        mask[1] = tag;
        blk.push(
            LoweredOp::Shuffle {
                dst: vt,
                lhs: v_acc,
                rhs: v_acc,
                mask,
                lanes,
            },
            class,
            None,
            MachineOp::SimdShuffle {
                dst: vt,
                lhs: v_acc,
                rhs: v_acc,
                lanes,
            },
        );
        blk.valu_r(class, ak, v_acc, v_acc, vt, elem_ty);
    }
    let mov_cls = if elem_ty.bytes() == 8 {
        SelectedClass::VecI64x4
    } else {
        SelectedClass::VecI32x8
    };
    blk.push(
        LoweredOp::Mov {
            dst: hreduce_dst,
            src: MachineOperand::Reg(v_acc),
        },
        mov_cls,
        None,
        MachineOp::Mov {
            dst: hreduce_dst,
            src: MachineOperand::Reg(v_acc),
        },
    );
    if elem_ty.bytes() <= 2 {
        let tg = tmp_gpr?;
        blk.push_alu(
            SelectedClass::Scalar32,
            AluKind::Ushr,
            tg,
            hreduce_dst,
            MachineOperand::Imm(16),
            ElemTy::U32,
            32,
        );
        blk.push_alu(
            SelectedClass::Scalar32,
            ak,
            hreduce_dst,
            hreduce_dst,
            MachineOperand::Reg(tg),
            ElemTy::U32,
            32,
        );
        if elem_ty.bytes() == 1 {
            blk.push_alu(
                SelectedClass::Scalar32,
                AluKind::Ushr,
                tg,
                hreduce_dst,
                MachineOperand::Imm(8),
                ElemTy::U32,
                32,
            );
            blk.push_alu(
                SelectedClass::Scalar32,
                ak,
                hreduce_dst,
                hreduce_dst,
                MachineOperand::Reg(tg),
                ElemTy::U32,
                32,
            );
        }
    }
    if elem_ty.bytes() <= 4 {
        blk.emit(
            LoweredOp::Cast {
                dst: hreduce_dst,
                src: hreduce_dst,
                from: ElemTy::I64,
                to: elem_ty,
                signed: !elem_ty.is_unsigned(),
            },
            class_for_elem(elem_ty),
            None,
        );
    }
    Some(())
}

/// Scalar epilogue for `BitXor` / `BitOr` `LoopKind::Reduction` (kept in `O_C5`).
pub(in crate::asm::isle) fn emit_bitop_scalar_epilogue(
    func: &Function,
    spec: &CountedLoopSpec,
    plan: &LowerPlan,
    blk: &mut LoweredBlock,
    op: ReductionOp,
) -> Option<()> {
    let LoopKind::Reduction { elem_root, .. } = &plan.kind else {
        return None;
    };
    let r_acc = plan.r_acc?;
    let mut regs: BTreeMap<NodeId, PhysReg> = BTreeMap::new();
    let mut used_tmp_mask = 0u16;
    let alloc_gpr = |mask: &mut u16| -> Option<PhysReg> {
        let g = (0..MAX_SAFE_GPR)
            .find(|&idx| ((plan.tmp_reserved_mask | *mask) & (1u16 << idx)) == 0)?;
        *mask |= 1u16 << g;
        Some(PhysReg::gpr(g))
    };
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
    let eff_load_buf = |load_nid: NodeId, orig_buf: u8| -> u8 {
        spec.load_shift_slots
            .get(&load_nid)
            .and_then(|&slot| plan.shifted_bufs.get(slot))
            .map_or(orig_buf, |x| x.0)
    };
    for &nid in &spec.body_eval_order {
        let node = &func.nodes[nid];
        let dst = alloc_gpr(&mut used_tmp_mask)?;
        match &node.op {
            Op::Load { buf, .. } => {
                let bty = func.bufs.get(usize::from(*buf))?.elem_ty;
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
                    let src = match resolve_op(*val, &regs)? {
                        MachineOperand::Reg(r) => r,
                        MachineOperand::Imm(c) => {
                            blk.mov_i(dst, c);
                            dst
                        }
                        _ => return None,
                    };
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
            _ => return None,
        }
        regs.insert(nid, dst);
    }
    let sc_cls = class_for_elem(plan.elem_ty);
    blk.push_alu(
        sc_cls,
        op.alu_kind(),
        r_acc,
        r_acc,
        resolve_op(*elem_root, &regs)?,
        plan.elem_ty,
        64,
    );
    if plan.elem_ty.bytes() <= 4 {
        blk.emit(
            LoweredOp::Cast {
                dst: r_acc,
                src: r_acc,
                from: ElemTy::I64,
                to: plan.elem_ty,
                signed: !plan.elem_ty.is_unsigned(),
            },
            sc_cls,
            None,
        );
    }
    Some(())
}
