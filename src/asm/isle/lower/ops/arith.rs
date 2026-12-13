//! Arithmetic, unary, Barrett-division, and Mersenne-remainder lowering.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AluKind, ArchProfile, DangerSignal, ElemTy, MachineOp, MachineOperand, NodeId, Op, PhysReg,
    RegClass, RegionId,
};

use super::super::super::patterns::{LoweredInstr, LoweredOp, SelectedClass, UnaryKind, op_to_alu};
use super::super::consts::BOOL_CAST_PROBE_DEPTH;
use super::super::spc_const::is_proven_bool;
use super::super::types::{GeneralLowerCtx, count_node_uses};

impl<'a> GeneralLowerCtx<'a> {
    fn is_single_use_u32_local(&self, region_id: RegionId, nid: NodeId) -> bool {
        let node = &self.func.nodes[nid];
        node.region == region_id
            && node.ty == ElemTy::U32
            && !self.is_spilled(nid)
            && !self.fused_lsb_parts.contains(&nid)
            && count_node_uses(self.func, nid) == 1
    }

    fn const_imm_of(&self, nid: NodeId) -> Option<i64> {
        if let Some(c) = self.const_vals.get(nid).copied().flatten() {
            return Some(c);
        }
        match self.operand_of(nid) {
            Ok(MachineOperand::Imm(c)) => Some(c),
            _ => match self.func.nodes[nid].op {
                Op::ConstInt(c) => Some(self.func.nodes[nid].ty.cast_i64(c)),
                _ => None,
            },
        }
    }

    fn match_lsb_xor_arm(
        &self,
        region_id: RegionId,
        ushr_id: NodeId,
        and2_id: NodeId,
    ) -> Option<(NodeId, u32, [NodeId; 4])> {
        if !self.is_single_use_u32_local(region_id, ushr_id)
            || !self.is_single_use_u32_local(region_id, and2_id)
        {
            return None;
        }
        let Op::Ushr(x0, shift_amt) = self.func.nodes[ushr_id].op else {
            return None;
        };
        if self.const_imm_of(shift_amt)? != 1 {
            return None;
        }
        let Op::BitAnd(p, q) = self.func.nodes[and2_id].op else {
            return None;
        };
        for (neg_id, poly_id) in [(p, q), (q, p)] {
            let Some(poly_imm) = self.const_imm_of(poly_id) else {
                continue;
            };
            if (u32::try_from(poly_imm).is_err() && i32::try_from(poly_imm).is_err())
                || !self.is_single_use_u32_local(region_id, neg_id)
            {
                continue;
            }
            let and1_id = match self.func.nodes[neg_id].op {
                Op::Neg(inner) => inner,
                Op::Sub(z, inner) if self.const_imm_of(z) == Some(0) => inner,
                _ => continue,
            };
            if !self.is_single_use_u32_local(region_id, and1_id) {
                continue;
            }
            let Op::BitAnd(u, v) = self.func.nodes[and1_id].op else {
                continue;
            };
            if [(u, v), (v, u)]
                .into_iter()
                .any(|(l, r)| l == x0 && self.const_imm_of(r) == Some(1))
            {
                return Some((x0, poly_imm as u32, [ushr_id, and1_id, neg_id, and2_id]));
            }
        }
        None
    }

    pub(super) fn collect_fused_lsb_xors(
        &mut self,
        region_id: RegionId,
        region_nodes: &[NodeId],
    ) -> BTreeMap<NodeId, (PhysReg, u32)> {
        let mut lsb_fused = BTreeMap::new();
        if !matches!(
            self.profile,
            ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512
        ) {
            return lsb_fused;
        }
        let node_pos: BTreeMap<NodeId, usize> = region_nodes
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i))
            .collect();
        for (xor_idx, &nid) in region_nodes.iter().enumerate() {
            let node = &self.func.nodes[nid];
            if node.ty != ElemTy::U32 || self.is_spilled(nid) {
                continue;
            }
            let Op::BitXor(a, b) = node.op else { continue };
            let Some((x0, poly, parts)) = self
                .match_lsb_xor_arm(region_id, a, b)
                .or_else(|| self.match_lsb_xor_arm(region_id, b, a))
            else {
                continue;
            };
            let Ok(MachineOperand::Reg(src)) = self.operand_of(x0) else {
                continue;
            };
            if src.class != RegClass::Gpr {
                continue;
            }
            let Some(earliest_idx) = parts
                .iter()
                .map(|id| node_pos.get(id).copied())
                .collect::<Option<Vec<_>>>()
                .and_then(|v| v.into_iter().min())
            else {
                continue;
            };
            if earliest_idx < xor_idx
                && self.cmp_operands_unclobbered_except(
                    &region_nodes[earliest_idx + 1..xor_idx],
                    src,
                    MachineOperand::Imm(0),
                    &parts,
                )
            {
                self.fused_lsb_parts.extend(parts);
                lsb_fused.insert(nid, (src, poly));
            }
        }
        lsb_fused
    }

    pub(super) fn lower_alu(
        &mut self,
        cur_block: usize,
        nid: NodeId,
        class: SelectedClass,
        lsb_fused: Option<(PhysReg, u32)>,
    ) -> Result<(), DangerSignal> {
        if self.fused_cmps.contains(&nid) || self.fused_lsb_parts.contains(&nid) {
            return Ok(());
        }
        let ty = self.func.nodes[nid].ty;
        let (s0, s1) = self.spill_scratches();
        if let Some((src, poly)) = lsb_fused {
            let (dst, spill) = self.resolve_dst_and_spill_in_block(cur_block, nid, 0)?;
            let op = LoweredOp::BranchlessLsbXor {
                dst,
                src,
                poly,
                elem_ty: ty,
            };
            let w = MachineOp::Alu {
                kind: AluKind::Xor,
                dst,
                lhs: src,
                rhs: MachineOperand::Imm(i64::from(poly)),
                width_bits: 32,
            };
            return self.emit_dst(
                cur_block,
                nid,
                dst,
                spill,
                LoweredInstr::new(op, class, Some(nid), w),
            );
        }
        let (raw_ak, mut a, mut b) =
            op_to_alu(&self.func.nodes[nid].op).expect("matched binary alu");
        let ak = if ty.is_float() {
            match raw_ak {
                AluKind::Add => AluKind::FAdd,
                AluKind::Sub => AluKind::FSub,
                AluKind::Mul => AluKind::FMul,
                AluKind::Div => AluKind::FDiv,
                other => other,
            }
        } else {
            raw_ak
        };
        let (dst, spill) = self.resolve_dst_and_spill_in_block(cur_block, nid, 0)?;
        let (mut op_a, mut op_b) = (self.operand_of(a)?, self.operand_of(b)?);
        if ak == AluKind::Sub
            && op_a == MachineOperand::Imm(0)
            && !ty.is_float()
            && !matches!(op_b, MachineOperand::Imm(_) | MachineOperand::Mem { .. })
        {
            let src = match op_b {
                MachineOperand::Reg(r) => {
                    self.forbid_gpr(r);
                    r
                }
                MachineOperand::StackSlot(slot) => {
                    let sc = self.borrow_or_scratch(cur_block, s0, 0)?;
                    self.emit_spill_load(cur_block, sc, slot, self.func.nodes[b].ty, b);
                    sc
                }
                _ => unreachable!(),
            };
            let ins = LoweredInstr::unary(
                class,
                UnaryKind::Neg,
                dst,
                src,
                ty,
                MachineOperand::Imm(0),
                Some(nid),
            );
            return self.emit_dst(cur_block, nid, dst, spill, ins);
        }
        let comm = matches!(
            ak,
            AluKind::Add | AluKind::Mul | AluKind::And | AluKind::Or | AluKind::Xor
        ) || (matches!(ak, AluKind::Min | AluKind::Max) && !ty.is_float());
        if comm && matches!(op_a, MachineOperand::Imm(_)) && !matches!(op_b, MachineOperand::Imm(_))
        {
            std::mem::swap(&mut a, &mut b);
            std::mem::swap(&mut op_a, &mut op_b);
        }
        if !ty.is_float()
            && let MachineOperand::Imm(imm) = op_b
        {
            let all_ones =
                (ty == ElemTy::U32 && (imm as u32) == u32::MAX) || (ty.bits() == 64 && imm == -1);
            let is_identity = (imm == 0
                && ty.bits() >= 32
                && matches!(
                    ak,
                    AluKind::Add
                        | AluKind::Sub
                        | AluKind::Or
                        | AluKind::Xor
                        | AluKind::Shl
                        | AluKind::Shr
                        | AluKind::Ushr
                ))
                || (imm == 1 && ty.bits() >= 32 && ak == AluKind::Mul)
                || (all_ones && ak == AluKind::And);
            if is_identity {
                if op_a == MachineOperand::Reg(dst) && spill.is_none() {
                    return Ok(());
                }
                self.materialize_into(cur_block, dst, a, ty, Some(nid))?;
                if let Some(slot) = spill {
                    self.emit_spill_store(cur_block, slot, dst, ty, nid);
                }
                return Ok(());
            }
            if imm == 0 && matches!(ak, AluKind::Mul | AluKind::And) {
                let ins = LoweredInstr::mov(class, dst, MachineOperand::Imm(0), Some(nid));
                return self.emit_dst(cur_block, nid, dst, spill, ins);
            }
        }
        let lhs = match op_a {
            MachineOperand::Reg(r) => {
                self.forbid_gpr(r);
                r
            }
            MachineOperand::StackSlot(slot) => {
                let sc = self.borrow_or_scratch(cur_block, s0, 0)?;
                self.emit_spill_load(cur_block, sc, slot, self.func.nodes[a].ty, a);
                sc
            }
            MachineOperand::Imm(c) => {
                let imm_dst = if op_b == MachineOperand::Reg(dst) {
                    if dst.class == RegClass::Vec {
                        let max_v = self.profile.budget().max_vecs;
                        (0..max_v)
                            .rev()
                            .map(|i| PhysReg::vec(i as u8))
                            .find(|&r| {
                                r != dst
                                    && !self.map.assignments.values().any(|&a| a == r)
                                    && !self.aliases.values().any(|&a| a == r)
                            })
                            .unwrap_or_else(|| PhysReg::vec((max_v - 1) as u8))
                    } else {
                        let cand = if s0 != Some(dst) { s0 } else { s1 };
                        let dst_bit = if dst.class == RegClass::Gpr && dst.index < 32 {
                            1u32 << dst.index
                        } else {
                            0
                        };
                        self.borrow_or_scratch(cur_block, cand, dst_bit)?
                    }
                } else {
                    dst
                };
                let sn = (imm_dst == dst).then_some(nid);
                self.push_ins(
                    cur_block,
                    LoweredInstr::mov(class, imm_dst, MachineOperand::Imm(c), sn),
                );
                imm_dst
            }
            MachineOperand::Mem { .. } => dst,
        };
        let rhs = if a == b && self.is_spilled(a) {
            MachineOperand::Reg(lhs)
        } else {
            self.operand_reg_or_imm(cur_block, b, s1)?
        };
        let emit_ty =
            if ty == ElemTy::Bool && matches!(ak, AluKind::And | AluKind::Or | AluKind::Xor) && {
                let mut vis = BTreeSet::new();
                is_proven_bool(
                    self.func,
                    &self.const_vals,
                    a,
                    BOOL_CAST_PROBE_DEPTH,
                    &mut vis,
                ) && is_proven_bool(
                    self.func,
                    &self.const_vals,
                    b,
                    BOOL_CAST_PROBE_DEPTH,
                    &mut vis,
                )
            } {
                ElemTy::U64
            } else {
                ty
            };
        let ins = LoweredInstr::alu(
            class,
            ak,
            dst,
            lhs,
            rhs,
            emit_ty,
            emit_ty.bits().max(32),
            Some(nid),
        );
        self.emit_dst(cur_block, nid, dst, spill, ins)
    }

    pub(super) fn lower_unary(
        &mut self,
        cur_block: usize,
        nid: NodeId,
        src_id: NodeId,
        uk: UnaryKind,
        class: SelectedClass,
    ) -> Result<(), DangerSignal> {
        if self.fused_lsb_parts.contains(&nid) {
            return Ok(());
        }
        let ty = self.func.nodes[nid].ty;
        let (s0, _) = self.spill_scratches();
        let (dst, spill) = self.resolve_dst_and_spill_in_block(cur_block, nid, 0)?;
        let src = match self.operand_of(src_id)? {
            MachineOperand::Reg(r) => {
                self.forbid_gpr(r);
                r
            }
            MachineOperand::StackSlot(slot) => {
                let sc = self.borrow_or_scratch(cur_block, s0, 0)?;
                self.emit_spill_load(cur_block, sc, slot, self.func.nodes[src_id].ty, src_id);
                sc
            }
            MachineOperand::Imm(c) => {
                self.push_ins(
                    cur_block,
                    LoweredInstr::mov(class, dst, MachineOperand::Imm(c), Some(nid)),
                );
                dst
            }
            MachineOperand::Mem { .. } => dst,
        };
        let ins = if ty == ElemTy::F32 && uk == UnaryKind::Neg {
            LoweredInstr::new(
                LoweredOp::Unary {
                    op: uk,
                    dst,
                    src,
                    elem_ty: ty,
                },
                class,
                Some(nid),
                MachineOp::Alu {
                    kind: AluKind::Xor,
                    dst,
                    lhs: src,
                    rhs: MachineOperand::Imm(i64::from(0x8000_0000u32)),
                    width_bits: 32,
                },
            )
        } else if ty == ElemTy::F64 && uk == UnaryKind::Neg {
            LoweredInstr::new(
                LoweredOp::Unary {
                    op: uk,
                    dst,
                    src,
                    elem_ty: ty,
                },
                class,
                Some(nid),
                MachineOp::Alu {
                    kind: AluKind::Xor,
                    dst,
                    lhs: src,
                    rhs: MachineOperand::Imm(0x8000_0000_0000_0000u64 as i64),
                    width_bits: 64,
                },
            )
        } else {
            LoweredInstr::unary(class, uk, dst, src, ty, MachineOperand::Reg(src), Some(nid))
        };
        self.emit_dst(cur_block, nid, dst, spill, ins)
    }

    pub(super) fn lower_fast_div_rem(
        &mut self,
        cur_block: usize,
        nid: NodeId,
        val: NodeId,
        class: SelectedClass,
        build: impl FnOnce(PhysReg, PhysReg) -> (LoweredOp, MachineOp),
    ) -> Result<(), DangerSignal> {
        let (s0, _) = self.spill_scratches();
        let (dst, spill) = self.resolve_dst_and_spill_in_block(cur_block, nid, 0)?;
        let src = self.load_operand_with_scratch(cur_block, val, s0)?;
        let (lop, wop) = build(dst, src);
        self.emit_dst(
            cur_block,
            nid,
            dst,
            spill,
            LoweredInstr::new(lop, class, Some(nid), wop),
        )
    }
}
