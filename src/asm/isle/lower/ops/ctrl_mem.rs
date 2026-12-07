//! Slice-length, memory load/store, bounds-check, and safety-assert lowering.

use crate::ir::{
    CmpKind, DangerSignal, ElemTy, MachineOp, MachineOperand, NodeId, PhysReg, RegionId,
};

use super::super::super::patterns::{
    IslePattern, LoweredInstr, LoweredOp, SelectedClass, is_discharged, node_domain, select_rule,
};
use super::super::types::{GeneralLowerCtx, class_for_elem};

fn mem_index_disp(idx_op: MachineOperand, elem_ty: ElemTy) -> (Option<PhysReg>, i32) {
    match idx_op {
        MachineOperand::Imm(i) => (None, (i * i64::from(elem_ty.bytes())) as i32),
        MachineOperand::Reg(r) => (Some(r), 0),
        MachineOperand::Mem { .. } | MachineOperand::StackSlot(_) => (None, 0),
    }
}

impl<'a> GeneralLowerCtx<'a> {
    pub(super) fn lower_slice_len(
        &mut self,
        cur_block: usize,
        nid: NodeId,
        buf: u8,
    ) -> Result<(), DangerSignal> {
        let is_dyn = self
            .func
            .bufs
            .get(usize::from(buf))
            .is_some_and(|b| b.known_len().is_none() && b.lanes == 0);
        if is_dyn && !self.map.assignments.contains_key(&nid) && !self.is_spilled(nid) {
            if self.map.buf_len_regs.contains_key(&buf) {
                return Ok(());
            }
            return Err(DangerSignal::TcbRefinementFailure {
                node: nid,
                detail: format!(
                    "missing RegMap::buf_len_regs entry for dynamic SliceLen buf {buf}"
                ),
            });
        }
        let (dst, spill) = match self.resolve_dst_and_spill_in_block(cur_block, nid, 0) {
            Ok(res) => res,
            Err(DangerSignal::TcbRefinementFailure { .. })
                if self
                    .func
                    .bufs
                    .get(usize::from(buf))
                    .and_then(|b| b.known_len())
                    .is_some() =>
            {
                return Ok(());
            }
            Err(err) => return Err(err),
        };
        let src = if let Some(lanes) = self.func.bufs.get(usize::from(buf)).and_then(|b| {
            b.known_len()
                .or((b.lanes > 0).then_some(usize::from(b.lanes)))
        }) {
            MachineOperand::Imm(lanes as i64)
        } else if let Some(&len_reg) = self.map.buf_len_regs.get(&buf) {
            MachineOperand::Reg(len_reg)
        } else {
            return Err(DangerSignal::TcbRefinementFailure {
                node: nid,
                detail: format!(
                    "missing RegMap::buf_len_regs entry for dynamic SliceLen buf {buf}"
                ),
            });
        };
        let ins = LoweredInstr::new(
            LoweredOp::SliceLen { dst, buf },
            SelectedClass::Scalar64,
            Some(nid),
            MachineOp::Mov { dst, src },
        );
        self.emit_dst(cur_block, nid, dst, spill, ins)
    }

    fn lower_scalar_mem(
        &mut self,
        cur_block: usize,
        nid: NodeId,
        buf: u8,
        idx: NodeId,
        store_val: Option<NodeId>,
        class: SelectedClass,
    ) -> Result<(), DangerSignal> {
        let (s0, s1) = self.spill_scratches();
        let elem_ty = self.func.bufs[usize::from(buf)].elem_ty;
        if let Some(val) = store_val {
            let src = self.load_operand_with_scratch(cur_block, val, s0)?;
            let idx_op = self.operand_reg_or_imm(cur_block, idx, s1)?;
            let (idx, disp) = mem_index_disp(idx_op, elem_ty);
            let op = LoweredOp::Store {
                buf,
                idx,
                disp,
                src,
                elem_ty,
                vec_lanes: 1,
            };
            let w = MachineOp::Store {
                buf,
                idx: idx_op,
                src,
                elem_ty,
            };
            self.push_instr(cur_block, op, class_for_elem(elem_ty), Some(nid), w);
            return Ok(());
        }
        let (dst, spill) = self.resolve_dst_and_spill_in_block(cur_block, nid, 0)?;
        let idx_op = self.operand_reg_or_imm(cur_block, idx, s1)?;
        let (idx, disp) = mem_index_disp(idx_op, elem_ty);
        let op = LoweredOp::Load {
            dst,
            buf,
            idx,
            disp,
            elem_ty,
            vec_lanes: 1,
        };
        let w = MachineOp::Load {
            dst,
            buf,
            idx: idx_op,
            elem_ty,
        };
        self.emit_dst(
            cur_block,
            nid,
            dst,
            spill,
            LoweredInstr::new(op, class, Some(nid), w),
        )
    }

    pub(super) fn lower_load(
        &mut self,
        cur_block: usize,
        nid: NodeId,
        buf: u8,
        idx: NodeId,
        class: SelectedClass,
    ) -> Result<(), DangerSignal> {
        self.lower_scalar_mem(cur_block, nid, buf, idx, None, class)
    }

    pub(super) fn lower_store(
        &mut self,
        cur_block: usize,
        nid: NodeId,
        buf: u8,
        idx: NodeId,
        val: NodeId,
    ) -> Result<(), DangerSignal> {
        self.lower_scalar_mem(cur_block, nid, buf, idx, Some(val), SelectedClass::Scalar64)
    }

    pub(super) fn lower_bounds_check(
        &mut self,
        cur_block: usize,
        region_id: RegionId,
        nid: NodeId,
        idx: NodeId,
        len: NodeId,
    ) -> Result<(), DangerSignal> {
        let ty = self.func.nodes[nid].ty;
        let (s0, s1) = self.spill_scratches();
        let dom = node_domain(self.func, self.safety, region_id, idx);
        let discharged = is_discharged(self.safety, region_id, nid, true);
        let _ = select_rule(IslePattern::BoundsCheckElide, dom, discharged, self.profile);
        if !discharged {
            let lhs = self.load_operand_with_scratch(cur_block, idx, s0)?;
            let rhs = self.operand_reg_or_imm(cur_block, len, s1)?;
            let op = LoweredOp::TrapIf {
                cond_zero: false,
                lhs,
                rhs,
                cmp: CmpKind::Uge,
            };
            self.blocks[cur_block].emit(op, SelectedClass::Scalar64, None);
        } else if self.use_counts[nid] == 0 {
            self.dead_nodes.insert(nid);
            return Ok(());
        }
        let (dst, spill) = self.resolve_dst_and_spill_in_block(cur_block, nid, 0)?;
        self.materialize_into(cur_block, dst, idx, ty, Some(nid))?;
        if let Some(slot) = spill {
            self.emit_spill_store(cur_block, slot, dst, ty, nid);
        }
        Ok(())
    }

    pub(super) fn lower_safety_assert(
        &mut self,
        cur_block: usize,
        region_id: RegionId,
        nid: NodeId,
        cond: NodeId,
    ) -> Result<(), DangerSignal> {
        if is_discharged(self.safety, region_id, nid, false) {
            return Ok(());
        }
        let (s0, _) = self.spill_scratches();
        let ty = self.func.nodes[cond].ty;
        let trap_lhs = match self.operand_of(cond)? {
            MachineOperand::Imm(c) if c != 0 => None,
            MachineOperand::Imm(_) => {
                let sc = self.borrow_or_scratch(cur_block, s0, 0)?;
                self.materialize_into(cur_block, sc, cond, ty, None)?;
                Some(sc)
            }
            MachineOperand::Reg(lhs) => {
                self.forbid_gpr(lhs);
                Some(lhs)
            }
            MachineOperand::StackSlot(slot) => {
                let sc = self.borrow_or_scratch(cur_block, s0, 0)?;
                self.emit_spill_load(cur_block, sc, slot, ty, cond);
                Some(sc)
            }
            MachineOperand::Mem { .. } => {
                Some(self.load_operand_with_scratch(cur_block, cond, s0)?)
            }
        };
        if let Some(lhs) = trap_lhs {
            let op = LoweredOp::TrapIf {
                cond_zero: true,
                lhs,
                rhs: MachineOperand::Imm(0),
                cmp: CmpKind::Eq,
            };
            self.blocks[cur_block].emit(op, SelectedClass::Scalar64, None);
        }
        Ok(())
    }
}
