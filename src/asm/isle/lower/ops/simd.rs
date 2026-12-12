//! Scalar-region SIMD lowering (`Fma`, `Broadcast`, `Shuffle`, `NarrowPack`).

use crate::ir::{DangerSignal, MachineOp, MachineOperand, NodeId, PhysReg};

use super::super::super::patterns::{LoweredInstr, LoweredOp, SelectedClass};
use super::super::types::GeneralLowerCtx;

impl<'a> GeneralLowerCtx<'a> {
    pub(super) fn lower_fma(
        &mut self,
        cur_block: usize,
        nid: NodeId,
        a: NodeId,
        b: NodeId,
        c: NodeId,
        class: SelectedClass,
    ) -> Result<(), DangerSignal> {
        let (dst, va, vb, vc) = (
            self.reg_of(nid)?,
            self.reg_of(a)?,
            self.reg_of(b)?,
            self.reg_of(c)?,
        );
        let op = LoweredOp::Fma {
            dst,
            a: va,
            b: vb,
            c: vc,
        };
        let w = MachineOp::SimdFma {
            dst,
            a: va,
            b: vb,
            c: vc,
            elem_ty: self.func.nodes[nid].ty,
            lanes: class.lanes(),
        };
        self.push_instr(cur_block, op, class, Some(nid), w);
        Ok(())
    }

    pub(super) fn lower_broadcast(
        &mut self,
        cur_block: usize,
        nid: NodeId,
        val: NodeId,
        lanes: u8,
    ) -> Result<(), DangerSignal> {
        let (s0, _) = self.spill_scratches();
        let dst = self.reg_of(nid)?;
        let src = self.operand_reg_or_imm(cur_block, val, s0)?;
        let w = match src {
            MachineOperand::Reg(s) => MachineOp::SimdBroadcast { dst, src: s, lanes },
            _ => MachineOp::SimdBroadcastConst { dst, lanes },
        };
        let op = LoweredOp::Broadcast {
            dst,
            src,
            elem_ty: self.func.nodes[nid].ty,
            lanes,
        };
        self.push_ins(
            cur_block,
            LoweredInstr::new(op, SelectedClass::VecI32x8, Some(nid), w),
        );
        Ok(())
    }

    pub(super) fn lower_binary_vec(
        &mut self,
        cur_block: usize,
        nid: NodeId,
        lhs: NodeId,
        rhs: NodeId,
        class: SelectedClass,
        build: impl FnOnce(PhysReg, PhysReg, PhysReg) -> (LoweredOp, MachineOp),
    ) -> Result<(), DangerSignal> {
        let (lop, wop) = build(self.reg_of(nid)?, self.reg_of(lhs)?, self.reg_of(rhs)?);
        self.push_instr(cur_block, lop, class, Some(nid), wop);
        Ok(())
    }
}
