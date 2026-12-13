//! Integer and float type-cast lowering.

use std::collections::BTreeSet;

use crate::ir::{DangerSignal, ElemTy, MachineOp, MachineOperand, NodeId};

use super::super::super::patterns::{
    LoweredInstr, LoweredOp, SelectedClass, is_zero_extended_bool,
};
use super::super::consts::BOOL_CAST_PROBE_DEPTH;
use super::super::spc_const::{is_proven_bool, is_proven_zero_ext_bits};
use super::super::types::GeneralLowerCtx;

pub(in crate::asm::isle) fn const_cast_i64(from: ElemTy, to: ElemTy, signed: bool, c: i64) -> i64 {
    if from.is_int() && to == ElemTy::F32 {
        if from == ElemTy::U32 && !signed {
            to.cast_i64(c)
        } else {
            let iv = from.cast_i128(i128::from(c));
            let f = if signed {
                (iv as i64) as f32
            } else {
                (iv as u64) as f32
            };
            i64::from(f.to_bits())
        }
    } else if from.is_int() && to == ElemTy::F64 {
        if from == ElemTy::U64 && !signed {
            to.cast_i64(c)
        } else {
            let iv = from.cast_i128(i128::from(c));
            let f = if signed {
                (iv as i64) as f64
            } else {
                (iv as u64) as f64
            };
            f.to_bits() as i64
        }
    } else if from == ElemTy::F32 && to == ElemTy::F64 {
        (f32::from_bits(c as u32) as f64).to_bits() as i64
    } else if from == ElemTy::F64 && to == ElemTy::F32 {
        i64::from((f64::from_bits(c as u64) as f32).to_bits())
    } else {
        to.cast_i64(c)
    }
}

impl<'a> GeneralLowerCtx<'a> {
    pub(super) fn lower_cast(
        &mut self,
        cur_block: usize,
        nid: NodeId,
        val: NodeId,
        to: ElemTy,
        signed: bool,
        class: SelectedClass,
    ) -> Result<(), DangerSignal> {
        let (s0, _) = self.spill_scratches();
        let (dst, spill) = match self.resolve_dst_and_spill_in_block(cur_block, nid, 0) {
            Ok(res) => res,
            Err(DangerSignal::TcbRefinementFailure { .. })
                if matches!(self.operand_of(val), Ok(MachineOperand::Imm(_))) =>
            {
                return Ok(());
            }
            Err(err) => return Err(err),
        };
        let src = match self.operand_of(val)? {
            MachineOperand::Reg(r) => {
                self.forbid_gpr(r);
                r
            }
            MachineOperand::StackSlot(slot) => {
                let sc = self.borrow_or_scratch(cur_block, s0, 0)?;
                self.emit_spill_load(cur_block, sc, slot, self.func.nodes[val].ty, val);
                sc
            }
            MachineOperand::Imm(c) => {
                let cv = const_cast_i64(self.func.nodes[val].ty, to, signed, c);
                let ins = LoweredInstr::mov(class, dst, MachineOperand::Imm(cv), Some(nid));
                return self.emit_dst(cur_block, nid, dst, spill, ins);
            }
            MachineOperand::Mem { .. } => dst,
        };
        let from = self.func.nodes[val].ty;
        let mut visited = BTreeSet::new();
        let bool_src = is_zero_extended_bool(self.func, val, BOOL_CAST_PROBE_DEPTH)
            || is_proven_bool(
                self.func,
                &self.const_vals,
                val,
                BOOL_CAST_PROBE_DEPTH,
                &mut visited,
            );
        let skip_bool = to == ElemTy::Bool && bool_src;
        let skip_widen_bool = !signed
            && matches!(
                to,
                ElemTy::U8
                    | ElemTy::U16
                    | ElemTy::U32
                    | ElemTy::U64
                    | ElemTy::I16
                    | ElemTy::I32
                    | ElemTy::I64
            )
            && bool_src;
        visited.clear();
        let skip_u8 = !signed
            && matches!(
                to,
                ElemTy::U8
                    | ElemTy::U16
                    | ElemTy::U32
                    | ElemTy::U64
                    | ElemTy::I16
                    | ElemTy::I32
                    | ElemTy::I64
            )
            && is_proven_zero_ext_bits(
                self.func,
                &self.const_vals,
                val,
                8,
                BOOL_CAST_PROBE_DEPTH,
                &mut visited,
            );
        visited.clear();
        let skip_u16 = !signed
            && matches!(
                to,
                ElemTy::U16 | ElemTy::U32 | ElemTy::U64 | ElemTy::I32 | ElemTy::I64
            )
            && is_proven_zero_ext_bits(
                self.func,
                &self.const_vals,
                val,
                16,
                BOOL_CAST_PROBE_DEPTH,
                &mut visited,
            );
        if skip_bool || skip_widen_bool || skip_u8 || skip_u16 {
            if dst != src {
                self.push_ins(
                    cur_block,
                    LoweredInstr::mov(class, dst, MachineOperand::Reg(src), Some(nid)),
                );
            }
            if let Some(slot) = spill {
                self.emit_spill_store(cur_block, slot, dst, self.func.nodes[nid].ty, nid);
            }
            return Ok(());
        }
        let op = LoweredOp::Cast {
            dst,
            src,
            from,
            to,
            signed,
        };
        let w = MachineOp::Mov {
            dst,
            src: MachineOperand::Reg(src),
        };
        self.emit_dst(
            cur_block,
            nid,
            dst,
            spill,
            LoweredInstr::new(op, class, Some(nid), w),
        )
    }
}
