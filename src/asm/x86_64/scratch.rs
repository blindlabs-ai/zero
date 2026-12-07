//! Aligned stack scratch-frame prologue/epilogue and `prefetcht0` emission for `X86Builder`.

use crate::asm::backend_common::mal_bin;
use crate::asm::isle::LoweredFunction;
use crate::ir::{DangerSignal, ElemTy, MachineOp, NodeId, PhysReg};

use super::encode::{RBP, RSP, X86Builder, map_gpr};

const MAX_PROBED_STACK_BYTES: u32 = 131_072;

impl X86Builder {
    pub(super) fn uses_aligned_scratch_frame(lf: &LoweredFunction) -> bool {
        if lf.reg_map.frame_bytes == 0 || !lf.reg_map.stack_slots.is_empty() {
            return false;
        }
        lf.blocks
            .iter()
            .flat_map(|b| b.instrs.iter())
            .any(|ins| match ins.witness_op {
                MachineOp::Load { buf, .. } | MachineOp::Store { buf, .. } => buf == u8::MAX,
                _ => false,
            })
    }

    pub(super) fn emit_aligned_scratch_prologue(
        &mut self,
        lf: &LoweredFunction,
        callee_used: &[u8],
    ) -> Result<(), DangerSignal> {
        let fb = lf.reg_map.frame_bytes;
        if !(32..=MAX_PROBED_STACK_BYTES).contains(&fb) || !fb.is_multiple_of(32) {
            return Err(mal_bin(format!(
                "aligned scratch frame_bytes={fb} must be in 32..={MAX_PROBED_STACK_BYTES} and a multiple of 32"
            )));
        }
        if callee_used.contains(&RBP) {
            return Err(mal_bin(
                "RBP cannot be used as a callee-saved body GPR with an aligned scratch frame",
            ));
        }
        if callee_used.len() * 8 > 64 || (!callee_used.is_empty() && fb < 64) {
            return Err(mal_bin(format!(
                "callee-saved save count {} exceeds 64-byte scratch save window (frame_bytes={fb})",
                callee_used.len()
            )));
        }
        self.emit_push(RBP);
        self.emit_mov_rr(RBP, RSP, MachineOp::NopMarker, None);
        self.noop(&[0x48, 0x83, 0xE4, 0xE0]);
        if fb <= 16_384 {
            self.alu_rsp(true, fb);
        } else {
            for _ in 0..(fb / 4096) {
                self.noop(&[0x48, 0x81, 0xEC, 0x00, 0x10, 0x00, 0x00]);
                self.noop(&[0x48, 0x89, 0x2C, 0x24]);
            }
            self.alu_rsp(true, fb % 4096);
        }
        let save_base = (fb as i32) - 64;
        for (idx, &cs) in callee_used.iter().enumerate() {
            let bytes = Self::encode_mem(
                &[],
                &[0x89],
                cs,
                RSP,
                None,
                save_base + (idx as i32) * 8,
                true,
            );
            self.noop(&bytes);
        }
        Ok(())
    }

    pub(super) fn emit_aligned_scratch_epilogue(
        &mut self,
        lf: &LoweredFunction,
        callee_used: &[u8],
    ) {
        let save_base = (lf.reg_map.frame_bytes as i32) - 64;
        for (idx, &cs) in callee_used.iter().enumerate().rev() {
            let bytes = Self::encode_mem(
                &[],
                &[0x8B],
                cs,
                RSP,
                None,
                save_base + (idx as i32) * 8,
                true,
            );
            self.noop(&bytes);
        }
        if self.used_ymm {
            self.noop(&[0xC5, 0xF8, 0x77]);
        }
        self.noop(&[0x48, 0x89, 0xEC]);
        self.emit_pop(RBP);
    }

    pub(super) fn resolve_buf_base_and_scale(
        &self,
        lf: &LoweredFunction,
        buf: u8,
        elem_ty: ElemTy,
    ) -> Result<(u8, u8), DangerSignal> {
        if buf == u8::MAX {
            Self::uses_aligned_scratch_frame(lf)
                .then_some((RSP, 0))
                .ok_or_else(|| {
                    mal_bin("sentinel scratch buf u8::MAX requires aligned scratch frame")
                })
        } else {
            Ok((self.buf_hw_reg(lf, buf)?, elem_ty.scale_shift()))
        }
    }

    pub(super) fn emit_prefetch(
        &mut self,
        lf: &LoweredFunction,
        buf: u8,
        idx: Option<PhysReg>,
        disp: i32,
        elem_ty: ElemTy,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) -> Result<(), DangerSignal> {
        let (br, sc) = self.resolve_buf_base_and_scale(lf, buf, elem_ty)?;
        let bytes = Self::encode_mem(
            &[],
            &[0x0F, 0x18],
            1,
            br,
            idx.map(|ir| (map_gpr(ir), sc)),
            disp,
            false,
        );
        self.emit_raw_insn(&bytes, wop, sn);
        Ok(())
    }
}
