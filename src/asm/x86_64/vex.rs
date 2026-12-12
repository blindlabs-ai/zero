//! Additional VEX AVX2 emitters (`vpmovmskb`, `vpshufb`, `vinserti128`,
//! `vpunpck*`, `vpsadbw`) aligned with `zero-tcb` VEX verification.

use crate::ir::{MachineOp, NodeId};

use super::encode::X86Builder;

impl X86Builder {
    pub(super) fn emit_vpmovmskb(
        &mut self,
        l: u8,
        gd: u8,
        vs: u8,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        self.emit_vex_rrr(1, 1, l, 0, 0xD7, gd, 0, vs, wop, sn);
    }

    pub(super) fn emit_vpshufb(
        &mut self,
        l: u8,
        vd: u8,
        vl: u8,
        vr: u8,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        self.emit_vex_rrr(2, 1, l, 0, 0x00, vd, vl, vr, wop, sn);
    }

    pub(super) fn emit_vpunpck_or_psadbw(
        &mut self,
        l: u8,
        opc: u8,
        vd: u8,
        vl: u8,
        vr: u8,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        self.emit_vex_rrr(1, 1, l, 0, opc, vd, vl, vr, wop, sn);
    }

    pub(super) fn emit_vinserti128(
        &mut self,
        vd: u8,
        vl: u8,
        vr: u8,
        imm8: u8,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        self.emit_vex_rri(3, 1, 1, 0, 0x38, vd, vl, vr, imm8, wop, sn);
    }
}
