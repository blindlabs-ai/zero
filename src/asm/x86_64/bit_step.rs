//! Branchless bit-step emitters (`BranchlessLsbXor`) for `X86Builder`.

use crate::ir::{ElemTy, MachineOp, NodeId, PhysReg};

use super::encode::{R11, X86Builder, map_gpr, modrm, rex_byte};

impl X86Builder {
    fn emit_u32_reg_op(&mut self, rex: u8, bytes: &[u8], wop: &MachineOp, sn: Option<NodeId>) {
        if rex != 0x40 {
            let mut out = Vec::with_capacity(1 + bytes.len());
            out.push(rex);
            out.extend_from_slice(bytes);
            self.raw(&out, wop, sn);
        } else {
            self.raw(bytes, wop, sn);
        }
    }

    pub(super) fn emit_branchless_lsb_xor(
        &mut self,
        dst: PhysReg,
        src: PhysReg,
        poly: u32,
        _elem_ty: ElemTy,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        let (d, s, pb) = (map_gpr(dst), map_gpr(src), poly.to_le_bytes());
        self.opt_rr(false, 0x89, s, R11, &wop, sn);
        self.opt_rr(false, 0xD1, 5, R11, &wop, sn);
        self.emit_u32_reg_op(
            rex_byte(false, 0, 0, R11),
            &[0x81, modrm(3, 6, R11), pb[0], pb[1], pb[2], pb[3]],
            &wop,
            sn,
        );
        if d != s {
            self.opt_rr(false, 0x89, s, d, &wop, sn);
        }
        self.opt_rr(false, 0xD1, 5, d, &wop, sn);
        self.emit_u32_reg_op(
            rex_byte(false, d, 0, R11),
            &[0x0F, 0x42, modrm(3, d, R11)],
            &wop,
            sn,
        );
    }
}
